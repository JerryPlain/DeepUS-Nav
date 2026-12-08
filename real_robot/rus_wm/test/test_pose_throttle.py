"""The pose relay: its configuration guards and its sample-and-hold decision."""

import math
import time

from geometry_msgs.msg import PoseStamped
import pytest
import rclpy

from rus_wm.pose_throttle import PoseThrottle


@pytest.fixture
def ros():
    """A context for one node.  ROS is initialised per test so a failure cannot leak one."""
    rclpy.init()
    try:
        yield
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def _node(**overrides) -> PoseThrottle:
    parameters = [rclpy.parameter.Parameter(name, value=value)
                  for name, value in overrides.items()]
    return PoseThrottle() if not parameters else _with(parameters)


def _with(parameters) -> PoseThrottle:
    import rclpy.node

    original = rclpy.node.Node.declare_parameter

    def declare(self, name, value=None, *args, **kwargs):
        for parameter in parameters:
            if parameter.name == name:
                value = parameter.value
        return original(self, name, value, *args, **kwargs)

    rclpy.node.Node.declare_parameter = declare
    try:
        return PoseThrottle()
    finally:
        rclpy.node.Node.declare_parameter = original


def _pose(x: float = 0.1) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = "base"
    msg.pose.position.x = x
    msg.pose.orientation.w = 1.0
    return msg


# ------------------------------------------------------------------------ configuration ----
@pytest.mark.parametrize("bad", [
    {"rate_hz": 0.0},
    {"rate_hz": -5.0},
    {"rate_hz": float("inf")},
    {"input_timeout_sec": 0.0},
])
def test_invalid_configuration_is_refused(ros, bad: dict) -> None:
    with pytest.raises(ValueError):
        _with([rclpy.parameter.Parameter(k, value=v) for k, v in bad.items()])


def test_relaying_a_topic_onto_itself_is_refused(ros) -> None:
    """It would feed the node its own output, which no timeout would ever clear."""
    with pytest.raises(ValueError, match="relaying a topic onto itself"):
        _with([rclpy.parameter.Parameter("input_topic", value="/fr3/current_pose"),
               rclpy.parameter.Parameter("output_topic", value="/fr3/current_pose")])


def test_defaults_separate_the_source_from_the_relay(ros) -> None:
    node = _node()
    try:
        assert node.params["input_topic"] == "/fr3/current_pose"
        assert node.params["output_topic"] == "/fr3/current_pose_throttled"
        assert node.params["rate_hz"] == pytest.approx(10.0)
        # Five samples inside the consumers' 0.5 s freshness window.
        assert node.params["rate_hz"] * float(node.params["input_timeout_sec"]) >= 5.0
    finally:
        node.destroy_node()


# --------------------------------------------------------------------- sample and hold ----
def test_nothing_is_relayed_before_the_first_pose(ros) -> None:
    node = _node()
    try:
        node._relay()
        assert node._relayed == 0
        assert node._stale_holds == 0
    finally:
        node.destroy_node()


def test_the_latest_pose_is_republished_not_every_one(ros) -> None:
    """Three arrivals then one tick publishes once, and it is the newest."""
    node = _node()
    try:
        for x in (0.1, 0.2, 0.3):
            node._on_pose(_pose(x))
        node._relay()
        assert node._received == 3
        assert node._relayed == 1
        assert node._latest.pose.position.x == pytest.approx(0.3)
    finally:
        node.destroy_node()


def test_the_same_pose_is_held_across_ticks(ros) -> None:
    """Sample and hold: a tick with no new arrival still republishes, so the consumer's own
    freshness check sees a live pose rather than a gap the source never had."""
    node = _node()
    try:
        node._on_pose(_pose())
        node._relay()
        node._relay()
        assert node._relayed == 2
        assert node._received == 1
    finally:
        node.destroy_node()


def test_a_stale_pose_is_not_restamped_forever(ros) -> None:
    """The relay must not keep a dead pose looking alive; that is the safety property."""
    node = _with([rclpy.parameter.Parameter("input_timeout_sec", value=0.05)])
    try:
        node._on_pose(_pose())
        node._relay()
        assert node._relayed == 1
        time.sleep(0.1)
        node._relay()
        assert node._relayed == 1          # not republished
        assert node._stale_holds == 1      # and counted
    finally:
        node.destroy_node()


def test_a_returning_stream_resumes_relaying(ros) -> None:
    node = _with([rclpy.parameter.Parameter("input_timeout_sec", value=0.05)])
    try:
        node._on_pose(_pose())
        time.sleep(0.1)
        node._relay()
        assert node._stale_holds == 1
        node._on_pose(_pose(0.4))
        node._relay()
        assert node._relayed == 1
        assert node._latest.pose.position.x == pytest.approx(0.4)
    finally:
        node.destroy_node()


def test_the_header_is_passed_through_untouched(ros) -> None:
    """The robot's own timestamp survives the relay: this node is not a better authority on
    when the pose was true, and a bag has to be able to align it with the source."""
    node = _node()
    try:
        msg = _pose()
        msg.header.stamp.sec = 12345
        msg.header.stamp.nanosec = 678
        node._on_pose(msg)
        node._relay()
        assert node._latest.header.stamp.sec == 12345
        assert node._latest.header.stamp.nanosec == 678
        assert node._latest.header.frame_id == "base"
    finally:
        node.destroy_node()


def test_the_report_resets_its_counters(ros) -> None:
    node = _node()
    try:
        node._on_pose(_pose())
        node._relay()
        node._report()
        assert (node._received, node._relayed, node._stale_holds) == (0, 0, 0)
    finally:
        node.destroy_node()
