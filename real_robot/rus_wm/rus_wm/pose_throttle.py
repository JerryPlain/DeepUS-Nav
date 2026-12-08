"""Sample-and-hold relay for the robot pose, so inference does not subscribe at 100 Hz.

``fr3_state`` republishes the FR3's pose at 100 Hz, which the jog adapter wants: its safety
timeout is 0.5 s and a stale pose there means a jog is refused.  The inference node wants
something else entirely -- it reads the pose once per tick, at 1 Hz, and only to know that
the robot is alive and where it has moved since the last frame.

Subscribing to 100 Hz to use 1 Hz is not free.  Measured on this Jetson, each message
delivered into the inference process costs roughly 12 ms of executor overhead, and 100 of
them a second is more than a core: the V-JEPA2 encode in the same process went from 285 ms
to over 800 ms with nothing else changed.  The work does not disappear by moving it here,
but it stops competing with a GPU pipeline that is launch-bound.

**Sample-and-hold, not decimation.**  Every tick republishes the *most recent* pose rather
than every n-th one, so the relayed pose is never older than one period plus the bridge's
own latency, whatever pattern the source arrives in.  The header is passed through
untouched: it is the robot's own timestamp and this node is not a better authority on when
the pose was true.
"""

from __future__ import annotations

import math
import time

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class PoseThrottle(Node):
    """Republish the latest pose at a fixed, lower rate."""

    def __init__(self) -> None:
        super().__init__("pose_throttle")
        defaults = {
            "input_topic": "/fr3/current_pose",
            "output_topic": "/fr3/current_pose_throttled",
            "rate_hz": 10.0,
            # Stop republishing a pose this old rather than holding a dead one forever: a
            # consumer's freshness check is the safety property, and a relay that keeps
            # restamping a stale pose would defeat it.
            "input_timeout_sec": 0.5,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.params = {name: self.get_parameter(name).value for name in defaults}

        rate = float(self.params["rate_hz"])
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("rate_hz must be positive and finite")
        timeout = float(self.params["input_timeout_sec"])
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("input_timeout_sec must be positive and finite")
        if str(self.params["input_topic"]) == str(self.params["output_topic"]):
            raise ValueError("input_topic and output_topic must differ; relaying a topic "
                            "onto itself would feed the node its own output")

        self._latest: PoseStamped | None = None
        self._received_at = -math.inf
        self._relayed = 0
        self._received = 0
        self._stale_holds = 0

        self.publisher = self.create_publisher(
            PoseStamped, str(self.params["output_topic"]), qos_profile_sensor_data
        )
        self.create_subscription(
            PoseStamped, str(self.params["input_topic"]), self._on_pose,
            qos_profile_sensor_data,
        )
        self.create_timer(1.0 / rate, self._relay)
        self.create_timer(10.0, self._report)
        self.get_logger().info(
            f"relaying {self.params['input_topic']} -> {self.params['output_topic']} "
            f"at {rate:g} Hz (sample and hold, {timeout:g} s input timeout)"
        )

    def _on_pose(self, msg: PoseStamped) -> None:
        self._latest = msg
        self._received_at = time.monotonic()
        self._received += 1

    def _relay(self) -> None:
        if self._latest is None:
            return
        if time.monotonic() - self._received_at > float(self.params["input_timeout_sec"]):
            self._stale_holds += 1
            return
        self.publisher.publish(self._latest)
        self._relayed += 1

    def _report(self) -> None:
        """Ten-second counts, so a relay that silently stops shows up in the log."""
        self.get_logger().info(
            f"in {self._received / 10.0:.1f} Hz, out {self._relayed / 10.0:.1f} Hz"
            + (f", {self._stale_holds} stale holds" if self._stale_holds else "")
        )
        self._received = self._relayed = self._stale_holds = 0


def main(args=None) -> None:
    """Run the pose throttle until ROS shuts down."""
    rclpy.init(args=args)
    node: PoseThrottle | None = None
    try:
        node = PoseThrottle()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
