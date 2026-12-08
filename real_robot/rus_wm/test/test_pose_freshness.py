"""The inference node's pose gate, including a stream that arrives but never advances.

Observed on this rig: ``/fr3/current_pose`` delivered 1 193 messages in twelve seconds with
exactly one distinct header stamp and one distinct position among them -- ``fr3_state`` kept
republishing its last pose at 100 Hz after its own source stopped.  Every arrival-based
freshness check passes on that stream while the data is hours old, so the gate has to look
at the stamp as well.

A bare node object is built rather than a real one: constructing
:class:`DeepUSNavInference` loads a V-JEPA2 ViT-L.  The gate is ordinary Python.
"""

import math
import threading
import time

from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import numpy as np
import pytest

from rus_wm.deepusnav_inference import DeepUSNavInference


PARAMS = {
    "state_timeout_sec": 0.5,
    "pose_stamp_timeout_sec": 2.0,
    "image_timeout_sec": 1.0,
    "image_frozen_timeout_sec": 2.0,
    "require_live_pose": True,
}


def _node() -> DeepUSNavInference:
    node = object.__new__(DeepUSNavInference)
    node._lock = threading.Lock()
    node._image = None
    node._pose = None
    node._received_at = {}
    node._pose_stamp = None
    node._pose_stamp_changed_at = -math.inf
    node._image_digest = None
    node._image_digest_changed_at = -math.inf
    node.params = dict(PARAMS)
    node.bridge = CvBridge()
    return node


def _pose(sec: int, nanosec: int = 0, x: float = 0.1) -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nanosec
    msg.pose.position.x = x
    msg.pose.orientation.w = 1.0
    return msg


def _image() -> object:
    frame = np.zeros((8, 8), dtype=np.uint8)
    return CvBridge().cv2_to_imgmsg(frame, encoding="mono8")


def _image_with(seed: int) -> object:
    frame = np.full((8, 8), seed % 256, dtype=np.uint8)
    return CvBridge().cv2_to_imgmsg(frame, encoding="mono8")


def _feed(node: DeepUSNavInference, pose: PoseStamped, seed: int = 0) -> None:
    node._on_pose(pose)
    node._on_image(_image_with(seed))


# ------------------------------------------------------------------- the stamp is tracked ----
def test_a_changing_stamp_records_when_it_changed() -> None:
    node = _node()
    node._on_pose(_pose(100))
    first = node._pose_stamp_changed_at
    assert node._pose_stamp == (100, 0)
    time.sleep(0.02)
    node._on_pose(_pose(101))
    assert node._pose_stamp == (101, 0)
    assert node._pose_stamp_changed_at > first


def test_a_repeated_stamp_does_not_refresh_the_change_time() -> None:
    """The heart of it: arrivals keep coming, so ``_received_at`` advances and the stamp's
    own clock does not."""
    node = _node()
    node._on_pose(_pose(100))
    changed_at = node._pose_stamp_changed_at
    for _ in range(50):
        node._on_pose(_pose(100))
    assert node._pose_stamp_changed_at == changed_at
    assert node._received_at["pose"] > changed_at or node._received_at["pose"] == changed_at


# ------------------------------------------------------------------------------- the gate ----
def test_a_live_stream_passes() -> None:
    node = _node()
    _feed(node, _pose(100))
    image, pose, reason = node._snapshot()
    assert reason is None
    assert image is not None and pose is not None


def test_a_frozen_stream_is_refused_although_it_keeps_arriving() -> None:
    node = _node()
    node.params["pose_stamp_timeout_sec"] = 0.05
    _feed(node, _pose(100))
    assert node._snapshot()[2] is None          # fresh at first
    time.sleep(0.1)
    for _ in range(20):                          # messages keep coming, stamp does not move
        node._on_pose(_pose(100))
    node._on_image(_image_with(1))
    reason = node._snapshot()[2]
    assert reason is not None and "frozen" in reason
    # Arrival age is not what tripped it; the message just arrived.
    assert node._received_at["pose"] == pytest.approx(time.monotonic(), abs=0.2)


def test_an_advancing_stamp_clears_the_frozen_state() -> None:
    node = _node()
    node.params["pose_stamp_timeout_sec"] = 0.05
    _feed(node, _pose(100))
    time.sleep(0.1)
    node._on_pose(_pose(100))
    assert "frozen" in node._snapshot()[2]
    node._on_pose(_pose(101))                    # the robot starts reporting again
    node._on_image(_image_with(2))
    assert node._snapshot()[2] is None


def test_a_stale_arrival_is_still_reported_as_a_stale_arrival() -> None:
    """The two failures are distinct and must not be collapsed: one is a dead link, the
    other a live link carrying dead data."""
    node = _node()
    _feed(node, _pose(100))
    node._received_at["pose"] = time.monotonic() - 5.0
    reason = node._snapshot()[2]
    assert reason == "waiting for a fresh robot pose"


def test_a_missing_image_is_reported_before_the_pose() -> None:
    node = _node()
    node._on_pose(_pose(100))
    assert node._snapshot()[2] == "waiting for a fresh ultrasound image"


def test_an_invalid_pose_is_refused_even_when_fresh() -> None:
    node = _node()
    bad = _pose(100)
    bad.pose.orientation.w = 0.0                 # zero-norm quaternion
    _feed(node, bad)
    assert node._snapshot()[2] == "robot pose contains invalid values"


def test_the_position_is_converted_from_metres_to_millimetres() -> None:
    """``/fr3/current_pose`` is metres; the atlas's scale is millimetres per canonical unit.
    A missed factor of a thousand does not raise, it silently invents motion."""
    pose = _pose(100)
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = 0.0386, 0.0101, 0.5189
    assert DeepUSNavInference._position_mm(pose) == pytest.approx([38.6, 10.1, 518.9])


# ------------------------------------------------------- parameters are start-up only ----
def test_a_runtime_parameter_change_is_refused_with_a_reason() -> None:
    """``self.params`` is a snapshot and the model is built from it in ``__init__``, so a
    later change reaches nothing.  Without this guard ``ros2 param set model_profile atlas``
    reports success and ``ros2 param get`` then disagrees with the running profile."""
    import rclpy.parameter

    class _Logger:
        def __init__(self): self.warnings = []
        def warning(self, text): self.warnings.append(text)

    node = object.__new__(DeepUSNavInference)
    logger = _Logger()
    node.get_logger = lambda: logger
    result = node._reject_runtime_change(
        [rclpy.parameter.Parameter("model_profile", value="atlas")]
    )
    assert result.successful is False
    assert "model_profile" in result.reason and "Restart" in result.reason
    assert logger.warnings and "refused parameter change" in logger.warnings[0]


# ------------------------------------------------- running without a live robot, on purpose ----
def test_without_require_live_pose_a_frozen_stream_still_localises() -> None:
    """Hand-guiding releases FCI on an FR3, which freezes the pose.  The sweep test reads
    only the single-frame localisation, which never touches the pose, so it has to be able
    to run -- degraded, and saying so, rather than refused."""
    node = _node()
    node.params["require_live_pose"] = False
    node.params["pose_stamp_timeout_sec"] = 0.05
    _feed(node, _pose(100))
    time.sleep(0.1)
    for _ in range(10):
        node._on_pose(_pose(100))
    node._on_image(_image_with(3))
    image, pose, reason = node._snapshot()
    assert reason is None          # it runs
    assert image is not None
    assert pose is None            # but the belief gets nothing to fold


def test_without_require_live_pose_a_missing_image_is_still_refused() -> None:
    """The frame is the one input nothing can stand in for."""
    node = _node()
    node.params["require_live_pose"] = False
    node._on_pose(_pose(100))
    assert node._snapshot()[2] == "waiting for a fresh ultrasound image"


def test_without_require_live_pose_a_live_pose_is_still_passed_through() -> None:
    node = _node()
    node.params["require_live_pose"] = False
    _feed(node, _pose(100))
    assert node._snapshot()[1] is not None


def test_without_require_live_pose_an_invalid_pose_degrades_rather_than_blocks() -> None:
    node = _node()
    node.params["require_live_pose"] = False
    bad = _pose(100)
    bad.pose.orientation.w = 0.0
    _feed(node, bad)
    image, pose, reason = node._snapshot()
    assert reason is None and image is not None and pose is None


# ----------------------------------------------------- the picture itself must change ----
def test_a_frozen_picture_is_refused_although_frames_keep_arriving() -> None:
    """A scanner in FREEZE keeps the capture card emitting one frame at full rate, so
    arrival age stays fresh while the content is static -- observed as 104 byte-identical
    frames in 8 s at 13 Hz. That is not a picture inference may run on."""
    node = _node()
    node.params["image_frozen_timeout_sec"] = 0.05
    _feed(node, _pose(100), seed=7)
    assert node._snapshot()[2] is None
    time.sleep(0.1)
    for _ in range(5):
        node._on_image(_image_with(7))            # same bytes, again and again
    node._on_pose(_pose(101))
    reason = node._snapshot()[2]
    assert reason is not None and "frozen" in reason and "FREEZE" in reason


def test_a_changing_picture_clears_the_frozen_state() -> None:
    node = _node()
    node.params["image_frozen_timeout_sec"] = 0.05
    _feed(node, _pose(100), seed=7)
    time.sleep(0.1)
    node._on_image(_image_with(7))
    assert "frozen" in node._snapshot()[2]
    node._on_image(_image_with(8))                # the scanner is unfrozen
    node._on_pose(_pose(101))
    assert node._snapshot()[2] is None


def test_frozen_picture_is_refused_even_when_a_live_pose_is_not_required() -> None:
    """The frame is the one input nothing can stand in for."""
    node = _node()
    node.params["require_live_pose"] = False
    node.params["image_frozen_timeout_sec"] = 0.05
    _feed(node, _pose(100), seed=1)
    time.sleep(0.1)
    node._on_image(_image_with(1))
    assert "frozen" in node._snapshot()[2]


# ------------------------------------------------- the surface calibration is live ----
def _calib_node() -> DeepUSNavInference:
    """A bare node with just what the parameter callback touches."""
    class _Atlas:
        world_to_anatomical = None
        reset_calls = 0
        def reset_belief(self): self.reset_calls += 1

    class _Logger:
        def __init__(self): self.warnings = []
        def warning(self, text): self.warnings.append(text)

    from rus_wm.surface_motion import SurfaceMotionModel, basis_from_axes
    node = object.__new__(DeepUSNavInference)
    node.get_logger = lambda: _Logger()
    node.atlas = _Atlas()
    # The phantom calibration, so the fixture's model and its parameters agree.
    node.params = {"surface_lateral_mm": [1.5, 0.0, 0.0],
                   "surface_cranio_caudal_mm": [0.0, 1.5, 0.0],
                   "surface_depth_mm": [0.0, 0.0, -1.5],
                   "surface_depth_per_step_mm": 0.0}
    node.surface_motion = SurfaceMotionModel(basis_mm=basis_from_axes(
        node.params["surface_lateral_mm"], node.params["surface_cranio_caudal_mm"],
        depth_mm=node.params["surface_depth_mm"]))
    return node


def test_flipping_the_calibration_sign_applies_without_a_restart() -> None:
    """Finding a sign inverted is what a first run is for; a restart costs fifteen
    seconds of model loading and re-placing the probe."""
    import numpy as np
    import rclpy.parameter

    node = _calib_node()
    before = node.surface_motion.base_to_anatomical_mm().copy()
    r = node._reject_runtime_change(
        [rclpy.parameter.Parameter("surface_cranio_caudal_mm", value=[0.0, -1.5, 0.0])])
    assert r.successful
    assert node.params["surface_cranio_caudal_mm"] == [0.0, -1.5, 0.0]
    after = node.surface_motion.base_to_anatomical_mm()
    assert not np.allclose(before, after)
    # A robot +Y displacement now reads as cranio-caudal with the opposite sign.
    assert (after @ [0.0, 1.0, 0.0])[2] == pytest.approx(-(before @ [0.0, 1.0, 0.0])[2])
    assert node.atlas.reset_calls == 1      # the window was folded with the old map


def test_an_unusable_calibration_is_refused_and_changes_nothing() -> None:
    import rclpy.parameter

    node = _calib_node()
    kept = node.surface_motion
    r = node._reject_runtime_change(
        [rclpy.parameter.Parameter("surface_lateral_mm", value=[0.0, 0.0, 0.0])])
    assert not r.successful and "invalid calibration" in r.reason
    assert node.surface_motion is kept and node.atlas.reset_calls == 0


def test_other_parameters_are_still_refused() -> None:
    import rclpy.parameter

    node = _calib_node()
    r = node._reject_runtime_change(
        [rclpy.parameter.Parameter("model_profile", value="atlas")])
    assert not r.successful and "Restart" in r.reason


# ------------------------------------------------------ the fan rectifier is live too ----
def _fan_params(**over) -> list:
    import rclpy.parameter
    values = {"rectify_fan": True, "fan_apex_px": [400.0, -300.0], "fan_face_radius_px": 500.0,
              "fan_half_fov_deg": 30.0, "fan_bottom_radius_px": 0.0, "fan_mm_per_px": 0.12,
              "fan_lateral_offset_mm": 0.0, **over}
    return [rclpy.parameter.Parameter(k, value=v) for k, v in values.items()]


def _fan_node() -> DeepUSNavInference:
    node = _calib_node()
    node.params.update({"rectify_fan": False, "fan_apex_px": [0.0, 0.0],
                        "fan_face_radius_px": 0.0, "fan_half_fov_deg": 0.0,
                        "fan_bottom_radius_px": 0.0, "fan_mm_per_px": 0.0,
                        "fan_lateral_offset_mm": 0.0})
    node.rectifier = None
    return node


def test_the_fan_can_be_fitted_against_the_running_node() -> None:
    """fan_fit.py measures the live picture and pushes the numbers here; a restart would
    cost the model load and re-placing the probe, and would not change the picture."""
    from rus_wm.fan_rectify import FanRectifier
    node = _fan_node()
    r = node._reject_runtime_change(_fan_params())
    assert r.successful, r.reason
    assert isinstance(node.rectifier, FanRectifier)
    assert node.rectifier.mm_per_px == pytest.approx(0.12)
    assert node.atlas.reset_calls == 1                 # the window saw a different picture


def test_an_unusable_fan_is_refused_and_the_old_one_kept() -> None:
    node = _fan_node()
    assert node._reject_runtime_change(_fan_params()).successful
    kept = node.rectifier
    r = node._reject_runtime_change(_fan_params(fan_face_radius_px=0.0))
    assert not r.successful and "invalid fan" in r.reason
    assert node.rectifier is kept


def test_turning_rectification_off_feeds_the_raw_sector_again() -> None:
    import rclpy.parameter
    node = _fan_node()
    assert node._reject_runtime_change(_fan_params()).successful
    r = node._reject_runtime_change([rclpy.parameter.Parameter("rectify_fan", value=False)])
    assert r.successful and node.rectifier is None


def test_an_unfitted_fan_at_startup_feeds_raw_and_says_so() -> None:
    """Zeros in the yaml mean "not measured yet"; the node must come up regardless, so the
    fit can be done against its live picture, and must not pretend to rectify."""
    node = _fan_node()
    node.params["rectify_fan"] = True
    assert node._build_rectifier(node.params) is None
    assert "RAW FAN" in node._rectify_tag()


def test_surface_and_fan_changes_do_not_interfere() -> None:
    import rclpy.parameter
    node = _fan_node()
    before = node.surface_motion
    r = node._reject_runtime_change(_fan_params())
    assert r.successful and node.surface_motion is before      # untouched by a fan change
    r = node._reject_runtime_change(
        [rclpy.parameter.Parameter("surface_cranio_caudal_mm", value=[0.0, -1.5, 0.0])])
    assert r.successful and node.rectifier is not None         # untouched by a surface change
