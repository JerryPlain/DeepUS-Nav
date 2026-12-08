"""Contract tests for guarded relative-jog conversion."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from rus_wm.jog_adapter import reach_from_base_m, refuses_for_reach, target_from_jog


ROOT = Path(__file__).resolve().parents[1]


def test_base_frame_jog_is_added_without_rotation() -> None:
    position, orientation = target_from_jog(
        (0.2, 0.1, 0.6),
        (0.0, 0.0, 0.0, 2.0),
        (0.005, -0.002, 0.001),
        "fr3_link0",
        "fr3_link0",
        "fr3_hand_tcp",
    )
    assert position == pytest.approx((0.205, 0.098, 0.601))
    assert orientation == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_tool_frame_jog_uses_current_orientation() -> None:
    half_turn = math.sqrt(0.5)
    position, _ = target_from_jog(
        (0.2, 0.1, 0.6),
        (0.0, 0.0, half_turn, half_turn),
        (0.005, 0.0, 0.0),
        "fr3_hand_tcp",
        "fr3_link0",
        "fr3_hand_tcp",
    )
    assert position == pytest.approx((0.2, 0.105, 0.6), abs=1e-12)


def test_unknown_jog_frame_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported jog frame"):
        target_from_jog(
            (0.2, 0.1, 0.6),
            (0.0, 0.0, 0.0, 1.0),
            (0.001, 0.0, 0.0),
            "camera",
            "fr3_link0",
            "fr3_hand_tcp",
        )


def test_jog_topics_are_consistent_and_recorded() -> None:
    config = yaml.safe_load((ROOT / "config/deepusnav_console.yaml").read_text())
    console = config["deepusnav_console"]["ros__parameters"]
    adapter = config["deepusnav_jog_adapter"]["ros__parameters"]
    assert console["robot_pose_topic"] == adapter["robot_pose_topic"]
    assert console["jog_command_topic"] == adapter["jog_command_topic"]
    assert console["jog_status_topic"] == adapter["status_topic"]
    assert adapter["target_pose_topic"] == "/topic_joint_velocity_controller/target_pose"
    assert adapter["target_pose_topic"] in console["record_topics"]
    assert adapter["status_topic"] in console["record_topics"]


# ------------------------------------------------------------------------- reach ----
def test_reach_is_the_distance_from_the_base_origin() -> None:
    assert reach_from_base_m((0.66, 0.36, 0.21)) == pytest.approx(0.781, abs=1e-3)
    assert reach_from_base_m((0.0, 0.0, 0.5)) == 0.5


def test_the_workspace_box_alone_would_pass_a_pose_the_arm_cannot_reach() -> None:
    """Why the reach guard exists: the box's corner is 1.13 m out, and the pose where the
    arm followed only 3 % radially on 2026-09-21 was well inside the box."""
    config = yaml.safe_load((Path(__file__).resolve().parents[1]
                             / "config/deepusnav_console.yaml").read_text())
    p = config["deepusnav_jog_adapter"]["ros__parameters"]
    lo, hi = p["workspace_min_xyz_m"], p["workspace_max_xyz_m"]
    stretched = (0.66, 0.36, 0.21)
    assert all(a <= v <= b for v, a, b in zip(stretched, lo, hi))      # the box lets it through
    assert reach_from_base_m(stretched) > 0.72                          # a set limit would not
    assert reach_from_base_m(hi) > 1.0
    assert p["max_reach_m"] == 0.0            # shipped off; the box is the only bound


def test_the_reach_guard_refuses_outward_and_never_the_way_back() -> None:
    """The guard's own failure mode on 2026-09-21: the probe sat at 0.787 m and every jog
    was refused, including the ones that would have rescued it. Driving the function the
    adapter calls, not a copy of its condition."""
    limit = 0.72
    stuck = (0.644, 0.394, 0.210)                       # 0.787 m: already outside
    assert reach_from_base_m(stuck) == pytest.approx(0.7836, abs=1e-3)

    inward = tuple(v * 0.99 for v in stuck)             # still outside, but closer in
    assert reach_from_base_m(inward) > limit
    assert not refuses_for_reach(stuck, inward, limit)

    assert refuses_for_reach(stuck, tuple(v * 1.01 for v in stuck), limit)   # further out
    assert refuses_for_reach(stuck, stuck, limit)                            # no progress

    # From inside the limit, a step that would cross it is refused ...
    inside = (0.50, 0.30, 0.21)
    assert reach_from_base_m(inside) < limit
    assert refuses_for_reach(inside, (0.68, 0.30, 0.21), limit)
    # ... and one that stays inside is not, whichever way it goes.
    assert not refuses_for_reach(inside, (0.55, 0.30, 0.21), limit)
    assert not refuses_for_reach(inside, (0.45, 0.30, 0.21), limit)


def test_the_guard_lets_a_trapped_arm_walk_all_the_way_home() -> None:
    """Not just the first step: 5 mm at a time from 0.787 m back inside the limit, every
    one of them through the real function."""
    limit, pos, taken = 0.72, np.array([0.644, 0.394, 0.210]), 0
    while reach_from_base_m(pos) > limit and taken < 200:
        step = -0.005 * pos / np.linalg.norm(pos)       # 5 mm straight at the base
        target = pos + step
        assert not refuses_for_reach(tuple(pos), tuple(target), limit), (
            f"stuck at {reach_from_base_m(pos):.3f} m after {taken} steps")
        pos, taken = target, taken + 1
    assert reach_from_base_m(pos) <= limit and taken == 13


def test_the_shipped_default_imposes_no_reach_limit() -> None:
    """Off unless the operator asks for it: 0 means every jog passes the reach check,
    however far out the arm already is."""
    stuck = (0.666, 0.396, 0.205)
    assert reach_from_base_m(stuck) > 0.8
    for target in ((0.9, 0.5, 0.3), (1.2, 0.0, 0.2), stuck):
        assert not refuses_for_reach(stuck, target, 0.0)
    # and the mechanism still works when a limit is given
    assert refuses_for_reach(stuck, (0.9, 0.5, 0.3), 0.72)
