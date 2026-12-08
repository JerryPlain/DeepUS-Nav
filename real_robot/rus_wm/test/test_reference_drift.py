"""The recording's claim that a run used the reference settings has to be checkable."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import pytest  # noqa: E402
import record_ui  # noqa: E402


def _snap(**inference) -> dict:
    params = {**record_ui.REFERENCE, **inference}
    return {"_inference_params": params, "auto_jog": {"max_steps": 60}}


def test_the_reference_settings_report_no_drift() -> None:
    assert record_ui.reference_drift(_snap()) == []


def test_a_changed_belief_window_is_reported() -> None:
    """The one I nearly talked us into changing: it is the reference's K, not a knob."""
    drift = record_ui.reference_drift(_snap(atlas_belief_window=8))
    assert len(drift) == 1 and "atlas_belief_window: 8 here, 3 in the reference" in drift[0]


def test_a_missing_setting_is_reported_rather_than_passing_quietly() -> None:
    snap = _snap()
    del snap["_inference_params"]["cem_topk"]
    assert any("cem_topk: not configured here" in line
               for line in record_ui.reference_drift(snap))


def test_the_shipped_config_matches_the_reference() -> None:
    """The yaml the launch loads, checked against the reference on every test run."""
    snap = record_ui.config_snapshot(live=False)
    snap["auto_jog"] = {**snap["auto_jog"], "max_steps": 60}   # the budget is the operator's
    assert record_ui.reference_drift(snap) == []


def test_the_rig_s_own_limits_are_declared_not_compared() -> None:
    """Rotation and depth cannot be matched by editing the yaml, so they are listed."""
    listed = " ".join(record_ui.STANDING_DEVIATIONS)
    assert "rotation is planned but never commanded" in listed
    assert "depth is never commanded" in listed


#: The phantom calibration: one index step is 1.5 mm, as in the reference's subjects.
CALIB = {"surface_lateral_mm": [1.5, 0.0, 0.0],
         "surface_cranio_caudal_mm": [0.0, 1.5, 0.0],
         "surface_depth_mm": [0.0, 0.0, -1.5]}


def test_the_policy_decides_its_own_step() -> None:
    """The action is bounded, so its reach is fixed by the calibration, not by us."""
    assert record_ui.policy_max_step_mm({"surface_calibration": CALIB}) == pytest.approx(
        4.2426, abs=1e-3)


def test_clipping_the_policys_step_is_reported_as_drift() -> None:
    """The run of 2026-09-21 was clipped to 3 mm on every one of its eight steps."""
    snap = _snap()
    snap["surface_calibration"] = CALIB
    snap["auto_jog"] = {"max_steps": 60, "max_step_mm": 3.0}
    drift = record_ui.reference_drift(snap)
    assert len(drift) == 1
    assert "clips the policy's own 4.24 mm step" in drift[0] and "29% shorter" in drift[0]


def test_a_ceiling_above_the_policys_reach_is_not_drift() -> None:
    snap = _snap()
    snap["surface_calibration"] = CALIB
    snap["auto_jog"] = {"max_steps": 60, "max_step_mm": 4.5}
    assert record_ui.reference_drift(snap) == []


def test_an_unreadable_calibration_does_not_invent_drift() -> None:
    snap = _snap()
    snap["surface_calibration"] = {"surface_lateral_mm": [0.0, 0.0, 0.0]}
    snap["auto_jog"] = {"max_steps": 60, "max_step_mm": 0.1}
    assert record_ui.reference_drift(snap) == []


def test_turning_the_lateral_axis_down_is_recorded_as_drift() -> None:
    """It is the operator overriding the policy on one axis; the ledger has to say so."""
    snap = _snap(); snap["auto_jog"] = {"max_steps": 60, "lateral_gain": 0.0}
    drift = record_ui.reference_drift(snap)
    assert any("lateral_gain: 0 here" in line and "cranio-caudal line" in line for line in drift)
    snap["auto_jog"] = {"max_steps": 60, "lateral_gain": 1.0}
    assert not any("lateral_gain" in line for line in record_ui.reference_drift(snap))


def _wm_snap(**over) -> dict:
    params = {**record_ui.REFERENCE_WM, "wm_planner": "cem", "wm_goal": "atlas_appearance",
              "model_profile": "vjepa", **over}
    return {"_inference_params": params, "model_profile": "vjepa", "auto_jog": {"max_steps": 60}}


def test_a_world_model_run_is_held_to_dino_wms_constants_not_the_beliefs() -> None:
    assert record_ui.reference_drift(_wm_snap()) == []
    drift = record_ui.reference_drift(_wm_snap(wm_horizon=2))
    assert drift == ["wm_horizon: 2 here, 5 in the reference"]
    # The belief's constants are not asked of a world-model run.
    assert not any("atlas_belief_window" in d for d in drift)


def test_the_greedy_planner_and_the_oracle_goal_are_named_as_departures() -> None:
    drift = record_ui.reference_drift(_wm_snap(wm_planner="greedy", wm_goal="image"))
    assert any("wm_planner: greedy" in d for d in drift)
    assert any("oracle protocol" in d for d in drift)


def test_world_model_recordings_are_named_by_planner_and_goal() -> None:
    # The shape config_snapshot actually produces: the world-model settings live under
    # _inference_params, not at the top level.
    snap = {"model_profile": "vjepa", "auto_jog": {"max_step_mm": 4.5, "min_interval_sec": 1.0},
            "_inference_params": {"wm_planner": "greedy", "wm_goal": "image"}}
    assert "__vjepa__wm-greedy-image__" in record_ui.video_name("run01", snap)
    snap = {"model_profile": "vjepa", "wm_planner": "cem", "wm_goal": "atlas_appearance",
            "auto_jog": {"max_step_mm": 4.5, "min_interval_sec": 1.0}}
    name = record_ui.video_name("run01", snap)
    assert "__vjepa__wm-cem-atlas_appearance__" in name
    snap = {"model_profile": "atlas", "atlas_planner": "cem",
            "auto_jog": {"max_step_mm": 4.5, "min_interval_sec": 1.0}}
    assert "__atlas__cem__" in record_ui.video_name("run01", snap)
