"""The rig's run metrics have to be the reference metrics, computed on a planted truth."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from rus_wm import run_metrics as rm


def test_in_plane_error_and_its_components_follow_the_calibration() -> None:
    """A calibration whose lateral axis is base +X and cranio-caudal is base +Y."""
    axes = rm.in_plane_axes({"surface_lateral_mm": [1.5, 0, 0],
                             "surface_cranio_caudal_mm": [0, 1.5, 0]})
    poses = np.array([[130.0, 40.0, 210.0], [100.0, 10.0, 205.0]])   # z ignored
    err = rm.position_errors(poses, np.array([100.0, 0.0, 999.0]), axes)
    assert err["pos_error_mm"] == pytest.approx([50.0, 10.0])
    assert err["lateral_mm"] == pytest.approx([30.0, 0.0])
    assert err["cranio_mm"] == pytest.approx([40.0, 10.0])


def test_a_rotated_calibration_rotates_the_components_not_the_length() -> None:
    axes = rm.in_plane_axes({"surface_lateral_mm": [1, 1, 0], "surface_cranio_caudal_mm": [-1, 1, 0]})
    err = rm.position_errors(np.array([[10.0, 10.0, 0.0]]), np.zeros(3), axes)
    assert err["pos_error_mm"] == pytest.approx([np.hypot(10, 10)])
    assert err["lateral_mm"] == pytest.approx([np.hypot(10, 10)])
    assert err["cranio_mm"] == pytest.approx([0.0], abs=1e-9)


def test_episode_metrics_match_the_reference_definitions() -> None:
    pos = np.array([80.0, 60.0, 35.0, 28.0, 25.0, 9.0, 12.0, 31.0, 29.0])
    m = rm.episode_metrics(pos)
    assert m["sonogym_final_pos_error_mm"] == 29.0
    assert m["ours_success"] is True and m["ours_steps_to_success"] == 5
    assert m["ours_best_pos_error_mm"] == 9.0 and m["ours_initial_pos_error_mm"] == 80.0
    assert m["ours_improvement_mm"] == 51.0
    assert m["ours_hit@30mm"] is True and m["ours_steps_to_hit@30mm"] == 3
    # Of the five steps after first entering 30 mm (25, 9, 12, 31, 29): four inside.
    assert m["ours_retention@30mm"] == pytest.approx(4 / 5)
    assert m["ours_occupancy@30mm"] == pytest.approx(5 / 9)
    assert m["ours_final_within@30mm"] is True


def test_parity_with_the_reference_implementation_when_it_is_importable() -> None:
    """Same numbers as deepusnav.envs.protocol on the same trace, key for key."""
    src = Path(os.environ.get("DEEPUSNAV_ROOT", "~/deepusnav")).expanduser() / "src"
    if not src.exists():
        pytest.skip("reference source tree not on this machine")
    sys.path.insert(0, str(src))
    protocol = pytest.importorskip("deepusnav.envs.protocol")
    pos = [70.0, 45.0, 33.0, 29.0, 8.0, 14.0, 40.0]
    trace = protocol.EpisodeTrace(pos_error_mm=pos, angle_error_rad=[0.0] * len(pos),
                                  reward=[0.0] * len(pos), patient_id="phantom")
    theirs = protocol.episode_metrics(trace)
    ours = rm.episode_metrics(np.array(pos))
    for key in ("sonogym_final_pos_error_mm", "ours_success", "ours_steps_to_success",
                "ours_best_pos_error_mm", "ours_initial_pos_error_mm", "ours_improvement_mm",
                "ours_hit@30mm", "ours_steps_to_hit@30mm", "ours_occupancy@30mm",
                "ours_final_within@30mm"):
        assert ours[key] == theirs[key], key
    assert ours["ours_retention@30mm"] == pytest.approx(theirs["ours_retention@30mm"])
    agg_t = protocol.aggregate([theirs, theirs])
    agg_o = rm.aggregate([ours, ours])
    for thr in (5, 10, 20, 30):
        assert agg_o[f"ours_success@{thr}mm"] == agg_t[f"ours_success@{thr}mm"]
    assert agg_o["ours_best_pos_error_mm"] == agg_t["ours_best_pos_error_mm"]


def test_target_in_view_is_a_named_geometric_proxy() -> None:
    m = rm.episode_metrics(np.array([50.0, 25.0]), lateral_mm=np.array([40.0, 20.0]),
                           cranio_mm=np.array([30.0, 15.0]))
    assert m["ours_target_in_view_final"] is True and m["target_in_view_is_proxy"] is True
    m = rm.episode_metrics(np.array([50.0, 45.0]), lateral_mm=np.array([40.0, 40.0]),
                           cranio_mm=np.array([30.0, 21.0]))
    assert m["ours_target_in_view_final"] is False


def test_aggregate_tiers_use_the_best_error_and_level_uses_the_final_view() -> None:
    eps = [rm.episode_metrics(np.array([60.0, 25.0, 8.0, 12.0]), lateral_mm=np.array([0, 0, 0, 5.0]),
                              cranio_mm=np.array([0, 0, 0, 10.0])),
           rm.episode_metrics(np.array([60.0, 55.0, 50.0]), lateral_mm=np.array([0, 0, 40.0]),
                              cranio_mm=np.array([0, 0, 30.0]))]
    a = rm.aggregate(eps)
    assert a["n_episodes"] == 2
    assert a["ours_success@10mm"] == 0.5 and a["ours_success@30mm"] == 0.5
    assert a["ours_success@5mm"] == 0.0
    assert a["ours_level_success"] == 0.5
    assert a["ours_median_steps@10mm"] == 2.0 and a["ours_median_steps@5mm"] is None


def test_belief_numbers_are_kept_apart_from_the_truth() -> None:
    b = rm.belief_metrics(np.array([80.0, 60.0, 38.0, 68.0]))
    assert b == {"belief_initial_mm": 80.0, "belief_best_mm": 38.0, "belief_final_mm": 68.0,
                 "belief_improvement_mm": 12.0, "belief_arrived": False}
    assert not any(k.startswith("ours_") or k.startswith("sonogym_") for k in b)


def _write_run(tmp_path: Path, with_pose: bool, target: dict | None = None) -> Path:
    csv_path = tmp_path / "20260921_1521__atlas__cem__step4.5mm_int1.0s__run01.csv"
    header = ["t", "cost_mm", "prop_x", "prop_y", "entropy_bits", "steps_sent", "travel_mm",
              "auto_reason"] + (["robot_x_mm", "robot_y_mm", "robot_z_mm"] if with_pose else [])
    rows = [[0.3, 80.0, 3, -3, 5.8, 1, 4.2, "jog"], [1.3, 60.0, 3, -3, 5.8, 2, 8.5, "jog"],
            [2.3, 45.0, 3, -3, 5.8, 3, 12.7, "jog"], [3.3, 68.0, 3, -3, 5.8, 3, 12.7, "pausing"]]
    if with_pose:
        xs = [[700.0, 400.0, 210.0], [690.0, 380.0, 210.0], [680.0, 360.0, 210.0], [680.0, 360.0, 210.0]]
        rows = [r + x for r, x in zip(rows, xs)]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    meta = {"model_profile": "atlas", "atlas_planner": "cem", "stop_reason": "arrived",
            "rectification": {"in_effect": True}, "auto_jog": {"stop_within_mm": 20.0},
            "surface_calibration": {"surface_lateral_mm": [1.5, 0, 0],
                                    "surface_cranio_caudal_mm": [0, 1.5, 0]}}
    if target:
        meta["target_pose"] = target
    csv_path.with_suffix(".json").write_text(json.dumps(meta))
    return csv_path


def test_a_run_without_a_planted_target_gets_belief_numbers_only(tmp_path: Path) -> None:
    row = rm.evaluate_run(_write_run(tmp_path, with_pose=False))
    assert row["has_target"] is False and "sonogym_final_pos_error_mm" not in row
    assert row["belief_best_mm"] == 45.0 and row["steps"] == 3 and row["rectified"] is True
    assert row["profile"] == "atlas"


def test_a_run_with_poses_and_a_target_is_scored_on_the_truth(tmp_path: Path) -> None:
    target = {"xyz_mm": [660.0, 350.0, 210.0], "note": "L4 by hand"}
    row = rm.evaluate_run(_write_run(tmp_path, with_pose=True, target=target))
    assert row["has_target"] is True
    assert row["ours_initial_pos_error_mm"] == pytest.approx(np.hypot(40, 50))
    assert row["sonogym_final_pos_error_mm"] == pytest.approx(np.hypot(20, 10))
    assert row["ours_best_pos_error_mm"] == pytest.approx(np.hypot(20, 10))
    assert row["final_lateral_mm"] == pytest.approx(20.0)
    assert row["final_cranio_mm"] == pytest.approx(10.0)
    assert row["ours_target_in_view_final"] is True
    assert row["ours_hit@30mm"] is True and row["ours_success"] is False


def test_the_ledger_is_written_in_the_reference_layout(tmp_path: Path) -> None:
    target = {"xyz_mm": [660.0, 350.0, 210.0]}
    rows = [rm.evaluate_run(_write_run(tmp_path, with_pose=True, target=target)),
            rm.evaluate_run(_write_run(tmp_path / "b", with_pose=False))
            if (tmp_path / "b").mkdir() is None else None]
    csv_path, md_path = rm.write_results(rows, tmp_path)
    got = list(csv.DictReader(csv_path.open()))
    assert len(got) == 2 and got[0]["run"].endswith("run01") and got[0]["ours_hit@30mm"] == "yes"
    md = md_path.read_text()
    assert "succ@10" in md and "| atlas | cem | yes | 2 (1 with target)" in md
    assert "belief_*" in md and "proxy" in md


def _write_wm_run(tmp_path: Path) -> Path:
    """A world-model run: no millimetre belief at all, a latent goal cost instead."""
    csv_path = tmp_path / "20260921_1730__vjepa__wm-cem-atlas_appearance__step4.5mm_int1.0s__run01.csv"
    header = ["t", "cost_mm", "cost_latent", "prop_x", "prop_y", "entropy_bits",
              "steps_sent", "travel_mm", "auto_reason",
              "robot_x_mm", "robot_y_mm", "robot_z_mm"]
    rows = [[0.3, "nan", 12.5, 3, -3, "nan", 1, 4.2, "jog", 700.0, 400.0, 210.0],
            [1.3, "nan", 11.0, 3, -3, "nan", 2, 8.5, "jog", 690.0, 380.0, 210.0],
            [2.3, "nan", 9.25, 3, -3, "nan", 3, 12.7, "jog", 680.0, 360.0, 210.0],
            [3.3, "nan", 9.75, 3, -3, "nan", 3, 12.7, "pausing", 680.0, 360.0, 210.0]]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    # The shape the recorder writes: _inference_params is dropped once the reference
    # comparison is built from it, and the two naming settings stay at the top level.
    csv_path.with_suffix(".json").write_text(json.dumps({
        "model_profile": "vjepa", "route": "world_model", "atlas_planner": "cem",
        "stop_reason": "step budget spent", "rectification": {"in_effect": True},
        "wm_planner": "cem", "wm_goal": "atlas_appearance",
        "surface_calibration": {"surface_lateral_mm": [1.5, 0, 0],
                                "surface_cranio_caudal_mm": [0, 1.5, 0]}}))
    return csv_path


def test_a_world_model_run_is_scored_on_the_same_truth_with_its_own_cost(tmp_path: Path) -> None:
    row = rm.evaluate_run(_write_wm_run(tmp_path),
                          target={"xyz_mm": [660.0, 350.0, 210.0]})
    # The truth metrics are the route's only comparable numbers, and they are unchanged.
    assert row["has_target"] is True
    assert row["sonogym_final_pos_error_mm"] == pytest.approx(np.hypot(20, 10))
    # Its own view is the latent cost, never a millimetre, and never the belief's keys.
    assert not any(k.startswith("belief_") for k in row)
    assert row["wm_cost_initial"] == 12.5 and row["wm_cost_best"] == 9.25
    assert row["wm_cost_final"] == 9.75 and row["wm_cost_improvement"] == pytest.approx(2.75)


def test_the_ledger_names_the_planner_that_actually_drove(tmp_path: Path) -> None:
    """A world-model run carries atlas_planner in its snapshot too; reporting that would
    file it in the ledger as an atlas run."""
    row = rm.evaluate_run(_write_wm_run(tmp_path))
    assert row["planner"] == "wm-cem-atlas_appearance"
    # A greedy run must not be filed as the cem row; they are different configurations.
    greedy = _write_wm_run(tmp_path / "g") if (tmp_path / "g").mkdir() is None else None
    meta = json.loads(greedy.with_suffix(".json").read_text())
    meta["wm_planner"] = "greedy"
    greedy.with_suffix(".json").write_text(json.dumps(meta))
    assert rm.evaluate_run(greedy)["planner"] == "wm-greedy-atlas_appearance"
    csv_path, md_path = rm.write_results([row], tmp_path)
    md = md_path.read_text()
    assert "12.50→9.75 (9.25) latent" in md
    assert "| vjepa | wm-cem-atlas_appearance |" in md


# ------------------------------------------------------------- jogging to the target ----
def test_the_guidance_names_the_axis_and_the_direction() -> None:
    """Which button to press, from the probe's offset. Reading it backwards would send
    the operator the wrong way across the phantom."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    import to_target

    target = np.array([609.0, 250.0, 209.0])
    text = to_target.line(np.array([657.0, 330.0, 212.0]), target, None, 3.0)
    assert "−X   48 mm" in text and "−Y   80 mm" in text          # too far +X and +Y
    assert "93.3 mm" in text
    text = to_target.line(np.array([580.0, 200.0, 209.0]), target, None, 3.0)
    assert "+X   29 mm" in text and "+Y   50 mm" in text          # too far −X and −Y


def test_arrival_is_reported_once_both_axes_are_inside_the_tolerance() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    import to_target

    target = np.array([609.0, 250.0, 209.0])
    assert "arrived" in to_target.line(np.array([610.0, 251.0, 250.0]), target, None, 3.0)
    assert "arrived" not in to_target.line(np.array([610.0, 260.0, 209.0]), target, None, 3.0)


def test_the_belief_is_shown_but_never_as_the_distance() -> None:
    """The left-hand number is the truth; the belief sits behind a separator so placing
    the probe is never done by the number that was 55 mm wrong at the true L4."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    pytest.importorskip("rclpy", reason="no ROS 2 on this machine")
    import to_target

    target = np.array([609.0, 250.0, 209.0])
    belief = {"expected_goal_distance_mm": 55.0, "entropy_bits": 5.8}
    text = to_target.line(np.array([610.0, 251.0, 209.0]), target, belief, 3.0)
    assert "arrived" in text and "belief  55.0 mm" in text
    assert text.index("to L4") < text.index("belief")


def test_the_spine_axis_is_scored_apart_from_the_plane() -> None:
    """Run 20260921_1732 passed within 1.2 mm of L4 along the spine, 76 mm off it across,
    and ended 19.8 mm away. A single planar number reports only the lateral offset."""
    cranio = np.array([80.7, 40.0, 5.0, 1.2, 12.0, 19.8])
    lateral = np.array([51.5, 60.0, 70.0, 75.8, 75.8, 75.8])
    m = rm.episode_metrics(np.hypot(lateral, cranio), lateral_mm=lateral, cranio_mm=cranio)
    assert m["ours_success"] is False                       # the plane never gets inside 10
    assert m["cranio_ours_success"] is True                 # the spine axis does
    assert m["cranio_ours_best_pos_error_mm"] == pytest.approx(1.2)
    assert m["cranio_sonogym_final_pos_error_mm"] == pytest.approx(19.8)
    assert m["cranio_ours_hit@30mm"] is True
    assert "cranio_ours_target_in_view_final" not in m      # the proxy belongs to the plane


def test_the_spine_axis_uses_the_magnitude_not_the_sign() -> None:
    """Crossing the target counts as arriving, not as a negative error."""
    m = rm.episode_metrics(np.array([50.0, 8.0]), cranio_mm=np.array([-50.0, -8.0]))
    assert m["cranio_ours_best_pos_error_mm"] == pytest.approx(8.0)
    assert m["cranio_ours_success"] is True
