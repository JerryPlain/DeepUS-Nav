"""The belief's arithmetic: scoring, the expectation, and the CEM search.

These build a bare :class:`AtlasRuntime` rather than constructing one, because a real
construction loads a V-JEPA2 ViT-L and takes fifteen seconds; the belief filter itself is
array code and needs none of it.  ``test_atlas_contract.py`` covers the artifacts and
``verify_belief`` on the bench covers the encoder path.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rus_wm.atlas_runtime import AtlasRuntime, Belief
from rus_wm.surface_motion import SurfaceMotionModel


TARGET = np.array([0.5, 0.2, 0.4])
SCALE = np.array([348.0, 251.0, 165.0])
#: Δu = A Δworld, with the diagonal the reciprocal of the scale so one millimetre of world
#: motion is one millimetre of anatomy -- it makes the expected numbers readable.
A = np.diag(1.0 / SCALE)


def _runtime(**overrides) -> AtlasRuntime:
    runtime = object.__new__(AtlasRuntime)
    runtime.A = overrides.pop("A", A)
    runtime.target_u_np = TARGET
    runtime.scale_np = SCALE
    runtime.target_tolerance_mm = overrides.pop("target_tolerance_mm", 20.0)
    runtime.belief_window = overrides.pop("belief_window", 3)
    runtime.belief_k = overrides.pop("belief_k", 32)
    runtime.belief_h_mm = overrides.pop("belief_h_mm", 10.0)
    runtime.population_frame_path = Path("population_frame.json")
    runtime.A_patients = 252
    runtime._belief_history = []
    runtime.world_to_anatomical = np.eye(3)     # what __init__ sets; the bare object skips it
    assert not overrides, f"unused overrides {overrides}"
    return runtime


def _belief(offsets_mm: np.ndarray, weights: np.ndarray) -> Belief:
    """A belief whose hypotheses sit at the given millimetre offsets from the target."""
    hypotheses = TARGET + np.asarray(offsets_mm, dtype=float) / SCALE
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return Belief(weights=w, hypotheses=hypotheses, frames=3, uninformative_frames=0,
                  entropy_bits=float(-(w * np.log2(w)).sum()),
                  single_frame_weights=w, single_frame_rows=hypotheses)


# ----------------------------------------------------------------------- the expectation ----
def test_zero_displacement_scores_the_current_expected_distance() -> None:
    runtime = _runtime()
    belief = _belief([[10.0, 0, 0], [0, 0, 30.0]], [0.5, 0.5])
    assert runtime.score_displacements(belief, np.zeros((1, 3)))[0] == pytest.approx(
        runtime.expected_distance_mm(belief)
    )


def test_the_cost_is_an_expectation_not_the_distance_of_the_mean() -> None:
    """The L3-or-L5 case: two modes either side of the target, whose mean is the target.

    A cost on the mean would call this arrived; the expectation calls it 20 mm away, which
    is the whole reason the belief is kept as a distribution.
    """
    runtime = _runtime()
    belief = _belief([[0, 0, -20.0], [0, 0, 20.0]], [0.5, 0.5])
    mean_u = (belief.weights[:, None] * belief.hypotheses).sum(axis=0)
    assert np.linalg.norm((mean_u - TARGET) * SCALE) == pytest.approx(0.0, abs=1e-9)
    assert runtime.expected_distance_mm(belief) == pytest.approx(20.0)


def test_a_displacement_towards_a_single_mode_reduces_the_cost() -> None:
    runtime = _runtime()
    belief = _belief([[0, 0, 12.0]], [1.0])
    before = runtime.expected_distance_mm(belief)
    after = runtime.score_displacements(belief, [[0.0, 0.0, -12.0]])[0]
    assert before == pytest.approx(12.0)
    assert after == pytest.approx(0.0, abs=1e-6)


def test_scoring_is_vectorised_over_candidates() -> None:
    runtime = _runtime()
    belief = _belief([[0, 0, 10.0], [5.0, 0, 0]], [0.7, 0.3])
    candidates = np.array([[0, 0, 0], [0, 0, -10.0], [0, 0, 10.0]], float)
    scores = runtime.score_displacements(belief, candidates)
    assert scores.shape == (3,)
    assert scores[1] < scores[0] < scores[2]


@pytest.mark.parametrize("bad", [np.full((1, 3), np.nan), np.zeros((1, 2))])
def test_invalid_displacements_are_refused(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        _runtime().score_displacements(_belief([[0, 0, 1.0]], [1.0]), bad)


# ------------------------------------------------------------------------------- the CEM ----
def test_cem_finds_a_direction_that_lowers_the_expected_distance() -> None:
    runtime = _runtime()
    belief = _belief([[0, 0, 40.0]], [1.0])       # 40 mm cranio-caudal of the target
    motion = SurfaceMotionModel.isotropic(1.5)
    plan = runtime.plan_cem(belief, motion, num_samples=300, opt_steps=10, topk=30, seed=0)
    assert plan["expected_goal_distance_mm"] < plan["expected_goal_distance_now_mm"]
    # One step is bounded, so it closes at most the policy's reach rather than all 40 mm.
    assert plan["step_mm"] <= motion.max_step_mm() + 1e-9
    assert -1.0 <= min(plan["action"]) and max(plan["action"]) <= 1.0
    # The target is cranio-caudal of here, so the chosen slide has to be negative on z.
    assert plan["displacement_mm"][2] < 0.0


def test_cem_saturates_both_slides_whatever_direction_the_target_is_in() -> None:
    """A known limitation, pinned here because it looks like a stuck planner.

    One step of 3 mm against a target 40 mm away makes the belief's cost effectively
    linear in the displacement, and the minimum of a linear cost over the action box is a
    corner of it. So the proposal is almost always both slides at full reach -- a 45
    degree diagonal -- whatever direction the target actually lies in, and the operator
    sees the same "X+3.0 Y-3.0" tick after tick. It still converges, because each step is
    chosen afresh and the sign flips once an axis overshoots; it just walks a staircase
    instead of a straight line.
    """
    runtime = _runtime()
    motion = SurfaceMotionModel.isotropic(1.5)
    for lateral, cranio in ((40.0, 10.0), (10.0, 40.0), (30.0, -30.0), (5.0, 45.0)):
        plan = runtime.plan_cem(_belief([[lateral, 0.0, cranio]], [1.0]), motion, seed=0)
        action = plan["action"]
        assert abs(action[0]) == pytest.approx(1.0, abs=1e-6), action
        assert abs(action[1]) == pytest.approx(1.0, abs=1e-6), action
        assert plan["expected_goal_distance_mm"] < plan["expected_goal_distance_now_mm"]


def test_one_greedy_step_never_increases_the_expected_distance() -> None:
    """What the auto-jog loop's wrong-way test rests on: the planner cannot propose a
    move that makes the expectation worse, so a cost that climbs is the belief moving or
    the calibration being wrong -- never the staircase above."""
    runtime = _runtime()
    motion = SurfaceMotionModel.isotropic(1.5)
    for offsets in ([[40.0, 0.0, 10.0]], [[2.0, 0.0, 1.0]], [[0.5, 0.0, 0.0]],
                    [[30.0, 0.0, 0.0], [-30.0, 0.0, 0.0]]):
        weights = [1.0] * len(offsets)
        plan = runtime.plan_cem(_belief(offsets, weights), motion, seed=0)
        assert plan["expected_goal_distance_mm"] <= \
            plan["expected_goal_distance_now_mm"] + 1e-9


def test_cem_is_deterministic_for_a_seed_and_moves_with_it() -> None:
    runtime = _runtime()
    belief = _belief([[8.0, 0, 25.0]], [1.0])
    motion = SurfaceMotionModel.isotropic(1.5)
    a = runtime.plan_cem(belief, motion, seed=7)
    b = runtime.plan_cem(belief, motion, seed=7)
    c = runtime.plan_cem(belief, motion, seed=8)
    assert a["action"] == b["action"]
    assert a["action"] != c["action"]


def test_cem_reports_its_budget_and_serialises() -> None:
    plan = _runtime().plan_cem(_belief([[0, 0, 10.0]], [1.0]),
                               SurfaceMotionModel.isotropic(1.5),
                               num_samples=64, opt_steps=3, topk=8, seed=1)
    assert plan["cem"] == {"num_samples": 64, "opt_steps": 3, "topk": 8,
                           "var_scale": 1.0, "seed": 1}
    json.dumps(plan)


@pytest.mark.parametrize("budget", [
    {"num_samples": 1}, {"opt_steps": 0}, {"topk": 0}, {"num_samples": 8, "topk": 9},
])
def test_an_impossible_cem_budget_is_refused(budget: dict) -> None:
    with pytest.raises(ValueError):
        _runtime().plan_cem(_belief([[0, 0, 1.0]], [1.0]),
                            SurfaceMotionModel.isotropic(1.5), **budget)


# --------------------------------------------------------------------------- the summary ----
def test_summary_reports_the_expectation_and_flags_a_bimodal_mean() -> None:
    runtime = _runtime()
    belief = _belief([[0, 0, -20.0], [0, 0, 20.0]], [0.5, 0.5])
    s = runtime.belief_summary(belief)
    assert s["expected_goal_distance_mm"] == pytest.approx(20.0)
    # The mean lands on the target although no hypothesis is there; both are reported so the
    # discrepancy is visible rather than hidden behind one number.
    assert np.allclose(s["mean_offset_to_target_mm"], 0.0, atol=1e-6)
    assert s["within_target"] is True          # 20 mm expected, 20 mm tolerance
    assert s["effective_hypotheses"] == pytest.approx(2.0)
    json.dumps(s)


def test_summary_counts_only_hypotheses_inside_the_tolerance() -> None:
    runtime = _runtime(target_tolerance_mm=10.0)
    belief = _belief([[0, 0, 5.0], [0, 0, 50.0]], [0.6, 0.4])
    s = runtime.belief_summary(belief)
    assert s["target_probability"] == pytest.approx(0.6)
    assert s["within_target"] is False


def test_belief_without_a_population_frame_is_refused() -> None:
    runtime = _runtime()
    runtime.A = None
    with pytest.raises(RuntimeError, match="population frame"):
        runtime.update_belief([0.0, 0.0, 0.0], image=np.zeros((4, 4), np.uint8))


def test_entropy_max_matches_the_hypothesis_count() -> None:
    runtime = _runtime()
    belief = _belief(np.zeros((8, 3)) + np.arange(8)[:, None], np.ones(8))
    assert runtime.belief_summary(belief)["entropy_bits_max"] == pytest.approx(math.log2(8))


# ------------------------------------------------ the odometry sees the anatomical frame ----
def test_scoring_rotates_base_displacements_into_the_anatomical_frame() -> None:
    """A was fitted on CT (RAS+) displacements. With the phantom calibration, robot +Y is
    cranio-caudal, so a +Y displacement must move the hypotheses along canonical axis 2
    and not along axis 1 -- which is what the un-rotated code did."""
    runtime = _runtime()
    belief = _belief([[0, 0, 12.0]], [1.0])              # 12 mm caudal of the target
    calibrated = SurfaceMotionModel(basis_mm=np.column_stack(
        [[1.5, 0, 0], [0, 0, -1.5], [0, 1.5, 0]]))     # lateral=+X, depth=-Z, cranio=+Y
    runtime.world_to_anatomical = calibrated.base_to_anatomical_mm()
    # The hypothesis sits 12 mm cranial of the target, so the robot has to go caudal: -Y.
    towards_target = runtime.score_displacements(belief, [[0.0, -12.0, 0.0]])[0]
    assert towards_target == pytest.approx(0.0, abs=1e-6)
    # Without the rotation that same robot -Y is read as an AP motion and misses.
    runtime.world_to_anatomical = np.eye(3)
    assert runtime.score_displacements(belief, [[0.0, -12.0, 0.0]])[0] > 10.0


def test_base_to_anatomical_is_identity_for_the_isotropic_default() -> None:
    assert np.allclose(SurfaceMotionModel.isotropic(1.5).base_to_anatomical_mm(), np.eye(3))


def test_base_to_anatomical_undoes_the_basis_up_to_spacing() -> None:
    """One index step along any anatomical axis, sent through basis then back, is 1.5 mm
    along that axis and nothing along the others."""
    basis = np.column_stack([[1.5, 0, 0], [0, 0, -1.5], [0, 1.5, 0]])
    model = SurfaceMotionModel(basis_mm=basis)
    M = model.base_to_anatomical_mm()
    assert np.allclose(M @ basis, 1.5 * np.eye(3))
