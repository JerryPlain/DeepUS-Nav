"""The world-model route's planners and goals have to be the reference's, run on a fake model."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rus_wm import wm_planner as wp  # noqa: E402


# --------------------------------------------------------------- actions & pooling ----
def test_raw_actions_become_the_environments_commands() -> None:
    """SurfaceDelta.from_policy: scale by ACTION_SCALE, clamp at MAX_ACTION."""
    cmd = wp.command_from_raw(np.array([[1.0, -1.0, 1.0], [0.5, 0.0, -0.25]]))
    assert cmd[0] == pytest.approx([2.0, -2.0, 0.1])
    assert cmd[1] == pytest.approx([1.0, 0.0, -0.025])
    assert wp.command_from_raw(np.array([[3.0, 0, 0]]))[0, 0] == 4.0      # the clamp


def test_grid4x4_is_the_banks_pooling() -> None:
    """Same reshape as atlas_probe.representation and AtlasRuntime._grid4x4: 256 patches
    into 16 cells of 4 x 4, cell-major, feature-minor."""
    d = 3
    tokens = torch.arange(256 * d, dtype=torch.float32).reshape(1, 256, d)
    pooled = wp.grid4x4(tokens)
    assert pooled.shape == (1, 16 * d)
    # Cell (0, 0) averages patches at rows 0-3, cols 0-3 of the 16 x 16 grid.
    grid = tokens.reshape(16, 16, d)
    assert torch.allclose(pooled[0, :d], grid[:4, :4].reshape(-1, d).mean(0))
    with pytest.raises(ValueError):
        wp.grid4x4(torch.zeros(1, 100, d))                     # 10 x 10: not divisible by 4


def test_a_goal_set_from_another_encoder_is_refused_with_the_reason() -> None:
    wp.check_goal_set(16384, 1024, "vjepa2_vitl", "goal_feats_15mm.npy")   # fits
    with pytest.raises(ValueError, match="6144-d"):
        wp.check_goal_set(16384, 384, "dinov2_vits14", "goal_feats_15mm.npy")


# ------------------------------------------------------------------------- costs ----
def test_appearance_cost_is_the_mean_distance_to_the_k_nearest_exemplars() -> None:
    d = 2
    goals = torch.zeros(4, 16 * d)
    goals[0] += 1.0                          # one exemplar at distance |1|*sqrt(32) from 0
    goals[1] += 2.0
    goals[2] += 10.0
    goals[3] += 20.0
    cost = wp.AppearanceGoalCost(goals=goals, k=2)
    z_hat = torch.zeros(1, 256, d)           # pools to the zero vector
    got = cost(z_hat)
    assert got.shape == (1,)
    expected = (np.sqrt(32 * 1.0) + np.sqrt(32 * 4.0)) / 2
    assert got[0] == pytest.approx(expected, rel=1e-5)
    assert cost.describe()["exemplars"] == 4


def test_image_goal_cost_is_a_flat_latent_distance() -> None:
    z_goal = torch.zeros(4, 3)
    z_hat = torch.ones(2, 4, 3)
    assert wp.ImageGoalCost(z_goal)(z_hat) == pytest.approx([np.sqrt(12.0)] * 2)


# ----------------------------------------------------------------------- greedy ----
def _fake_predict(target):
    """A 'world model' whose next latent is the action itself, padded to (N, 4, 3)."""
    def predict(z, actions):
        a = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
        return a[:, None, :].expand(-1, 4, -1)
    return predict


def _toward(target):
    t = torch.as_tensor(target, dtype=torch.float32)
    return lambda z_hat: torch.linalg.vector_norm(z_hat[:, 0, :] - t, dim=1).numpy()


def test_greedy_draws_candidates_once_with_a_no_op_and_takes_the_best() -> None:
    planner = wp.GreedyPlanner(predict=_fake_predict(None), n_candidates=8, seed=0)
    planner.reset()
    assert planner.actions.shape == (8, 3) and np.all(planner.actions[0] == 0.0)
    first = planner.actions.copy()
    a = planner.act(z=None, cost=_toward([0.9, -0.9, 0.0]))
    assert np.array_equal(planner.actions, first)              # same choices every step
    assert np.allclose(a, planner.actions[int(np.argmin(planner.last_scores))])
    # Given the same seed, another instance faces the same candidates.
    other = wp.GreedyPlanner(predict=_fake_predict(None), n_candidates=8, seed=0)
    other.reset()
    assert np.array_equal(other.actions, first)


def test_greedy_prefers_to_stay_when_it_is_already_there() -> None:
    planner = wp.GreedyPlanner(predict=_fake_predict(None), n_candidates=8, seed=0)
    assert np.all(planner.act(z=None, cost=_toward([0.0, 0.0, 0.0])) == 0.0)


# ---------------------------------------------------------------------------- CEM ----
def _fake_rollout(step_len=0.3):
    """A 'world model' whose final imagined latent is the summed sequence of actions."""
    def rollout(z, sequences):
        a = torch.as_tensor(np.asarray(sequences), dtype=torch.float32)      # (B, H, 3)
        pos = a.sum(dim=1)                                                    # (B, 3)
        return pos[:, None, :].expand(-1, 4, -1)
    return rollout


def test_cem_converges_toward_the_goal_and_scores_the_final_frame() -> None:
    planner = wp.CEMPlanner(rollout=_fake_rollout(), horizon=5, num_samples=300,
                            opt_steps=10, topk=30, seed=0)
    plan = planner.plan(z=None, cost=_toward([2.0, -1.5, 0.0]))
    assert plan.shape == (5, 3)
    total = plan.sum(0)
    assert total[0] == pytest.approx(2.0, abs=0.25) and total[1] == pytest.approx(-1.5, abs=0.25)
    assert planner.last_loss is not None and planner.last_loss < 0.5
    assert planner.last_plan_ms is not None and planner.last_plan_ms > 0


def test_cem_executes_n_taken_actions_then_replans_with_a_warm_start() -> None:
    planner = wp.CEMPlanner(rollout=_fake_rollout(), horizon=5, num_samples=64,
                            opt_steps=3, topk=8, n_taken_actions=5, seed=0)
    cost = _toward([1.0, 1.0, 0.0])
    first = planner.act(None, cost)
    assert planner.planned_this_tick and planner.queued == 4
    for _ in range(4):
        planner.act(None, cost)
        assert not planner.planned_this_tick
    assert planner.queued == 0
    planner.act(None, cost)
    assert planner.planned_this_tick                         # replanned when the queue emptied
    assert first.dtype == np.float32 and first.shape == (3,)


def test_cem_reset_clears_the_queue_and_the_warm_start() -> None:
    planner = wp.CEMPlanner(rollout=_fake_rollout(), num_samples=16, opt_steps=1, topk=4)
    planner.act(None, _toward([1, 0, 0]))
    assert planner.queued > 0
    planner.reset()
    assert planner.queued == 0 and planner._warm is None and planner.last_loss is None


def test_cem_is_deterministic_for_a_seed() -> None:
    a = wp.CEMPlanner(rollout=_fake_rollout(), num_samples=64, opt_steps=3, topk=8, seed=3)
    b = wp.CEMPlanner(rollout=_fake_rollout(), num_samples=64, opt_steps=3, topk=8, seed=3)
    assert np.allclose(a.plan(None, _toward([1, 0, 0])), b.plan(None, _toward([1, 0, 0])))


def test_impossible_cem_budgets_are_refused() -> None:
    for kw in ({"topk": 500}, {"num_samples": 1}, {"horizon": 0}, {"n_taken_actions": 0}):
        with pytest.raises(ValueError):
            wp.CEMPlanner(rollout=_fake_rollout(), **kw)


def test_the_reference_constants_are_dino_wms() -> None:
    assert wp.REFERENCE == {"wm_horizon": 5, "wm_num_samples": 300, "wm_opt_steps": 10,
                            "wm_topk": 30, "wm_var_scale": 1.0, "wm_n_taken_actions": 5,
                            "wm_momentum": 0.0, "wm_goal_k": 5, "wm_candidates": 8}
    planner = wp.CEMPlanner(rollout=_fake_rollout())
    d = planner.describe()
    assert (d["horizon"], d["num_samples"], d["opt_steps"], d["topk"], d["n_taken_actions"]) \
        == (5, 300, 10, 30, 5)
