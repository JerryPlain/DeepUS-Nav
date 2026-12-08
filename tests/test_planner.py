"""Closing the loop: the checks that catch the errors a closed-loop score would absorb.

A planner bug does not raise. It produces episodes, and episodes produce a number, and the
number is wrong in a way that looks like "the model is not very good". So the sign of the
cost, the alignment of the action, the presence of an actual choice, and the floors all get
asserted here rather than inferred from a success rate.
"""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.envs.protocol import episode_metrics
from deepusnav.planner import (
    AtlasCost,
    ImageGoalCost,
    LookAheadPolicy,
    NoOpPolicy,
    OracleGeometryPolicy,
    RandomPolicy,
    run_episode,
)


@pytest.fixture
def pid(env):
    return next(iter(env.patients))


# --------------------------------------------------------------- the floors ----

def test_no_op_does_not_move_the_probe(env, pid):
    trace, commands = run_episode(env, NoOpPolicy(), pid, max_steps=8)
    assert np.allclose(commands, commands[0]), "a zero action moved the probe"
    assert len(set(np.round(trace.pos_error_mm, 6))) == 1, "the error changed without motion"


def test_random_moves_and_stays_inside_the_reachable_box(env, pid):
    _, commands = run_episode(env, RandomPolicy(seed=1), pid, max_steps=12)
    assert not np.allclose(commands, commands[0]), "the random policy never moved"
    low, high = env.task.bounds_for(env.patients[pid])
    inside = (commands >= low - 1e-6).all(axis=1) & (commands <= high + 1e-6).all(axis=1)
    assert inside.all(), "the planner left the command rectangle"


def test_one_step_never_exceeds_the_task_action_limit(env, pid):
    """A planner that could take arbitrarily large steps is solving a different task."""
    _, commands = run_episode(env, RandomPolicy(seed=2), pid, max_steps=12)
    step = np.abs(np.diff(commands, axis=0))
    assert (step <= env.task.max_action + 1e-6).all(), f"step {step.max(0)} over limit"


# ---------------------------------------------------- the geometry ceiling ----

def test_the_oracle_geometry_policy_actually_reaches_the_goal(env, pid):
    """It is told the answer, so if it does not converge the fault is in the action
    alignment or the sign, not in perception -- which is exactly why it is run first."""
    trace, _ = run_episode(env, OracleGeometryPolicy(), pid, max_steps=60)
    m = episode_metrics(trace)
    assert m["ours_best_pos_error_mm"] < m["ours_initial_pos_error_mm"], "no progress"
    assert trace.pos_error_mm[-1] < trace.pos_error_mm[0]
    # and monotonically, near enough: a policy walking straight at the goal should not
    # spend most of its steps getting further away
    worse = np.diff(trace.pos_error_mm) > 1e-9
    assert worse.mean() < 0.5, "it moves away from the goal more often than towards it"


def test_the_oracle_policy_signs_are_right_in_every_direction(env, pid):
    """A flipped sign on one axis still converges on the others and looks like noise."""
    policy = OracleGeometryPolicy()
    obs, info = env.reset(patient_id=pid)
    policy.reset(env)
    want = np.asarray(info.goal) - np.asarray(info.command)
    action = policy.act(obs, info)
    for axis in range(3):
        if abs(want[axis]) > 1e-6:
            assert np.sign(action[axis]) == np.sign(want[axis]), f"axis {axis} sign"


# ------------------------------------------------------- the look-ahead loop ----

def _stub_model(n_latent=5):
    """A predictor whose output depends on the action, and an encoder that ignores the
    image: this file is testing the loop, not the world model."""
    def encode(obs):
        return np.zeros(n_latent)

    def predict(z, actions):
        # each candidate lands somewhere different, driven by its own action
        return np.stack([z + a.sum() for a in actions])[:, None] * np.ones(n_latent)
    return encode, predict


def test_candidates_are_actually_distinguished(env, pid):
    """If every candidate scores the same the planner is choosing arbitrarily, which no
    closed-loop metric would reveal."""
    encode, predict = _stub_model()
    policy = LookAheadPolicy(encode=encode, predict=predict,
                             make_cost=lambda e: ImageGoalCost(np.zeros(5)),
                             n_candidates=8, seed=0)
    obs, info = env.reset(patient_id=pid)
    policy.reset(env)
    policy.act(obs, info)
    assert len(np.unique(np.round(policy.last, 9))) > 1, "all candidates scored identically"


def test_the_planner_takes_the_lowest_cost_action_not_the_highest(env, pid):
    """The one bug that turns a working system into an anti-working one."""
    encode, predict = _stub_model()
    policy = LookAheadPolicy(encode=encode, predict=predict,
                             make_cost=lambda e: ImageGoalCost(np.zeros(5)),
                             n_candidates=8, seed=0)
    obs, info = env.reset(patient_id=pid)
    policy.reset(env)
    chosen = policy.act(obs, info)
    best = policy.actions[int(np.argmin(policy.last))]
    assert np.allclose(chosen, best)
    assert not np.allclose(chosen, policy.actions[int(np.argmax(policy.last))])


def test_every_policy_faces_the_same_candidates_under_the_same_seed(env, pid):
    """Otherwise a difference between two costs is partly a difference in what each was
    offered, and the comparison is not about the cost at all."""
    encode, predict = _stub_model()
    made = []
    for goal in (np.zeros(5), np.ones(5)):
        p = LookAheadPolicy(encode=encode, predict=predict,
                            make_cost=lambda e, g=goal: ImageGoalCost(g),
                            n_candidates=8, seed=7)
        p.reset(env)
        made.append(p.actions)
    assert np.allclose(made[0], made[1])


def test_a_no_op_candidate_is_always_available(env, pid):
    """A planner forced to move when it is already right oscillates, and the oscillation
    reads as a perception failure."""
    encode, predict = _stub_model()
    p = LookAheadPolicy(encode=encode, predict=predict,
                        make_cost=lambda e: ImageGoalCost(np.zeros(5)), seed=3)
    p.reset(env)
    assert np.allclose(p.actions[0], 0.0)


def test_the_atlas_cost_prefers_the_candidate_nearest_the_target():
    """Lower cost has to mean closer, in the weighted space the deployment uses."""
    class Head:
        def predict(self, x):
            return np.asarray(x, dtype=float)

    mu = np.array([0.5, 0.2, 0.4])
    cost = AtlasCost(head=Head(), mu=mu, scale=np.array([300.0, 250.0, 170.0]))
    candidates = np.stack([mu, mu + [0.01, 0, 0], mu + [0.1, 0, 0]])
    scores = cost(candidates)
    assert scores[0] < scores[1] < scores[2]
    assert scores[0] == pytest.approx(0.0)
    # the weighting is not cosmetic: the same canonical offset costs more laterally
    lateral = cost(np.stack([mu + [0.01, 0, 0]]))[0]
    along = cost(np.stack([mu + [0, 0, 0.01]]))[0]
    assert lateral > along


def test_an_episode_records_one_more_state_than_it_takes_steps(env, pid):
    """Off by one here silently shifts every action against the state it was taken in."""
    trace, commands = run_episode(env, NoOpPolicy(), pid, max_steps=5)
    assert len(commands) == 6 and len(trace.pos_error_mm) == 6


def test_a_cost_is_handed_numpy_whatever_device_the_model_ran_on(env, pid):
    """The predictor returns a tensor on its own device, and a cost that mixes that with a
    NumPy goal fails only on GPU -- every CPU test passed before the smoke run caught it.
    The conversion belongs in one place, so the contract is asserted here."""
    import torch

    seen = {}

    def encode(obs):
        return torch.zeros(5)

    def predict(z, actions):
        return torch.stack([z + float(a.sum()) for a in actions])

    def cost(z):
        seen["type"] = type(z)
        return np.arange(len(z), dtype=float)

    policy = LookAheadPolicy(encode=encode, predict=predict, make_cost=lambda e: cost,
                             n_candidates=4, seed=0)
    obs, info = env.reset(patient_id=pid)
    policy.reset(env)
    policy.act(obs, info)
    assert seen["type"] is np.ndarray, f"cost was handed {seen['type']}"


def test_the_image_goal_cost_accepts_a_tensor_or_an_array():
    """It is constructed from an encoder's output, which may be either."""
    import torch

    for goal in (np.zeros(6), torch.zeros(6)):
        for z in (np.ones((3, 6)), torch.ones(3, 6)):
            out = ImageGoalCost(z_goal=goal)(z)
            assert out.shape == (3,) and np.allclose(out, np.sqrt(6))


def test_the_mahalanobis_cost_discounts_the_axis_the_atlas_is_unsure_about():
    """The point of a probabilistic target: being off along a direction the population
    itself is spread out in should count for less than being off along a tight one."""
    class Head:
        def predict(self, x):
            return np.asarray(x, dtype=float)

    mu = np.zeros(3)
    # the target is loose along axis 0 and tight along axis 2
    cov = np.diag([0.01, 0.001, 0.0001])
    cost = AtlasCost(head=Head(), mu=mu, scale=np.ones(3),
                     precision=np.linalg.inv(cov))
    same_offset = np.eye(3) * 0.05
    scores = cost(same_offset)
    assert scores[0] < scores[1] < scores[2], "a looser axis must cost less"
    # and without a precision it is the weighted Euclidean distance, unchanged
    plain = AtlasCost(head=Head(), mu=mu, scale=np.array([2.0, 1.0, 1.0]))
    assert plain(np.array([[1.0, 0, 0]]))[0] == pytest.approx(2.0)
    assert plain(np.array([[0.0, 1.0, 0]]))[0] == pytest.approx(1.0)


def test_the_mahalanobis_cost_is_zero_at_the_target_and_never_negative():
    class Head:
        def predict(self, x):
            return np.asarray(x, dtype=float)

    mu = np.array([0.5, 0.2, 0.4])
    cost = AtlasCost(head=Head(), mu=mu, scale=np.ones(3),
                     precision=np.linalg.inv(np.diag([0.01, 0.01, 0.01])))
    out = cost(np.stack([mu, mu + 0.1]))
    assert out[0] == pytest.approx(0.0) and (out >= 0).all()


# ------------------------------------------------------------------- CEM ----

def _toy_world(goal):
    """A world where the latent is the running sum of the actions, so the optimal plan is
    known in closed form and the planner can be checked against it rather than against
    itself."""
    def encode(obs):
        return np.zeros(3)

    def rollout(z, actions):                    # (B, H, 3) -> (B, H, 3)
        return np.asarray(z)[None, None] + np.cumsum(actions, axis=1)

    def cost(final):                            # (B, 3) -> (B,)
        return np.linalg.norm(np.asarray(final) - goal, axis=1)
    return encode, rollout, cost


def _cem(goal, env, **kw):
    from deepusnav.planner import CEMPlanner
    encode, rollout, cost = _toy_world(goal)
    p = CEMPlanner(encode=encode,
                   rollout=lambda z, a: rollout(z, a)[:, -1],
                   make_cost=lambda e: cost, **kw)
    p.reset(env)
    return p


def test_cem_finds_the_plan_that_minimises_the_cost(env, pid):
    """Three steps of +0.3 on one axis reach the goal exactly; a planner that cannot find
    that is not optimising."""
    goal = np.array([0.9, 0.0, 0.0])
    p = _cem(goal, env, horizon=3, num_samples=200, opt_steps=8, topk=20, seed=0)
    obs, info = env.reset(patient_id=pid)
    plan = p._plan(p.encode(obs))
    assert plan.shape == (3, 3)
    reached = plan.sum(axis=0)
    assert np.linalg.norm(reached - goal) < 0.12, f"ended at {reached}, wanted {goal}"


def test_more_optimisation_steps_do_not_make_it_worse(env, pid):
    goal = np.array([0.6, -0.6, 0.0])
    obs, _ = env.reset(patient_id=pid)
    losses = []
    for steps in (1, 4, 12):
        p = _cem(goal, env, horizon=2, num_samples=200, opt_steps=steps, topk=20, seed=1)
        plan = p._plan(p.encode(obs))
        losses.append(float(np.linalg.norm(plan.sum(0) - goal)))
    assert losses[-1] <= losses[0] + 1e-9, f"optimising made it worse: {losses}"
    assert losses[-1] < losses[0], f"optimising changed nothing: {losses}"


def test_it_replans_only_after_the_taken_actions_are_used(env, pid):
    """`n_taken_actions` is DINO-WM's own value and it is what makes a sixty-step episode
    affordable -- if the queue were ignored the planner would run every step."""
    goal = np.array([0.5, 0.0, 0.0])
    p = _cem(goal, env, horizon=4, num_samples=60, opt_steps=2, topk=10,
             n_taken_actions=3, seed=0)
    obs, info = env.reset(patient_id=pid)
    calls = {"n": 0}
    inner = p._plan
    p._plan = lambda z: (calls.__setitem__("n", calls["n"] + 1), inner(z))[1]
    for _ in range(6):
        p.act(obs, info)
    assert calls["n"] == 2, f"planned {calls['n']} times over 6 steps, wanted 2"


def test_the_unused_tail_of_a_plan_warm_starts_the_next_one(env, pid):
    """`MPCPlanner` carries `memo_actions` forward; without it every replan starts cold."""
    goal = np.array([0.4, 0.4, 0.0])
    p = _cem(goal, env, horizon=4, num_samples=60, opt_steps=2, topk=10,
             n_taken_actions=2, seed=0)
    obs, info = env.reset(patient_id=pid)
    p.act(obs, info)
    assert p._warm is not None and len(p._warm) == 2, "the tail was not carried"


def test_actions_stay_inside_the_action_space(env, pid):
    """The environment clips anyway; sampling outside it would make the elite statistics
    describe sequences that were never the ones executed."""
    goal = np.array([9.0, 9.0, 9.0])                 # unreachable, so it pushes outward
    p = _cem(goal, env, horizon=3, num_samples=120, opt_steps=6, topk=15, seed=0)
    obs, info = env.reset(patient_id=pid)
    plan = p._plan(p.encode(obs))
    assert (np.abs(plan) <= 1.0 + 1e-9).all(), f"plan left [-1, 1]: {plan}"


def test_momentum_off_by_default_matches_dino_wm(env, pid):
    from deepusnav.planner import CEMPlanner
    assert CEMPlanner.momentum == 0.0
    assert (CEMPlanner.horizon, CEMPlanner.num_samples, CEMPlanner.opt_steps,
            CEMPlanner.topk, CEMPlanner.n_taken_actions) == (5, 300, 10, 30, 5)


# ------------------------------------------------------ the retrieval belief ----

def test_the_belief_policy_moves_its_hypotheses_by_the_odometry_and_takes_the_argmin(env, pid):
    """With a point belief, the chosen action must be the one whose candidate pose, moved
    through A, lands the hypothesis nearest the target -- computed here independently."""
    import torch
    from deepusnav.planner import RetrievalBeliefPolicy

    env.rng = np.random.default_rng(0)
    obs, info = env.reset(patient_id=pid)
    frame = env.patient.frame
    A = np.asarray(frame.A, dtype=float)[:3, :3]
    here_u = np.asarray(frame.to_canonical(info.pose[:3, 3]))
    scale = np.array([300.0, 250.0, 170.0])

    class Metric:                       # "embed" returns the frame's true position
        def embed(self, feat):
            return here_u[None].astype(np.float32)

    bank_u = np.stack([here_u, here_u + 0.3, here_u - 0.3])
    mu = here_u + A @ np.array([15.0, 0.0, 0.0])   # 15 mm along the first world axis
    pol = RetrievalBeliefPolicy(
        encode=lambda o: torch.zeros(4, 8), metric=Metric(), bank_z=bank_u.copy(),
        bank_u=bank_u, representation="pooled", A=A, mu=mu, scale=scale, window=3, k=1,
        n_candidates=6, seed=3)
    pol.reset(env)
    a = pol.act(obs, info)
    poses = env.candidate_poses(pol.actions)
    du = (A @ (poses[:, :3, 3] - info.pose[:3, 3]).T).T
    expect = np.linalg.norm((here_u + du - mu) * scale, axis=1)
    assert np.allclose(pol.last, expect)
    np.testing.assert_array_equal(a, pol.actions[int(np.argmin(expect))])
    assert len(pol.history) == 1 and len(pol.entropy_bits) == 1
    # A second step keeps only `window` frames and folds the executed motion in.
    obs, _, _, _, info = env.step(a)
    pol.act(obs, info)
    assert len(pol.history) == 2


def test_the_shuffled_bank_is_a_different_map_and_a_fixed_one():
    from deepusnav.planner import RetrievalBeliefPolicy
    bank_u = np.random.default_rng(0).random((50, 3))

    class Env:
        pass
    pol = RetrievalBeliefPolicy(encode=None, metric=None, bank_z=bank_u, bank_u=bank_u,
                                representation="pooled", A=np.eye(3), mu=np.zeros(3),
                                scale=np.ones(3), shuffle_bank=True, seed=1)
    pol.reset(Env())
    first = pol._bank_u.copy()
    assert not np.allclose(first, bank_u) and np.allclose(np.sort(first, 0), np.sort(bank_u, 0))
    pol.reset(Env())
    np.testing.assert_array_equal(pol._bank_u, first)


def test_acquisition_metrics_separate_passing_through_from_holding():
    from deepusnav.envs.protocol import acquisition_metrics
    through = acquisition_metrics([50, 40, 29, 40, 50, 60, 70, 80], radius=30, retention_steps=5)
    held = acquisition_metrics([50, 40, 29, 28, 27, 26, 25, 24], radius=30, retention_steps=5)
    never = acquisition_metrics([50, 40, 45], radius=30, retention_steps=5)
    assert through["ours_hit@30mm"] and through["ours_steps_to_hit@30mm"] == 2
    assert through["ours_retention@30mm"] == 0.0 and not through["ours_final_within@30mm"]
    assert held["ours_retention@30mm"] == 1.0 and held["ours_final_within@30mm"]
    assert not never["ours_hit@30mm"] and never["ours_steps_to_hit@30mm"] == -1
    assert np.isnan(never["ours_retention@30mm"])
    assert held["ours_occupancy@30mm"] == 6 / 8


def test_the_retrieval_cost_is_the_expected_distance_over_the_imagined_frames_neighbours():
    from deepusnav.planner import RetrievalCost
    bank_u = np.array([[0, 0, 0.0], [0, 0, 0.3], [0, 0, 0.6]])
    bank_z = bank_u * 100.0                          # embedding = millimetres

    class Metric:                                    # "embed" reads the latent's mean
        def embed(self, feats):
            return feats.mean(axis=1, keepdims=True).repeat(3, axis=1) * np.array([0, 0, 1.0])

    mu, scale = np.array([0, 0, 0.3]), np.array([100.0, 100.0, 100.0])
    cost = RetrievalCost(metric=Metric(), bank_z=bank_z, bank_u=bank_u, representation="pooled",
                         mu=mu, scale=scale, k=1)
    # Three imagined frames whose pooled latent is 0, 30 and 60 "mm": nearest rows are the
    # three bank rows, so the k=1 cost is their distance to the target row at 30 mm.
    z_hat = np.stack([np.full((4, 2), v) for v in (0.0, 30.0, 60.0)])
    np.testing.assert_allclose(cost(z_hat), [30.0, 0.0, 30.0], atol=1e-6)
    import torch
    np.testing.assert_allclose(cost(torch.as_tensor(z_hat)), [30.0, 0.0, 30.0], atol=1e-6)


def test_the_appearance_goal_cost_is_the_distance_to_the_nearest_exemplars():
    from deepusnav.planner import AppearanceGoalCost
    goals = np.array([[0.0, 0.0], [10.0, 0.0], [100.0, 0.0]])
    cost = AppearanceGoalCost(goals=goals, representation="pooled", k=2)
    # pooled: (N, P, D) -> mean over P -> (N, D); frames at 0 and 5 along the first axis
    z = np.stack([np.zeros((3, 2)), np.full((3, 2), [5.0, 0.0])])
    np.testing.assert_allclose(cost(z), [(0 + 10) / 2, (5 + 5) / 2])


def test_the_staged_policy_hands_over_on_the_belief_not_the_truth():
    from deepusnav.planner import StagedPolicy

    class Coarse:
        def __init__(self): self.calls = 0
        def reset(self, env): pass
        def act(self, obs, info):
            self.calls += 1
            self.last = np.array([50.0, 40.0]) if self.calls < 3 else np.array([25.0, 29.0])
            return np.array([1.0, 0, 0])

    class Fine:
        def reset(self, env): pass
        def act(self, obs, info): return np.array([0, 1.0, 0])

    pol = StagedPolicy(coarse=Coarse(), fine=Fine(), switch_mm=30.0)
    pol.reset(None)
    acts = [pol.act(None, None) for _ in range(4)]
    assert pol.stage == [0, 0, 1, 1]
    np.testing.assert_array_equal(acts[0], [1.0, 0, 0]) and np.testing.assert_array_equal(acts[3], [0, 1.0, 0])
