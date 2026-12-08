"""The navigation MDP, the branching generator, and the protocol."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.anatomy.heightmap import SurfaceHeightmap
from deepusnav.envs import (
    MANIFEST_VERSION,
    POLICY_INPUTS,
    NavTask,
    TransitionBatch,
    USNavEnv,
    aggregate,
    branch_transitions,
    decision_accuracy,
    episode_metrics,
    generate_patient,
    generation_manifest,
    rollout_transitions,
    sample_actions,
)
from deepusnav.envs.protocol import EpisodeTrace
from deepusnav.probe.imaging import ImagingConfig
from deepusnav.probe.surface_cmd import SurfaceDelta
from deepusnav.us.reslice import ProbeGeometry


def test_reset_returns_an_image_and_a_hidden_state(env):
    obs, info = env.reset()
    assert obs.ndim == 2 and obs.dtype == np.float32
    assert 0.0 <= obs.min() and obs.max() <= 1.0
    # The policy sees the image; everything else is bookkeeping it must not receive.
    assert info.command.shape == (3,) and info.goal.shape == (3,)
    assert info.pose.shape == (4, 4)
    assert info.pos_error_mm >= 0.0


def test_step_before_reset_fails_loudly(env):
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0.0, 0.0, 0.0])


def test_reward_is_the_reduction_in_distance(env):
    """Potential-based, exactly as SonoGym: r_t = d_{t-1} - d_t."""
    _, info0 = env.reset()
    d_prev = info0.distance
    _, r, _, _, info1 = env.step([1.0, 0.0, 0.0])
    assert r == pytest.approx(d_prev - info1.distance, abs=1e-9)


def test_moving_toward_the_goal_is_rewarded_and_away_is_penalised(env):
    env.reset()
    start = env.command
    goal = env.task.goal_command(env.patient)
    toward = np.sign(goal.as_array() - start.as_array())

    env.reset(command=start)
    _, r_to, _, _, _ = env.step(SurfaceDelta(toward[0] * 2, toward[1] * 2, 0.0))
    env.reset(command=start)
    _, r_away, _, _, _ = env.step(SurfaceDelta(-toward[0] * 2, -toward[1] * 2, 0.0))
    assert r_to > r_away


def test_episode_truncates_at_the_step_budget_and_never_terminates_early(env):
    """SonoGym runs every episode to timeout; `out_of_bounds` is hard-coded to zero."""
    env.reset()
    for i in range(env.task.max_steps):
        _, _, terminated, truncated, _ = env.step([0.5, 0.5, 0.0])
        assert not terminated, "default protocol has no success termination"
        assert truncated == (i == env.task.max_steps - 1)


def test_success_termination_is_opt_in(env):
    env.task.terminate_on_success = True
    env.task.success_mm = 1e9  # trivially reached
    env.reset()
    _, _, terminated, _, _ = env.step([0.0, 0.0, 0.0])
    assert terminated


def test_look_ahead_does_not_move_the_probe(env):
    """The planner has to evaluate candidates without committing to one."""
    env.reset()
    before = env.command.as_array().copy()
    outs = env.look_ahead([SurfaceDelta(4, 0, 0), SurfaceDelta(-4, 0, 0.2)])
    assert len(outs) == 2
    np.testing.assert_allclose(env.command.as_array(), before)
    assert not np.allclose(outs[0][1].command, outs[1][1].command)


def test_env_rejects_a_patient_missing_the_target(synthetic_patient):
    task = NavTask(target="vertebrae_L4")  # the synthetic patient has a liver
    with pytest.raises(ValueError, match="vertebrae_L4"):
        USNavEnv([synthetic_patient], task)


# ------------------------------------------------------------- generator ----

def test_branching_gives_the_same_state_under_different_actions(env):
    b = branch_transitions(env, n_states=4, k_actions=6, seed=0)
    assert len(b) == 24
    # Each anchor is shared by its K successors and stored once, not K times.
    assert len(np.unique(b.anchor_index)) == 4
    assert len(b.images) == 4 + 24
    for a in np.unique(b.anchor_index):
        acts = b.actions[b.anchor_index == a]
        assert len(np.unique(acts, axis=0)) > 1, "a state must see several actions"


def test_k_of_one_is_rejected(env):
    """K=1 is the degenerate case the whole design exists to avoid."""
    with pytest.raises(ValueError, match="degenerate"):
        branch_transitions(env, n_states=2, k_actions=1)


def test_sampled_actions_include_the_null_action_and_stay_in_the_box(env):
    acts = sample_actions(np.random.default_rng(0), 8, env.task.max_action)
    arr = np.stack([a.as_array() for a in acts])
    assert np.any(np.all(arr == 0.0, axis=1)), "the model must see 'nothing happens'"
    assert np.all(np.abs(arr) <= env.task.max_action + 1e-9)


def test_actions_are_not_all_toward_the_goal(env):
    """A demonstration only ever moves toward the target; a planner asks about both."""
    b = branch_transitions(env, n_states=8, k_actions=8, seed=0)
    frac = b.improved.mean()
    assert 0.1 < frac < 0.9, f"{frac:.0%} improved — the action distribution is one-sided"


def test_transition_labels_are_consistent_with_the_recorded_commands(env):
    """`next_command` is the sum clamped to the box *and* slid back onto the body.

    Asserting an unclamped `command + action == next_command` would be wrong — it fails
    exactly at the boundary, which is where a large fraction of states sit. Two
    constraints act there, and the position one is not a simple clip: the command box is
    a rectangle, the torso is not, so a step off the skin snaps to the nearest column
    that has one. The rotation has no such support and stays an exact clip.
    """
    b = branch_transitions(env, n_states=5, k_actions=4, seed=1)
    patient = env.patients[b.patients[0]]
    lo, hi = env.task.bounds_for(patient)
    hm = patient.heightmap

    np.testing.assert_allclose(np.clip(b.command[:, 2] + b.actions[:, 2], lo[2], hi[2]),
                               b.next_command[:, 2], atol=1e-4)

    clipped = np.clip(b.command[:, :2] + b.actions[:, :2], lo[:2], hi[:2])
    expected = np.array([hm.snap_to_valid(x, z) for x, z in clipped])
    np.testing.assert_allclose(expected, b.next_command[:, :2], atol=1e-4)

    assert all(hm.is_valid(x, z) for x, z in b.next_command[:, :2]), \
        "a transition landed where the probe has no surface to rest on"
    assert np.array_equal(b.improved, b.next_pos_error_mm < b.pos_error_mm)


def test_transition_batch_round_trips(tmp_path, env):
    b = branch_transitions(env, n_states=3, k_actions=4, seed=0)
    b.save(tmp_path / "t.npz")
    from deepusnav.envs.generate import TransitionBatch
    c = TransitionBatch.load(tmp_path / "t.npz")
    np.testing.assert_array_equal(b.images, c.images)
    np.testing.assert_allclose(b.actions, c.actions)
    assert c.patients == b.patients


def test_default_target_angle_is_reachable_and_starts_are_valid():
    """Our corrected defaults contain pi and never initialise outside motion bounds."""
    task = NavTask()
    assert task.goal_alpha == np.pi
    assert task.bounds[0, 2] <= task.goal_alpha <= task.bounds[1, 2]
    assert task.init_bounds[0, 2] >= task.bounds[0, 2]
    assert task.init_bounds[1, 2] <= task.bounds[1, 2]


# -------------------------------------------------------------- rollouts ----

@pytest.fixture
def env_offset_start(synthetic_patient):
    """SonoGym's two rectangles, whose rotation ranges do not agree.

    `init_x_z_range` spans alpha in [1.5, 3.5] and `x_z_range` spans [1.0, 3.0], so a
    start above 3.0 cannot be held: the first `apply` pulls it back whatever action was
    asked for. This fixture reproduces that pair so the consequence is testable.
    """
    p = synthetic_patient
    ct = np.asarray(p.ct)
    labels = np.where(ct > -500, 120, 0).astype(np.int16)
    p._heightmap = SurfaceHeightmap.from_label_map(labels, p.affine)

    ni, nk = p.heightmap.shape
    lo, hi = ni * 0.3, ni * 0.7
    zlo, zhi = nk * 0.3, nk * 0.7
    task = NavTask(target=next(iter(p.targets)), max_steps=6,
                   bounds=np.array([[lo, zlo, 1.0], [hi, zhi, 3.0]]),
                   init_bounds=np.array([[lo, zlo, 1.5], [hi, zhi, 3.5]]),
                   per_patient_bounds=False)
    cfg = ImagingConfig(geometry=ProbeGeometry(30.0, 60.0, 60.0, 24, 24), randomize=False)
    return USNavEnv([p], task, imaging=cfg, seed=0)


def test_rollouts_are_frame_contiguous_chains(env):
    b = rollout_transitions(env, n_episodes=3, episode_len=5, seed=0)
    assert len(b) == 15
    assert np.all(b.is_rollout) and not b.is_branch.any()
    assert np.all(b.edge_group == -1), "a rollout edge belongs to no branch fan"
    assert len(b.images) == 3 * 6, "one start frame per episode, then one per step"

    episodes = b.episodes()
    assert len(episodes) == 3
    for edges in episodes:
        assert np.array_equal(b.edge_timestep[edges], np.arange(5))
        # The frame an edge lands on is the frame the next edge starts from. Without
        # this the chain is a jump cut and every temporal window straddles it.
        np.testing.assert_array_equal(b.next_index[edges[:-1]], b.anchor_index[edges[1:]])


def test_a_branch_shard_yields_no_temporal_window(env):
    """The whole reason rollouts exist: a star contains no chain longer than two."""
    b = branch_transitions(env, n_states=4, k_actions=4, seed=0)
    frames, actions = b.windows(4)
    assert len(frames) == 0 and len(actions) == 0


def test_windows_align_each_action_with_the_frame_it_produced(env):
    """`a_t` is the action that turned frame `t` into frame `t + 1` — both upstream methods agree."""
    b = rollout_transitions(env, n_episodes=2, episode_len=5, seed=0)
    frames, actions = b.windows(4)
    assert frames.shape == (2 * 3, 4)  # 6 frames an episode, so 3 windows of 4
    assert actions.shape == (2 * 3, 3, 1, 3)

    for w in range(len(frames)):
        for i in range(3):
            edge = np.flatnonzero((b.anchor_index == frames[w, i])
                                  & (b.next_index == frames[w, i + 1]))
            assert len(edge) == 1, "a window step is not one edge of the graph"
            np.testing.assert_allclose(actions[w, i, 0], b.actions[edge[0]])


def test_frameskip_keeps_the_skipped_steps_rather_than_dropping_them(env):
    """DINO-WM concatenates them and V-JEPA 2-AC does not; the file must not choose."""
    b = rollout_transitions(env, n_episodes=1, episode_len=5, seed=0)
    frames, actions = b.windows(3, frameskip=2)
    assert frames.shape == (2, 3) and actions.shape == (2, 2, 2, 3)
    np.testing.assert_array_equal(frames[0], b.anchor_index[0] + np.array([0, 2, 4]))
    np.testing.assert_allclose(actions[0, 0], b.actions[0:2])


def test_a_window_longer_than_the_episode_returns_nothing(env):
    b = rollout_transitions(env, n_episodes=1, episode_len=4, seed=0)  # five frames
    assert len(b.windows(8)[0]) == 0
    assert len(b.windows(5)[0]) == 1


def test_an_episode_the_environment_would_truncate_is_refused(env):
    with pytest.raises(ValueError, match="max_steps"):
        rollout_transitions(env, n_episodes=1, episode_len=env.task.max_steps + 1)


def test_a_broken_chain_is_an_error_rather_than_a_silent_jump_cut(env):
    b = rollout_transitions(env, n_episodes=1, episode_len=5, seed=0)
    b.edge_timestep = b.edge_timestep.copy()
    b.edge_timestep[2] = 99
    with pytest.raises(ValueError, match="timestep"):
        b.episodes()


def test_one_shard_holds_both_kinds_without_their_indices_colliding(env):
    pid = next(iter(env.patients))
    b = generate_patient(env, pid, n_states=3, k_actions=4, n_episodes=2,
                         episode_len=4, seed=0)
    assert int(b.is_rollout.sum()) == 8 and int(b.is_branch.sum()) == 12
    assert len(b.images) == 2 * 5 + 3 * 5
    assert len(b.episodes()) == 2 and len(b.groups()) == 3
    assert sorted(np.unique(b.edge_group[b.is_branch])) == [0, 1, 2]

    rollout_frames = set(b.anchor_index[b.is_rollout]) | set(b.next_index[b.is_rollout])
    branch_frames = set(b.anchor_index[b.is_branch]) | set(b.next_index[b.is_branch])
    assert rollout_frames.isdisjoint(branch_frames), "concat reused a frame index"
    assert max(rollout_frames | branch_frames) == len(b.images) - 1


def test_a_legacy_shard_still_loads_as_branch_data(tmp_path, env):
    """Shards written before the trajectory columns must not need regenerating."""
    b = branch_transitions(env, n_states=3, k_actions=4, seed=0)
    b.save(tmp_path / "t.npz")
    columns = dict(np.load(tmp_path / "t.npz"))
    for dropped in ("edge_kind", "edge_episode", "edge_timestep", "edge_group"):
        columns.pop(dropped)
    np.savez_compressed(tmp_path / "legacy.npz", **columns)

    c = TransitionBatch.load(tmp_path / "legacy.npz")
    assert np.all(c.is_branch) and len(c.groups()) == 3
    np.testing.assert_array_equal(c.edge_group, b.edge_group)


def test_the_null_action_does_nothing(env_offset_start):
    """It is the sample that teaches what "nothing happens" looks like."""
    b = branch_transitions(env_offset_start, n_states=24, k_actions=4, seed=0)
    null = np.all(b.actions == 0.0, axis=1)
    assert null.sum() == 24
    np.testing.assert_allclose(b.executed_actions[null], 0.0, atol=1e-6)


def test_sonogym_literal_ranges_make_the_null_action_rotate_the_probe(env_offset_start):
    """Their start rectangle reaches alpha the movement rectangle cannot hold.

    Keeping the flag honest: this is the behaviour `clamp_init_to_bounds` turns off, and
    it is why it defaults to on. Measured on the debug shards at 20.8 % of anchors.
    """
    env_offset_start.task.clamp_init_to_bounds = False
    b = branch_transitions(env_offset_start, n_states=24, k_actions=4, seed=0)
    null = np.all(b.actions == 0.0, axis=1)
    assert np.abs(b.executed_actions[null, 2]).max() > 0.1


# ------------------------------------------------------- visibility + manifest ----

@pytest.fixture
def env_spine(spine_patient):
    """A tiny env whose target really is a lumbar vertebra, with its real id."""
    p = spine_patient
    ni, nk = p.heightmap.shape
    bounds = np.array([[ni * 0.3, nk * 0.3, 1.0], [ni * 0.7, nk * 0.7, 3.0]])
    task = NavTask(target="vertebrae_L4", bounds=bounds, init_bounds=bounds, max_steps=6)
    cfg = ImagingConfig(geometry=ProbeGeometry(30.0, 60.0, 60.0, 24, 24), randomize=False)
    return USNavEnv([p], task, imaging=cfg, seed=0)


def test_every_frame_records_how_much_anatomy_it_shows(env):
    """Measured off the renderer's own label slice, so it is this frame's anatomy."""
    b = branch_transitions(env, n_states=4, k_actions=4, seed=0)
    for column in (b.frame_lumbar_fraction, b.frame_target_fraction):
        assert column.shape == (len(b.images),)
        assert np.all(np.isfinite(column)), "a frame went unmeasured"
        assert np.all((column >= 0.0) & (column <= 1.0))


def test_the_target_is_a_subset_of_the_lumbar_column(env_spine):
    """L4 is one of L1-L5, so its fraction can never exceed theirs."""
    b = rollout_transitions(env_spine, n_episodes=2, episode_len=4, seed=0)
    assert np.all(b.frame_target_fraction <= b.frame_lumbar_fraction + 1e-6)
    assert b.frame_lumbar_fraction.max() > 0.0, "no frame saw any vertebra at all"


def test_the_visibility_threshold_is_a_choice_not_a_stored_boolean(env_spine):
    b = rollout_transitions(env_spine, n_episodes=2, episode_len=4, seed=0)
    assert b.target_visible(0.0).sum() >= b.target_visible(0.5).sum()
    np.testing.assert_array_equal(b.target_visible(1e-9),
                                  b.frame_target_fraction > 0.0)


def test_an_unmeasured_frame_is_not_the_same_as_an_empty_one(tmp_path, env):
    """NaN must not silently become "no anatomy in view" — that is a real answer."""
    b = branch_transitions(env, n_states=2, k_actions=4, seed=0)
    b.save(tmp_path / "t.npz")
    columns = dict(np.load(tmp_path / "t.npz"))
    for dropped in ("frame_lumbar_fraction", "frame_target_fraction"):
        columns.pop(dropped)
    np.savez_compressed(tmp_path / "legacy.npz", **columns)

    c = TransitionBatch.load(tmp_path / "legacy.npz")
    assert np.all(np.isnan(c.frame_lumbar_fraction))
    assert not c.target_visible().any(), "unmeasured must never read as visible"


def test_concatenating_keeps_each_frames_own_visibility(env):
    pid = next(iter(env.patients))
    b = generate_patient(env, pid, n_states=2, k_actions=4, n_episodes=2,
                         episode_len=3, seed=0)
    assert b.frame_lumbar_fraction.shape == (len(b.images),)
    assert np.all(np.isfinite(b.frame_lumbar_fraction))


def test_the_manifest_records_what_cannot_be_recovered_from_the_arrays(env):
    m = generation_manifest(env, run={"mode": "debug"})
    assert m["manifest_version"] == MANIFEST_VERSION
    assert m["imaging"]["renderer"] == env.imaging.renderer
    assert m["imaging"]["use_ct"] == env.imaging.use_ct
    assert m["imaging"]["geometry"]["class"] == type(env.imaging.geometry).__name__
    assert m["task"]["target"] == env.task.target
    assert m["task"]["clamp_init_to_bounds"] == env.task.clamp_init_to_bounds
    assert m["run"] == {"mode": "debug"}


def test_the_manifest_is_json_serialisable(env):
    """It is written to disk beside the shards; a numpy array in it would fail there."""
    import json
    text = json.dumps(generation_manifest(env), indent=2)
    assert json.loads(text)["imaging"]["renderer"]


def test_the_manifest_declares_that_only_the_image_may_reach_a_policy(env):
    """`command` is already in the patient's frame — feeding it assumes the registration."""
    m = generation_manifest(env)
    assert m["protocol"]["policy_inputs"] == ["images"] == list(POLICY_INPUTS)
    assert "command" not in m["protocol"]["policy_inputs"]


# -------------------------------------------------------------- protocol ----


def test_episode_metrics_separate_theirs_from_ours():
    t = EpisodeTrace()
    for pos, ang in [(50.0, 0.5), (30.0, 0.4), (8.0, 0.2), (12.0, 0.1)]:
        t.record(_info(pos, ang), reward=1.0)
    m = episode_metrics(t, success_mm=10.0)

    assert m["sonogym_final_pos_error_mm"] == 12.0   # last, not best -- their definition
    assert m["ours_best_pos_error_mm"] == 8.0
    assert m["ours_success"] and m["ours_steps_to_success"] == 2
    assert all(k.startswith(("sonogym_", "ours_", "patient")) for k in m)


def test_aggregate_keeps_a_per_patient_breakdown():
    eps = []
    for pid, err in [("a", 5.0), ("a", 6.0), ("b", 40.0)]:
        t = EpisodeTrace()
        t.record(_info(err, 0.1))
        e = episode_metrics(t)
        e["patient_id"] = pid
        eps.append(e)
    agg = aggregate(eps)
    # A pooled mean would hide that patient b failed completely.
    assert agg["per_patient"]["a"]["success@10mm"] == 1.0
    assert agg["per_patient"]["b"]["success@10mm"] == 0.0
    assert agg["ours_success@10mm"] == pytest.approx(2 / 3)


def test_decision_accuracy_is_perfect_for_an_oracle_and_chance_for_noise():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(50), 4)
    improved = rng.random(200) < 0.5

    oracle = decision_accuracy(improved.astype(float), improved, group)
    assert oracle["top1_accuracy"] == 1.0 and oracle["pairwise_auc"] == 1.0

    noise = decision_accuracy(rng.random(200), improved, group)
    assert 0.25 < noise["pairwise_auc"] < 0.75


def test_decision_accuracy_skips_states_with_no_discrimination():
    """A state where every action helps (or none does) cannot score a ranking."""
    group = np.array([0, 0, 1, 1])
    improved = np.array([True, True, True, False])
    out = decision_accuracy(np.array([0.1, 0.2, 0.3, 0.4]), improved, group)
    assert out["n_states_scored"] == 1 and out["n_states_skipped"] == 1


def _info(pos_mm: float, ang: float):
    class _I:
        pos_error_mm = pos_mm
        angle_error_rad = ang
        patient_id = "p"
    return _I()


def test_the_goal_pose_puts_the_target_in_the_imaging_plane(env):
    """Matching the target's (x, z) indices does not put it in the image.

    The probe enters along the surface normal, which on a back is not perpendicular to
    the spine, so following it inward lands off along the spine — the one direction a
    B-mode slice is thin in. On the real cohort that made L4 the most-visible vertebra
    at its own goal on 63 % of subjects, usually showing L5 instead. Guard the property
    that fixed it: the solved goal is at least as close to the plane as the projected
    one.
    """
    from deepusnav.probe.pose import target_in_probe_frame

    patient = next(iter(env.patients.values()))
    centre = patient.target(env.task.target).centroid_mm
    hm = patient.heightmap

    projected = env.task.projected_goal(patient)
    solved = env.task.goal_command(patient, env.imaging.geometry)

    off_projected = abs(target_in_probe_frame(projected.pose(hm), centre)[1])
    off_solved = abs(target_in_probe_frame(solved.pose(hm), centre)[1])
    assert off_solved <= off_projected + 1e-6, (
        f"solving moved the target further out of plane: "
        f"{off_projected:.1f} mm -> {off_solved:.1f} mm"
    )

    # And the opt-out still reproduces SonoGym's literal definition.
    from deepusnav.envs import NavTask
    literal = NavTask(target=env.task.target, goal_in_plane=False)
    assert literal.goal_command(patient) == literal.projected_goal(patient)


def test_target_in_view_is_a_level_scale_success():
    from types import SimpleNamespace
    t = EpisodeTrace()
    frames = [np.array([[0, 0], [0, 3]]), np.array([[0, 0], [0, 0]]), np.array([[7, 7], [0, 0]])]
    for k, lab in enumerate(frames):
        info = SimpleNamespace(pos_error_mm=30.0 - k, angle_error_rad=0.1, patient_id="a",
                               labels=lab)
        t.record(info, 0.0, target_label=7)
    m = episode_metrics(t)
    assert t.target_in_view == [False, False, True]
    assert m["ours_target_in_view_final"] is True
    assert abs(m["ours_target_in_view_frac"] - 1 / 3) < 1e-9
    # Without a target label nothing is claimed, and the metric never crashes on it.
    t2 = EpisodeTrace(); t2.record(_info(5.0, 0.1))
    assert episode_metrics(t2)["ours_target_in_view_final"] is False
    agg = aggregate([m, episode_metrics(t2)])
    assert agg["ours_level_success"] == 0.5 and "ours_best_pos_error_mm" in agg
