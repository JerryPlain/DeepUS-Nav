"""The loader both baselines read — and above all, that it does not shift the actions.

A loader off by one still trains, still reports a falling loss, and is caught only in
closed loop weeks later. So the alignment `a_t : I_t -> I_{t+1}` is asserted against the
shard's own graph rather than trusted, in every window shape either baseline uses.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from deepusnav.envs import branch_transitions, generate_patient, rollout_transitions
from deepusnav.models.world_model_data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ActionStats,
    BranchDataset,
    USTrajDataset,
    letterbox,
)


@pytest.fixture
def shards(tmp_path, env):
    """A two-patient split written to disk, the way a loader will meet it."""
    root = tmp_path / "transitions"
    root.mkdir()
    pid = next(iter(env.patients))
    for i, name in enumerate(("s0001", "s0002")):
        batch = generate_patient(env, pid, n_states=3, k_actions=4, n_episodes=2,
                                 episode_len=5, seed=100 * i)
        batch.save(root / f"{name}.npz")
    return root


# ------------------------------------------------------------------ letterbox ----

def test_letterbox_keeps_the_whole_depth_axis():
    """A centre crop would drop a quarter of the axis the vertebra shadow lives on."""
    frames = torch.rand(2, 200, 150)
    out = letterbox(frames, 224, patch=14)
    assert out.shape == (2, 3, 224, 224)

    # 200 -> 224 fills the square; 150 -> 168 leaves a padded border on each side. Black
    # padding normalises to -mean/std, so a column at exactly that value is pad.
    pad_value = -IMAGENET_MEAN[0] / IMAGENET_STD[0]
    padded = torch.isclose(out[0, 0], torch.tensor(pad_value), atol=1e-4).all(dim=0)
    assert int(padded.sum()) == 224 - 168, "the pad is not where an aspect fit puts it"
    assert not bool(padded[112]), "the centre column must be image, not padding"
    # Every one of the 200 depth rows survives into the 224 the encoder sees.
    assert not torch.isclose(out[0, 0, :, 112], torch.tensor(pad_value),
                             atol=1e-4).any()


def test_letterbox_rounds_to_whole_patches():
    for size, patch in ((224, 14), (256, 16)):
        out = letterbox(torch.rand(1, 200, 150), size, patch)
        assert out.shape == (1, 3, size, size)


def test_letterbox_rejects_a_batch_that_is_not_grayscale():
    with pytest.raises(ValueError, match="grayscale"):
        letterbox(torch.rand(2, 3, 200, 150), 224)


# -------------------------------------------------------------- action stats ----

def test_action_statistics_come_from_the_named_patients_only(shards):
    """Fitting over val or test leaks a population quantity across the split."""
    train = ActionStats.fit([shards / "s0001.npz"])
    assert train.patients and train.mean.shape == (3,)
    assert np.all(train.std > 0)

    both = ActionStats.fit(sorted(shards.glob("*.npz")))
    assert not np.allclose(train.mean, both.mean) or not np.allclose(train.std, both.std)


def test_a_held_out_split_reuses_the_training_statistics(shards):
    train = ActionStats.fit([shards / "s0001.npz"])
    val = USTrajDataset(shards, pids=["s0002"], stats=train, n_frames=4)
    assert val.stats is train


# ----------------------------------------------------------------- alignment ----

@pytest.mark.parametrize("n_frames,exit_action", [(4, True), (4, False), (6, False)])
def test_each_action_is_the_one_that_produced_the_next_frame(shards, n_frames,
                                                             exit_action):
    """The check that a shifted action column would fail and a loss curve would not."""
    ds = USTrajDataset(shards, n_frames=n_frames, exit_action=exit_action)
    assert len(ds) > 0

    for i in range(len(ds)):
        shard, row = ds.index[i]
        _, frame_index, actions = ds.windows[row]
        b = ds.batches[shard]
        item = ds[i]
        assert item["visual"].shape == (n_frames, 3, 224, 224)
        assert item["action"].shape == (n_frames if exit_action else n_frames - 1, 3)

        # Every step in the window is one edge of the graph, in order.
        for step in range(len(actions)):
            src, dst = frame_index[step], None
            if step < n_frames - 1:
                dst = frame_index[step + 1]
            edges = np.flatnonzero(b.anchor_index == src)
            if dst is not None:
                edges = edges[b.next_index[edges] == dst]
            match = [e for e in edges if np.allclose(b.actions[e], actions[step, 0])]
            assert match, (f"window {i} step {step}: no edge carries this action "
                           "from this frame")

        # And the normalisation is invertible back onto the recorded action.
        raw = item["action"].numpy() * ds.stats.std + ds.stats.mean
        np.testing.assert_allclose(raw, actions[:, 0], atol=1e-4)


def test_a_shifted_action_column_would_be_caught(shards):
    """Shows the previous test has teeth: perturb the alignment and it must fail."""
    ds = USTrajDataset(shards, n_frames=4)
    shard, row = ds.index[0]
    _, frame_index, actions = ds.windows[row]
    b = ds.batches[shard]

    rolled = np.roll(actions, 1, axis=0)
    edges = np.flatnonzero(b.anchor_index == frame_index[0])
    edges = edges[b.next_index[edges] == frame_index[1]]
    assert not any(np.allclose(b.actions[e], rolled[0, 0]) for e in edges), \
        "rolling the actions produced a still-valid edge; the fixture is too small"


def test_frameskip_concatenates_the_skipped_steps(shards):
    ds = USTrajDataset(shards, n_frames=3, frameskip=2)
    item = ds[0]
    assert item["action"].shape == (2, 6), "two transitions, two 3-d steps each"


# ---------------------------------------------------------------- no leakage ----

def test_the_loader_hands_over_no_pose(shards):
    """`command` is already in the patient's frame; a policy must never receive it."""
    item = USTrajDataset(shards, n_frames=4)[0]
    assert set(item) == {"visual", "action", "proprio", "patient", "frame_index"}
    assert torch.all(item["proprio"] == 0.0), "the proprio slot must carry nothing"


def test_the_branch_loader_hands_over_no_pose(shards):
    item = BranchDataset(shards)[0]
    for forbidden in ("command", "next_command", "target_in_probe_mm", "pose"):
        assert forbidden not in item


# -------------------------------------------------------------------- fans ----

def test_a_fan_is_one_anchor_and_its_counterfactuals(shards):
    ds = BranchDataset(shards)
    assert len(ds) == 2 * 3, "two patients, three anchors each"
    item = ds[0]
    k = len(item["action"])
    assert item["anchor"].shape == (3, 224, 224)
    assert item["candidates"].shape == (k, 3, 224, 224)
    assert item["improved"].shape == (k,) and item["next_pos_error_mm"].shape == (k,)
    assert len(np.unique(item["action"].numpy(), axis=0)) > 1


def test_the_fan_label_matches_the_stored_errors(shards):
    ds = BranchDataset(shards)
    for i in range(len(ds)):
        item = ds[i]
        expected = item["next_pos_error_mm"] < item["pos_error_mm"]
        np.testing.assert_array_equal(item["improved"].bool().numpy(), expected.numpy())


def test_a_branch_only_shard_yields_no_windows(tmp_path, env):
    root = tmp_path / "branch_only"
    root.mkdir()
    branch_transitions(env, n_states=3, k_actions=4, seed=0).save(root / "s0001.npz")
    assert len(USTrajDataset(root, n_frames=4)) == 0
    assert len(BranchDataset(root)) == 3


def test_a_rollout_only_shard_yields_no_fans(tmp_path, env):
    root = tmp_path / "rollout_only"
    root.mkdir()
    rollout_transitions(env, n_episodes=2, episode_len=5, seed=0).save(root / "s0001.npz")
    assert len(USTrajDataset(root, n_frames=4)) > 0
    assert len(BranchDataset(root)) == 0


def test_load_without_images_keeps_the_length_but_not_the_pixels(shards):
    """A split's pixels are ~0.7 GB a patient; 292 of them do not fit anywhere."""
    from deepusnav.envs.generate import TransitionBatch

    path = shards / "s0001.npz"
    batch = TransitionBatch.load(path)
    lazy = TransitionBatch.load(path, with_images=False)
    assert len(lazy.images) == len(batch.images)
    assert lazy.images.shape == batch.images.shape
    # Index validation in __post_init__ has to have run against the real frame count.
    assert len(lazy) == len(batch)
    with pytest.raises(RuntimeError, match="with_images=False"):
        lazy.images[0]


def test_cached_latents_remaps_a_partial_cache_onto_shard_frames(tmp_path):
    """Row 200 of an anchors-only cache is not frame 200, and must not answer as one."""
    from deepusnav.models.world_model_data import CachedLatents

    frames = np.array([3, 11, 40], dtype=np.int32)
    latents = np.arange(3 * 2 * 4, dtype=np.float16).reshape(3, 2, 4)
    np.save(tmp_path / "s0001.npy", latents)
    np.save(tmp_path / "s0001.index.npy", frames)
    (tmp_path / "cache.json").write_text(json.dumps({"shape": [2, 4]}))

    cache = CachedLatents(tmp_path)
    assert "s0001" in cache
    got = cache.gather("s0001", np.array([40, 3]))
    assert np.allclose(got.numpy(), latents[[2, 0]].astype(np.float32))
    # A frame the cache does not hold is an error, never a nearby row.
    with pytest.raises(KeyError, match="not in this cache"):
        cache.gather("s0001", np.array([12]))


def test_cached_latents_without_an_index_treats_the_row_as_the_frame(tmp_path):
    from deepusnav.models.world_model_data import CachedLatents

    latents = np.arange(5 * 2 * 4, dtype=np.float16).reshape(5, 2, 4)
    np.save(tmp_path / "s0001.npy", latents)
    (tmp_path / "cache.json").write_text(json.dumps({"shape": [2, 4]}))

    got = CachedLatents(tmp_path).gather("s0001", np.array([4, 1]))
    assert np.allclose(got.numpy(), latents[[4, 1]].astype(np.float32))


def test_frames_are_scaled_by_dtype_not_guessed_from_range():
    """A float frame in [0, 1] must not be divided by 255 again -- the closed loop's
    encoder saw black images for as long as it was."""
    import numpy as np
    import pytest
    from deepusnav.models.world_model_data import as_unit_interval
    u8 = np.array([[0, 128, 255]], dtype=np.uint8)
    np.testing.assert_allclose(as_unit_interval(u8), [[0.0, 128 / 255, 1.0]])
    f = np.array([[0.0, 0.13, 0.9]], dtype=np.float32)
    np.testing.assert_allclose(as_unit_interval(f), f)
    assert as_unit_interval(f).dtype == np.float32
    with pytest.raises(ValueError):
        as_unit_interval(np.array([[0.0, 128.0, 255.0]]))

