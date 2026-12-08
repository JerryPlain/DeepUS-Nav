"""SonoGym interop: label ids, asset import, and the expert-data reader's honesty."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.anatomy.organs import SPINE
from deepusnav.sonogym.lerobot import SonoGymFrames, episode_split
from deepusnav.sonogym.totalseg_labels import NAME_TO_ID, TOTALSEG_V2, label_id


def test_totalseg_map_is_complete_and_bijective():
    assert len(TOTALSEG_V2) == 117
    assert len(NAME_TO_ID) == 117, "structure names must be unique"
    assert min(TOTALSEG_V2) >= 1, "0 is background, never a structure"


def test_the_navigation_target_resolves():
    # SonoGym's goal is the L4 vertebra; the released label maps store raw
    # TotalSegmentator ids, so this is the number the importer looks for.
    assert label_id("vertebrae_L4") == 28
    assert label_id("sacrum") == 25


def test_every_spine_structure_exists_in_totalsegmentator():
    # A typo here would silently produce a patient with a missing target rather than
    # an error, so pin it.
    for name in SPINE.all_structures:
        assert name in NAME_TO_ID, f"{name!r} is not a TotalSegmentator v2 structure"


def test_unknown_structure_fails_loudly():
    with pytest.raises(KeyError):
        label_id("vertebrae_L9")


# ------------------------------------------------------------------ lerobot ----

def _frames(n_ep=6, per_ep=5, seed=0):
    rng = np.random.default_rng(seed)
    n = n_ep * per_ep
    return SonoGymFrames(
        images=rng.integers(0, 255, (n, 8, 6), dtype=np.uint8),
        actions=rng.normal(0, 0.3, (n, 3)).astype(np.float32),
        episode_index=np.repeat(np.arange(n_ep), per_ep).astype(np.int32),
        frame_index=np.tile(np.arange(per_ep), n_ep).astype(np.int32),
        subset="test",
    )


def test_frames_round_trip(tmp_path):
    f = _frames()
    f.save(tmp_path / "f.npz")
    g = SonoGymFrames.load(tmp_path / "f.npz")
    np.testing.assert_array_equal(f.images, g.images)
    np.testing.assert_allclose(f.actions, g.actions)
    assert g.n_episodes == f.n_episodes == 6


def test_episode_split_never_puts_an_episode_in_both_halves():
    """The released expert data has no patient id, so this is an EPISODE split.

    Held-out episodes share anatomy with training ones. The split must at least be
    clean at the episode level, and the name must not suggest more than that.
    """
    f = _frames(n_ep=10, per_ep=4)
    tr, te = episode_split(f.episode_index, test_frac=0.3, seed=0)

    assert not np.any(tr & te) and np.all(tr | te), "split must partition the frames"
    train_eps = set(f.episode_index[tr].tolist())
    test_eps = set(f.episode_index[te].tolist())
    assert train_eps.isdisjoint(test_eps)
    assert 1 <= len(test_eps) < 10


def test_episode_split_is_deterministic():
    f = _frames(n_ep=8, per_ep=3)
    a = episode_split(f.episode_index, 0.25, seed=1)[1]
    b = episode_split(f.episode_index, 0.25, seed=1)[1]
    np.testing.assert_array_equal(a, b)
    c = episode_split(f.episode_index, 0.25, seed=2)[1]
    assert not np.array_equal(a, c), "different seeds must give different splits"


def test_action_stats_flags_a_saturated_dimension():
    """A clamped action dimension carries direction but not distance.

    In the real data the rotation component is pinned at its limit for entire
    episodes, so a regressor on it looks better than the information warrants.
    `action_stats` is what surfaces that before it becomes a result.
    """
    f = _frames(n_ep=4, per_ep=5)
    f.actions[:, 2] = 0.1  # fully clamped, as observed in real episodes
    s = f.action_stats()
    assert s["tip_frame_z_angle"]["saturated_frac"] == pytest.approx(1.0)
    assert s["tip_frame_x"]["saturated_frac"] < 0.5
