"""The partition is the one thing a wrong answer cannot be detected from downstream.

Every test here is about leakage: a subject in two places, a design subject reaching the
test set, a scheme quietly answering a question it has no answer to. A model trained on a
broken split still trains, still converges, and still reports a number -- so these
invariants have to be checked here or not at all.
"""
from __future__ import annotations

import pytest

from deepusnav.splits import HOLDOUT, LOO, build, digest, load, save

POP = [f"s{i:04d}" for i in range(1, 101)]
DEV = ["s0004", "s0006", "s0010", "s0015"]


# ------------------------------------------------------------- holdout ----

def test_the_three_partitions_are_disjoint_and_cover_the_population():
    f = build(POP, dev=DEV).fold(0)
    assert set(f.train) | set(f.val) | set(f.test) == set(POP)
    assert not set(f.train) & set(f.val)
    assert not set(f.train) & set(f.test)
    assert not set(f.val) & set(f.test)


def test_sizes_follow_the_requested_fractions():
    f = build(POP, dev=DEV, test_frac=0.2, val_frac=0.1).fold(0)
    assert len(f.test) == 20
    assert len(f.val) == 10
    assert len(f.train) == 70


def test_design_subjects_are_pinned_to_train():
    """A subject that informed a default is fitted to, however clean the training loop is."""
    for seed in range(20):
        f = build(POP, dev=DEV, seed=seed).fold(0)
        assert not set(DEV) & set(f.test), f"a dev subject reached test at seed {seed}"
        assert not set(DEV) & set(f.val)
        assert set(DEV) <= set(f.train)


def test_the_partition_is_a_permutation_not_a_slice_of_the_sorted_ids():
    """TotalSegmentator ids run roughly in acquisition order; a tail slice would confound
    the held-out set with whatever changed at the scanner over time."""
    f = build(POP, dev=DEV).fold(0)
    assert f.test != sorted(POP)[-len(f.test):]
    assert f.test != sorted(POP)[:len(f.test)]
    # and it is spread through the population rather than clustered at one end
    ranks = [POP.index(p) for p in f.test]
    assert min(ranks) < len(POP) // 3 < 2 * len(POP) // 3 < max(ranks)


def test_the_same_seed_gives_the_same_partition_and_a_different_one_does_not():
    a = build(POP, dev=DEV, seed=0).fold(0)
    b = build(POP, dev=DEV, seed=0).fold(0)
    c = build(POP, dev=DEV, seed=1).fold(0)
    assert a.test == b.test and a.val == b.val and a.train == b.train
    assert a.test != c.test


def test_a_population_too_small_to_split_is_refused_rather_than_rounded_to_zero():
    with pytest.raises(ValueError):
        build([f"s{i:04d}" for i in range(4)], dev=[])


# --------------------------------------------------------- leave-one-out ----

def test_every_subject_is_held_out_exactly_once():
    s = build(POP, dev=DEV, scheme=LOO)
    assert len(s.folds) == len(POP)
    assert sorted(f.test[0] for f in s.folds) == sorted(POP)


def test_a_fold_never_trains_or_validates_on_its_own_held_out_subject():
    for f in build(POP, dev=DEV, scheme=LOO).folds:
        held = set(f.test)
        assert not held & set(f.train)
        assert not held & set(f.val)
        assert not set(f.train) & set(f.val)
        assert set(f.train) | set(f.val) | held == set(POP)


def test_asking_for_the_test_set_under_leave_one_out_is_refused():
    """Every subject is held out in some fold, so the question has no answer -- and a
    plausible-looking default is exactly the leak this module exists to prevent."""
    s = build(POP, dev=DEV, scheme=LOO)
    for which in ("train", "val", "test"):
        with pytest.raises(ValueError, match="not defined"):
            s.subjects(which)
    assert s.subjects("dev") == DEV
    assert s.subjects("all") == sorted(POP)


# ------------------------------------------------------------------ io ----

def test_a_saved_split_round_trips(tmp_path):
    s = build(POP, dev=DEV)
    d = save(s, tmp_path / "split.json", note="hello")
    back = load(tmp_path / "split.json")
    assert back.scheme == s.scheme == HOLDOUT
    assert back.patients == s.patients and back.dev == s.dev
    assert [(f.test, f.val, f.train) for f in back.folds] == \
           [(f.test, f.val, f.train) for f in s.folds]
    assert digest(back) == d


def test_the_digest_identifies_the_partition_and_nothing_else(tmp_path):
    """It is written into training configs to tell whether two runs saw the same subjects.

    A digest that moved when the same split was rebuilt -- because the file carries a
    timestamp -- would answer that question wrongly in the direction that hides leakage.
    """
    s = build(POP, dev=DEV)
    a = save(s, tmp_path / "a.json", created="2026-01-01", note="first")
    b = save(s, tmp_path / "b.json", created="2026-08-02", note="rebuilt months later")
    assert a == b, "the same partition must digest the same"
    assert a != digest(build(POP, dev=DEV, seed=1)), "a different partition must not"
    assert a != digest(build(POP, dev=DEV, test_frac=0.3))


def test_a_missing_split_fails_loudly_instead_of_being_invented(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_jepa_split"):
        load(tmp_path / "nope.json")
