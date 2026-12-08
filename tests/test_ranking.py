"""The shared ranking layer: that the fans are the ones asked for, and the two scales stay apart.

Two properties carry the weight here. The first is that a candidate set scored by one
experiment is the same candidate set another experiment scores, which is what makes
Version 4's main table a table rather than a list. The second is that a correlation
*within* a fan and one *between* fans are never pooled -- the whole diagnosis that started
Version 4 is a cost with a healthy between-fan correlation and no within-fan one, and a
metric that averaged them would have reported it as working.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deepusnav.envs import generate_patient
from deepusnav.ranking import (
    Fan,
    Scoreboard,
    _pearson,
    beats_chance,
    iter_shards,
    rank_loss,
    rank_metrics,
    summarise,
)


@pytest.fixture
def shards(tmp_path, env):
    """A three-patient split on disk, with real fans in it."""
    root = tmp_path / "transitions"
    root.mkdir()
    pid = next(iter(env.patients))
    for i, name in enumerate(("s0001", "s0002", "s0003")):
        generate_patient(env, pid, n_states=4, k_actions=4, n_episodes=1,
                         episode_len=4, seed=100 * i).save(root / f"{name}.npz")
    return root


# ------------------------------------------------------------------ iteration ----

def test_fans_carry_frame_numbers_not_row_numbers(shards):
    """A latent cache is keyed by shard frame; handing it a row number reads the wrong frame."""
    for pid, batch, fans in iter_shards(shards):
        for fan in fans:
            assert len(fan) == len(fan.next_index) == len(fan.actions) == 4
            # every candidate leaves the *same* anchor, and lands somewhere else
            assert (batch.anchor_index[fan.edges] == fan.anchor).all()
            assert (fan.next_index < len(batch.images)).all()
            assert fan.anchor not in set(fan.next_index.tolist())
            assert fan.patient == pid


def test_a_named_patient_the_split_lacks_is_an_error(shards):
    """A quietly smaller evaluation set is the failure this signature exists to prevent."""
    with pytest.raises(FileNotFoundError, match="s9999"):
        list(iter_shards(shards, only=["s0001", "s9999"]))


def test_a_patient_the_cache_lacks_is_filtered_quietly(shards):
    """`only` is what the experiment declares; `available` is what a cache happens to hold."""
    seen = [pid for pid, _, _ in iter_shards(shards, only=["s0001", "s0002"],
                                             available=["s0002", "s0003"])]
    assert seen == ["s0002"]


def test_capping_thins_every_patient_rather_than_dropping_patients(shards):
    """A prefix cap would report a three-patient split from one patient's fans."""
    counts = {pid: len(f) for pid, _, f in iter_shards(shards, max_fans=3)}
    assert len(counts) == 3 and set(counts.values()) == {1}


# -------------------------------------------------------------------- metrics ----

def test_a_perfect_cost_scores_perfectly():
    truth = np.array([0.4, 0.1, 0.9, 0.2])
    m = rank_metrics(truth.copy(), truth)
    assert m["top1"] == 1.0 and m["auc"] == 1.0 and m["regret"] == 0.0
    assert m["r"] == pytest.approx(1.0) and m["rho"] == pytest.approx(1.0)


def test_a_reversed_cost_is_the_worst_case_not_chance():
    truth = np.array([0.4, 0.1, 0.9, 0.2])
    m = rank_metrics(-truth, truth)
    assert m["top1"] == 0.0 and m["auc"] == 0.0
    assert m["rho"] == pytest.approx(-1.0)
    assert m["regret"] == pytest.approx(0.8)


def test_pairs_the_environment_cannot_separate_are_dropped_not_won():
    """Two actions that achieved the same thing are no evidence about a cost."""
    truth = np.array([0.5, 0.5, 0.1])
    assert rank_metrics(np.array([1.0, 2.0, 0.0]), truth)["auc"] == 1.0
    # all tied: no pair survives, and the AUC is undefined rather than a free 1.0
    assert np.isnan(rank_metrics(np.arange(3.0), np.ones(3))["auc"])


def test_a_constant_cost_correlates_with_nothing_rather_than_zero():
    """NaN says 'no evidence'; 0.0 would be read as 'measured, and uncorrelated'."""
    assert np.isnan(_pearson(np.ones(4), np.arange(4.0)))
    assert np.isnan(rank_metrics(np.ones(4), np.arange(4.0))["r"])


# ------------------------------------------------------- the two scales, apart ----

def _fans(n_patients, n_fans, k=4, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for p in range(n_patients):
        for _ in range(n_fans):
            truth = rng.random(k)
            out.append(Fan(patient=f"s{p:04d}", anchor=0, next_index=np.arange(k),
                           actions=np.zeros((k, 3)), truth=truth, edges=np.arange(k)))
    return out


def test_within_fan_signal_is_not_credited_to_the_between_fan_scale():
    """Orders every fan perfectly, knows nothing about which fan is better."""
    board = Scoreboard()
    rng = np.random.default_rng(1)
    for fan in _fans(6, 20):
        board.add("within_only", fan, fan.truth + 100 * rng.random())
    s = board.summarise("within_only", n_boot=200)
    assert s["r_within"] == pytest.approx(1.0)
    assert abs(s["r_between"]) < 0.4
    assert s["top1"] == 1.0


def test_between_fan_signal_is_not_credited_to_the_planner_s_question():
    """Knows roughly where it is, cannot separate the candidates -- the Version 3 finding."""
    board = Scoreboard()
    for fan in _fans(6, 20):
        board.add("between_only", fan, np.full(len(fan), fan.truth.mean()))
    s = board.summarise("between_only", n_boot=200)
    assert np.isnan(s["r_within"]), "a constant-within-fan cost has no within-fan signal"
    assert s["r_between"] == pytest.approx(1.0)


# ---------------------------------------------------------- patients, not fans ----

def test_the_bootstrap_resamples_patients_not_fans():
    """One patient with a thousand fans is one sample, and its interval must show that."""
    rows = [{"top1": 1.0, "auc": 1.0, "regret": 0.0, "r": 1.0, "rho": 1.0,
             "cost_mean": float(i), "truth_mean": float(i), "k": 4, "patient": "s0001"}
            for i in range(1000)]
    one = summarise(rows, n_boot=200)
    assert one["patients"] == 1 and one["fans"] == 1000
    low, high = one["top1_ci"]
    assert low == high, "resampling fans would have produced a non-degenerate interval"

    # the same thousand fans spread over twenty patients, half of which are random
    mixed = []
    rng = np.random.default_rng(0)
    for p in range(20):
        for _ in range(50):
            good = p < 10
            mixed.append({"top1": 1.0 if good else float(rng.random() < 0.25),
                          "auc": 1.0 if good else 0.5, "regret": 0.0,
                          "r": 1.0 if good else 0.0, "rho": 1.0 if good else 0.0,
                          "cost_mean": rng.random(), "truth_mean": rng.random(),
                          "k": 4, "patient": f"s{p:04d}"})
    many = summarise(mixed, n_boot=400)
    assert many["patients"] == 20
    lo, hi = many["top1_ci"]
    assert lo < many["top1"] < hi, "twenty patients must give a real interval"
    assert len(many["by_patient"]) == 20, "per-patient results survive the aggregation"


def test_the_gate_refuses_a_metric_with_no_fixed_null():
    s = summarise(_rows_for_gate(), n_boot=100)
    assert beats_chance(s, "top1_excess") is True
    with pytest.raises(ValueError, match="no fixed null"):
        beats_chance(s, "auc")


def _rows_for_gate():
    return [{"top1": 1.0, "auc": 1.0, "regret": 0.0, "r": 0.9, "rho": 0.9,
             "cost_mean": float(i), "truth_mean": float(i), "k": 8,
             "patient": f"s{i % 12:04d}"} for i in range(120)]


# --------------------------------------------------- the fan-relative loss ----

def test_the_ranking_loss_ignores_scale_the_way_auc_does():
    """AUC is invariant to rescaling one fan's costs; a loss that is not spends its
    capacity on the part of the signal the metric throws away -- and fans sit at wildly
    different distances from the target, so that part would dominate every gradient."""
    fan = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    truth = torch.tensor([1.0, 2, 3, 4, 10, 20, 30, 40])
    perfect = truth.clone()
    # same ordering inside each fan, scales four orders of magnitude apart
    rescaled = truth * torch.tensor([1.0, 1, 1, 1, 1e4, 1e4, 1e4, 1e4])
    assert rank_loss(perfect, truth, fan) == pytest.approx(
        float(rank_loss(rescaled, truth, fan)), abs=1e-5)


def test_a_costless_ordering_is_worse_than_a_correct_one_and_better_than_a_reversed_one():
    fan = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    truth = torch.tensor([1.0, 2, 3, 4, 10, 20, 30, 40])
    good = float(rank_loss(truth.clone(), truth, fan))
    flat = float(rank_loss(torch.ones(8), truth, fan))
    bad = float(rank_loss(-truth, truth, fan))
    assert good < flat < bad
    # a cost that separates nothing sits exactly at softplus(0)
    assert flat == pytest.approx(float(np.log(2)), abs=1e-6)


def test_pairs_are_never_taken_across_fans():
    """Two candidates from different anchors were never alternatives to each other."""
    truth = torch.tensor([1.0, 2, 3, 4])
    cost = torch.tensor([1.0, 2, 30, 40])          # correct within each pair, not across
    apart = torch.tensor([0, 0, 1, 1])
    together = torch.zeros(4, dtype=torch.long)
    assert float(rank_loss(cost, truth, apart)) < float(rank_loss(cost, truth, together))


def test_the_loss_has_a_gradient():
    fan = torch.tensor([0, 0, 0, 0])
    truth = torch.tensor([1.0, 2, 3, 4])
    cost = torch.nn.Parameter(torch.randn(4))
    rank_loss(cost, truth, fan).backward()
    assert float(cost.grad.abs().sum()) > 0


def test_a_fan_the_environment_cannot_separate_contributes_nothing():
    """No pair survives, so there is nothing to learn from and no NaN either."""
    fan = torch.zeros(4, dtype=torch.long)
    loss = rank_loss(torch.randn(4), torch.ones(4), fan)
    assert float(loss) == 0.0 and not torch.isnan(loss)


def test_a_fan_whose_costs_are_all_equal_does_not_poison_the_gradient():
    """`sqrt` has an infinite derivative at zero and a head that has not separated
    anything yet produces exactly zero variance -- which turned two training runs to NaN
    on their first epochs."""
    fan = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    truth = torch.tensor([1.0, 2, 3, 4, 10, 20, 30, 40])
    # fan 0 is perfectly flat, fan 1 carries the signal
    cost = torch.nn.Parameter(torch.tensor([5.0, 5, 5, 5, 1, 2, 3, 4]))
    loss = rank_loss(cost, truth, fan)
    assert torch.isfinite(loss), "a flat fan must not make the loss NaN"
    loss.backward()
    assert torch.isfinite(cost.grad).all(), "a flat fan must not make the gradient NaN"

    # every fan flat: still finite, and it is the no-information value
    flat = torch.nn.Parameter(torch.full((8,), 3.0))
    out = rank_loss(flat, truth, fan)
    assert torch.isfinite(out) and float(out) == pytest.approx(float(np.log(2)), abs=1e-6)
    out.backward()
    assert torch.isfinite(flat.grad).all()


def test_a_head_round_trips_whatever_shape_it_was_saved_with(tmp_path):
    """A cost head has one output and a coordinate head three; rebuilding with the wrong
    number is a load error, and the number was not being recorded."""
    from deepusnav.models.atlas_probe import PositionHead, load_head, save_head

    for out_dim in (1, 3):
        head = PositionHead(9, 8, out_dim)
        head.set_normalisation(torch.arange(9.0), torch.arange(9.0) + 1)
        path = save_head(tmp_path / f"h{out_dim}.pt", head, encoder="e",
                         representation="grid4x4", frame="spine_cpr", fitted_on=["s0001"])
        back, meta = load_head(path)
        x = np.random.default_rng(0).standard_normal((4, 9)).astype(np.float32)
        assert back.predict(x).shape == (4, out_dim)
        assert np.allclose(head.predict(x), back.predict(x), atol=1e-6)
        assert meta["frame"] == "spine_cpr"


def test_a_cost_that_separates_nothing_scores_half_not_zero():
    """Strict `<` scores both directions of a tie as wrong, which puts an uninformative
    cost at 0.0 -- indistinguishable from one that is perfectly backwards. Continuous costs
    almost never tie, so this survived until an atlas lookup on a discrete grid produced
    fans whose eight candidates all scored the same."""
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    assert rank_metrics(np.ones(4), truth)["auc"] == pytest.approx(0.5)
    assert rank_metrics(truth.copy(), truth)["auc"] == pytest.approx(1.0)
    assert rank_metrics(-truth, truth)["auc"] == pytest.approx(0.0)


def test_a_partial_tie_is_worth_half_a_pair():
    """Two candidates the cost cannot separate, where the truth can: 11 of 12 ordered pairs
    are right and the twelfth is a coin flip."""
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    out = rank_metrics(np.array([1.0, 1.0, 3.0, 4.0]), truth)
    assert out["auc"] == pytest.approx((5 + 0.5) / 6)


def test_ties_in_the_truth_are_still_dropped_not_scored():
    """The change is about ties in the *cost*; a pair the environment does not separate
    still carries no evidence and stays out of the denominator."""
    assert np.isnan(rank_metrics(np.arange(3.0), np.ones(3))["auc"])
