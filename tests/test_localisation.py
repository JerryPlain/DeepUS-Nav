"""Task 2b-R0's statistics, on data whose answer is known."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.atlas.localisation import (
    SPINE_AXIS,
    lumbar_level,
    neighbour_diagnostics,
    paired_difference,
    patient_bootstrap,
    recall_at,
    summarise,
)
from deepusnav.models.atlas_probe import (
    retrieve_coordinates,
    retrieve_neighbours,
    weighted_coordinates,
)


def _centroids():
    c = np.tile([0.5, 0.5, 0.0], (5, 1))
    c[:, SPINE_AXIS] = np.linspace(0.9, 0.1, 5)     # L1 cranial ... L5 caudal
    return c


def test_level_is_decided_along_the_spine_and_nothing_else():
    c = _centroids()
    u = c.copy()
    u[:, 0] += np.linspace(-0.4, 0.4, 5)            # far lateral offsets must not matter
    u[:, 1] -= 0.3                                   # nor a constant depth offset
    np.testing.assert_array_equal(lumbar_level(u, c), np.arange(5))


def test_a_frame_beyond_the_ends_goes_to_the_end_vertebra():
    c = _centroids()
    assert lumbar_level(np.array([[0.5, 0.5, 0.99]]), c)[0] == 0
    assert lumbar_level(np.array([[0.5, 0.5, 0.01]]), c)[0] == 4


def test_recall_counts_the_threshold_as_a_hit():
    r = recall_at(np.array([5.0, 10.0, 25.0, 40.0]), radii=(10.0, 30.0))
    assert r == {"recall@10mm": 0.5, "recall@30mm": 0.75}


def test_the_bootstrap_resamples_patients_not_frames():
    # Two patients, one of them very bad. Resampling frames would give an interval that
    # sits near the pooled median; resampling patients reaches both the good and the bad
    # medians, because a draw of {A, A} or {B, B} is a quarter of the draws each.
    owner = np.repeat([0, 1], 200)
    err = np.concatenate([np.full(200, 5.0), np.full(200, 50.0)])
    out = patient_bootstrap(owner, lambda take: {"median": float(np.median(err[take]))},
                            n_boot=400, seed=0)
    lo, hi = out["median_ci"]
    assert lo <= 5.0 + 1e-9 and hi >= 50.0 - 1e-9
    assert out["patients"] == 2 and out["frames"] == 400


def test_summarise_carries_levels_and_the_confusion_matrix():
    owner = np.repeat(["a", "b", "c", "d", "e", "f"], 10)
    err = np.full(60, 12.0)
    lt = np.tile(np.arange(5), 12)
    lh = lt.copy()
    lh[::5] = (lh[::5] + 1) % 5                      # 12 of 60 go to a neighbour or wrap
    s = summarise(err, owner, level_true=lt, level_hat=lh, n_boot=50)
    assert s["median_mm"] == 12.0 and s["recall@10mm"] == 0.0 and s["recall@20mm"] == 1.0
    assert abs(s["level_acc"] - 48 / 60) < 1e-9
    assert np.asarray(s["level_confusion"]).sum() == 60
    assert set(s["by_patient_median_mm"]) == set("abcdef")


def test_paired_difference_is_signed_and_patient_weighted():
    owner = np.repeat([0, 1, 2, 3, 4, 5], 5)
    b = np.full(30, 40.0)
    a = b - 15.0
    d = paired_difference(a, b, owner, n_boot=100)
    assert d["mean_of_patient_median_diff_mm"] == pytest.approx(-15.0)
    assert d["significant"] and d["ci"][1] < 0 and d["patients_improved"] == 6
    # One patient with a thousand frames must count once.
    owner2 = np.concatenate([np.zeros(1000, int), np.arange(1, 6)])
    a2 = np.concatenate([np.full(1000, 0.0), np.full(5, 30.0)])
    b2 = np.concatenate([np.full(1000, 10.0), np.full(5, 10.0)])
    d2 = paired_difference(a2, b2, owner2, n_boot=10)
    assert d2["mean_of_patient_median_diff_mm"] == pytest.approx((-10 + 5 * 20) / 6)


def test_neighbours_and_weights_recover_a_planted_position():
    rng = np.random.default_rng(0)
    bank_u = rng.random((500, 3))
    bank_z = bank_u * 100.0                          # an embedding that *is* millimetres
    query_u = rng.random((20, 3))
    d, i = retrieve_neighbours(bank_z, query_u * 100.0, k=3)
    assert d.shape == (20, 3) and i.shape == (20, 3)
    assert (np.diff(d, axis=1) >= 0).all(), "neighbours come nearest first"
    u_hat = weighted_coordinates(bank_u, d, i)
    assert np.abs(u_hat - query_u).max() < 0.2
    np.testing.assert_allclose(retrieve_coordinates(bank_z, bank_u, query_u * 100.0, k=3),
                               u_hat, atol=1e-5)
    # k=1 is exactly the neighbour's coordinate, whatever the weights do.
    d1, i1 = retrieve_neighbours(bank_z, query_u * 100.0, k=1)
    np.testing.assert_allclose(weighted_coordinates(bank_u, d1, i1), bank_u[i1[:, 0]])


def test_cosine_neighbours_ignore_the_norm():
    bank = np.array([[1.0, 0.0], [0.0, 1.0]])
    q = np.array([[50.0, 1.0], [0.1, 9.0]])
    _, i = retrieve_neighbours(bank, q, k=1, metric="cosine")
    np.testing.assert_array_equal(i[:, 0], [0, 1])
    with pytest.raises(ValueError):
        retrieve_neighbours(bank, q, k=1, metric="manhattan")


def test_neighbour_diagnostics_count_patients_and_spread():
    bank_u = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]])
    bank_owner = np.array([0, 0, 1, 2])
    index = np.array([[0, 1], [2, 3], [0, 0]])
    d = neighbour_diagnostics(index, bank_owner, bank_u, scale_mm=np.array([100.0, 1, 1]))
    assert d["k"] == 2
    assert d["distinct_patients_mean"] == pytest.approx((1 + 2 + 1) / 3)
    assert d["single_patient_fraction"] == pytest.approx(2 / 3)
    # Rows 0 and 1: two points 10 mm and 10 mm apart -> RMS from the mean is 5 mm; row 2 is 0.
    assert d["spread_mm_median"] == pytest.approx(5.0)
    assert d["spread_mm_mean"] == pytest.approx(10 / 3)


def test_a_shuffled_bank_is_at_chance():
    rng = np.random.default_rng(1)
    bank_u = rng.random((2000, 3))
    query_u = rng.random((300, 3))
    d, i = retrieve_neighbours(bank_u * 100, query_u * 100, k=8)
    good = np.linalg.norm(weighted_coordinates(bank_u, d, i) - query_u, axis=1)
    shuffled = bank_u[rng.permutation(len(bank_u))]
    bad = np.linalg.norm(weighted_coordinates(shuffled, d, i) - query_u, axis=1)
    one = np.linalg.norm(bank_u[rng.integers(0, 2000, 300)] - query_u, axis=1)
    eight = np.linalg.norm(bank_u[rng.integers(0, 2000, (300, 8))].mean(axis=1) - query_u,
                           axis=1)
    assert np.median(good) < 0.1
    # Averaging eight random rows lands near the bank's centre, which is nearer to a
    # typical query than one random row is. The shuffled bank is at *that* chance, and the
    # benchmark's `chance/k8` row exists so the two are read against each other.
    assert abs(np.median(bad) - np.median(eight)) < 0.05
    assert np.median(one) > np.median(eight) + 0.1


def test_entropy_is_zero_for_a_point_mass_and_log_k_for_uniform():
    from deepusnav.atlas.localisation import posterior_entropy
    h = posterior_entropy(np.array([[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]]))
    np.testing.assert_allclose(h, [0.0, 2.0])


def test_dominant_patient_share_uses_the_weights():
    bank_u = np.zeros((4, 3))
    bank_owner = np.array([0, 0, 1, 2])
    index = np.array([[0, 1, 2, 3]])
    w = np.array([[0.1, 0.1, 0.7, 0.1]])
    d = neighbour_diagnostics(index, bank_owner, bank_u, np.ones(3), weights=w)
    assert d["max_patient_share_mean"] == pytest.approx(0.7)
    assert d["entropy_bits_uniform"] == pytest.approx(2.0)
    # Without weights the share is a count: two of four rows are patient 0.
    d = neighbour_diagnostics(index, bank_owner, bank_u, np.ones(3))
    assert d["max_patient_share_mean"] == pytest.approx(0.5)


def test_a_bimodal_posterior_costs_its_expectation_not_its_mean():
    from deepusnav.atlas.integrations import method_costs
    mu, scale = np.zeros(3), np.array([100.0, 100.0, 100.0])
    # Two bank rows 30 mm either side of the target along the spine: "L3 or L5".
    bank_u = np.array([[0, 0, -0.3], [0, 0, 0.3]])
    ctx = {"mu": mu, "scale": scale, "bank_u": bank_u,
           "retr_index": np.array([[0, 1]]), "retr_w": np.array([[0.5, 0.5]]),
           "u_retr": np.array([[0.0, 0.0, 0.0]])}
    rows = np.array([0])
    assert method_costs("retrieval", ctx, rows)[0] == pytest.approx(30.0)
    assert method_costs("retrieval@mean", ctx, rows)[0] == pytest.approx(0.0)
