"""The R1 filter on a bank whose geometry is known: motion must resolve an ambiguity that a
frame alone cannot, and a wrong motion must not."""
from __future__ import annotations

import numpy as np

from deepusnav.atlas.belief import sensor_density, window_posterior

SCALE = np.array([100.0, 100.0, 100.0])       # 1 canonical unit = 100 mm


def _rows(*positions_mm):
    return np.array([[0.0, 0.0, p / 100.0] for p in positions_mm])


def _mean_mm(w, hyp):
    return float((w * hyp[:, 2]).sum() * 100.0)


def test_sensor_density_peaks_on_the_rows_and_uses_the_weights():
    rows, wts = _rows(0.0, 50.0), np.array([0.8, 0.2])
    l = sensor_density(_rows(0.0, 50.0, 25.0), rows, wts, SCALE, h_mm=5.0)
    assert l[0] > l[1] > l[2]
    np.testing.assert_allclose(l[:2], [0.8, 0.2], atol=1e-6)


def test_one_frame_is_the_frame_alone():
    rows, wts = _rows(0.0, 60.0), np.array([0.5, 0.5])
    w, hyp, bad = window_posterior([rows], [wts], [], SCALE, h_mm=5.0)
    assert bad == 0 and np.allclose(w, [0.5, 0.5]) and np.allclose(hyp, rows)


def test_motion_resolves_an_ambiguity_a_single_frame_cannot():
    # Frame 1 looks equally like 0 mm ("L3") and 60 mm ("L5"). The probe then moves
    # +10 mm and frame 2's rows are only near 10 mm: the 60 mm hypothesis, moved to 70,
    # finds nothing there and the belief collapses onto the L3 branch.
    rows = [_rows(0.0, 60.0), _rows(10.0, 11.0)]
    like = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]
    w, hyp, bad = window_posterior(rows, like, [np.array([0, 0, 0.1])], SCALE, h_mm=5.0)
    assert bad == 0
    assert abs(_mean_mm(w, hyp) - 10.0) < 1.0
    # The moved 60 mm hypothesis keeps only the floor's share: one frame can demote a
    # hypothesis a thousandfold, never to zero (that is what the floor is for).
    assert w[1] < 1e-2


def test_a_wrong_motion_cannot_produce_the_right_answer():
    rows = [_rows(0.0, 60.0), _rows(10.0, 11.0)]
    like = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]
    # -50 mm: the 60 mm hypothesis lands on 10 mm and is *confirmed* by frame 2 -- the
    # wrong story fits, which is exactly why the shuffled-action control exists.
    w, hyp, _ = window_posterior(rows, like, [np.array([0, 0, -0.5])], SCALE, h_mm=5.0)
    assert w[1] > 0.3, "under a wrong motion the wrong hypothesis survives"
    # +35 mm: nothing fits; both frames' evidence disagree and the posterior spreads.
    w, hyp, bad = window_posterior(rows, like, [np.array([0, 0, 0.35])], SCALE, h_mm=5.0)
    assert bad == 0 and 0.2 < w.max() < 0.6


def test_born_limits_hypotheses_not_evidence():
    rows = [_rows(0.0, 60.0), _rows(10.0, 11.0), _rows(20.0)]
    like = [np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([1.0])]
    du = [np.array([0, 0, 0.1])] * 2
    w, hyp, _ = window_posterior(rows, like, du, SCALE, h_mm=5.0, born=1)
    assert len(hyp) == 1 and abs(_mean_mm(w, hyp) - 20.0) < 1e-9
