"""Task 2b-R1: a belief over anatomical position carried across frames by the probe's motion.

A single frame localises to ~29 mm on an unseen patient (R0), about one vertebra, and
its k neighbours agree with each other to 15 mm -- the single-frame posterior is narrow
and often wrong. Two frames a known motion apart are a different question: a wrong mode
for frame t-1 has to be *consistent with the executed action* to survive into frame t.
This module is that consistency check, and nothing else.

**The filter.** A hypothesis is a position `u` at the current time. Frame s's retrieval
gives a sensor model over position -- a kernel density on its k nearest bank rows,

    l_s(u) = Σ_j w_j exp( -‖ (u - u_j) ⊙ s ‖² / 2h² ) + ε,

with `s` the population millimetres per unit, `h` the bank's sampling width and `ε` a
floor so that no single frame can veto every hypothesis (*Probabilistic Robotics*,
2005, §6.3: the random-measurement term). The probe's executed
motion is deterministic odometry, so a hypothesis `u` at time t was at `u - c_s` at frame
s, `c_s` the displacement accumulated since, and its posterior over a window of K frames is

    w(u)  ∝  Π_s  l_s( u - c_s ).

Hypotheses are the top-k rows of every frame in the window, each moved to the current
time. This is Markov localisation ("Markov localization for mobile robots in dynamic
environments", JAIR 11:391-427, 1999) with a sample-based state as in Monte Carlo
localisation (1999): the map is the
population atlas, the odometry is the probe's surface command, the sensor model is
retrieval. Nothing in the update is ours; what is ours is the map and the sensor.

A first version matched *rows to rows* with a per-step Gaussian transition between
consecutive frames' neighbour sets. It cannot work at this bank density: the current
frame's 32 rows are ~15 mm apart, a step is ~5 mm, so the transition width has to exceed
the step and every control (zero motion, shuffled motion) passes as easily as the real
one. Evaluating the sensor model *at the moved hypothesis* has no such quantisation.

**Where Δu comes from, and why that is deployable.** The probe knows its own surface
commands `(x, z, α)` on the patient's skin, so the world displacement between two frames
is odometry, not perception. Canonical coordinates are an affine of world coordinates
(`CanonicalFrame`) plus a curved-planar term that changes a per-step displacement by ~4 %
(measured on s0011), so `Δu ≈ A Δworld` with `A` the *population mean* linear map --
no landmark of the new patient enters. The new patient's own `A` is kept as a ceiling row.

**What it does not do.** Angle is not a state (the atlas cost is α-blind, see
`atlas_note.md` §8.5); α enters only through what the frame looks like. The particle set
is the top-k of each frame rather than a fixed population resampled over time, so a
window of K frames is K retrievals and K-1 transitions and nothing accumulates beyond it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..anatomy.atlas import patient_frame
from ..anatomy.patient import load_population


def sensor_density(points_u: np.ndarray, rows_u: np.ndarray, weights: np.ndarray,
                   scale_mm: np.ndarray, h_mm: float) -> np.ndarray:
    """``l(u)`` for each of ``points_u`` (P, 3) from one frame's rows (k, 3) and weights (k,).

    Without the floor; `window_posterior` adds it relative to the frame's own maximum so
    that its size does not depend on how many rows the frame has or how peaked they are.
    """
    d2 = (((np.asarray(points_u, dtype=float)[:, None, :]
            - np.asarray(rows_u, dtype=float)[None, :, :]) * np.asarray(scale_mm)) ** 2).sum(2)
    return (np.asarray(weights, dtype=float)[None, :] * np.exp(-d2 / (2.0 * h_mm ** 2))).sum(1)


def window_posterior(rows_u: list[np.ndarray], likelihoods: list[np.ndarray],
                     motions: list[np.ndarray], scale_mm: np.ndarray, h_mm: float, *,
                     floor: float = 1e-3, born: int | None = None
                     ) -> tuple[np.ndarray, np.ndarray, int]:
    """The belief at the last of ``K`` frames.

    ``rows_u[s]`` are frame s's candidate coordinates (k, 3), ``likelihoods[s]`` their
    weights, ``motions[s]`` the displacement executed between frame s and s+1 (K-1 of
    them). Returns ``(weights, positions, uninformative)``: the posterior over the
    hypotheses, the hypotheses' positions *at the last frame*, and how many frames gave
    every hypothesis only the floor -- a frame whose rows lie nowhere near anything the
    motion predicts, which is counted rather than hidden. ``born`` limits which frames
    contribute hypotheses (the last ``born`` of them); every frame contributes evidence.
    """
    K = len(rows_u)
    if len(motions) != K - 1:
        raise ValueError(f"{K} frames need {K - 1} motions, got {len(motions)}")
    # c[s]: displacement from frame s to the last frame.
    c = np.zeros((K, 3))
    for s in range(K - 2, -1, -1):
        c[s] = c[s + 1] + np.asarray(motions[s], dtype=float)
    first = 0 if born is None else max(0, K - born)
    hyp = np.concatenate([np.asarray(rows_u[s], dtype=float) + c[s] for s in range(first, K)])
    logw = np.zeros(len(hyp))
    uninformative = 0
    for s in range(K):
        l = sensor_density(hyp - c[s], rows_u[s], likelihoods[s], scale_mm, h_mm)
        eps = floor * max(float(np.asarray(likelihoods[s]).max()), 1e-300)
        if l.max() <= eps:
            uninformative += 1
        logw += np.log(l + eps)
    logw -= logw.max()
    w = np.exp(logw)
    return w / w.sum(), hyp, uninformative


def population_linear_map(patients_root, pids, frame_kind: str,
                          cache: Path | None = None) -> np.ndarray:
    """The mean over ``pids`` of the canonical frame's linear part, ``(3, 3)``.

    ``u = A @ world_mm + b`` up to the reformation term, so ``Δu = A @ Δworld``. Averaged
    over training patients because a new patient's own frame is built from its landmarks
    and is not available; the spread of ``A`` across patients is what the σ of the
    transition has to absorb. Cached because it walks every manifest.
    """
    pids = list(pids)
    if not pids:
        raise ValueError("population_linear_map needs the training subjects; an empty list "
                         "would average nothing and overwrite the cache with NaN")
    if cache is not None and Path(cache).exists():
        blob = json.loads(Path(cache).read_text())
        if blob["frame"] == frame_kind and blob["n"] == len(pids):
            return np.asarray(blob["A"], dtype=float)
    mats = []
    for patient in load_population(str(patients_root), list(pids)):
        frame = patient_frame(patient, frame_kind)
        base = getattr(frame, "base", frame)
        mats.append(np.asarray(base.A, dtype=float)[:3, :3])
    A = np.mean(mats, axis=0)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(
            {"frame": frame_kind, "n": len(pids), "A": A.tolist(),
             "A_std": np.std(mats, axis=0).tolist()}, indent=2) + "\n")
    return A
