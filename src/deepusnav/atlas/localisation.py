"""Task 2b-R0: does a single frame say *where on an unseen patient* it was taken?

Everything the atlas route does downstream -- ranking actions by their distance to L4,
propagating a belief over the probe's position, stopping -- assumes an answer to this
question, and the M3 diagnosis (`atlas_note.md` §8.4) showed what happens when it is
skipped: a head that ranks eight actions from one anchor at 0.76 AUC and localises that
anchor to 28.8 mm, because the anchor's error is common to all eight candidates and
cancels inside the fan. Ranking cannot measure localisation. This module does, on its own,
before any fan is involved.

**The question is asked of a read-out, never of a representation.** Five regression heads
on the frozen latent land at 32-53 mm (`results/atlas/position_sweep_full.json`), and the
one read-out that does not regress -- nearest neighbours in a learned metric space -- is
the one that can still tell "the representation carries no cross-patient position" apart
from "a coordinate is the wrong thing to read out of it". So the same statistics are
computed for every read-out on identical queries against identical bank rows, and the
paired difference between them is what the gate reads.

**Provenance of the measurements.**

*Localisation error in the query patient's own millimetres* (`canonical_error_mm`): the
canonical estimate is mapped back through the query patient's frame, so 30 mm means
30 mm of that patient's anatomy and can be read against the ~34 mm between adjacent
lumbar levels.

*Recall at a distance threshold* -- the fraction of queries localised within r mm -- is
the place-recognition convention: "NetVLAD: CNN architecture for weakly supervised
place recognition", CVPR 2016 (recall@N within 25 m), and "Benchmarking 6DOF Outdoor
Visual Localization in Changing Conditions", CVPR 2018 (the share of queries under
(0.25 m, 2°) / (0.5 m, 5°) / (5 m, 10°)).
Ours are 10 / 20 / 30 mm: the fine and coarse success tiers the closed loop is scored at,
and the adjacent-vertebra scale.

*Level accuracy* is the five-way vertebra decision (L1..L5) taken by nearest lumbar
centroid along the canonical spine axis, in the query patient's own geometry. It is the
coarse question AdLocUI asks of a fetal brain slice -- "Adaptive 3D Localization of 2D
Freehand Ultrasound Brain Images", MICCAI 2022, arXiv:2209.05477 -- and the one a planner needs answered before a
millimetre matters.

*Neighbour diagnostics* -- how many bank patients a query's k neighbours came from, and how
far apart they sit -- exist because a metric that pulls every neighbour from one training
patient can post a good median while having learned "which patient looks like this",
which is not localisation. The nearest-neighbour rule ("Nearest neighbor pattern
classification", IEEE Trans. Information Theory 13(1):21-27, 1967) is standard; the
diagnostic is ours.

*Patient-level bootstrap*: the cluster bootstrap ("Bootstrapping clustered data", JRSS-B
69(3):369-390, 2007) -- the same resampling unit `ranking.summarise` uses, because two
thousand frames of one patient are two thousand looks at one anatomy.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..anatomy.atlas import LUMBAR_NAMES, patient_frame

#: Row 2 of every canonical frame is the L5 -> L1 axis (`CanonicalFrame.from_spine_landmarks`
#: puts L5 at ``margin`` and L1 at ``1 - margin``); the curved reformation only moves row 1.
SPINE_AXIS = 2

#: The thresholds recall is reported at, in millimetres: the closed loop's fine and coarse
#: success tiers (`protocol.py`: FINE_MM / COARSE_MM) and the adjacent-vertebra scale.
RECALL_MM = (10.0, 20.0, 30.0)


# ------------------------------------------------------------------- levels ----

def lumbar_centroids_u(patient, frame_kind: str) -> np.ndarray:
    """``(5, 3)`` canonical coordinates of the patient's own L1..L5 centroids."""
    frame = patient_frame(patient, frame_kind)
    mm = np.stack([patient.target(name).centroid_mm for name in LUMBAR_NAMES])
    return np.asarray(frame.to_canonical(mm), dtype=float)


def lumbar_level(u: np.ndarray, centroids_u: np.ndarray) -> np.ndarray:
    """Which vertebra a canonical coordinate sits at: 0 for L1 .. 4 for L5.

    Nearest centroid **along the spine axis only.** The probe origin is on the skin and
    every vertebral centroid is deep to it by roughly the same amount, so a full 3-D
    nearest-centroid rule would be deciding on the same depth offset for every level and
    letting lateral position break the tie; along the spine is the one axis on which the
    levels actually differ. Frames beyond L1 or L5 are assigned to the end vertebra --
    there is no sixth class for "off the lumbar spine", because the bank has no such
    frames to retrieve.
    """
    u = np.asarray(u, dtype=float).reshape(-1, 3)
    c = np.asarray(centroids_u, dtype=float).reshape(-1, 3)
    return np.abs(u[:, None, SPINE_AXIS] - c[None, :, SPINE_AXIS]).argmin(axis=1)


# ---------------------------------------------------------------- statistics ----

def recall_at(err_mm: np.ndarray, radii=RECALL_MM) -> dict[str, float]:
    e = np.asarray(err_mm, dtype=float)
    return {f"recall@{int(r)}mm": float((e <= r).mean()) if len(e) else float("nan")
            for r in radii}


def _point(err: np.ndarray, level_true, level_hat) -> dict[str, float]:
    out = {"median_mm": float(np.median(err)), "mean_mm": float(err.mean()),
           "p90_mm": float(np.percentile(err, 90)), **recall_at(err)}
    if level_true is not None:
        out["level_acc"] = float((level_true == level_hat).mean())
        out["level_within_1"] = float((np.abs(level_true - level_hat) <= 1).mean())
    return out


def patient_bootstrap(owner: np.ndarray, statistic: Callable[[np.ndarray], dict],
                      *, n_boot: int = 1000, seed: int = 0) -> dict:
    """Point estimates plus a patient-level percentile interval for each.

    ``statistic`` receives an index array into the frames and returns a dict of floats.
    Patients are resampled with replacement and their frames concatenated, exactly as
    `ranking.summarise` does: the claim is cross-patient, so the resampling unit is a
    patient, and an interval over frames would describe how well the number is pinned
    down *within* the patients seen rather than how it moves on the next one.
    """
    owner = np.asarray(owner)
    patients = np.unique(owner)
    where = {p: np.flatnonzero(owner == p) for p in patients}
    point = statistic(np.arange(len(owner)))
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot) for k in point}
    for b in range(n_boot):
        take = np.concatenate([where[p] for p in
                               patients[rng.integers(0, len(patients), len(patients))]])
        for k, v in statistic(take).items():
            draws[k][b] = v
    ci = {f"{k}_ci": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
          for k, v in draws.items()}
    return {"frames": int(len(owner)), "patients": int(len(patients)), **point, **ci}


def summarise(err_mm: np.ndarray, owner: np.ndarray, *, level_true=None, level_hat=None,
              n_boot: int = 1000, seed: int = 0) -> dict:
    """One read-out's localisation: error percentiles, recall@r, level accuracy, CIs."""
    err = np.asarray(err_mm, dtype=float)
    lt = None if level_true is None else np.asarray(level_true)
    lh = None if level_hat is None else np.asarray(level_hat)

    def stat(take):
        return _point(err[take], None if lt is None else lt[take],
                      None if lh is None else lh[take])

    out = patient_bootstrap(owner, stat, n_boot=n_boot, seed=seed)
    owner = np.asarray(owner)
    out["by_patient_median_mm"] = {str(p): float(np.median(err[owner == p]))
                                   for p in np.unique(owner)}
    if lt is not None:
        # Rows are the true level, columns the assigned one, so an off-diagonal band says
        # "confused with the neighbour" and a scattered matrix says "not localised".
        m = np.zeros((len(LUMBAR_NAMES), len(LUMBAR_NAMES)), dtype=int)
        np.add.at(m, (lt, lh), 1)
        out["level_confusion"] = m.tolist()
    return out


def paired_difference(err_a: np.ndarray, err_b: np.ndarray, owner: np.ndarray, *,
                      n_boot: int = 1000, seed: int = 0) -> dict:
    """``a - b`` on the same frames: mean over patients of the per-patient median difference.

    Paired because the two read-outs saw identical queries against identical bank rows,
    so the frame-to-frame variation they share -- which frames are hard -- is removed
    rather than left to widen two separate intervals. Per-patient median first, then the
    mean over patients, so a patient with more frames does not weigh more; the interval
    resamples patients. Negative means ``a`` localises better.
    """
    a, b, owner = (np.asarray(x) for x in (err_a, err_b, owner))
    patients = np.unique(owner)
    per_patient = np.array([np.median(a[owner == p]) - np.median(b[owner == p])
                            for p in patients])
    rng = np.random.default_rng(seed)
    draws = np.array([per_patient[rng.integers(0, len(patients), len(patients))].mean()
                      for _ in range(n_boot)])
    lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    return {"mean_of_patient_median_diff_mm": float(per_patient.mean()),
            "ci": [lo, hi], "patients": int(len(patients)),
            "patients_improved": int((per_patient < 0).sum()),
            "significant": bool(hi < 0 or lo > 0)}


# ------------------------------------------------------------- neighbours ----

def posterior_entropy(weights: np.ndarray) -> np.ndarray:
    """Shannon entropy in bits of each row of ``weights`` (Q, k); ``log2 k`` is uniform."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(w > 0, w * np.log2(w), 0.0).sum(axis=1)


def neighbour_diagnostics(index: np.ndarray, bank_owner: np.ndarray, bank_u: np.ndarray,
                          scale_mm: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """What a query's k neighbours look like as a *set*, before they are averaged.

    ``distinct_patients``: how many bank patients the k rows came from; ``single_patient``
    the share of queries whose neighbours all came from one; ``max_patient_share``: the
    weight (or, without ``weights``, the count) of the single most-represented patient --
    a posterior that puts most of its mass on one training patient has recognised a
    person, not a place. ``spread_mm``: the RMS distance of the neighbours from their own
    mean, in population millimetres -- the spatial agreement of the evidence, which is the
    width a single-frame belief would have if it were built from these rows. A small
    spread with a large error is a confident wrong answer; a large spread is ambiguity a
    second frame could resolve. ``entropy_bits`` says the same of the weights themselves.
    """
    index = np.asarray(index)
    q, k = index.shape
    owners = np.asarray(bank_owner)[index]                            # (Q, k)
    w = (np.full((q, k), 1.0 / k) if weights is None
         else np.asarray(weights, dtype=float) / np.asarray(weights, dtype=float).sum(1, keepdims=True))
    distinct = np.array([len(np.unique(row)) for row in owners])
    share = np.array([max(w[i][owners[i] == o].sum() for o in np.unique(owners[i]))
                      for i in range(q)])
    pts = np.asarray(bank_u, dtype=float)[index] * np.asarray(scale_mm, dtype=float)
    spread = np.sqrt(((pts - pts.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1))
    out = {"k": int(k),
           "distinct_patients_mean": float(distinct.mean()),
           "distinct_patients_median": float(np.median(distinct)),
           "single_patient_fraction": float((distinct == 1).mean()),
           "max_patient_share_mean": float(share.mean()),
           "max_patient_share_median": float(np.median(share)),
           "spread_mm_median": float(np.median(spread)),
           "spread_mm_mean": float(spread.mean()),
           "spread_mm_p90": float(np.percentile(spread, 90))}
    if weights is not None:
        h = posterior_entropy(w)
        out.update({"entropy_bits_mean": float(h.mean()),
                    "entropy_bits_median": float(np.median(h)),
                    "entropy_bits_uniform": float(np.log2(k))})
    return out
