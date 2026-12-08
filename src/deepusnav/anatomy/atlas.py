"""Build a population occupancy atlas in shared canonical coordinates.

Each patient first receives its own world-to-canonical transform from ``frame.py``. This
module resamples that patient's segmentation into a common grid and averages the aligned
grids over training patients. A channel therefore estimates
``P(anatomical label | canonical position)``.

The result is an occupancy atlas, not a mean CT or learned latent embedding. It provides
the anatomical address system used by later ultrasound retrieval and coordinate-prediction
experiments. Landmark spread, boundary mass, and neighbouring-label overlap measure how
well that address system is aligned.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .frame import CanonicalFrame, SpineCurveFrame, occupancy_grid
from .patient import PatientAsset

LUMBAR_NAMES = (
    "vertebrae_L1",
    "vertebrae_L2",
    "vertebrae_L3",
    "vertebrae_L4",
    "vertebrae_L5",
)


@dataclass(frozen=True)
class PopulationAtlas:
    """Aligned label occupancy and the per-patient geometry needed to audit it.

    ``occupancy[c, i, j, k]`` is the mean occupancy of label ``c`` at a canonical grid
    cell over ``patient_ids``. Stored transforms and landmarks make the alignment
    reproducible and allow errors to be converted back to patient millimetres.
    """

    occupancy: np.ndarray  # (C, H, W, D) float32
    label_names: tuple[str, ...]
    label_ids: np.ndarray  # (C,) int
    patient_ids: tuple[str, ...]
    frames: np.ndarray  # (N, 4, 4), affine base; curve frames add parameters below
    centroids_u: np.ndarray  # (N, C, 3)
    curve_coefficients: np.ndarray | None  # (N, degree + 1)
    curve_spine_domains: np.ndarray | None  # (N, 2)
    curve_fit_landmark_masks: np.ndarray | None  # (N, C)
    curve_landmark_ap_residuals_u: np.ndarray | None  # (N, C)
    curve_ap_reference: float | None


#: Frames are named for what they do. The version labels they replace said only which
#: came first, which is no help at a call site deciding whether a number is circular.
#: The old names are still accepted so that anything written against them keeps working.
LEGACY_FRAME_NAMES = {
    "body_v0": "body_box",
    "spine_v1": "spine_affine",
    "curve_v2": "spine_cpr",
    "curve_v2_odd_anchors": "spine_cpr_holdout",
}
FRAME_NAMES = ("body_box", "spine_affine", "spine_cpr", "spine_cpr_holdout")


def patient_frame(
    patient: PatientAsset,
    kind: str,
    *,
    margin: float = 0.1,
    curve_degree: int = 2,
) -> CanonicalFrame | SpineCurveFrame:
    """One patient's canonical frame, in one of four increasingly anatomical flavours.

    ``body_box``
        The body's own robust bounding box. Corrects size, nothing else.
    ``spine_affine``
        Replaces the cranio-caudal axis with the L5-to-L1 axis. Corrects torso length
        and where the lumbar spine sits inside it -- two errors that compound, and the
        pair that leaves this the worst-aligned direction under ``body_box``.
    ``spine_cpr``
        Adds a curved planar reformation: a polynomial through the lumbar centreline,
        subtracted from the anterior-posterior coordinate, which straightens lordosis.
        **Use this for modelling.**
    ``spine_cpr_holdout``
        The same reformation fitted to L1/L3/L5 only, leaving L2 and L4 blind.
        **Use this for reporting** any number about L4: under ``spine_cpr`` the L4
        centroid is one of the curve's own anchors, so a spread measured there is
        circular. Measured over 120 training patients, the two differ by 0.4 mm in L4's
        anterior-posterior spread (1.5 against 1.1), so the honest variant costs little.

    The reformation is not ours. Straightening the spine about a polynomial fitted to
    vertebral body centres, as a bijective change of coordinates, is the standard
    curved planar reformation of spine imaging:

        "Automated curved planar reformation of 3D spine images", Physics in Medicine
        & Biology 50(19):4527-4540, 2005.
        https://doi.org/10.1088/0031-9155/50/19/007

    That work's purpose is visualisation -- putting a curved spine into one flat view. Ours is
    to make an atlas index mean the same anatomy on every patient, which is why the
    transform is applied to coordinates rather than to voxels. Two simplifications are
    ours and are worth naming: the curve is fitted to segmentation centroids rather than
    optimised from image intensities, and it is quadratic over L1-L5 rather than a
    general spline over the whole spine.
    """
    kind = LEGACY_FRAME_NAMES.get(kind, kind)
    if kind == "body_box":
        return patient.frame
    if kind == "spine_affine":
        return CanonicalFrame.from_spine_landmarks(
            patient.frame,
            patient.target("vertebrae_L1").centroid_mm,
            patient.target("vertebrae_L5").centroid_mm,
            margin=margin,
        )
    if kind in {"spine_cpr", "spine_cpr_holdout"}:
        landmarks = np.stack(
            [patient.target(name).centroid_mm for name in LUMBAR_NAMES]
        )
        fit_mask = np.ones(len(LUMBAR_NAMES), dtype=bool)
        if kind == "spine_cpr_holdout":
            fit_mask[:] = False
            fit_mask[[0, 2, 4]] = True  # L1/L3/L5; L2 and L4 remain blind.
        return SpineCurveFrame.from_landmarks(
            patient.frame,
            landmarks,
            margin=margin,
            degree=curve_degree,
            fit_landmark_mask=fit_mask,
        )
    raise ValueError(f"unknown frame {kind!r}; use one of {FRAME_NAMES}")


def build_population_atlas(
    patients: Iterable[PatientAsset],
    *,
    frame_kind: str,
    label_names: tuple[str, ...] = LUMBAR_NAMES,
    grid: tuple[int, int, int] = (32, 32, 32),
    margin: float = 0.1,
    curve_degree: int = 2,
) -> PopulationAtlas:
    """Resample and average labels from an already-approved subject collection.

    Subject selection is intentionally outside this function: the CLI accepts only the
    training fold and records its digest, while this pure core stays usable in tests.
    Accumulation is streaming, so the population's per-patient grids are never retained.
    """
    population = list(patients)
    if not population:
        raise ValueError("cannot build an atlas from no patients")
    if len(grid) != 3 or any(int(n) < 2 for n in grid):
        raise ValueError(f"grid must contain three dimensions >= 2, got {grid}")

    grid = tuple(int(n) for n in grid)
    label_ids = np.array(
        [population[0].organ_set.label_id(name) for name in label_names], dtype=np.int16
    )
    total = np.zeros((len(label_names), *grid), dtype=np.float64)
    frames = np.empty((len(population), 4, 4), dtype=np.float64)
    centroids = np.empty((len(population), len(label_names), 3), dtype=np.float64)
    frame_kind = LEGACY_FRAME_NAMES.get(frame_kind, frame_kind)
    is_curve = frame_kind in {"spine_cpr", "spine_cpr_holdout"}
    curve_coefficients = (
        np.empty((len(population), curve_degree + 1), dtype=np.float64)
        if is_curve else None
    )
    curve_fit_masks = (
        np.empty((len(population), len(label_names)), dtype=bool) if is_curve else None
    )
    curve_domains = (
        np.empty((len(population), 2), dtype=np.float64) if is_curve else None
    )
    curve_residuals = (
        np.empty((len(population), len(label_names)), dtype=np.float64)
        if is_curve else None
    )

    for index, patient in enumerate(population):
        missing = [name for name in label_names if name not in patient.targets]
        if missing:
            raise ValueError(f"{patient.pid}: atlas targets missing: {missing}")
        ids = np.array([patient.organ_set.label_id(name) for name in label_names])
        if not np.array_equal(ids, label_ids):
            raise ValueError(f"{patient.pid}: label ids differ from the population")

        frame = patient_frame(
            patient, frame_kind, margin=margin, curve_degree=curve_degree
        )
        total += occupancy_grid(patient.labels, patient.affine, frame, label_ids, grid)
        landmarks = np.stack(
            [patient.target(name).centroid_mm for name in label_names]
        )
        centroids[index] = frame.to_canonical(landmarks)
        if isinstance(frame, SpineCurveFrame):
            frames[index] = frame.base.A
            assert curve_coefficients is not None
            assert curve_fit_masks is not None
            assert curve_domains is not None
            assert curve_residuals is not None
            curve_coefficients[index] = frame.ap_coefficients
            curve_domains[index] = frame.spine_domain
            curve_fit_masks[index] = frame.fit_landmark_mask
            curve_residuals[index] = frame.landmark_ap_residuals(landmarks)
        else:
            frames[index] = frame.A

    return PopulationAtlas(
        occupancy=(total / len(population)).astype(np.float32),
        label_names=tuple(label_names),
        label_ids=label_ids,
        patient_ids=tuple(patient.pid for patient in population),
        frames=frames,
        centroids_u=centroids,
        curve_coefficients=curve_coefficients,
        curve_spine_domains=curve_domains,
        curve_fit_landmark_masks=curve_fit_masks,
        curve_landmark_ap_residuals_u=curve_residuals,
        curve_ap_reference=0.5 if is_curve else None,
    )


def spatial_moments(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted canonical centroid and standard deviation of one 3-D atlas channel."""
    w = np.asarray(field, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"atlas channel must be 3-D, got {w.shape}")
    mass = float(w.sum())
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("atlas channel has no finite positive mass")

    axes = [(np.arange(n, dtype=float) + 0.5) / n for n in w.shape]
    mean = np.array([
        np.sum(w * axis.reshape((-1 if dim == 0 else 1,
                                 -1 if dim == 1 else 1,
                                 -1 if dim == 2 else 1))) / mass
        for dim, axis in enumerate(axes)
    ])
    variance = np.array([
        np.sum(w * ((axis - mean[dim]) ** 2).reshape((-1 if dim == 0 else 1,
                                                       -1 if dim == 1 else 1,
                                                       -1 if dim == 2 else 1))) / mass
        for dim, axis in enumerate(axes)
    ])
    return mean, np.sqrt(np.maximum(variance, 0.0))


def soft_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Soft intersection-over-union, using voxelwise min/max for probability fields."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"soft IoU shapes differ: {x.shape} vs {y.shape}")
    union = float(np.maximum(x, y).sum())
    return float(np.minimum(x, y).sum() / union) if union > 0.0 else 0.0


def atlas_metrics(atlas: PopulationAtlas) -> dict:
    """Measurements for uncertainty, neighbouring overlap and centroid alignment."""
    channels = {}
    for index, name in enumerate(atlas.label_names):
        centre, uncertainty = spatial_moments(atlas.occupancy[index])
        subject_centres = atlas.centroids_u[:, index]
        edge_mass = []
        for axis in range(3):
            low = np.take(atlas.occupancy[index], 0, axis=axis).sum()
            high = np.take(atlas.occupancy[index], -1, axis=axis).sum()
            edge_mass.append(float((low + high) / max(float(atlas.occupancy[index].sum()),
                                                       1e-12)))
        channels[name] = {
            "centroid_u": centre.tolist(),
            "uncertainty_u": uncertainty.tolist(),
            "subject_centroid_mean_u": subject_centres.mean(axis=0).tolist(),
            "subject_centroid_std_u": subject_centres.std(axis=0).tolist(),
            "mass": float(atlas.occupancy[index].sum()),
            "edge_mass_fraction_u": edge_mass,
            "spine_edge_mass_fraction": float(
                (atlas.occupancy[index, ..., 0].sum()
                 + atlas.occupancy[index, ..., -1].sum())
                / max(float(atlas.occupancy[index].sum()), 1e-12)
            ),
        }

    overlaps = {}
    for index in range(len(atlas.label_names) - 1):
        left, right = atlas.label_names[index:index + 2]
        overlaps[f"{left}__{right}"] = soft_iou(
            atlas.occupancy[index], atlas.occupancy[index + 1]
        )

    result = {"channels": channels, "adjacent_soft_iou": overlaps}
    if atlas.curve_landmark_ap_residuals_u is not None:
        residuals = atlas.curve_landmark_ap_residuals_u
        masks = atlas.curve_fit_landmark_masks
        assert masks is not None
        result["curve_diagnostics"] = {
            "degree": int(atlas.curve_coefficients.shape[1] - 1),
            "fit_landmark_names": [
                name for index, name in enumerate(atlas.label_names)
                if bool(np.all(masks[:, index]))
            ],
            "landmark_ap_residual_rms_u": {
                name: float(np.sqrt(np.mean(residuals[:, index] ** 2)))
                for index, name in enumerate(atlas.label_names)
            },
        }
    return result
