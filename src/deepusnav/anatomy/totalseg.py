"""TotalSegmentator case -> :class:`PatientAsset`.

Source layout (Zenodo 10047292, v2.0.1, CC-BY-4.0; SonoGym draws its anatomy from
the same dataset, which is what makes our patient population comparable to theirs)::

    Totalsegmentator_dataset_v201/
        meta.csv
        s0001/
            ct.nii.gz
            segmentations/liver.nii.gz, kidney_right.nii.gz, ... (117 files)

All 117 structures are read, not just the organ set's.  The set names what the probe
navigates *to*; the renderer needs to know what the beam passes *through*, and a
structure left unlabelled reads as air.  Preparation therefore costs 117 resamples per
case, which is why :func:`screen_case` rejects before any of it happens.

Two things the dataset does not give us, both handled here:

* **No skin or body class.**  The 117 stop at organs, bones, muscles and vessels; body
  and skin live in TotalSegmentator's separate ``body`` subtask.  We derive the body
  mask from the CT instead and paint it as ``body_trunc`` (120), which is the id
  SonoGym's fused label maps carry — so a prepared case is interchangeable with one of
  theirs as far as the renderer is concerned.
* **No probe surface parameterisation.**  SonoGym ships precomputed height maps for
  their twelve subjects; here it is computed from the label map by the same rule.

The filter is the part that bites.  These are clinical-routine scans: many are chest
or head studies with no abdomen at all, and abdominal ones frequently crop the
lateral body wall, leaving an *open* body surface that a surface-constrained probe
can start inside of.  :func:`screen_case` rejects both before any expensive work.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..sonogym.totalseg_labels import NAME_TO_ID
from .frame import CanonicalFrame
from .heightmap import BODY_TRUNC_LABEL, SurfaceHeightmap
from .organs import OrganSet, get_organ_set
from .patient import PatientAsset, TargetInfo, centroid_mm
from .surface import body_mask, fov_truncation, surface_manifold

DEFAULT_SPACING_MM = 1.5  # TotalSegmentator's own working resolution


def _load_nii(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(data, affine) from a NIfTI file. nibabel is imported here, not at module level."""
    import nibabel as nib

    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), np.asarray(img.affine, dtype=float)


def _resample(data: np.ndarray, affine: np.ndarray, spacing_mm: float,
              order: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample to isotropic ``spacing_mm``. order=1 for CT, order=0 for labels."""
    from scipy.ndimage import zoom

    src = np.linalg.norm(affine[:3, :3], axis=0)
    factor = src / spacing_mm
    if np.allclose(factor, 1.0, atol=1e-3):
        return data, affine

    out = zoom(data, factor, order=order, prefilter=order > 1)
    new_affine = affine.copy()
    # Columns carry direction * spacing; rescale each to the new spacing, keeping
    # the world position of voxel (0,0,0) fixed.
    for a in range(3):
        new_affine[:3, a] = affine[:3, a] / src[a] * spacing_mm
    return out, new_affine


def screen_case(case_dir: Path, organ_set: OrganSet, *,
                max_truncation: float = 0.02,
                min_target_volume_mm3: float = 2000.0) -> dict:
    """Cheap accept/reject before the expensive resample. Returns a QC dict.

    ``ok`` is False when the case has none of the targets, or when the body is
    clipped by the scan FOV (an open surface breaks the contact constraint).
    """
    seg = case_dir / "segmentations"
    qc: dict = {"pid": case_dir.name, "ok": False, "reason": None}

    present = [s for s in organ_set.targets if (seg / f"{s}.nii.gz").exists()]
    if not present:
        qc["reason"] = "no target structure files"
        return qc

    ct, affine = _load_nii(case_dir / "ct.nii.gz")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    vox_mm3 = float(np.prod(spacing))

    volumes = {}
    for s in present:
        m, _ = _load_nii(seg / f"{s}.nii.gz")
        volumes[s] = float(np.count_nonzero(m)) * vox_mm3
    usable = [s for s, v in volumes.items() if v >= min_target_volume_mm3]
    if not usable:
        qc["reason"] = "all targets below minimum volume (likely partially in FOV)"
        qc["target_volumes_mm3"] = volumes
        return qc

    mask = body_mask(ct)
    trunc = fov_truncation(mask)
    qc.update(targets_present=usable, target_volumes_mm3=volumes,
              fov_truncation=trunc, spacing_mm=spacing.tolist(),
              shape=list(ct.shape))
    if trunc > max_truncation:
        qc["reason"] = f"body truncated by FOV ({trunc:.3f} > {max_truncation})"
        return qc

    qc["ok"] = True
    return qc


def prepare_case(case_dir, out_dir, organ_set: OrganSet | str = "abdomen", *,
                 spacing_mm: float = DEFAULT_SPACING_MM,
                 surface_spacing_mm: float = 1.8,
                 reach_radius_mm: float = 12.0,
                 min_reachable: float = 0.9,
                 write_stl: bool = False,
                 seed: int = 0) -> PatientAsset | None:
    """Prepare one TotalSegmentator case. Returns None (and writes ``qc.json``) if rejected.

    ``reach_radius_mm`` / ``min_reachable`` drop targets the probe cannot be placed over:
    a vertebra is only a navigation goal if the skin above it survived the scan FOV.
    """
    case_dir, out_dir = Path(case_dir), Path(out_dir)
    organ_set = get_organ_set(organ_set) if isinstance(organ_set, str) else organ_set

    qc = screen_case(case_dir, organ_set)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not qc["ok"]:
        (out_dir / "qc.json").write_text(json.dumps(qc, indent=2))
        return None

    ct, affine = _load_nii(case_dir / "ct.nii.gz")
    ct, affine = _resample(ct.astype(np.float32), affine, spacing_mm, order=1)
    ct = np.clip(ct, -1024, 3071).astype(np.int16)

    # Merge into one uint8 volume carrying **raw TotalSegmentator ids**, because that is
    # what the acoustic table is keyed on (`deepusnav.probe.acoustics.class_lut`).
    #
    # Every structure, not just the organ set's. The set names what we navigate *to*; the
    # renderer needs to know what the beam passes *through*. Loading only the eleven spine
    # structures leaves the other 106 at 0, which the renderer reads as air -- the whole
    # abdomen would come out black and every organ boundary would be a tissue/air
    # interface. Later structures overwrite earlier ones on overlap; TotalSegmentator's
    # are near-disjoint, so fixing the order just makes it deterministic.
    seg = case_dir / "segmentations"
    labels = np.zeros(ct.shape, dtype=np.uint8)
    n_found = 0
    for s, lid in sorted(NAME_TO_ID.items(), key=lambda kv: kv[1]):
        f = seg / f"{s}.nii.gz"
        if not f.exists():
            continue
        m, m_affine = _load_nii(f)
        if not m.any():          # out-of-FOV structures ship as empty masks
            continue
        m, _ = _resample(m.astype(np.uint8), m_affine, spacing_mm, order=0)
        m = _fit_to(m, ct.shape)
        labels[m > 0] = lid
        n_found += 1
    qc["n_structures"] = n_found

    mask = body_mask(ct)
    # TotalSegmentator's 117 classes do not include skin or body -- that lives in a
    # separate `body` subtask we do not run. Without it, unsegmented flesh is 0 and the
    # renderer treats it as air, so a probe on the back would image a void. Painting the
    # body mask as SonoGym's `body_trunc` id gives the same soft-tissue background their
    # combined label maps carry, derived from the CT rather than from a second network.
    labels[(labels == 0) & mask] = BODY_TRUNC_LABEL
    surface = surface_manifold(mask, affine, target_spacing_mm=surface_spacing_mm,
                              rng=np.random.default_rng(seed))
    frame = CanonicalFrame.from_body_mask(mask, affine)

    # The probe's action space. SonoGym ships precomputed arrays for their twelve
    # subjects; for anyone else it is computed from the label map by the same rule, which
    # is what makes a newly prepared subject usable by the same environment.
    heightmap = SurfaceHeightmap.from_label_map(labels, affine)
    qc["heightmap_source"] = "computed"
    qc["heightmap_valid_fraction"] = heightmap.valid_fraction

    targets: dict[str, TargetInfo] = {}
    reach: dict[str, float] = {}
    vox_mm3 = float(spacing_mm ** 3)
    for s in organ_set.targets:
        lid = organ_set.label_id(s)
        m = labels == lid
        n = int(m.sum())
        if n * vox_mm3 < 2000.0:  # absent or clipped in this patient
            continue
        c = centroid_mm(m, affine)
        reach[s] = _reachable_fraction(heightmap, affine, c, reach_radius_mm)
        if reach[s] < min_reachable:
            continue
        targets[s] = TargetInfo(name=s, label_id=lid, centroid_mm=c,
                                volume_mm3=n * vox_mm3)
    qc["target_reachable_fraction"] = reach
    if not targets:
        qc.update(ok=False, reason="no target survived resampling"
                  if not reach else
                  f"no target has a reachable surface (best "
                  f"{max(reach.values()):.2f} < {min_reachable})")
        (out_dir / "qc.json").write_text(json.dumps(qc, indent=2))
        return None

    np.save(out_dir / "ct.npy", ct)
    np.save(out_dir / "labels.npy", labels)
    np.save(out_dir / "affine.npy", affine)
    surface.save(out_dir / "surface.npz")
    heightmap.save(out_dir / "heightmap.npz")
    if write_stl:  # only the one-off Genesis contact pass needs triangles
        from .surface import export_stl
        export_stl(mask, affine, out_dir / "body.stl")

    qc["n_surface_points"] = len(surface)
    asset = PatientAsset(pid=case_dir.name, root=out_dir, affine=affine,
                         organ_set=organ_set, targets=targets, frame=frame, qc=qc)
    asset.write_manifest()
    return asset


def _reachable_fraction(heightmap: SurfaceHeightmap, affine: np.ndarray,
                        centroid_mm_: np.ndarray, radius_mm: float) -> float:
    """Fraction of a disc of skin above a target that the probe can actually be put on.

    The goal command is the target's centroid projected onto the ``(i, k)`` grid, so this
    asks whether that neighbourhood of the height map is valid.  It is not a formality:
    on clinical-routine CT, 17 of 487 otherwise-good subjects have *no* valid column above
    L4 -- the anterior surface was cropped -- and the first one reached crashes any script
    that assumes a goal can be rendered.  Better to declare the target absent here than to
    discover it a thousand episodes into data generation.
    """
    inv = np.linalg.inv(affine)
    vox = inv[:3, :3] @ np.asarray(centroid_mm_, dtype=float) + inv[:3, 3]
    step_mm = float(np.linalg.norm(affine[:3, 0]))
    r = max(round(radius_mm / step_mm), 1)

    offs = np.arange(-r, r + 1)
    di, dk = np.meshgrid(offs, offs, indexing="ij")
    inside = (di ** 2 + dk ** 2) <= r ** 2
    ok = [bool(heightmap.is_valid(float(vox[0] + a), float(vox[2] + b)))
          for a, b in zip(di[inside], dk[inside])]
    return float(np.mean(ok))


def _fit_to(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Crop/pad an array to ``shape`` — guards against off-by-one resample rounding."""
    if arr.shape == tuple(shape):
        return arr
    out = np.zeros(shape, dtype=arr.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, shape))
    out[sl] = arr[sl]
    return out
