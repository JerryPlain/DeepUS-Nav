"""Import SonoGym's released anatomy assets as :class:`PatientAsset` objects.

``assets.tar.gz`` (720 MB, CC-BY-4.0) turned out to carry far more than meshes::

    assets/data/HumanModels/
        selected_dataset/<sid>/ct.nii.gz                    CT, int16, 1.5 mm isotropic
        selected_dataset_stl/<sid>/combined_label_map.nii.gz  TotalSegmentator ids, same grid
        selected_dataset_stl/<sid>/*.stl                    per-structure meshes
        selected_dataset_stl/<sid>/body_surface_normal_array.pt   precomputed skin normals
        selected_dataset_stl/<sid>/body_lowest_y_array.pt

**12 subjects** carry CT + label map (10 of them also the precomputed surface arrays) —
two more than the ten SonoGym describes. CT and label share an affine exactly, and both
are already resampled to 1.5 mm, so no resampling is needed and image/label alignment is
exact by construction.

Why this matters more than it sounds: these are the *same subjects the baselines were
built on*, the subject identity is known per directory, and reading them needs neither
IsaacSim nor the 23.6 GB TotalSegmentator archive. The cross-patient split SonoGym's
released expert dataset cannot support (it records no patient id) is available here for
free.

Labels are remapped from TotalSegmentator ids to the compact positional ids of the chosen
:class:`~deepusnav.anatomy.organs.OrganSet`, matching what
:mod:`deepusnav.anatomy.totalseg` produces, so both ingest paths yield interchangeable
assets.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..anatomy.frame import CanonicalFrame
from ..anatomy.heightmap import SurfaceHeightmap
from ..anatomy.organs import OrganSet, get_organ_set
from ..anatomy.patient import PatientAsset, TargetInfo, centroid_mm
from ..anatomy.surface import body_mask, fov_truncation, surface_manifold
from .totalseg_labels import NAME_TO_ID

HUMAN_MODELS = "assets/data/HumanModels"
CT_DIR = "selected_dataset"
LABEL_DIR = "selected_dataset_stl"
MIN_TARGET_VOLUME_MM3 = 500.0  # a vertebra is ~30-60 cm^3; this only rejects slivers


def asset_root(data_raw) -> Path:
    """Locate ``assets/data/HumanModels`` under a data directory."""
    p = Path(data_raw)
    for cand in (p, p / "sonogym_assets", p / "assets"):
        h = cand / HUMAN_MODELS if (cand / HUMAN_MODELS).exists() else cand
        if (h / CT_DIR).exists() and (h / LABEL_DIR).exists():
            return h
    raise FileNotFoundError(
        f"no SonoGym HumanModels under {p} — expected {p}/{HUMAN_MODELS}. "
        "Run `bash scripts/data/fetch_data.sh assets` and extract the tarball."
    )


def list_subjects(root) -> list[str]:
    """Subject ids that have both a CT and a label map, sorted."""
    root = asset_root(root)
    return sorted(
        d.name for d in (root / CT_DIR).iterdir()
        if (d / "ct.nii.gz").exists()
        and (root / LABEL_DIR / d.name / "combined_label_map.nii.gz").exists()
    )


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import nibabel as nib

    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), np.asarray(img.affine, dtype=float)


def _check_aligned(sid: str, ct_shape, ct_affine, lab_shape, lab_affine,
                   max_voxel_disp: float = 0.05) -> None:
    """Assert CT and label map describe the same physical grid.

    Compared as a *displacement*, not as matrix entries: several subjects' NIfTI headers
    differ in the 4th decimal (float32 round-tripping in the writer), which is a fraction
    of a micrometre and physically identical, while a genuine misalignment shows up as a
    fraction of a voxel or more. Testing the matrix directly would reject the former and
    could pass the latter for a fine grid.
    """
    if tuple(ct_shape) != tuple(lab_shape):
        raise ValueError(f"{sid}: CT {tuple(ct_shape)} and label {tuple(lab_shape)} differ in shape")

    corners = np.array([[i, j, k, 1.0]
                        for i in (0, ct_shape[0] - 1)
                        for j in (0, ct_shape[1] - 1)
                        for k in (0, ct_shape[2] - 1)])
    disp_mm = np.linalg.norm((corners @ ct_affine.T - corners @ lab_affine.T)[:, :3], axis=1).max()
    spacing = float(np.linalg.norm(ct_affine[:3, :3], axis=0).min())
    if disp_mm > max_voxel_disp * spacing:
        raise ValueError(
            f"{sid}: CT and label grids disagree by {disp_mm:.3f} mm "
            f"({disp_mm / spacing:.3f} voxel) — alignment cannot be trusted"
        )


def import_subject(root, sid: str, out_dir,
                   organ_set: OrganSet | str = "spine", *,
                   surface_spacing_mm: float = 1.8,
                   seed: int = 0) -> PatientAsset | None:
    """Convert one SonoGym subject into a :class:`PatientAsset`.

    Returns ``None`` (and writes ``qc.json``) when the subject carries none of the
    organ set's targets — e.g. a scan whose field of view stops above the lumbar spine.
    """
    root = asset_root(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    organ_set = get_organ_set(organ_set) if isinstance(organ_set, str) else organ_set

    ct, affine = _load(root / CT_DIR / sid / "ct.nii.gz")
    labels_ts, label_affine = _load(root / LABEL_DIR / sid / "combined_label_map.nii.gz")
    _check_aligned(sid, ct.shape, affine, labels_ts.shape, label_affine)
    labels_ts = np.rint(labels_ts).astype(np.int16)

    # Stored as raw TotalSegmentator ids (max 120, fits uint8). No renumbering: it
    # was lossy, and it is also what the acoustic table is keyed on.
    labels = labels_ts.astype(np.uint8)
    present = {name: int((labels_ts == NAME_TO_ID[name]).sum())
               for name in organ_set.all_structures if name in NAME_TO_ID}
    present = {k: v for k, v in present.items() if v > 0}

    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    vox_mm3 = float(np.prod(spacing))
    qc = {
        "sid": sid, "source": "sonogym_assets", "shape": list(ct.shape),
        "spacing_mm": spacing.tolist(),
        "structures_present": {k: v * vox_mm3 for k, v in present.items()},
    }

    targets: dict[str, TargetInfo] = {}
    for name in organ_set.targets:
        lid = organ_set.label_id(name)
        m = labels == lid
        n = int(m.sum())
        if n * vox_mm3 < MIN_TARGET_VOLUME_MM3:
            continue
        targets[name] = TargetInfo(name=name, label_id=lid,
                                   centroid_mm=centroid_mm(m, affine),
                                   volume_mm3=n * vox_mm3)
    if not targets:
        qc.update(ok=False, reason=f"no {organ_set.name} target present in this scan")
        (out_dir / "qc.json").write_text(json.dumps(qc, indent=2))
        return None

    mask = body_mask(ct)
    qc["fov_truncation"] = fov_truncation(mask)
    surface = surface_manifold(mask, affine, target_spacing_mm=surface_spacing_mm,
                               rng=np.random.default_rng(seed))
    qc["n_surface_points"] = len(surface)

    # SonoGym's own surface parameterisation. Prefer their arrays over recomputing:
    # using the same height map is what makes the action space identical rather than
    # merely similar, and it is what their baselines moved on.
    src = root / LABEL_DIR / sid
    if (src / "body_lowest_y_array.pt").exists():
        heightmap = SurfaceHeightmap.from_sonogym(src, affine)
        qc["heightmap_source"] = "sonogym"
    else:
        heightmap = SurfaceHeightmap.from_label_map(labels_ts, affine)
        qc["heightmap_source"] = "computed"
    qc["heightmap_valid_fraction"] = heightmap.valid_fraction
    qc["ok"] = True

    np.save(out_dir / "ct.npy", ct.astype(np.int16))
    np.save(out_dir / "labels.npy", labels)
    np.save(out_dir / "affine.npy", affine)
    surface.save(out_dir / "surface.npz")
    heightmap.save(out_dir / "heightmap.npz")

    asset = PatientAsset(pid=sid, root=out_dir, affine=affine, organ_set=organ_set,
                         targets=targets,
                         frame=CanonicalFrame.from_body_mask(mask, affine), qc=qc)
    asset.write_manifest()
    return asset


def import_all(root, out_dir, organ_set: OrganSet | str = "spine", *,
               subjects: list[str] | None = None,
               surface_spacing_mm: float = 1.8,
               progress: bool = True) -> dict[str, str]:
    """Import every subject. Returns ``{sid: "ok" | reason}``."""
    out_dir = Path(out_dir)
    sids = subjects or list_subjects(root)
    result: dict[str, str] = {}
    for k, sid in enumerate(sids):
        asset = import_subject(root, sid, out_dir / sid, organ_set,
                               surface_spacing_mm=surface_spacing_mm, seed=k)
        if asset is None:
            reason = json.loads((out_dir / sid / "qc.json").read_text())["reason"]
            result[sid] = reason
        else:
            result[sid] = "ok"
        if progress:
            print(f"  {sid}: {result[sid]}"
                  + (f"  targets={sorted(asset.targets)}" if asset else ""))
    return result
