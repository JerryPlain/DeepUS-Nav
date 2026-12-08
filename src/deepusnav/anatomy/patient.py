"""``PatientAsset`` — the unit that replaces "the one phantom".

Everything downstream (pose sampling, rendering, dataset generation, the atlas, the
environment) talks to this and nothing else, so adding a patient is adding a
directory and adding a *dataset* is pointing at a different root.  That is the whole
structural change behind the pivot: the old pipeline hard-coded a single
phantom-centred frame; here the frame travels with the patient.

On-disk layout, written once by :func:`deepusnav.anatomy.totalseg.prepare_case`::

    patients/<pid>/
        ct.npy          (ni, nj, nk) int16   resampled CT, Hounsfield units
        labels.npy      (ni, nj, nk) uint8   merged organ ids, 0 = background
        affine.npy      (4, 4) float64       voxel (i,j,k) -> world mm
        surface.npz                          SurfaceManifold (skin points + normals)
        manifest.json                        organ set, targets, canonical frame, QC

``.npy`` rather than NIfTI on purpose: training and dataset generation then need
neither nibabel nor SimpleITK, and load by mmap.  The medical-format readers are
only used once, during preparation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .frame import CanonicalFrame
from .heightmap import SurfaceHeightmap
from .organs import OrganSet, get_organ_set
from .surface import SurfaceManifold


@dataclass
class TargetInfo:
    """A findable organ: its label id and where it actually is (the free label)."""

    name: str
    label_id: int
    centroid_mm: np.ndarray  # (3,) in patient world mm
    volume_mm3: float

    def to_dict(self) -> dict:
        return {"name": self.name, "label_id": int(self.label_id),
                "centroid_mm": np.asarray(self.centroid_mm, dtype=float).tolist(),
                "volume_mm3": float(self.volume_mm3)}

    @classmethod
    def from_dict(cls, d: dict) -> TargetInfo:
        return cls(name=d["name"], label_id=int(d["label_id"]),
                   centroid_mm=np.asarray(d["centroid_mm"], dtype=float),
                   volume_mm3=float(d["volume_mm3"]))


@dataclass
class PatientAsset:
    pid: str
    root: Path
    affine: np.ndarray
    organ_set: OrganSet
    targets: dict[str, TargetInfo]
    frame: CanonicalFrame
    qc: dict

    # Heavy arrays are memory-mapped on demand — a full population stays openable.
    _ct: np.ndarray | None = None
    _labels: np.ndarray | None = None
    _surface: SurfaceManifold | None = None
    _heightmap: SurfaceHeightmap | None = None

    @property
    def ct(self) -> np.ndarray:
        if self._ct is None:
            self._ct = np.load(self.root / "ct.npy", mmap_mode="r")
        return self._ct

    @property
    def labels(self) -> np.ndarray:
        if self._labels is None:
            self._labels = np.load(self.root / "labels.npy", mmap_mode="r")
        return self._labels

    @property
    def surface(self) -> SurfaceManifold:
        if self._surface is None:
            self._surface = SurfaceManifold.load(self.root / "surface.npz")
        return self._surface

    @property
    def heightmap(self) -> SurfaceHeightmap:
        """SonoGym's skin height map — the surface the probe command lives on."""
        if self._heightmap is None:
            self._heightmap = SurfaceHeightmap.load(self.root / "heightmap.npz")
        return self._heightmap

    def volume(self):
        """CT as a :class:`~deepusnav.data.volume.Volume` (what the reslicer takes)."""
        from ..data.volume import Volume
        return Volume(data=np.asarray(self.ct), affine=self.affine)

    def label_volume(self):
        from ..data.volume import Volume
        return Volume(data=np.asarray(self.labels), affine=self.affine)

    def target(self, name: str) -> TargetInfo:
        try:
            return self.targets[name]
        except KeyError:
            raise KeyError(
                f"{self.pid} has no target {name!r}; have {sorted(self.targets)}"
            ) from None

    # ---------------------------------------------------------------- io ----
    def write_manifest(self) -> None:
        manifest = {
            "pid": self.pid,
            "organ_set": self.organ_set.name,
            "affine": np.asarray(self.affine, dtype=float).tolist(),
            "shape": list(np.load(self.root / "ct.npy", mmap_mode="r").shape),
            "targets": {k: v.to_dict() for k, v in self.targets.items()},
            "frame": self.frame.to_dict(),
            "qc": self.qc,
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    @classmethod
    def load(cls, root) -> PatientAsset:
        root = Path(root)
        m = json.loads((root / "manifest.json").read_text())
        return cls(
            pid=m["pid"],
            root=root,
            affine=np.asarray(m["affine"], dtype=float),
            organ_set=get_organ_set(m["organ_set"]),
            targets={k: TargetInfo.from_dict(v) for k, v in m["targets"].items()},
            frame=CanonicalFrame.from_dict(m["frame"]),
            qc=m.get("qc", {}),
        )


def centroid_mm(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Centre of mass of a binary mask, in world mm."""
    idx = np.array(np.nonzero(np.asarray(mask, dtype=bool))).T
    if len(idx) == 0:
        raise ValueError("empty mask has no centroid")
    c = idx.mean(axis=0)
    return np.asarray(affine)[:3, :3] @ c + np.asarray(affine)[:3, 3]


def load_population(root, pids: list[str] | None = None) -> list[PatientAsset]:
    """Load every prepared patient under ``root`` (or just ``pids``), sorted by id."""
    root = Path(root)
    dirs = sorted(p for p in root.iterdir() if (p / "manifest.json").exists())
    if pids is not None:
        keep = set(pids)
        dirs = [p for p in dirs if p.name in keep]
    return [PatientAsset.load(p) for p in dirs]
