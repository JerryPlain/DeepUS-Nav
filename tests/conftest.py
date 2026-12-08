"""Shared fixtures. A synthetic patient lets the whole pipeline be tested with no
downloads, no GPU and no medical-format readers."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.anatomy.frame import CanonicalFrame
from deepusnav.anatomy.heightmap import SurfaceHeightmap
from deepusnav.anatomy.organs import get_organ_set
from deepusnav.anatomy.patient import PatientAsset, TargetInfo, centroid_mm
from deepusnav.anatomy.surface import body_mask, surface_manifold
from deepusnav.envs import NavTask, USNavEnv
from deepusnav.probe.imaging import ImagingConfig
from deepusnav.us.reslice import ProbeGeometry


def make_synthetic_ct(shape=(64, 64, 48), spacing_mm=2.0, seed=0):
    """An ellipsoidal 'body' of soft tissue holding one bright 'organ' sphere.

    Returns (ct_hu, labels, affine). Air outside the body, so the body mask, the
    surface normals and the renderer all see the same boundary a real CT would.
    """
    rng = np.random.default_rng(seed)
    ni, nj, nk = shape
    i, j, k = np.meshgrid(np.arange(ni), np.arange(nj), np.arange(nk), indexing="ij")
    c = np.array(shape) / 2.0
    radii = np.array(shape) * np.array([0.42, 0.34, 0.40])

    body = (((i - c[0]) / radii[0]) ** 2 + ((j - c[1]) / radii[1]) ** 2
            + ((k - c[2]) / radii[2]) ** 2) <= 1.0

    organ_c = c + np.array([6.0, -4.0, 3.0])
    organ = ((i - organ_c[0]) ** 2 + (j - organ_c[1]) ** 2
             + (k - organ_c[2]) ** 2) <= 7.0 ** 2

    ct = np.full(shape, -1000.0, dtype=np.float32)          # air
    ct[body] = 40.0 + rng.normal(0, 12, size=int(body.sum()))  # soft tissue
    ct[organ & body] = 110.0                                 # a denser organ
    ct = ct.astype(np.int16)

    labels = np.zeros(shape, dtype=np.uint8)
    labels[organ & body] = 1  # id 1 == first target of the organ set

    affine = np.eye(4)
    affine[:3, :3] = np.eye(3) * spacing_mm
    affine[:3, 3] = -np.array(shape) * spacing_mm / 2.0
    return ct, labels, affine


@pytest.fixture
def spine_patient(tmp_path) -> PatientAsset:
    """The same synthetic body, but its organ relabelled as a lumbar vertebra.

    Anything that counts vertebra pixels needs a volume that contains a vertebra id.
    Reusing the abdomen fixture would test the counting against an id the label volume
    never holds, which passes for the wrong reason.
    """
    from deepusnav.sonogym.totalseg_labels import label_id as ts_label_id

    ct, labels, affine = make_synthetic_ct()
    l4 = ts_label_id("vertebrae_L4")
    labels = np.where(labels == 1, l4, 0).astype(np.uint8)
    mask = body_mask(ct)

    root = tmp_path / "s0002"
    root.mkdir()
    np.save(root / "ct.npy", ct)
    np.save(root / "labels.npy", labels)
    np.save(root / "affine.npy", affine)
    surface_manifold(mask, affine, n_points=600,
                     rng=np.random.default_rng(1)).save(root / "surface.npz")
    SurfaceHeightmap.from_label_map(
        np.where(ct > -500, 120, 0).astype(np.int16), affine).save(root / "heightmap.npz")

    m = labels == l4
    asset = PatientAsset(
        pid="s0002", root=root, affine=affine, organ_set=get_organ_set("spine"),
        targets={"vertebrae_L4": TargetInfo(name="vertebrae_L4", label_id=l4,
                                            centroid_mm=centroid_mm(m, affine),
                                            volume_mm3=float(m.sum()) * 8.0)},
        frame=CanonicalFrame.from_body_mask(mask, affine),
        qc={"synthetic": True},
    )
    asset.write_manifest()
    return asset


@pytest.fixture
def synthetic_patient(tmp_path) -> PatientAsset:
    ct, labels, affine = make_synthetic_ct()
    mask = body_mask(ct)
    surface = surface_manifold(mask, affine, n_points=600,
                               rng=np.random.default_rng(1))

    root = tmp_path / "s0001"
    root.mkdir()
    np.save(root / "ct.npy", ct)
    np.save(root / "labels.npy", labels)
    np.save(root / "affine.npy", affine)
    surface.save(root / "surface.npz")
    # The height map is the command space everything downstream samples in, so the
    # fixture must carry one or the tests exercise a path production never takes.
    heightmap = SurfaceHeightmap.from_label_map(
        np.where(ct > -500, 120, 0).astype(np.int16), affine)
    heightmap.save(root / "heightmap.npz")

    organ_set = get_organ_set("abdomen")
    name = organ_set.targets[0]
    m = labels == 1
    asset = PatientAsset(
        pid="s0001", root=root, affine=affine, organ_set=organ_set,
        targets={name: TargetInfo(name=name, label_id=1,
                                  centroid_mm=centroid_mm(m, affine),
                                  volume_mm3=float(m.sum()) * 8.0)},
        frame=CanonicalFrame.from_body_mask(mask, affine),
        qc={"synthetic": True},
    )
    asset.write_manifest()
    return asset


@pytest.fixture
def env(synthetic_patient):
    """A tiny env on the synthetic patient, with the command range scaled to its grid."""
    p = synthetic_patient
    ct = np.asarray(p.ct)
    labels = np.where(ct > -500, 120, 0).astype(np.int16)
    p._heightmap = SurfaceHeightmap.from_label_map(labels, p.affine)

    ni, nk = p.heightmap.shape
    bounds = np.array([[ni * 0.3, nk * 0.3, 1.0], [ni * 0.7, nk * 0.7, 3.0]])
    name = next(iter(p.targets))
    task = NavTask(target=name, bounds=bounds, init_bounds=bounds, max_steps=6)
    cfg = ImagingConfig(geometry=ProbeGeometry(30.0, 60.0, 60.0, 24, 24), randomize=False)
    return USNavEnv([p], task, imaging=cfg, seed=0)
