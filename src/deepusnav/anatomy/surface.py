"""Body surface as a point cloud with outward normals — scipy only, no meshing.

The probe is surface-constrained: it may slide over the skin and spin about the
local normal, but it cannot leave the body.  That constraint set is exactly a
*surface manifold*, and this module builds it from the CT itself.

Why not marching cubes?  A triangle mesh is what a physics engine wants, and we do
export one for Genesis (:func:`export_stl`, optional, needs scikit-image).  But the
environment never needs triangles — it needs, at each of a few thousand sample
points, a position, an outward normal, and (later) a feasibility flag.  A point
cloud carries all three and costs nothing but ``scipy.ndimage``.

Normals come from the Euclidean distance transform of the filled body mask: inside
the body the EDT grows away from the skin, so its (smoothed) gradient points inward
and the outward normal is its negation.  This is far more robust than mesh normals
on a non-watertight surface — the exact failure that made the phantom's supplied
STL unusable (see ``legacy/``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AIR_HU = -500.0  # skin/air boundary; the cleanest threshold there is on CT


def body_mask(ct: np.ndarray, threshold_hu: float = AIR_HU,
              closing_iters: int = 3, opening_iters: int = 1) -> np.ndarray:
    """Filled body mask from a CT volume: threshold, open, keep the largest blob, fill.

    The CT table and any padding show up as separate components, so keeping only the
    largest connected component is what removes them.  Filling closes the lungs and
    bowel gas, which are air but are *inside* the body — without the fill they would
    be punched out and the "surface" would run through the chest.

    The opening is what removes sheets and blankets.  These are clinical scans: a gown or
    a positioning sheet draped over the patient reads as a one-voxel film at about
    -400 HU, well above the air threshold, and it is *connected* to the body where it
    touches — so the largest-component step keeps it.  Nothing downstream can recover
    from that, because the surface finder takes the first body voxel down each column and
    the film is the first thing it meets: on s0006 the entire back over L2 and L3 was a
    sheet floating 40 voxels above the skin.  One erosion destroys anything thinner than
    a voxel-and-a-half; the matching dilation puts the body back.
    """
    from scipy import ndimage

    mask = np.asarray(ct) > threshold_hu
    if not mask.any():
        raise ValueError("body mask is empty — is this really a CT in Hounsfield units?")

    if opening_iters:
        # Same edge padding as the closing below, and for the same reason: a bare erosion
        # eats the faces of the volume and destroys the evidence of FOV truncation.
        pad = opening_iters + 1
        padded = np.pad(mask, pad, mode="edge")
        padded = ndimage.binary_opening(padded, iterations=opening_iters)
        mask = padded[pad:-pad, pad:-pad, pad:-pad]
        if not mask.any():
            raise ValueError("body mask is empty after opening — is this a CT at all?")

    labels, n = ndimage.label(mask)
    if n > 1:  # drop the table, the arms-off-FOV fragments, the padding
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        mask = labels == counts.argmax()

    # Pad with an edge replica before closing. Without it the erosion half of the
    # closing eats `closing_iters` voxels off every face, which silently *removes*
    # the evidence of a body clipped by the scan FOV — the one thing
    # `fov_truncation` exists to detect.
    pad = closing_iters + 1
    padded = np.pad(mask, pad, mode="edge")
    padded = ndimage.binary_closing(padded, iterations=closing_iters)
    mask = padded[pad:-pad, pad:-pad, pad:-pad]

    # Fill per axial slice as well as in 3D: 3D filling alone leaks out through the
    # open top/bottom of the scan FOV.
    mask = ndimage.binary_fill_holes(mask)
    for k in range(mask.shape[2]):
        mask[:, :, k] = ndimage.binary_fill_holes(mask[:, :, k])
    return mask


def fov_truncation(mask: np.ndarray) -> float:
    """Fraction of the mask's voxels sitting on a volume face.

    Clinical abdominal CT often crops the lateral body wall.  A truncated body gives
    an open surface, and a probe placed there images from inside the patient.  This
    is the number the patient filter thresholds on.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 1.0
    faces = (mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum()
             + mask[:, :, 0].sum() + mask[:, :, -1].sum())
    return float(faces) / float(mask.sum())


@dataclass
class SurfaceManifold:
    """Sampled skin points with outward normals, in patient world mm.

    ``feasible`` is a per-point flag reserved for the Genesis contact pass: it stays
    all-True until that pass runs, at which point unreachable points are cleared.
    Because contact for a rigid reslice depends only on (patient, point, orientation)
    and never on history, it is a pure function and can be tabulated once — which is
    why the environment can query it instead of stepping a physics engine.
    """

    points: np.ndarray  # (N, 3) mm, on the skin
    normals: np.ndarray  # (N, 3) unit, pointing OUT of the body
    feasible: np.ndarray  # (N,) bool

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float).reshape(-1, 3)
        self.normals = np.asarray(self.normals, dtype=float).reshape(-1, 3)
        self.feasible = np.asarray(self.feasible, dtype=bool).reshape(-1)
        if not (len(self.points) == len(self.normals) == len(self.feasible)):
            raise ValueError("points / normals / feasible must have equal length")

    def __len__(self) -> int:
        return len(self.points)

    def neighbours(self, index: int, radius_mm: float) -> np.ndarray:
        """Indices of feasible points within ``radius_mm`` of point ``index``."""
        d = np.linalg.norm(self.points - self.points[index], axis=1)
        return np.flatnonzero((d <= radius_mm) & self.feasible & (d > 0))

    def spacing_mm(self, n_sample: int = 500, seed: int = 0) -> float:
        """Median nearest-neighbour distance — the manifold's effective resolution."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self), min(n_sample, len(self)), replace=False)
        d = np.linalg.norm(self.points[idx, None, :] - self.points[None, :, :], axis=-1)
        d[np.arange(len(idx)), idx] = np.inf
        return float(np.median(d.min(axis=1)))

    def noop_rate(self, action_mm: float, n_sample: int = 300, seed: int = 0) -> float:
        """Fraction of ``action_mm`` steps that land back on the point they started from.

        Actions are applied by snapping to the nearest surface point, so a step shorter
        than the local sampling spacing is silently a **no-op**: the transition
        ``(o, a, o')`` comes out with ``o' == o``. A world model trained on those learns
        the identity map, and the failure is invisible — nothing raises, the loss just
        goes to zero. Measured directly rather than inferred from a spacing ratio,
        because what matters is the outcome, not the proxy.
        """
        rng = np.random.default_rng(seed)
        feasible = np.flatnonzero(self.feasible)
        idx = rng.choice(feasible, min(n_sample, len(feasible)), replace=False)
        noop = 0
        for i in idx:
            p, n = self.points[i], self.normals[i]
            ref = np.eye(3)[np.argmin(np.abs(n))]
            t1 = np.cross(n, ref)
            t1 /= max(np.linalg.norm(t1), 1e-12)
            d = np.linalg.norm(self.points - (p + action_mm * t1), axis=1)
            d = np.where(self.feasible, d, np.inf)
            noop += int(np.argmin(d) == i)
        return noop / len(idx)

    def check_resolves(self, min_action_mm: float, max_noop: float = 0.10,
                       seed: int = 0) -> None:
        """Raise if too many ``min_action_mm`` steps are silent no-ops."""
        rate = self.noop_rate(min_action_mm, seed=seed)
        if rate > max_noop:
            need = int(len(self) * ((rate / max_noop) ** 1.5))
            raise ValueError(
                f"{rate:.0%} of {min_action_mm:.1f} mm actions are no-ops "
                f"(spacing {self.spacing_mm(seed=seed):.1f} mm, limit {max_noop:.0%}). "
                f"Re-sample the manifold with roughly {need} points."
            )

    def save(self, path) -> None:
        np.savez_compressed(path, points=self.points, normals=self.normals,
                            feasible=self.feasible)

    @classmethod
    def load(cls, path) -> SurfaceManifold:
        z = np.load(path)
        return cls(points=z["points"], normals=z["normals"], feasible=z["feasible"])


def surface_manifold(mask: np.ndarray, affine: np.ndarray, *,
                     target_spacing_mm: float = 1.8, n_points: int | None = None,
                     smooth_sigma_vox: float = 2.0,
                     rng: np.random.Generator | None = None) -> SurfaceManifold:
    """Sample skin points with outward normals from a filled body mask.

    Density is set by ``target_spacing_mm``, not by a point count, because the count
    needed for a given spacing scales with the patient's surface area — a fixed count
    silently under-samples a large subject. The spacing has to stay well below the
    smallest probe action, or that action snaps back to the point it started from and
    the transition becomes a no-op (see :meth:`SurfaceManifold.noop_rate`).

    Pass ``n_points`` to override with a fixed budget. Either way the sampling cannot
    exceed one point per boundary voxel, so a target finer than the voxel grid just
    keeps every boundary voxel.

    ``affine`` maps voxel (i, j, k) to world mm, matching
    :class:`~deepusnav.data.volume.Volume`.
    """
    from scipy import ndimage

    rng = rng or np.random.default_rng(0)
    mask = np.asarray(mask, dtype=bool)

    # Boundary = voxels in the mask that erosion removes.
    boundary = mask & ~ndimage.binary_erosion(mask)
    idx = np.array(np.nonzero(boundary)).T  # (M, 3) voxel indices
    if len(idx) == 0:
        raise ValueError("body mask has no boundary voxels")

    if n_points is None:
        # Each boundary voxel covers about spacing^2 of surface; to place points
        # target_spacing apart we keep area / target_spacing^2 of them.
        vox = float(np.min(_spacing(affine)))
        n_points = int(len(idx) * min(1.0, (vox / target_spacing_mm) ** 2))
    if 0 < n_points < len(idx):
        idx = idx[rng.choice(len(idx), n_points, replace=False)]

    # Outward normal = -grad(EDT).  Inside the body the EDT increases away from the
    # skin, so its gradient points inward; smoothing first keeps it stable on the
    # staircased voxel boundary.
    edt = ndimage.distance_transform_edt(mask, sampling=_spacing(affine))
    edt = ndimage.gaussian_filter(edt, smooth_sigma_vox)
    grad = np.stack(np.gradient(edt), axis=-1)  # (ni, nj, nk, 3) in voxel axes

    g = grad[idx[:, 0], idx[:, 1], idx[:, 2]]  # (M, 3)
    # Gradient components are per voxel index; rotate into world with the affine's
    # linear part, then normalise.
    n_world = -(np.asarray(affine)[:3, :3] @ g.T).T
    norm = np.linalg.norm(n_world, axis=1, keepdims=True)
    ok = norm[:, 0] > 1e-9
    idx, n_world, norm = idx[ok], n_world[ok], norm[ok]
    normals = n_world / norm

    pts = (np.asarray(affine)[:3, :3] @ idx.T).T + np.asarray(affine)[:3, 3]
    return SurfaceManifold(points=pts, normals=normals,
                           feasible=np.ones(len(pts), dtype=bool))


def _spacing(affine: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(affine, dtype=float)[:3, :3], axis=0)


def export_stl(mask: np.ndarray, affine: np.ndarray, path, step: int = 2) -> None:
    """Write the body surface as an STL for Genesis (needs scikit-image + numpy-stl).

    Optional: only the one-off contact pass consumes triangles.  Everything on the
    training path uses :class:`SurfaceManifold` instead.
    """
    from skimage import measure

    verts, faces, _, _ = measure.marching_cubes(np.asarray(mask, dtype=np.uint8),
                                                level=0.5, step_size=step)
    verts = (np.asarray(affine)[:3, :3] @ verts.T).T + np.asarray(affine)[:3, 3]
    _write_binary_stl(verts, faces, path)


def _write_binary_stl(verts: np.ndarray, faces: np.ndarray, path) -> None:
    import struct

    tri = verts[faces]  # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as fh:
        fh.write(b"deepusnav body surface".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(faces)))
        for k in range(len(faces)):
            fh.write(np.concatenate([n[k], tri[k].ravel()]).astype("<f4").tobytes())
            fh.write(b"\0\0")
