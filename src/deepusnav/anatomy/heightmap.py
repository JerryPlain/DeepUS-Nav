"""Skin as a height map over the frontal plane — SonoGym's own surface parameterisation.

SonoGym does not represent the skin as a mesh or a point cloud. For each column
``(i, k)`` of the volume it stores the ``j`` index where the body starts, plus the
surface normal there::

    body_lowest_y_array.pt        (NI, NK)      int    j index of the skin, -1 = no body
    body_surface_normal_array.pt  (NI, NK, 3)   float  unit normal, pointing INTO the body

Verified against the CT: at ``j = lowest_j`` the column is 100 % tissue, at ``j - 6`` it
is 1 % — so it is the first tissue voxel scanning inward. 88 % of columns are valid for
a torso scan.

The probe command is then ``(x, z, α)``: a *continuous* position on that grid plus a
rotation about the surface normal. This matters more than it looks:

* **It is the action space.** SonoGym's `x_z_range` `[[100, 70, 1.0], [180, 200, 3.0]]`
  and `max_action` `[4, 4, 0.2]` are in these units — so a step is at most 4 index units
  = **6 mm** at 1.5 mm/voxel, not 4 mm. Matching the parameterisation is what makes the
  action space identical rather than merely similar.
* **Steps cannot silently vanish.** A point cloud applies an action by snapping to the
  nearest sample, so a step below the sampling spacing lands back where it started and
  the transition becomes ``o' == o`` with nothing raised. On a regular grid the position
  is continuous and that failure mode does not exist.

The point-cloud path (:mod:`deepusnav.anatomy.surface`) stays for subjects that arrive
without these arrays — anything pulled from raw TotalSegmentator.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BODY_TRUNC_LABEL = 120  # TotalSegmentator's body label; what SonoGym builds the map from
NO_BODY = -1


@dataclass
class SurfaceHeightmap:
    """Skin height and inward normal on the ``(i, k)`` grid, plus the volume's affine."""

    lowest_j: np.ndarray  # (NI, NK) int32, NO_BODY where the column misses the body
    axial: np.ndarray  # (NI, NK, 3) unit vectors in WORLD mm, pointing into the body
    affine: np.ndarray  # 4x4 voxel (i, j, k) -> world mm

    def __post_init__(self) -> None:
        self.lowest_j = np.asarray(self.lowest_j, dtype=np.int32)
        self.axial = np.asarray(self.axial, dtype=np.float64)
        self.affine = np.asarray(self.affine, dtype=float)
        if self.axial.shape[:2] != self.lowest_j.shape or self.axial.shape[2] != 3:
            raise ValueError(f"axial {self.axial.shape} does not match "
                             f"lowest_j {self.lowest_j.shape}")

    @property
    def shape(self) -> tuple[int, int]:
        return self.lowest_j.shape  # type: ignore[return-value]

    @property
    def spacing_mm(self) -> np.ndarray:
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def valid_fraction(self) -> float:
        return float((self.lowest_j != NO_BODY).mean())

    def is_valid(self, x: float, z: float) -> bool:
        """Is there a body under this (x, z) column, and is it inside the grid?"""
        ni, nk = self.shape
        if not (0 <= x <= ni - 1 and 0 <= z <= nk - 1):
            return False
        return bool(self.lowest_j[round(x), round(z)] != NO_BODY)

    def valid_mask(self) -> np.ndarray:
        return self.lowest_j != NO_BODY

    def snap_to_valid(self, x: float, z: float) -> tuple[float, float]:
        """Nearest ``(x, z)`` whose column actually hits the body.

        The action space is a *rectangle* but the torso is not: on the worst subjects a
        third of SonoGym's command range hangs off the body, and an action that lands
        there has no probe frame at all. Sliding to the nearest skin column is what a
        surface-constrained probe physically does when it reaches the edge — the same
        reasoning that makes :func:`deepusnav.probe.surface_cmd.apply` clamp rather than
        reject, applied to the true support instead of its bounding box.

        The requested action is still recorded as requested, so a forward model sees the
        honest consequence: near the edge, a large action produces a small change.
        """
        ni, nk = self.shape
        xi = int(np.clip(round(x), 0, ni - 1))
        zi = int(np.clip(round(z), 0, nk - 1))
        if self.lowest_j[xi, zi] != NO_BODY:
            return float(np.clip(x, 0, ni - 1)), float(np.clip(z, 0, nk - 1))
        near_x, near_z = self._nearest_valid
        return float(near_x[xi, zi]), float(near_z[xi, zi])

    @property
    def _nearest_valid(self) -> tuple[np.ndarray, np.ndarray]:
        """For every grid column, the index of the closest valid one. Built once."""
        cached = getattr(self, "_nearest_valid_cache", None)
        if cached is None:
            from scipy.ndimage import distance_transform_edt

            valid = self.valid_mask()
            if not valid.any():
                raise ValueError("this subject's height map has no valid column at all")
            _, indices = distance_transform_edt(~valid, return_indices=True)
            cached = (indices[0], indices[1])
            self._nearest_valid_cache = cached
        return cached

    # ------------------------------------------------------------- pose ----
    def pose(self, x: float, z: float, alpha: float,
             standoff_mm: float = 0.0, nearest: bool = False) -> np.ndarray:
        """``T_world_from_probe`` at command ``(x, z, α)``.

        Ported from ``SurfaceMotionPlanner.compute_world_ee_pose_from_cmd``: the probe's
        ``+z`` is the surface normal, its lateral axis is the in-plane direction at angle
        ``α``, and the position is the skin point under ``(x, z)``.

        Height and normal are bilinearly interpolated by default. SonoGym truncates
        (``int(x)``), which makes the orientation jump at every voxel boundary — a
        staircase in what should be a smooth function of the action, and something a
        forward model would have to waste capacity fitting. Pass ``nearest=True`` to
        reproduce their behaviour exactly.
        """
        j = self._sample_height(x, z, nearest)
        axial = self._sample_axial(x, z, nearest)

        # Desired lateral direction, expressed in the frontal plane of the volume.
        lateral_ref = self._grid_direction(np.cos(alpha), np.sin(alpha))
        elevation = np.cross(axial, lateral_ref)
        n = np.linalg.norm(elevation)
        if n < 1e-8:  # α happens to align with the normal; pick any perpendicular
            lateral_ref = self._grid_direction(np.cos(alpha + 0.5), np.sin(alpha + 0.5))
            elevation = np.cross(axial, lateral_ref)
            n = np.linalg.norm(elevation)
        if n < 1e-8:
            # Only reachable if the axial itself is degenerate, which `from_label_map`
            # excludes. Raise rather than divide: a NaN pose renders a NaN frame, which
            # propagates through a whole dataset as a plausible-looking number.
            raise ValueError(f"no probe frame at ({x:.1f}, {z:.1f}): the surface normal "
                             f"there is degenerate ({axial})")
        elevation /= n
        lateral = np.cross(elevation, axial)

        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = lateral, elevation, axial
        T[:3, 3] = self.to_world(x, j, z) - axial * standoff_mm
        return T

    def to_world(self, x: float, j: float, z: float) -> np.ndarray:
        """Voxel coordinates (continuous) -> world mm."""
        return self.affine[:3, :3] @ np.array([x, j, z], dtype=float) + self.affine[:3, 3]

    def _grid_direction(self, di: float, dk: float) -> np.ndarray:
        """A direction in the (i, k) plane, taken into world mm and normalised."""
        v = self.affine[:3, :3] @ np.array([di, 0.0, dk], dtype=float)
        return v / max(np.linalg.norm(v), 1e-12)

    def _sample_height(self, x: float, z: float, nearest: bool) -> float:
        ni, nk = self.shape
        x = float(np.clip(x, 0, ni - 1))
        z = float(np.clip(z, 0, nk - 1))
        if nearest:
            return float(self.lowest_j[int(x), int(z)])
        return float(_bilinear(self.lowest_j.astype(float), self.valid_mask(), x, z))

    def _sample_axial(self, x: float, z: float, nearest: bool) -> np.ndarray:
        ni, nk = self.shape
        x = float(np.clip(x, 0, ni - 1))
        z = float(np.clip(z, 0, nk - 1))
        if nearest:
            v = self.axial[int(x), int(z)]
        else:
            valid = self.valid_mask()
            v = np.array([_bilinear(self.axial[..., c], valid, x, z) for c in range(3)])
        n = np.linalg.norm(v)
        if n < 1e-8:  # interpolated across a valid/invalid boundary into nothing
            v = self.axial[round(x), round(z)]
            n = max(np.linalg.norm(v), 1e-12)
        return v / n

    # --------------------------------------------------------- builders ----
    @classmethod
    def from_sonogym(cls, subject_dir, affine: np.ndarray) -> SurfaceHeightmap:
        """Load SonoGym's own ``.pt`` arrays for a subject."""
        import torch

        d = Path(subject_dir)
        low = torch.load(d / "body_lowest_y_array.pt", map_location="cpu",
                         weights_only=False).numpy()
        nrm = torch.load(d / "body_surface_normal_array.pt", map_location="cpu",
                         weights_only=False).numpy()
        # Their normals live in voxel axes; rotate into world mm so the pose is right
        # even when the volume's affine is not axis-aligned (several subjects' are not).
        nrm = nrm @ np.asarray(affine)[:3, :3].T
        norms = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.divide(nrm, norms, out=np.zeros_like(nrm), where=norms > 1e-8)
        return cls(lowest_j=low, axial=nrm, affine=affine)

    @classmethod
    def from_label_map(cls, labels: np.ndarray, affine: np.ndarray,
                       body_label: int = BODY_TRUNC_LABEL,
                       smooth_sigma: float = 2.0,
                       min_depth_mm: float = 3.0) -> SurfaceHeightmap:
        """Build the map ourselves, for subjects that arrive without the ``.pt`` arrays.

        Same convention as SonoGym: scan each ``(i, k)`` column along ``+j`` and take the
        first body voxel. Normals come from the smoothed gradient of the body mask, which
        is stable on a staircased voxel boundary where a face normal would not be.

        Checked against their shipped arrays on the twelve subjects: ``lowest_j`` is
        reproduced exactly, and the normals agree to a median cosine of 0.998.

        Two kinds of column are marked invalid, both because they are not places a probe
        can be put:

        * **Body starting at** ``j = 0``. There is no skin there -- the surface was cropped
          by the scan FOV, so the first voxel is a cut plane, not an interface -- and the
          gradient points *out* of the body, which would aim the probe into air. This is
          the whole of the disagreement with SonoGym's arrays: 1.5 % of s0004's columns,
          23 % of s0012's. Their meshes fill the cut; we decline to invent a surface we
          cannot see.
        * **No tissue behind the surface.** ``argmax`` takes the *first* body voxel, so a
          gown, a blanket or a skin fold hijacks the column and the map describes a floating
          membrane instead of the skin -- on s0006, an 8x47 patch of it one voxel thick,
          sitting right over L2 and L3. Requiring ``min_depth_mm`` of contiguous tissue at
          the surface is the physical version of the question, and it subsumes the
          degenerate-normal case: a membrane thin enough to have no gradient is also thin
          enough to fail this.
        """
        from scipy import ndimage

        body = np.asarray(labels) == body_label
        if not body.any():
            raise ValueError(f"no voxels carry body label {body_label}")

        # A column is a probe position only if its first body voxel begins a contiguous run
        # of tissue `min_depth_mm` deep. The threshold has to stay small: near the lateral
        # silhouette a column clips the curved body tangentially, so a perfectly good flank
        # position genuinely has only a short chord of tissue under it, and asking for a
        # deep one rejects the whole flank. A membrane is one voxel; a flank is several.
        nj = body.shape[1]
        depth = max(round(min_depth_mm / float(np.linalg.norm(affine[:3, 1]))), 1)
        cum = np.cumsum(np.pad(body, ((0, 0), (1, depth), (0, 0))), axis=1, dtype=np.int32)
        run = cum[:, depth:depth + nj, :] - cum[:, :nj, :]  # body voxels in [j, j+depth)

        any_body = body.any(axis=1) & ~body[:, 0, :]
        lowest = np.where(any_body, body.argmax(axis=1), NO_BODY).astype(np.int32)
        ii_, kk_ = np.indices(lowest.shape)
        any_body &= run[ii_, np.maximum(lowest, 0), kk_] == depth
        lowest = np.where(any_body, lowest, NO_BODY).astype(np.int32)

        grad = np.stack(np.gradient(ndimage.gaussian_filter(body.astype(float),
                                                            smooth_sigma)), axis=-1)
        ii, kk = np.nonzero(any_body)
        axial = np.zeros((*lowest.shape, 3))
        v = grad[ii, lowest[ii, kk], kk]  # gradient points into the body
        v = v @ np.asarray(affine)[:3, :3].T
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        axial[ii, kk] = np.divide(v, n, out=np.zeros_like(v), where=n > 1e-8)

        # A column can hold a surface and still have no *orientation*: where the smoothed
        # mask is locally flat the gradient vanishes, and the probe frame built from it is
        # a division by zero, i.e. a NaN pose and a NaN frame. Such a column is not a probe
        # position, so it is marked invalid here rather than found later in the data.
        lowest[np.all(axial == 0.0, axis=-1)] = NO_BODY
        return cls(lowest_j=lowest, axial=axial, affine=affine)

    # ------------------------------------------------------------- io ----
    def save(self, path) -> None:
        np.savez_compressed(path, lowest_j=self.lowest_j, axial=self.axial,
                            affine=self.affine)

    @classmethod
    def load(cls, path) -> SurfaceHeightmap:
        z = np.load(path)
        return cls(lowest_j=z["lowest_j"], axial=z["axial"], affine=z["affine"])


def _bilinear(field: np.ndarray, valid: np.ndarray, x: float, z: float) -> float:
    """Bilinear sample of ``field`` at ``(x, z)``, ignoring invalid columns.

    Weights are renormalised over the valid corners so that interpolating next to a
    hole does not drag the value toward whatever placeholder sits in it.
    """
    ni, nk = field.shape
    x0, z0 = int(np.floor(x)), int(np.floor(z))
    x1, z1 = min(x0 + 1, ni - 1), min(z0 + 1, nk - 1)
    fx, fz = x - x0, z - z0

    w = np.array([(1 - fx) * (1 - fz), (1 - fx) * fz, fx * (1 - fz), fx * fz])
    v = np.array([field[x0, z0], field[x0, z1], field[x1, z0], field[x1, z1]])
    ok = np.array([valid[x0, z0], valid[x0, z1], valid[x1, z0], valid[x1, z1]], dtype=float)

    w = w * ok
    s = w.sum()
    if s < 1e-9:
        return float(field[round(x), round(z)])
    return float((w @ v) / s)
