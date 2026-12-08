"""Reslice a 3D volume along the US imaging fan (the geometric half of Step 5).

The probe is curvilinear (convex) — see :class:`ProbeGeometry`. Given ``T_world_from_probe``
we lay out the fan of sample points in the probe frame, map them into world millimetres, then
into fractional voxel indices, and trilinearly sample the volume with
``scipy.ndimage.map_coordinates``.

Use ``order=1`` (trilinear) for the intensity volume and ``order=0`` (nearest) for a
label volume so anatomy classes are never blended.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from ..data.volume import Volume


@dataclass
class ProbeGeometry:
    """Curvilinear (convex) probe geometry — the real DeepUSSim probe.

    Scan lines fan out from a virtual apex behind the transducer face. Frame convention
    (right-handed): origin at the face centre, +x lateral, +y elevation (0 for a thin 2D
    slice), +z axial (into tissue). The apex sits at ``z = -radius_mm``; scan lines span
    ``+/- fov_deg/2`` about it; each line is sampled from the face (radial distance
    ``radius_mm``) out to ``radius_mm + depth_mm``. The centre line (theta = 0) is a straight
    +z beam, so a pose places the face centre and aims the central beam into the tissue.
    """

    radius_mm: float = 60.0   # convex-array radius (virtual apex -> transducer face)
    fov_deg: float = 60.0     # total sector angle (lateral field of view)
    depth_mm: float = 120.0   # imaging depth along each beam, from the face outward
    n_lat: int = 256          # number of scan lines (image width, px)
    n_ax: int = 512           # samples per scan line (image height, px)

    def axial_depths_mm(self) -> np.ndarray:
        """Depth (mm) along each beam from the face — identical for every scan line."""
        return np.linspace(0.0, self.depth_mm, self.n_ax)

    @property
    def axial_pitch_mm(self) -> float:
        """Millimetres between consecutive samples down a beam.

        An acoustic model that integrates attenuation per row needs this: the exponent
        is per *millimetre*, and the row spacing is what converts it to per pixel.
        """
        return float(self.depth_mm / (self.n_ax - 1))

    def plane_grid(self) -> np.ndarray:
        """Homogeneous probe-frame coordinates of every pixel, shape (4, n_ax*n_lat).

        Row index = depth along the beam, column index = scan line — matching the (n_ax,
        n_lat) layout :func:`reslice` reshapes to.
        """
        thetas = np.deg2rad(np.linspace(-self.fov_deg / 2.0, self.fov_deg / 2.0, self.n_lat))
        s = self.radius_mm + self.axial_depths_mm()        # (n_ax,) radial dist from apex
        ss, th = np.meshgrid(s, thetas, indexing="ij")      # both (n_ax, n_lat)
        x = ss * np.sin(th)
        z = ss * np.cos(th) - self.radius_mm                # apex at z = -radius_mm
        flat = np.stack(
            [x.ravel(), np.zeros(x.size), z.ravel(), np.ones(x.size)], axis=0
        )
        return flat  # (4, N)


@dataclass
class LinearArrayGeometry:
    """SonoGym's probe: a linear array on a plain Cartesian grid.

    Their sampling grid (``label_img_slicer.py``) is ``arange(W) - W//2`` laterally and
    ``arange(H)`` in depth, scaled by one pitch — no apex, no sector angle, no angular
    divergence. "Scan lines" are just image columns, which is what lets their renderer
    integrate attenuation with a ``cumsum`` down ``dim=1``.

    The defaults are theirs verbatim (``us_cfg.yaml``): ``image_size: [150, 200]`` and
    ``resolution: 0.0005`` m, i.e. 100 mm deep by 75 mm wide. Note their own comment says
    the model-based renderer "should" use 0.0004; 0.0005 is the value actually committed,
    and it is the one their released data was produced with, so it is the one we match.

    ``pitch_mm`` is not a free parameter once a renderer is attached: the model-based
    renderer's ``element_size`` is this same pitch, and attenuation per pixel scales with
    it. :class:`deepusnav.us.sonogym_mb.MBRenderer` reads it from here rather than letting
    the two drift apart.

    Interface matches :class:`ProbeGeometry` (``n_ax``, ``n_lat``, ``depth_mm``,
    ``axial_depths_mm``, ``plane_grid``) so everything downstream is agnostic.
    """

    pitch_mm: float = 0.5
    n_lat: int = 150   # image width, px  (lateral)
    n_ax: int = 200    # image height, px (depth)

    @property
    def depth_mm(self) -> float:
        return float(self.n_ax * self.pitch_mm)

    @property
    def width_mm(self) -> float:
        return float(self.n_lat * self.pitch_mm)

    def axial_depths_mm(self) -> np.ndarray:
        """Depth (mm) of each row, from the transducer face."""
        return np.arange(self.n_ax, dtype=float) * self.pitch_mm

    @property
    def axial_pitch_mm(self) -> float:
        """Millimetres between consecutive samples down a scan line."""
        return float(self.pitch_mm)

    def plane_grid(self) -> np.ndarray:
        """Homogeneous probe-frame coordinates of every pixel, shape (4, n_ax*n_lat)."""
        z = self.axial_depths_mm()
        x = (np.arange(self.n_lat, dtype=float) - self.n_lat // 2) * self.pitch_mm
        zz, xx = np.meshgrid(z, x, indexing="ij")          # both (n_ax, n_lat)
        return np.stack(
            [xx.ravel(), np.zeros(xx.size), zz.ravel(), np.ones(xx.size)], axis=0
        )


def reslice(
    data: np.ndarray,
    affine: np.ndarray,
    T_world_from_probe: np.ndarray,
    geom: ProbeGeometry | LinearArrayGeometry,
    order: int = 1,
    cval: float = 0.0,
    truncate: bool = False,
) -> np.ndarray:
    """Sample the imaging fan out of ``data``; returns (n_ax, n_lat).

    ``truncate`` only applies to ``order=0``. SonoGym's slicer indexes the volume with
    ``coords.int()``, which truncates, while ``map_coordinates`` rounds; since
    ``round(c) == floor(c + 0.5)``, the two differ by exactly half a voxel of probe
    standoff and nothing else. Off by default — see ``ImagingConfig.truncate_voxels`` for
    the measurement that says rounding at zero standoff and truncation at -0.75 mm are the
    same thing.
    """
    pts_plane = geom.plane_grid()  # (4, N) in probe frame
    pts_world = np.asarray(T_world_from_probe, dtype=float) @ pts_plane  # (4, N)
    vox = np.linalg.inv(np.asarray(affine, dtype=float)) @ pts_world  # (4, N)
    coords = vox[:3]  # (3, N) -> (i, j, k)
    if truncate:
        if order != 0:
            raise ValueError("truncate only makes sense for nearest-neighbour (order=0)")
        # map_coordinates(order=0) rounds; shifting by half a voxel makes it floor, and
        # floor == truncate for the non-negative coordinates that land inside a volume.
        coords = coords - 0.5
    sampled = map_coordinates(data, coords, order=order, cval=cval, mode="constant")
    return sampled.reshape(geom.n_ax, geom.n_lat)


def reslice_volume(
    volume: Volume,
    T_world_from_probe: np.ndarray,
    geom: ProbeGeometry | LinearArrayGeometry,
    order: int = 1,
    cval: float = 0.0,
) -> np.ndarray:
    """Convenience wrapper around :func:`reslice` for a :class:`Volume`."""
    return reslice(volume.data, volume.affine, T_world_from_probe, geom, order, cval)
