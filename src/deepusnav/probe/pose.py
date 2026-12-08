"""Probe-pose geometry and the retained point-cloud surface controller.

The current navigation environment does not use ``ProbeState`` or ``ProbeAction``; it
uses the continuous height-map commands in ``surface_cmd.py`` to match SonoGym and avoid
nearest-point snapping. The point-cloud classes remain as an explicit geometry baseline
and test the failure mode that motivated the current command space.

``target_in_probe_frame`` is active: the environment uses it to express anatomical
targets relative to the current probe for labels and evaluation. All poses follow the
ultrasound convention ``+x`` lateral, ``+y`` elevation, and ``+z`` into tissue.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..anatomy.surface import SurfaceManifold


def _orthonormal_tangents(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Any two unit vectors spanning the plane perpendicular to ``normal``.

    The choice of reference axis is arbitrary but must vary smoothly; picking the
    world axis *least* aligned with the normal avoids the degenerate cross product.
    """
    n = np.asarray(normal, dtype=float)
    n = n / max(np.linalg.norm(n), 1e-12)
    ref = np.eye(3)[np.argmin(np.abs(n))]
    t1 = np.cross(n, ref)
    t1 /= max(np.linalg.norm(t1), 1e-12)
    t2 = np.cross(n, t1)
    return t1, t2


def pose_on_surface(point_mm: np.ndarray, outward_normal: np.ndarray,
                    yaw_rad: float = 0.0, standoff_mm: float = 0.0) -> np.ndarray:
    """4x4 ``T_world_from_probe`` for a probe seated at ``point_mm``.

    ``standoff_mm`` lifts the face off the skin along the outward normal; leave it 0
    for a contacting probe (a small positive value is useful only for visualisation).
    """
    n = np.asarray(outward_normal, dtype=float)
    n = n / max(np.linalg.norm(n), 1e-12)
    axial = -n  # +z points into the body

    t1, t2 = _orthonormal_tangents(n)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    lateral = c * t1 + s * t2
    elevation = np.cross(axial, lateral)

    T = np.eye(4)
    T[:3, 0] = lateral
    T[:3, 1] = elevation
    T[:3, 2] = axial
    T[:3, 3] = np.asarray(point_mm, dtype=float) + n * standoff_mm
    return T


@dataclass(frozen=True)
class ProbeState:
    """Where the probe is: a surface point plus a spin about its normal."""

    index: int
    yaw_rad: float

    def pose(self, manifold: SurfaceManifold, standoff_mm: float = 0.0) -> np.ndarray:
        return pose_on_surface(manifold.points[self.index],
                               manifold.normals[self.index],
                               self.yaw_rad, standoff_mm)


@dataclass(frozen=True)
class ProbeAction:
    """A tangential slide (mm, in the local tangent basis) and a yaw change (rad)."""

    d_t1_mm: float
    d_t2_mm: float
    d_yaw_rad: float

    def as_array(self) -> np.ndarray:
        return np.array([self.d_t1_mm, self.d_t2_mm, self.d_yaw_rad], dtype=float)


def apply_action(manifold: SurfaceManifold, state: ProbeState, action: ProbeAction,
                 max_snap_mm: float = 12.0) -> tuple[ProbeState, bool]:
    """Slide along the skin and spin. Returns ``(new_state, moved)``.

    The displacement is taken in the tangent plane at the current point and then
    *snapped back* to the nearest feasible surface point — the point cloud is the
    constraint set, so this is how "stay on the body" is enforced.  ``moved`` is
    False when the target lands nowhere feasible within ``max_snap_mm`` (the probe
    is at an edge of the reachable region); the caller decides whether that ends
    the episode or is simply a wasted step.
    """
    p = manifold.points[state.index]
    n = manifold.normals[state.index]
    t1, t2 = _orthonormal_tangents(n)

    target = p + action.d_t1_mm * t1 + action.d_t2_mm * t2
    j, dist = _nearest_feasible(manifold, target)

    new_yaw = float(np.mod(state.yaw_rad + action.d_yaw_rad, 2 * np.pi))
    if not np.isfinite(dist) or dist > max_snap_mm:
        return ProbeState(state.index, new_yaw), False
    return ProbeState(j, new_yaw), True


def _nearest_feasible(manifold: SurfaceManifold, target: np.ndarray) -> tuple[int, float]:
    """Nearest feasible surface point, via a cached KD-tree.

    Linear search is fine for a few thousand points but the manifold has to be dense
    enough that a 4 mm step is not a no-op, which puts it in the 10^5 range — and the
    env queries this on every step, for every candidate action of every look-ahead
    rollout. The tree is built once per manifold and cached on it.
    """
    tree = getattr(manifold, "_kdtree", None)
    if tree is None or getattr(manifold, "_kdtree_n", -1) != int(manifold.feasible.sum()):
        from scipy.spatial import cKDTree

        feasible_idx = np.flatnonzero(manifold.feasible)
        tree = (cKDTree(manifold.points[feasible_idx]), feasible_idx)
        object.__setattr__(manifold, "_kdtree", tree)
        object.__setattr__(manifold, "_kdtree_n", int(manifold.feasible.sum()))
    kd, feasible_idx = tree
    if len(feasible_idx) == 0:
        return -1, np.inf
    dist, k = kd.query(target)
    return int(feasible_idx[k]), float(dist)


def sample_state(manifold: SurfaceManifold, rng: np.random.Generator) -> ProbeState:
    """A uniformly random feasible starting placement."""
    feasible = np.flatnonzero(manifold.feasible)
    if len(feasible) == 0:
        raise ValueError("manifold has no feasible points")
    return ProbeState(int(rng.choice(feasible)), float(rng.uniform(0, 2 * np.pi)))


def target_in_probe_frame(T_world_from_probe: np.ndarray,
                          point_world_mm: np.ndarray) -> np.ndarray:
    """Express a world point in the probe frame — the localiser's regression target.

    Predicting the organ *relative to the probe* rather than in world coordinates is
    what makes the label meaningful across patients: "12 mm left, 40 mm deep" is the
    same instruction whoever the patient is.
    """
    T = np.asarray(T_world_from_probe, dtype=float)
    R, t = T[:3, :3], T[:3, 3]
    return R.T @ (np.asarray(point_world_mm, dtype=float) - t)
