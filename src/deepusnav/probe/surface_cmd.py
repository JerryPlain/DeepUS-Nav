"""SonoGym's probe command: ``(x, z, α)`` on the skin height map, and its 3-DoF action.

This is the action space, ported to match rather than approximate. Units are **voxel
index** on the ``(i, k)`` grid, which is what SonoGym's numbers are in — so at 1.5 mm
per voxel its `max_action` of 4 is **6 mm**, and its `x_z_range` of
``[[100, 70, 1.0], [180, 200, 3.0]]`` is a 120 x 195 mm patch of back.

The command is continuous and the height map is a regular grid, so an action always
moves the probe by exactly what it says. The point-cloud alternative snaps to the
nearest sample, which turns any step below the sampling spacing into a silent no-op —
see :meth:`deepusnav.anatomy.surface.SurfaceManifold.noop_rate`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..anatomy.heightmap import SurfaceHeightmap

# SonoGym's navigation task, from robotic_US_guidance.yaml.
SONOGYM_RANGE = np.array([[100.0, 70.0, 1.0], [180.0, 200.0, 3.0]])
SONOGYM_INIT_RANGE = np.array([[100.0, 70.0, 1.5], [180.0, 200.0, 3.5]])
SONOGYM_ACTION_SCALE = np.array([2.0, 2.0, 0.1])
SONOGYM_MAX_ACTION = np.array([4.0, 4.0, 0.2])

# Corrected defaults for our task. SonoGym sets the transverse target to 3.14 rad but
# caps motion at 3.0 rad and samples starts up to 3.5 rad. Keep the literal constants
# above for parity experiments; the navigation environment uses these internally
# consistent ranges instead.
NAV_RANGE = np.array([[100.0, 70.0, 1.0], [180.0, 200.0, np.pi]])
NAV_INIT_RANGE = np.array([[100.0, 70.0, 1.5], [180.0, 200.0, np.pi]])


@dataclass(frozen=True)
class SurfaceCommand:
    """Probe state: position on the skin grid plus rotation about the surface normal."""

    x: float
    z: float
    alpha: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.z, self.alpha], dtype=float)

    @classmethod
    def from_array(cls, a) -> SurfaceCommand:
        a = np.asarray(a, dtype=float).reshape(3)
        return cls(float(a[0]), float(a[1]), float(a[2]))

    def pose(self, hm: SurfaceHeightmap, standoff_mm: float = 0.0,
             nearest: bool = False) -> np.ndarray:
        return hm.pose(self.x, self.z, self.alpha, standoff_mm, nearest)


@dataclass(frozen=True)
class SurfaceDelta:
    """A 3-DoF action: two slides on the grid (index units) and a rotation (rad)."""

    dx: float
    dz: float
    dalpha: float

    def as_array(self) -> np.ndarray:
        return np.array([self.dx, self.dz, self.dalpha], dtype=float)

    @classmethod
    def from_policy(cls, raw, scale=SONOGYM_ACTION_SCALE,
                    max_action=SONOGYM_MAX_ACTION) -> SurfaceDelta:
        """Scale and clamp a raw policy output exactly as SonoGym's env does."""
        a = np.clip(np.asarray(raw, dtype=float).reshape(3) * scale, -max_action, max_action)
        return cls(float(a[0]), float(a[1]), float(a[2]))


def apply(cmd: SurfaceCommand, delta: SurfaceDelta,
          bounds: np.ndarray = SONOGYM_RANGE) -> SurfaceCommand:
    """Add the action and clamp to the reachable rectangle, as ``update_cmd`` does.

    Clamping rather than rejecting: an action into the wall slides along it. That is
    SonoGym's behaviour, and it keeps the action space a box with no invalid region for
    a planner to have to reason about.
    """
    v = np.clip(cmd.as_array() + delta.as_array(), bounds[0], bounds[1])
    return SurfaceCommand.from_array(v)


LUMBAR = ("vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4", "vertebrae_L5")


def anatomy_centred_bounds(patient, reference: np.ndarray, target: str) -> np.ndarray:
    """``reference``'s box, re-centred on *this* subject's own anatomy.

    SonoGym's ``x_z_range`` is a fixed rectangle in voxel indices, which is well defined
    only because their 12 subjects were cropped alike. Across our 417 it is not: the
    scans differ in extent (255x177x440 against 259x259x283 for two of them), so the
    same indices name different anatomy. Measured over all 417, the fixed rectangle puts
    the goal out of reach for 39 subjects — up to 519 voxels out, on the whole-body scans
    — and leaves the box only 21 % on the body at worst. Re-centring drops that to 0
    subjects and 81 %. Those 39 could not reach their own goal, so every distance label
    on them was noise.

    The centre is the whole lumbar span when the target is a lumbar vertebra, because
    that span is the region the probe actually navigates; otherwise it is the target.
    Keeping the box *size* keeps the action limits meaningful relative to the reachable
    area, which is what makes our setting comparable to theirs; only the centre moves.
    """
    names = [n for n in LUMBAR if n in patient.targets] if target in LUMBAR else []
    if not names:
        names = [target] if target in patient.targets else []
    if not names:
        raise ValueError(f"{patient.pid}: nothing to centre the command range on "
                         f"({target!r} absent, no lumbar vertebra either)")

    inv = np.linalg.inv(patient.affine)
    centres = [inv[:3, :3] @ patient.targets[n].centroid_mm + inv[:3, 3] for n in names]
    centre = np.mean(centres, axis=0)[[0, 2]]  # (x, z) in voxel index units

    half = (reference[1, :2] - reference[0, :2]) / 2.0
    out = reference.copy().astype(float)
    out[0, :2], out[1, :2] = centre - half, centre + half
    return out


def sample_command(hm: SurfaceHeightmap, rng: np.random.Generator,
                   bounds: np.ndarray = SONOGYM_INIT_RANGE,
                   max_tries: int = 200) -> SurfaceCommand:
    """A uniformly random start inside ``bounds`` whose column actually hits the body."""
    for _ in range(max_tries):
        v = rng.uniform(bounds[0], bounds[1])
        if hm.is_valid(v[0], v[1]):
            return SurfaceCommand.from_array(v)
    raise RuntimeError(
        "no valid start found in the command range — the range is in voxel index units "
        f"on a {hm.shape} grid; check it matches this subject's volume"
    )


def step_size_mm(hm: SurfaceHeightmap,
                 max_action: np.ndarray = SONOGYM_MAX_ACTION) -> np.ndarray:
    """The action limit expressed in millimetres, for reporting."""
    spacing = hm.spacing_mm
    return np.array([max_action[0] * spacing[0], max_action[1] * spacing[2]])
