"""SonoGym surface actions as robot-base displacements.

This module is ROS-independent and does not import ``deepusnav``, so the geometry can be
tested without either.  It converts a policy's raw ``[-1, 1]^3`` output into the
millimetres and radians a controller can act on, and nothing else: it never talks to a
robot and never decides whether a motion is safe.

**Where the parameterisation comes from.**  In simulation the command ``(x, z)`` indexes
the volume's frontal-plane grid and ``SurfaceHeightmap.pose`` returns the skin point under
it, so the world displacement of a command delta is ``affine[:3, :3] @ (dx, dj, dz)`` --
the volume's own voxel-to-world matrix, whose columns are the world directions of one
index step along the grid's lateral, depth and cranio-caudal axes.  On the robot there is
no registered volume, so that matrix is supplied directly as ``basis_mm``.  Calibrating
the real system is therefore not "port the height map": it is measuring three columns.

**What the plane model leaves out.**  In simulation a slide re-reads the height map and the
probe follows the skin, so a step also moves along the surface normal and re-orients the
probe.  Here the depth column is driven by ``depth_per_step_mm``, which is zero by default:
the commanded motion is a slide in the plane ``basis_mm`` spans.  On a phantom's lumbar
back over a 6 mm step that is a sub-millimetre error; it grows with curvature, which is why
it is a parameter and why :meth:`SurfaceMotionModel.describe` reports it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


#: ``SONOGYM_ACTION_SCALE`` -- raw ``[-1, 1]`` output times this is a command delta in
#: grid-index units for the two slides and radians for the rotation.
ACTION_SCALE = (2.0, 2.0, 0.1)
#: ``SONOGYM_MAX_ACTION`` -- the clamp applied after scaling, in the same units.
MAX_ACTION = (4.0, 4.0, 0.2)
#: Millimetres per grid index on the two in-plane axes.  SonoGym's subjects are 1.5 mm
#: isotropic, which is what makes its ``max_action`` of 4 a 6 mm step.
VOXEL_MM = 1.5


def _rotation_from_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """``Rz @ Ry @ Rx``, matching :func:`deepusnav.geometry.euler_xyz`."""
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                              math.sin(ry), math.cos(rz), math.sin(rz))
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ])


def basis_from_axes(
    lateral_mm: tuple[float, float, float],
    cranio_caudal_mm: tuple[float, float, float],
    *,
    depth_mm: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """A ``basis_mm`` from the two in-plane axes, as a probe-touch calibration yields them.

    Each argument is the base-frame displacement, in millimetres, of **one grid index
    step** along that anatomical axis -- so touching two points a known number of steps
    apart and differencing the recorded poses gives a column directly.  The depth column
    defaults to the unit normal of the other two, pointing so that the frame is
    right-handed; it is only used when ``depth_per_step_mm`` is non-zero.
    """
    lateral = np.asarray(lateral_mm, dtype=float).reshape(3)
    cranio = np.asarray(cranio_caudal_mm, dtype=float).reshape(3)
    if not (np.isfinite(lateral).all() and np.isfinite(cranio).all()):
        raise ValueError("calibration axes must be finite")
    if np.linalg.norm(lateral) < 1e-9 or np.linalg.norm(cranio) < 1e-9:
        raise ValueError("calibration axes must have a non-zero length")
    if depth_mm is None:
        normal = np.cross(lateral, cranio)
        if np.linalg.norm(normal) < 1e-9:
            raise ValueError("the two calibration axes are parallel; they cannot span the "
                             "skin plane")
        depth = normal / np.linalg.norm(normal)
    else:
        depth = np.asarray(depth_mm, dtype=float).reshape(3)
    return np.column_stack([lateral, depth, cranio])


@dataclass(frozen=True)
class SurfaceMotionModel:
    """Raw policy output -> ``(displacement_mm, d_alpha_rad)`` in the robot base frame."""

    #: ``(3, 3)``; columns are the base-frame mm of one index step along the grid's
    #: lateral, depth and cranio-caudal axes.  The analogue of ``heightmap.affine[:3, :3]``.
    basis_mm: np.ndarray = field(
        default_factory=lambda: np.diag([VOXEL_MM, VOXEL_MM, VOXEL_MM])
    )
    action_scale: tuple[float, float, float] = ACTION_SCALE
    max_action: tuple[float, float, float] = MAX_ACTION
    #: Index steps along the depth column per unit of in-plane step; 0 keeps the motion in
    #: the plane.  Non-zero only makes sense with a measured surface.
    depth_per_step_mm: float = 0.0

    def __post_init__(self) -> None:
        basis = np.asarray(self.basis_mm, dtype=float)
        if basis.shape != (3, 3):
            raise ValueError(f"basis_mm must be 3x3, got {basis.shape}")
        if not np.isfinite(basis).all():
            raise ValueError("basis_mm must be finite")
        if abs(float(np.linalg.det(basis))) < 1e-12:
            raise ValueError("basis_mm is singular; its columns do not span a 3-d motion")
        for name, value in (("action_scale", self.action_scale),
                            ("max_action", self.max_action)):
            v = np.asarray(value, dtype=float)
            if v.shape != (3,) or not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError(f"{name} must be three positive finite numbers")
        object.__setattr__(self, "basis_mm", basis)

    # -------------------------------------------------------------- the conversion ----
    def command_delta(self, raw: np.ndarray) -> np.ndarray:
        """``(N, 3)`` raw output in ``[-1, 1]`` -> command deltas, scaled and clamped.

        The same arithmetic as ``SurfaceDelta.from_policy``: scale, then clamp.  Kept here
        so a controller that never imports ``deepusnav`` still applies the identical limit,
        and cross-checked against the original in ``test_surface_motion.py``.
        """
        a = np.atleast_2d(np.asarray(raw, dtype=float))
        if a.shape[-1] != 3:
            raise ValueError(f"expected raw actions of width 3, got {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError("raw actions must be finite")
        scale = np.asarray(self.action_scale, dtype=float)
        limit = np.asarray(self.max_action, dtype=float)
        return np.clip(a * scale, -limit, limit)

    def displacements(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, 3)`` base-frame displacement in mm and ``(N,)`` rotation in rad.

        The rotation is about the probe's own ``+z`` (the surface normal at contact) and is
        deliberately *not* folded into the displacement: a controller has to apply it to the
        orientation, and a belief over position is unaffected by it.
        """
        delta = self.command_delta(raw)
        steps = np.stack([delta[:, 0],
                          self.depth_per_step_mm * np.hypot(delta[:, 0], delta[:, 1]),
                          delta[:, 1]], axis=1)
        return steps @ self.basis_mm.T, delta[:, 2]

    def base_to_anatomical_mm(self) -> np.ndarray:
        """``(3, 3)`` taking a base-frame displacement in mm to millimetres along the
        anatomical axes ``[lateral, depth, cranio-caudal]``.

        The belief's odometry is ``Δu = A Δworld`` with ``A`` fitted on CT-frame
        displacements, whose axes are the anatomical ones -- so a robot displacement has to
        be rotated into that frame before ``A`` sees it.  ``basis_mm`` maps index steps to
        base mm, so its inverse maps base mm to index steps, and one index step is
        ``mm_per_index`` along each axis.  For the isotropic default this is the identity,
        which is what the code assumed before a calibration existed.
        """
        mm_per_index = np.linalg.norm(self.basis_mm, axis=0)
        return np.diag(mm_per_index) @ np.linalg.inv(self.basis_mm)

    def step_mm(self, raw: np.ndarray) -> np.ndarray:
        """``(N,)`` Euclidean length of each displacement, for a limit check."""
        return np.linalg.norm(self.displacements(raw)[0], axis=1)

    # ------------------------------------------------------------------ reporting ----
    def max_step_mm(self) -> float:
        """The longest displacement the clamp permits, whatever a policy emits.

        What a guard has to be sized for, so it is computed from ``max_action`` and not
        from the policy's nominal output range.
        """
        limit = np.asarray(self.max_action, dtype=float)
        corners = np.array([[sx * limit[0], sz * limit[1], 0.0]
                            for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)])
        steps = np.stack([corners[:, 0],
                          self.depth_per_step_mm * np.hypot(corners[:, 0], corners[:, 1]),
                          corners[:, 1]], axis=1)
        return float(np.linalg.norm(steps @ self.basis_mm.T, axis=1).max())

    def policy_step_mm(self) -> float:
        """The longest displacement a raw output inside ``[-1, 1]^3`` can actually produce.

        Worth reporting separately because it is **smaller than the clamp**: scaling 1.0 by
        ``action_scale`` of 2 gives two index steps, and ``max_action`` of 4 is never
        reached.  So the clamp is inert for any policy that respects its own output box --
        including every planner in DeepUSNav, which samples or clips to ``[-1, 1]`` -- and
        the per-step slide on SonoGym's 1.5 mm grid is 3 mm rather than the 6 mm the clamp
        would allow.
        """
        corners = np.array([[sx, sz, 0.0] for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)])
        return float(self.step_mm(corners).max())

    def describe(self) -> dict:
        """JSON-serialisable provenance, so a bag records which geometry produced a step."""
        return {
            "model": "local_plane",
            "basis_mm": self.basis_mm.tolist(),
            "mm_per_index": [float(np.linalg.norm(self.basis_mm[:, i])) for i in (0, 1, 2)],
            "action_scale": list(self.action_scale),
            "max_action": list(self.max_action),
            "depth_per_step_mm": self.depth_per_step_mm,
            "max_step_mm": self.max_step_mm(),
            "policy_step_mm": self.policy_step_mm(),
            "max_rotation_rad": float(self.max_action[2]),
            "policy_rotation_rad": float(self.action_scale[2]),
            "approximation": "skin curvature ignored; a slide stays in the plane basis_mm "
                             "spans, and the probe is not re-oriented to a new normal",
        }

    # ------------------------------------------------------------------ factories ----
    @classmethod
    def isotropic(cls, voxel_mm: float = VOXEL_MM, *, rx: float = 0.0, ry: float = 0.0,
                  rz: float = 0.0, **kwargs) -> SurfaceMotionModel:
        """An isotropic grid whose axes are the base axes turned by ``(rx, ry, rz)``.

        The starting point for a phantom lying on the table: one rotation says which way
        its cranio-caudal axis points, and the spacing says how far one index step is.
        """
        if not math.isfinite(voxel_mm) or voxel_mm <= 0:
            raise ValueError("voxel_mm must be positive and finite")
        basis = _rotation_from_euler_xyz(rx, ry, rz) @ np.diag([voxel_mm] * 3)
        return cls(basis_mm=basis, **kwargs)
