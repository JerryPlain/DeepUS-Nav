"""Probe commands, geometry, and the observation model.

The active navigation API is ``SurfaceCommand(x, z, alpha)`` plus
``SurfaceDelta(dx, dz, d_alpha)`` from ``surface_cmd.py``. It matches SonoGym's
continuous height-map action space and is what :class:`deepusnav.envs.USNavEnv` uses.

``pose.py`` also contains the older point-cloud probe representation used by geometry
and surface-resolution tests. New controllers must use the height-map command API; the
shared ``target_in_probe_frame`` helper remains part of the active label/evaluation path.
``imaging.py`` converts a patient and probe pose into an ultrasound image and the exactly
aligned segmentation slice used only for supervision and evaluation.
"""

from .imaging import ImagingConfig, render_view
from .pose import (
    ProbeAction,
    ProbeState,
    apply_action,
    pose_on_surface,
    sample_state,
    target_in_probe_frame,
)
from .surface_cmd import (
    SONOGYM_INIT_RANGE,
    SONOGYM_MAX_ACTION,
    SONOGYM_RANGE,
    NAV_INIT_RANGE,
    NAV_RANGE,
    SurfaceCommand,
    SurfaceDelta,
    apply,
    sample_command,
    step_size_mm,
)

__all__ = [
    "SONOGYM_INIT_RANGE",
    "SONOGYM_MAX_ACTION",
    "SONOGYM_RANGE",
    "NAV_INIT_RANGE",
    "NAV_RANGE",
    "ImagingConfig",
    "ProbeAction",
    "ProbeState",
    "SurfaceCommand",
    "SurfaceDelta",
    "apply",
    "apply_action",
    "pose_on_surface",
    "render_view",
    "sample_command",
    "sample_state",
    "step_size_mm",
    "target_in_probe_frame",
]
