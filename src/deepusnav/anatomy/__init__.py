"""Patient anatomy and the shared coordinate system used by the population atlas.

The package separates patient data from cross-patient alignment:

- ``patient.py`` loads CT, segmentation, affine, surface assets, and landmarks.
- ``organs.py`` and ``totalseg.py`` define structures and prepare cases.
- ``surface.py`` and ``heightmap.py`` represent the skin on which the probe moves.
- ``frame.py`` maps each patient from world millimetres to shared canonical coordinates.
- ``atlas.py`` aligns training patients and aggregates a population atlas.

The data flow is::

    patient CT/segmentation landmarks
                 -> patient-specific world-to-canonical transform
                 -> aligned anatomy and probe/frame positions
                 -> population atlas in one shared canonical grid

Each patient has a different transform, but every transform produces coordinates with the
same anatomical meaning. This transform supplies an atlas address; inferring that address
from a new ultrasound image is a separate model-layer problem.
"""

from .atlas import (
    LUMBAR_NAMES,
    PopulationAtlas,
    atlas_metrics,
    build_population_atlas,
    patient_frame,
    soft_iou,
    spatial_moments,
)
from .frame import CanonicalFrame, SpineCurveFrame, occupancy_grid
from .heightmap import NO_BODY, SurfaceHeightmap
from .organs import ABDOMEN, ORGAN_SETS, SPINE, OrganSet, get_organ_set
from .patient import PatientAsset, TargetInfo, centroid_mm, load_population
from .surface import SurfaceManifold, body_mask, fov_truncation, surface_manifold

__all__ = [
    "ABDOMEN",
    "LUMBAR_NAMES",
    "NO_BODY",
    "ORGAN_SETS",
    "SPINE",
    "CanonicalFrame",
    "OrganSet",
    "PatientAsset",
    "PopulationAtlas",
    "SpineCurveFrame",
    "SurfaceHeightmap",
    "SurfaceManifold",
    "TargetInfo",
    "atlas_metrics",
    "body_mask",
    "build_population_atlas",
    "centroid_mm",
    "fov_truncation",
    "get_organ_set",
    "load_population",
    "occupancy_grid",
    "patient_frame",
    "soft_iou",
    "spatial_moments",
    "surface_manifold",
]
