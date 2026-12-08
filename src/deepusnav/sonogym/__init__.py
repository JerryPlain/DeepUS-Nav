"""SonoGym interop — read their released data without installing IsaacSim.

Everything SonoGym publishes is plain files under CC-BY-4.0, and both halves are useful
for different halves of our question:

``assets``   the anatomy: 12 subjects with CT + TotalSegmentator label map (1.5 mm,
             shared affine) + per-structure meshes + precomputed skin normals. Subject
             identity is known per directory, so this is what supports a **cross-patient**
             split.
``lerobot``  the expert demonstrations: 872 episodes x 419 frames of (ultrasound image,
             expert action) on 5 subjects — but with **no patient id recorded**, so it
             can bound what a reactive policy achieves and cannot answer a cross-patient
             question.

Use both: the expert data says how much one frame is worth on *their* observation and
task; the assets say whether that survives a patient it has not seen.
"""

from .assets import import_all, import_subject, list_subjects
from .lerobot import (
    NAV_5_MODELS,
    NAV_SINGLE_MB,
    NAV_SINGLE_NET,
    REPO_ID,
    SonoGymFrames,
    episode_split,
    load_subset,
    read_episode,
)
from .totalseg_labels import NAME_TO_ID, TOTALSEG_V2, label_id

__all__ = [
    "NAME_TO_ID",
    "NAV_5_MODELS",
    "NAV_SINGLE_MB",
    "NAV_SINGLE_NET",
    "REPO_ID",
    "TOTALSEG_V2",
    "SonoGymFrames",
    "episode_split",
    "import_all",
    "import_subject",
    "label_id",
    "list_subjects",
    "load_subset",
    "read_episode",
]
