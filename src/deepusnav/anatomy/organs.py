"""Target-organ sets — the one decision that shapes every downstream experiment.

TotalSegmentator ships each of its 117 structures as a separate binary NIfTI under
``<case>/segmentations/<name>.nii.gz``.  We never need all of them: a run picks one
*organ set*, and only those files are read, merged into a small multi-label volume,
and given integer ids ``1..N`` (0 = background).

Two presets, because the abdomen-vs-spine choice is still open (see README):

``abdomen``
    Large, individually distinctive organs.  Easy to see, easy to localise from a
    single frame — which is exactly the risk: if one frame already pins the target
    down, look-ahead has nothing to buy and the headline experiment has no headroom.

``spine``
    Lumbar vertebrae.  Self-similar by construction: an image of *a* vertebra does
    not tell you *which* vertebra, so the belief is genuinely multi-modal until the
    probe moves somewhere disambiguating (the sacrum, the ribs).  Ambiguity is what
    a world model is for, so this set has headroom by design.  It is also the domain
    SonoGym works in.

``targets`` are the organs an episode may be asked to find; ``context`` structures
are carried in the label volume as well because they are what *disambiguates* a view
(and they feed the atlas), but are never themselves a goal.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OrganSet:
    name: str
    targets: tuple[str, ...]
    context: tuple[str, ...] = field(default=())

    @property
    def all_structures(self) -> tuple[str, ...]:
        """Every structure this task cares about, targets first."""
        return self.targets + self.context

    def label_id(self, structure: str) -> int:
        """The structure's **TotalSegmentator** id, as stored in the label volume.

        Volumes keep raw TotalSegmentator ids rather than a compact per-organ-set
        renumbering. Renumbering was lossy — everything outside the chosen set became
        background, so adding a context structure later meant re-importing every
        subject — and it put two id systems in play at once, which is a standing
        invitation to read a volume with the wrong one.

        An ``OrganSet`` is therefore only a *task definition* (which structures may be
        goals, which are context for the atlas), never a data format.
        """
        from ..sonogym.totalseg_labels import label_id as ts_label_id

        if structure not in self.all_structures:
            raise KeyError(f"{structure!r} is not in organ set {self.name!r}")
        return ts_label_id(structure)

    def target_ids(self) -> dict[str, int]:
        return {t: self.label_id(t) for t in self.targets}


ABDOMEN = OrganSet(
    name="abdomen",
    targets=("liver", "kidney_right", "kidney_left", "gallbladder", "spleen", "pancreas"),
    context=("stomach", "aorta", "inferior_vena_cava", "vertebrae_L1", "vertebrae_L3"),
)

SPINE = OrganSet(
    name="spine",
    targets=(
        "vertebrae_L1",
        "vertebrae_L2",
        "vertebrae_L3",
        "vertebrae_L4",
        "vertebrae_L5",
    ),
    # Unique landmarks: these are what makes a self-similar vertebra identifiable,
    # i.e. the evidence a look-ahead planner should learn to go and fetch.
    context=("sacrum", "vertebrae_T12", "hip_left", "hip_right", "kidney_left", "kidney_right"),
)

ORGAN_SETS: dict[str, OrganSet] = {s.name: s for s in (ABDOMEN, SPINE)}


def get_organ_set(name: str) -> OrganSet:
    try:
        return ORGAN_SETS[name]
    except KeyError:
        raise KeyError(f"unknown organ set {name!r}; have {sorted(ORGAN_SETS)}") from None
