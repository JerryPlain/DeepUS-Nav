"""M4 -- the atlas as a spatial prior over vertebral level, fused with image evidence.

    posterior(level) = image_evidence(level) * atlas_prior(level) / Z,  C(a) = -posterior(L4)

**Provenance.** The classical probabilistic-atlas construction:

    "Automated Model-Based Tissue Classification of MR Images of the Brain",
    IEEE TMI 18(10):897-908, 1999.
    doi:10.1109/42.811270

There it is `MR intensity evidence x tissue spatial prior -> tissue posterior`, for classes
intensity alone cannot separate; here it is `US evidence x lumbar spatial prior -> L1..L5
posterior`, for levels a single frame cannot separate either. The task framing -- 2D US
placed into a 3D anatomical atlas and then used for guidance -- follows Pose-GuideNet
(MICCAI 2024, arXiv:2408.09931), which does *not* do this per-level multiplication; the
multiplication is the probabilistic atlas's.

**Why it earns a row of its own.** It never regresses a coordinate, so it does not inherit
the limit every method above runs into. A five-way level decision is a coarser question:
adjacent lumbar centres are 34 mm apart against the 9 mm a fan spans.

**Scored on a ladder, because it needs a pose to look the prior up with.**
`bayes/<pose>_<evidence>` names which half is given and which is read from the frame; only
`learned_*` is deployable, and `oracle_*` bounds what the fusion could do at best.
`*_uniform` is the ablation that says how much of the method is the spatial prior alone --
with no information from the frame, the posterior *is* the prior. Reporting only the top of
the ladder would be reporting an oracle.

**Trains nothing** -- the atlas grid comes from `scripts/experiments/build_atlas.py`.
"""

from __future__ import annotations

from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

METHODS = ("oracle_coord", "bayes")


def main() -> None:
    score(run_from(parser(__doc__).parse_args(), methods=METHODS))


if __name__ == "__main__":
    main()
