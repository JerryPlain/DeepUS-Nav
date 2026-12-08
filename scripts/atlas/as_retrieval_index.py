"""Route B -- a latent atlas queried by similarity instead of by regression.

A metric head maps a frame into a space where Euclidean distance is anatomical
millimetres, and position comes from the coordinates of the nearest *indexed training
frames* rather than from a regressed coordinate. The cost is then M1a's -- the distance
from that coordinate to the population L4 target -- so a difference between this row and
`coord` is the read-out mechanism and nothing else.

**Why it is worth its own row.** The frozen-representation diagnosis rests on five
read-out families all landing in 0.49-0.55 AUC, and every one of them regresses. A
regression can answer with a coordinate no patient occupies; retrieval can only answer
with somewhere the training set has been. If retrieval scores no better, "a coordinate is
the wrong thing to read out of this representation" is out of explanations.

**Provenance.** AdLocUI (MICCAI 2022, arXiv:2209.05477) for 2D-into-3D localisation -- supervised
pretraining on slices of aligned 3D volumes, then *unsupervised* adaptation by cycle
consistency, so it is not a purely supervised method and must not be cited as one; arXiv:2412.07741
for putting probe location into a
contrastive objective for ultrasound retrieval. Both losses are contrastive; the one used
here regresses the distance itself, which has no temperature and no positive/negative
threshold to pick, and leaves the embedding in millimetres.

The head and its bank are built by `scripts/train/train_metric_head.py` and travel in one
file: an embedding is defined only against the bank it is matched to, so pairing a head
with someone else's index would be a silent wrong answer rather than a missing file.
`scripts/experiments/probe_retrieval.py` holds the raw-encoder retrieval this grew out of.

Usage::

    python scripts/atlas/as_retrieval_index.py --split val \
        --index results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt \
        --json results/runs/val/task2b_atlas_integration/retrieval.json
"""

from __future__ import annotations

from pathlib import Path

from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

METHODS = ("retrieval",)


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--wm", type=Path, nargs="*", default=[], metavar="CKPT",
                    help="R3: also retrieve with each checkpoint's *imagined* successor "
                         "(`retrieval@pred/<arm>/<ckpt>`), on the same fans as `retrieval`")
    args = ap.parse_args()
    score(run_from(args, methods=METHODS, wm=tuple(args.wm)))


if __name__ == "__main__":
    main()
