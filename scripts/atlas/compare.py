"""Every atlas integration, on one set of fans, with one metric.

The per-method entry points beside this file each score one integration; this one scores
them together, which is the run whose table is reported. A difference between two
rows here is a difference between integrations, because everything from the fan sampling to
the patient-level bootstrap is shared code (`deepusnav.atlas.scoring`).

The selection happens on one-step ranking rather than in closed loop: a fan is seconds and
an episode is minutes, the metric has patient-level intervals, and the winner is what goes
forward into navigation.

Run `--list` to see the ladder, what each method consumes at deployment, and what choosing
it costs in training time.

Usage::

    python scripts/atlas/compare.py --list
    python scripts/atlas/compare.py --split val \
        --wm results/atlas_arms/vjepa2_vitl__dino_wm/m3_l1.0.pt results/atlas_arms/vjepa2_vitl__dino_wm/control_l1.0.pt \
        --json results/runs/val/task2b_atlas_integration/all.json
"""
from __future__ import annotations

import sys
from pathlib import Path

from deepusnav.atlas import INTEGRATIONS
from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

#: `retrieval` is left out: its metric head does not exist, and `rows_for` refuses it
#: rather than letting a missing method become a missing row nobody notices.
DEFAULT = ("oracle_coord", "coord", "maha", "bayes")


def show_ladder() -> None:
    for i in INTEGRATIONS:
        print(f"\n{i.key}  --  {i.title}")
        print(f"  what      {i.summary}")
        print(f"  needs     {', '.join(i.needs)}")
        print(f"  trains    {i.trains}")
        print(f"  deploy    {'yes' if i.deployable else 'NO -- upper bound only'}")
        print(f"  from      {i.provenance}")


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--list", action="store_true",
                    help="print the ladder and exit, without scoring anything")
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT),
                    choices=[i.key for i in INTEGRATIONS])
    ap.add_argument("--wm", type=Path, nargs="*", default=[], metavar="CKPT",
                    help="M3 checkpoints; pass an arm and its detached control together")
    args = ap.parse_args()
    if args.list:
        show_ladder()
        sys.exit(0)
    score(run_from(args, methods=tuple(args.methods), wm=tuple(args.wm)))


if __name__ == "__main__":
    main()
