"""The atlas as an INPUT to the predictor: the dynamics model is told where it is.

    z_hat_{t+1} = P( z_{1..t}, a_{1..t}, u_1 )

The window's first-frame canonical coordinate ``u_1`` goes into the predictor's proprio
slot, held across the window -- so the *dynamics* model knows roughly where in the anatomy
it is. That is the fifth and last place an atlas can enter a world-model planner: not the
goal, not a prior on the output, not the training loss, not an index, but what the model
sees.

**Provenance.** "Autonomous Path Planning for Intercostal Robotic Ultrasound Imaging Using
Reinforcement Learning" (arXiv:2404.09927, 2024) uses a CT atlas as the RL *state*, arguing
that it turns the POMDP fully observable. It can: it has the patient's own CT and a
registration to it. Here the same slot is fed the
**population-frame** coordinate a localiser produces from the image alone -- which is what
makes it deployable, and also what makes it inherit the localiser's error. Training feeds
the true coordinate (teacher forcing), as that work feeds the registered atlas.

**What it does and does not change.** It changes the predictor, not the cost. This arm has
no coordinate head of its own, so ranking uses a frozen `PositionHead` on its `z_hat` --
exactly the cost the closed loop's `atlas` policy plans with -- and the comparison is
against the same frozen head on the *baseline* predictor's `z_hat` (the `@frozen` row of
any other checkpoint, which is `coord`'s deployable form and was missing from the table
until this arm made it necessary).

**One training run, scored twice.** Which coordinate is fed at test time is the ladder:

==============================  ===========================================================
row                             the proprio input is
==============================  ===========================================================
`input/<tag>@oracle_u@frozen`   the anchor's **true** coordinate -- what anatomical context
                                is worth to the dynamics if you had it. An upper bound.
`input/<tag>@learned_u@frozen`  the frozen head's estimate for the anchor -- deployable.
==============================  ===========================================================

If the oracle row does not beat the baseline's `@frozen` row, anatomical context does not
help the predictor and nothing downstream will rescue it. If the oracle row helps and the
learned row does not, the wall is the localiser again -- the same one every method that
consumes a read-out pose runs into.

**Trains the predictor.** `scripts/slurm/m3.sbatch` with `ARM=input`, from scratch, under
the released checkpoint's own configuration and the same pinned population as every other
arm, so the only difference between it and the control is the input.

Usage::

    python scripts/atlas/as_predictor_input.py --split val \\
        --wm results/atlas_arms/vjepa2_vitl__dino_wm/input.pt results/atlas_arms/vjepa2_vitl__dino_wm/control_l1.0.pt \\
        --json results/runs/val/task2b_atlas_integration/input.json
"""
from __future__ import annotations

from pathlib import Path

from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

METHODS = ("oracle_coord", "coord")


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--wm", type=Path, nargs="+", required=True, metavar="CKPT",
                    help="the input-arm checkpoint and the control it is read against; "
                         "scoring them in separate runs would put them on different fans")
    args = ap.parse_args()
    score(run_from(args, methods=METHODS, wm=tuple(args.wm)))


if __name__ == "__main__":
    main()
