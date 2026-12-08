"""M3 -- the atlas inside the predictor's training loss, not on top of a frozen one.

    L = L_latent + lambda * || g( z_hat_{t+1} ) - u_{t+1} ||^2

`g` is a coordinate head trained *jointly* with the predictor, so its gradient reaches the
predictor and the representation the planner ranks with is the one being shaped. `u_{t+1}`
is the probe origin of the frame being predicted, in the `spine_cpr` canonical frame,
standardised by the training set's per-axis statistics so that lambda is dimensionless.

At planning time the cost is M1a's, with the coordinate from a different source:

    u_hat_k = g( P(z_t, a_k) ),   C(a_k) = || s * ( u_hat_k - mu_L4 ) ||

**Why this one is different in kind.** R5-R8 and R11 tried five ways of reading a position
out of a *frozen* representation -- an MLP on pooled tokens, a spatial-token head, a free
value head, a rank loss, a Bayesian level prior -- and every one landed between 0.49 and
0.55 AUC against the oracle coordinate's 0.892. Changing the read-out stopped being an
informative move. M3 is the only integration that changes what is being read from.

**Provenance.** Ours. The precedent for adding an auxiliary spatial prediction to a
navigation objective is "Learning to Navigate in Complex Environments"
(ICLR 2017, arXiv:1611.03673) -- "jointly learning the goal-driven reinforcement learning
problem with auxiliary depth prediction and loop closure classification tasks" -- and
"Reinforcement Learning with Unsupervised Auxiliary Tasks" (ICLR 2017,
arXiv:1611.05397), whose tasks "share a common representation".

The nearest ultrasound precedent is "Self-Supervised Ultrasound-Video Segmentation with
Feature Prediction and 3D Localised Loss" (arXiv:2507.18424, 2025), which attaches an
auxiliary head to a V-JEPA **predictor's** patch embeddings -- the same place this one
attaches -- and combines it as
`L = lambda * L_jepa + (1 - lambda) * L_ll` with lambda 0.25.

**The difference, stated plainly.** That head regresses the *relative* temporal,
vertical and horizontal offset between two patches of the same clip: a self-supervised
locality regulariser with no anatomy in it, evaluated on segmentation. Ours regresses an
*absolute* coordinate in the cross-patient canonical frame that the population atlas
defines, and that coordinate is not a regulariser -- it is the planner's cost. That work's
weight ratio `(1 - lambda) / lambda = 3` is why the lambda sweep here reaches 3.0.

DINO-WM (arXiv:2411.04983) deliberately does none of this; its claim is that task-agnostic
pre-trained features suffice. M3 is a departure from the baseline recipe and is reported as
one.

**Trains the predictor.** One run per lambda, plus its control. Both arms are produced by
`scripts/slurm/m3.sbatch`, which trains from scratch under the released checkpoint's own
recorded configuration so that the only difference between the arms is this loss.

**Two rows per checkpoint, and they answer different questions.**

======================  ================================  ==============================
row              the coordinate is read from            comparable to
======================  ================================  ==============================
`aux_coord/<tag>`       `z_hat`, the predicted successor  what a planner has; the closed
                                                          loop's `atlas_aux_coord` policy
`aux_coord/<tag>@true`  the encoded *real* successor     `coord` and `maha`, which read
                                                          the real frame too
======================  ================================  ==============================

The gap between them is the predictor's error, not the read-out's. Comparing across the two
without saying so is comparing across two amounts of oracle.

**Read the millimetres, not only the AUC.** Within one fan the anchor is shared, so a head
that read the *action* well and the anchor badly would still order the eight candidates --
the anchor's error is common to all of them. That is the planner's own question and not
cheating, but it is a different claim from "the representation now carries position". This
script therefore prints absolute localisation error in the query patient's own millimetres
beside every M3 row, and `action_size` -- a rule that is a function of the action alone, and
scores *below* chance -- bounds the degenerate corner from the other side.

Usage::

    python scripts/atlas/in_training_loss.py --split val \
        --wm results/atlas_arms/vjepa2_vitl__dino_wm/m3_l1.0.pt results/atlas_arms/vjepa2_vitl__dino_wm/control_l1.0.pt \
        --json results/runs/val/task2b_atlas_integration/m3.json
"""
from __future__ import annotations

from pathlib import Path

from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

#: `aux_coord` contributes no fixed row name -- its rows are named after the checkpoints, and the
#: arm label comes from what each checkpoint records rather than from its filename.
METHODS = ("oracle_coord", "coord")


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--wm", type=Path, nargs="+", required=True, metavar="CKPT",
                    help="the M3 checkpoints. Pass the arm and its --aux-coord-detach "
                         "control together: they are the comparison, and scoring them in "
                         "separate runs would put them on different fans")
    args = ap.parse_args()
    if len(args.wm) < 2:
        print("  note: only one checkpoint given. M3's claim is a *difference* from its "
              "detached control;\n  a single arm's AUC has nothing to be read against.")
    score(run_from(args, methods=METHODS, wm=tuple(args.wm)))


if __name__ == "__main__":
    main()
