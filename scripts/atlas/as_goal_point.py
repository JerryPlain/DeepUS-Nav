"""M1a -- distance from the read-out coordinate to the population L4 target.

    C(a) = || s * ( u_hat(a) - mu_L4 ) ||

``u_hat`` is a fitted head's canonical coordinate for the frame, ``mu_L4`` the training
population's mean L4 standard-view probe pose in that canonical frame, and ``s`` the
population mean number of millimetres per canonical unit -- an approximation to each
subject's own frame, because building the query patient's frame would need their CT and
deployment does not have it. `atlas_target.py` records the spread of that approximation.

**Ours.** This is the minimal atlas: the world model is untouched and only the *goal*
changes, from "does this look like an L4 image" to "is this near L4 in anatomical
coordinates". It is what `rank_position_cost.py` scores and what the closed loop's `atlas`
policy plans with.

**Trains nothing.** The head is fitted separately by `scripts/train/train_position_head.py`,
so choosing this method costs no GPU time.

Scored beside `oracle_coord`, the ceiling that removes the read-out and leaves only the
target and the cost. The gap between the two rows is the read-out's contribution and is the
number every other integration is trying to close.

Usage::

    python scripts/atlas/as_goal_point.py --split val \
        --json results/runs/val/task2b_atlas_integration/m1a_coord.json
"""

from __future__ import annotations

from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

METHODS = ("oracle_coord", "coord")


def main() -> None:
    score(run_from(parser(__doc__).parse_args(), methods=METHODS))


if __name__ == "__main__":
    main()
