"""M1b -- the same population target, weighted by its own across-subject covariance.

    C(a) = sqrt( (u_hat - mu_L4)^T Sigma_L4^-1 (u_hat - mu_L4) )

Reads as "how many target uncertainties away" rather than "how many millimetres", which is
what a *probabilistic* atlas says rather than a mean: an offset along a direction the
population target is itself spread out in counts for less, because the target is not pinned
down there either.

**Ours**, and deliberately reported beside M1a rather than replacing it. The task's own
metric is millimetres, so a Mahalanobis cost optimises something the score does not measure;
whether that trade is worth making is the question this row answers, and it can only be
answered by running both.

**Trains nothing** -- the same head as M1a, different arithmetic over its output.
"""

from __future__ import annotations

from deepusnav.atlas.cli import parser, run_from
from deepusnav.atlas.scoring import score

METHODS = ("oracle_coord", "maha")


def main() -> None:
    score(run_from(parser(__doc__).parse_args(), methods=METHODS))


if __name__ == "__main__":
    main()
