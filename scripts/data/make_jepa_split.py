"""Freeze the train/val/test partition and lay out the JEPA data directory.

    python scripts/data/make_jepa_split.py --patients data/patients --out data/splits

Writes ``data/splits/full.json`` -- the partition plus the declared dev subset -- and the
directory skeleton the transition generator fills. Run it once; the printed digest belongs
in every training config, so a checkpoint can always be traced to the subjects it was
allowed to see.

Two schemes, and :mod:`deepusnav.splits` argues which one applies when. The short version:
a single held-out set is the stronger claim whenever it is large enough to measure with,
and at 487 subjects a 20 % test set gives a 95 % interval of +/- 0.6 mm on a quantity whose
between-subject spread is 3.1 mm. Leave-one-out is for the twelve-subject SonoGym
population, where no single held-out set is large enough and the interval has to be bought
with twelve training runs instead.

**By subject, never by frame.** Raw-pixel retrieval localises a frame to 0.9 mm against a
gallery from its own subject and to chance -- 13.8 mm -- against another's. A frame-level
split leaks the held-out anatomy so completely that a model which learned nothing but
appearance memorisation would score near-perfectly.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deepusnav.splits import HOLDOUT, LOO, SONOGYM_SUBJECTS, build, save

LAYOUT = """\
data/splits/
  split.json            the partition, the dev subset, and the digest
  transitions/          one shard per subject: (o, a, o') plus the ground truth
    <pid>.npz
  atlas/                built from TRAIN subjects only
    fold_<i>/
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patients", type=Path, default=Path("data/patients"))
    ap.add_argument("--out", type=Path, default=Path("data/splits"))
    ap.add_argument("--scheme", default=HOLDOUT, choices=[HOLDOUT, LOO])
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--require-all-targets", action="store_true", default=True,
                    help="keep only subjects with every target of the organ set; the task "
                         "is otherwise not the same task from subject to subject")
    ap.add_argument("--any-targets", dest="require_all_targets", action="store_false")
    ap.add_argument("--dev", nargs="*", default=None,
                    help="subjects used for pre-split design decisions (default: those "
                         "that already were)")
    args = ap.parse_args()

    pids, n_targets = _population(args.patients, args.require_all_targets)
    if not pids:
        raise SystemExit(f"no prepared patients under {args.patients}")
    split = build(pids, dev=args.dev, scheme=args.scheme, seed=args.seed,
                  test_frac=args.test_frac, val_frac=args.val_frac)

    for sub in ("transitions", "frames"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    for f in split.folds:
        (args.out / "atlas" / f"fold_{f.index}").mkdir(parents=True, exist_ok=True)

    digest = save(split, args.out / "split.json",
                  created=datetime.now(UTC).isoformat(timespec="seconds"),
                  patients_dir=str(args.patients),
                  n_targets_required=n_targets,
                  seed=args.seed,
                  note="split by subject; the atlas is built from train subjects only, and "
                       "design decisions were made on `dev` before the partition")

    print(LAYOUT)
    print(f"population : {len(split.patients)} subjects from {args.patients}"
          + (f" (all {n_targets} targets present)" if args.require_all_targets else ""))
    print(f"scheme     : {split.scheme}, {len(split.folds)} fold(s)")
    print(f"dev subset : {' '.join(split.dev)}   (design decisions only; pinned to train)")

    if len(split.folds) == 1:
        f = split.fold(0)
        n = len(split.patients)
        print(f"\ntrain {len(f.train):4d} ({len(f.train)/n:.0%})"
              f"   val {len(f.val):4d} ({len(f.val)/n:.0%})"
              f"   test {len(f.test):4d} ({len(f.test)/n:.0%})")
        print(f"  95 % interval on a test mean, at sigma = 3.1 mm between subjects: "
              f"+/- {1.96 * 3.1 / len(f.test) ** 0.5:.2f} mm")
        print(f"  test head: {' '.join(f.test[:12])} ...")
        overlap = sorted(set(SONOGYM_SUBJECTS) & set(f.test))
        print(f"  of SonoGym's twelve: {len(set(SONOGYM_SUBJECTS) & set(f.train))} in train, "
              f"{len(set(SONOGYM_SUBJECTS) & set(f.val))} in val, {len(overlap)} in test"
              + (f" ({' '.join(overlap)})" if overlap else ""))
        assert not (set(f.test) & set(f.train)) and not (set(f.test) & set(f.val))
        assert not set(split.dev) & set(f.test), "a dev subject reached the test set"
    else:
        print(f"\nfolds: {len(split.folds)}, one held-out subject each")
        print("  " + "  ".join(f.test[0] for f in split.folds))

    print(f"\nwrote {args.out / 'split.json'}   sha256:{digest}")
    print("\nPut that digest in every training config. A checkpoint whose split is unknown "
          "cannot be\nevaluated honestly -- there is no way to tell whether the held-out "
          "subjects were in its\ntraining set.")


def _population(patients: Path, require_all: bool) -> tuple[list[str], int]:
    """Subject ids from a prepare report if there is one, else from the directory."""
    report = patients / "prepare_report.json"
    if not report.exists():
        from deepusnav.anatomy.patient import load_population
        return [p.pid for p in load_population(patients)], 0

    r = json.loads(report.read_text())
    acc = r["accepted"]
    n_targets = max((len(a["targets"]) for a in acc), default=0)
    if require_all:
        acc = [a for a in acc if len(a["targets"]) == n_targets]
    return sorted(a["pid"] for a in acc), n_targets


if __name__ == "__main__":
    main()
