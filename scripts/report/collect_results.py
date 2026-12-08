"""Concatenate every evaluation record into one CSV, and print it wide.

    python scripts/report/collect_results.py                    # latest run of each eval
    python scripts/report/collect_results.py --all              # every run ever recorded

Each eval writes its own tidy CSV next to its JSON. This gathers them into
``results/eval/summary.csv`` so the report reads one file rather than four, and prints the
comparison table pivoted into the shape a table wants.

By default only the most recent record per eval is taken. `--all` keeps the history, which
is what you want when checking whether a number moved after a fix -- every row carries the
commit that produced it.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results/eval"))
    ap.add_argument("--all", action="store_true", help="keep every run, not just the latest")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.root / "summary.csv"

    files = sorted(args.root.glob("*/*.csv"))
    files = [f for f in files if f.name != out.name]
    if not files:
        raise SystemExit(f"no eval CSVs under {args.root} -- run the eval scripts first")
    if not args.all:
        latest: dict[str, Path] = {}
        for f in files:                      # sorted by name, so timestamp order
            latest[f.parent.name] = f
        files = sorted(latest.values())

    rows = []
    for f in files:
        with f.open() as fh:
            rows.extend(csv.DictReader(fh))
    if not rows:
        raise SystemExit("eval CSVs are empty")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} rows from {len(files)} record(s) -> {out}\n")
    for ev in sorted({r["eval"] for r in rows}):
        sub = [r for r in rows if r["eval"] == ev]
        dirty = {r["dirty"] for r in sub}
        commits = sorted({r["commit"] for r in sub})
        flag = "  [DIRTY TREE -- not reproducible]" if "True" in dirty else ""
        print(f"== {ev}   commit {' '.join(commits)}{flag}")

        groups = sorted({r["group"] for r in sub if r["group"]})
        metrics = list(dict.fromkeys(r["metric"] for r in sub))
        if not groups:                        # flat eval: just list the numbers
            for r in sub:
                print(f"     {r['metric']:34s} {r['value']}")
            print()
            continue
        table = defaultdict(dict)
        for r in sub:
            table[r["group"]][r["metric"]] = r["value"]
        used = [m for m in metrics if any(m in table[g] for g in groups)]
        w0 = max(len(g) for g in groups) + 2
        print(" " * w0 + "".join(f"{m[:12]:>14s}" for m in used))
        for g in groups:
            print(f"{g:{w0}s}" + "".join(f"{table[g].get(m, '--')[:12]:>14s}" for m in used))
        print()


if __name__ == "__main__":
    main()
