"""Where does each controller stop reducing the error? -- the measurement behind `switch_mm`.

    PYTHONPATH=src python scripts/experiments/probe_progress_range.py \
        results/runs/val/task3_closed_loop results/runs/val/step1_frozen_wm

**Offline, from archived ledgers.** No simulator, no checkpoint; it reads the per-episode
position-error traces that every closed-loop run already writes.

Why not simply bin by current error. Conditioning on the error a policy is *at* mixes its
descent with its stationary wandering: once a controller has settled around some distance,
E[de | e] is positive below that distance and negative above it no matter how good the
controller is, so the zero crossing reports where it settles rather than where it stops
helping. Both estimators are printed and they disagree, which is the point.

The estimator used for `switch_mm` conditions on *first entry* instead: take the first step
whose error is at or below a threshold, then report the change over the following ten
steps. Each episode contributes once per threshold, episodes are averaged within a patient
before the median across patients, and the count of contributing patients is printed beside
every cell because the thresholds nearest the target are supported by the fewest.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import glob
import json

import numpy as np

THRESHOLDS = (50, 40, 30, 25, 20, 15, 10)
BINS = ((0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 70), (70, 200))


def traces(dirs: list[Path]) -> dict[str, list[tuple[str, np.ndarray]]]:
    out: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(str(d / "*.episodes.jsonl"))):
            stem = Path(f).name.replace(".episodes.jsonl", "").split("__p")[0]
            for line in open(f):
                e = json.loads(line); m = e["metrics"]
                if "ours_pos_error_trace_mm" in m:
                    out[f"{stem}:{e['policy']}"].append(
                        (m["patient_id"], np.asarray(m["ours_pos_error_trace_mm"], dtype=float)))
    return out


def patient_median(per: dict[str, list[float]], min_patients: int = 8) -> str:
    if len(per) < min_patients:
        return "     -"
    return f"{np.median([np.mean(v) for v in per.values()]):+.1f}({len(per)})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--horizon", type=int, default=10, help="steps to look ahead after first entry")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    runs = traces(args.dirs)
    if not runs:
        raise SystemExit("no ledgers found")
    L = [f"First entry below a threshold, then the change over the next {args.horizon} steps "
         f"(negative = still closing), mm:", "",
         "| row | " + " | ".join(f"<{t}" for t in THRESHOLDS) + " |",
         "|---|" + "---:|" * len(THRESHOLDS)]
    for name, eps in sorted(runs.items()):
        cells = []
        for t in THRESHOLDS:
            per = defaultdict(list)
            for pid, a in eps:
                i = np.flatnonzero(a <= t)
                if len(i) and i[0] + args.horizon < len(a):
                    per[pid].append(a[i[0] + args.horizon] - a[i[0]])
            cells.append(patient_median(per))
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    L += ["", "The same, but the best error reached within that window:", "",
          "| row | " + " | ".join(f"<{t}" for t in THRESHOLDS) + " |", "|---|" + "---:|" * len(THRESHOLDS)]
    for name, eps in sorted(runs.items()):
        cells = []
        for t in THRESHOLDS:
            per = defaultdict(list)
            for pid, a in eps:
                i = np.flatnonzero(a <= t)
                if len(i) and i[0] + args.horizon < len(a):
                    per[pid].append(a[i[0]:i[0] + args.horizon + 1].min() - a[i[0]])
            cells.append(patient_median(per))
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    L += ["", "For contrast, the estimator that conditions on the current error instead -- it "
          "reports where a policy settles, not where it stops helping:", "",
          "| row | " + " | ".join(f"{lo}-{hi}" for lo, hi in BINS) + " |", "|---|" + "---:|" * len(BINS)]
    for name, eps in sorted(runs.items()):
        per_bin = {b: defaultdict(list) for b in BINS}
        for pid, a in eps:
            for i in range(len(a) - 1):
                for b in BINS:
                    if b[0] <= a[i] < b[1]:
                        per_bin[b][pid].append(a[i + 1] - a[i]); break
        L.append(f"| {name} | " + " | ".join(patient_median(per_bin[b]) for b in BINS) + " |")

    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(text)


if __name__ == "__main__":
    main()
