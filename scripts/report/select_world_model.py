"""Choose the primary world model from the four Step 1 val runs, by a rule fixed before the runs.

    python scripts/report/select_world_model.py results/runs/val/step1_frozen_wm

Rule: highest patient-level mean dwell@30 (at least five consecutive states within
30 mm); an exact tie goes to hit@30, then to the lower Final-5 median.
Writes ``primary.json`` beside the ledgers and prints the checkpoint stem.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_pt = importlib.util.spec_from_file_location("episodes", Path(__file__).with_name("episodes.py"))
episodes = importlib.util.module_from_spec(_pt); _pt.loader.exec_module(episodes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path,
                    help="the directory holding the four Step 1 val ledgers")
    d = ap.parse_args().run_dir
    tables = episodes.load([d])
    cands = {}
    for name, rows in tables.items():
        stem, pol = name.split(":")
        if pol != "atlas_goal_image" or "_h1__val" not in stem:
            continue
        pat = episodes.per_patient(rows)
        cands[stem.replace("step1_", "").replace("_h1__val", "")] = {
            "patients": len(pat), "episodes": len(rows),
            "dwell@30": float(np.mean([p["dwell@30"] for p in pat.values()])),
            "hit@30": float(np.mean([p["hit@30"] for p in pat.values()])),
            "final5_mm": float(np.median([p["final5_mm"] for p in pat.values()]))}
    if len(cands) != 4:
        raise SystemExit(f"expected four val runs, found {sorted(cands)}")
    n = {c["patients"] for c in cands.values()}
    if n != {42}:
        raise SystemExit(f"val runs are not all on 42 patients: { {k: v['patients'] for k, v in cands.items()} }")
    order = sorted(cands, key=lambda k: (-round(cands[k]["dwell@30"], 6), -round(cands[k]["hit@30"], 6), round(cands[k]["final5_mm"], 6)))
    out = {"primary": order[0], "rule": "dwell@30 desc, hit@30 desc, final5 asc; exact ties", "ranking": order, "candidates": cands}
    (d / "primary.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in order:
        c = cands[k]; print(f"{k:22s} dwell@30 {c['dwell@30']:.3f}  hit@30 {c['hit@30']:.3f}  final5 {c['final5_mm']:.1f}", file=sys.stderr)
    print(order[0])


if __name__ == "__main__":
    main()
