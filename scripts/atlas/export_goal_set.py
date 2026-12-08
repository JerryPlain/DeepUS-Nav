"""Save the world model's appearance goal set as one array, so a run needs no feature cache.

    python scripts/atlas/export_goal_set.py --index checkpoints/atlas/metric_index.pt \
        --target checkpoints/atlas/atlas_target.json --out checkpoints/atlas/goal_feats_15mm.npy

The rows are exactly the ones `run_closed_loop.py` selects for `atlas_goal_image`: the bank
frames whose canonical position lies within ``--radius-mm`` of the population L4 target,
in bank order, read from the pooled feature cache the index was built from. The robot's
inference node loads the same file (`atlas_goal_feats_path`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=Path("checkpoints/atlas/metric_index.pt"))
    ap.add_argument("--target", type=Path, default=Path("checkpoints/atlas/atlas_target.json"))
    ap.add_argument("--radius-mm", type=float, default=15.0)
    ap.add_argument("--out", type=Path, default=Path("checkpoints/atlas/goal_feats_15mm.npy"))
    args = ap.parse_args()

    meta = torch.load(args.index, map_location="cpu", weights_only=False)
    target = json.loads(args.target.read_text())
    mu, scale = np.asarray(target["mu"], float), np.asarray(target["scale_mm_per_unit"], float)
    bank_u = np.asarray(meta["bank_u"], float)
    near = np.linalg.norm((bank_u - mu) * scale, axis=1) <= args.radius_mm
    rows = np.sort(np.asarray(meta["bank_rows"])[near])
    x = np.load(str(meta["features"]) + ".x.npy", mmap_mode="r")
    goals = np.asarray(x[rows], dtype=np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, goals)
    owners = np.unique(np.asarray(meta["bank_owner"])[near])
    print(f"{args.out}: {goals.shape[0]} frames from {len(owners)} training patients, {goals.shape[1]}-d")


if __name__ == "__main__":
    main()
