#!/usr/bin/env python3
"""Create a small, deterministic view of the frozen full patient split."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

_SPLITS_SPEC = importlib.util.spec_from_file_location("deepusnav_splits", Path(__file__).parents[2] / "src" / "deepusnav" / "splits.py")
_SPLITS = importlib.util.module_from_spec(_SPLITS_SPEC)
sys.modules[_SPLITS_SPEC.name] = _SPLITS
_SPLITS_SPEC.loader.exec_module(_SPLITS)
Fold, Split, load, save = _SPLITS.Fold, _SPLITS.Split, _SPLITS.load, _SPLITS.save


def _choose(pool: list[str], n: int, seed: int) -> list[str]:
    ranked = sorted(
        pool,
        key=lambda pid: hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest(),
    )
    if n > len(ranked):
        raise ValueError(f"requested {n} subjects from a pool of {len(ranked)}")
    return sorted(ranked[:n])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--patients", type=Path, default=Path("data/patients"))
    p.add_argument("--split", type=Path, default=Path("data/splits/full.json"))
    p.add_argument("--out", type=Path, default=Path("data/splits"))
    p.add_argument("--train", type=int, default=8)
    p.add_argument("--val", type=int, default=2)
    p.add_argument("--test", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260802)
    args = p.parse_args()

    parent = load(args.split)
    fold = parent.fold(0)
    required_train = sorted(set(parent.dev) & set(fold.train))
    if len(required_train) > args.train:
        raise ValueError("--train is smaller than the number of pinned dev subjects")

    train = sorted(required_train + _choose(
        sorted(set(fold.train) - set(required_train)),
        args.train - len(required_train),
        args.seed,
    ))
    val = _choose(fold.val, args.val, args.seed + 1)
    test = _choose(fold.test, args.test, args.seed + 2)
    selected = train + val + test

    patient_view = args.out / "patients"
    patient_view.mkdir(parents=True, exist_ok=True)
    selected_set = set(selected)
    for entry in patient_view.iterdir():
        if entry.is_symlink() and entry.name not in selected_set:
            entry.unlink()
    for pid in selected:
        source = (args.patients / pid).resolve()
        if not (source / "manifest.json").exists():
            raise FileNotFoundError(f"missing prepared patient: {source}")
        link = patient_view / pid
        if link.exists() or link.is_symlink():
            if link.is_symlink() and link.resolve() == source:
                continue
            raise FileExistsError(f"refusing to replace existing path: {link}")
        link.symlink_to(source, target_is_directory=True)

    debug = Split(
        scheme=parent.scheme,
        patients=sorted(selected),
        dev=required_train,
        folds=[Fold(index=0, train=train, val=val, test=test)],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        debug, args.out / "split.json",
        purpose="small end-to-end pipeline debugging; never use for final metrics",
        parent_split=str(args.split),
    )
    for kind in ("frames", "transitions"):
        for subset in ("train", "val", "test"):
            (args.out / kind / subset).mkdir(parents=True, exist_ok=True)
    (args.out / "atlas" / "fold_0").mkdir(parents=True, exist_ok=True)

    print(json.dumps({
        "out": str(args.out),
        "train": train,
        "val": val,
        "test": test,
        "symlinked_bytes": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
