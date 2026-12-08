"""The argument surface every `scripts/atlas/` entry point shares.

Written once because the entry points must not drift in what they mean by `--split` or
`--max-fans`: two scripts that disagree on how many fans a patient contributes are two
different experiments wearing one table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .. import splits as split_lib
from ..modes import MODES, get_mode
from .scoring import Run


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", type=Path,
                    default=Path("data/out/main/latents_fans/vjepa2_vitl"),
                    help="the latent cache; must hold each fan's anchor and successors")
    ap.add_argument("--head", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__n250.pt"),
                    help="the fitted position head, for the frozen-read-out methods")
    ap.add_argument("--index", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"),
                    help="the metric head and its indexed training frames, for `retrieval`")
    ap.add_argument("--atlas", type=Path,
                    default=Path("data/out/main/atlas/spine_cpr.npz"))
    ap.add_argument("--atlas-target", type=Path,
                    default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--mode", choices=tuple(MODES), default="main")
    ap.add_argument("--split", default="val",
                    help="val while the protocol is being frozen; test exactly once")
    ap.add_argument("--only", nargs="*", default=None, metavar="PID",
                    help="score these subjects instead of the whole split")
    ap.add_argument("--dev-holdout", action="store_true",
                    help="score the forty development subjects held out of `train`")
    ap.add_argument("--max-fans", type=int, default=8000,
                    help="spread evenly over patients, never taken as a prefix")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    return ap


def run_from(args, methods: tuple, wm: tuple = ()) -> Run:
    subjects = args.only
    if args.dev_holdout:
        if subjects:
            raise SystemExit("--dev-holdout and --only name two different subject sets")
        subjects = split_lib.dev_holdout(split_lib.load(get_mode(args.mode).split))
    return Run(latents=args.latents, head=args.head, index=args.index,
               wm=tuple(wm), atlas=args.atlas,
               atlas_target=args.atlas_target, mode=args.mode, split=args.split,
               subjects=tuple(subjects) if subjects else None, max_fans=args.max_fans,
               n_boot=args.n_boot, chunk=args.chunk, device=args.device,
               methods=methods, json_out=args.json)
