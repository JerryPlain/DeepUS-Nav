"""Score a saved predictor's K-way action matching, on every split, two ways.

Scoring is cheap and training is not, so a checkpoint is re-scored rather than re-trained
whenever the question changes. Three things this reports that the in-training gate did not:

**Every split.** `train` says whether the model learned action-conditioning at all;
`val`/`test` say whether it survives an unseen patient. A model that scores well on train
and at chance on val has a generalisation problem, not a learning one, and the two want
different fixes.

**A significance interval.** The debug val split holds two patients and forty fans, so a
score is drawn from 160 assignments and its standard error is about 3.4 points. 29 % and
25 % are not distinguishable there. Reporting the score without the interval invites
reading a difference that is not in the data.

**Centred as well as raw.** Raw nearest-neighbour assignment is what a planner does, and
it is dominated by whatever the K predictions share. Centring both sets removes that and
asks only about the part that depends on the action -- the quantity the branches were
generated to teach. A model can be clearly action-conditioned and still score near chance
raw if its predictions are shrunk toward their mean.

Usage::

    python scripts/experiments/score_action_matching.py results/gates/with_branches.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from deepusnav.models.world_model import (
    LatentWorldModel,
    k_way_action_matching,
    load_weights,
)
from deepusnav.models.world_model_data import ActionStats
from deepusnav.modes import MODES, get_mode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--latents", type=Path, default=None,
                    help="the latent cache root; defaults to the checkpoint's encoder "
                         "under the mode. K-way matching needs each fan's *true* "
                         "successors, so this has to be a cache built with `--frames all` "
                         "or `--frames fans`.")
    ap.add_argument("--max-fans", type=int, default=0,
                    help="cap the candidate sets per split; 0 scores every one the cache "
                         "can answer")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    blob = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = LatentWorldModel(**blob["config"]).to(args.device)
    load_weights(model, blob["state_dict"])
    stats = ActionStats.from_dict(blob["action_stats"])
    preset = get_mode(args.mode)

    print(f"{args.checkpoint}  encoder={blob['encoder']}  "
          f"recipe={blob.get('recipe', 'dino_wm')}  "
          f"trained on {'+'.join(blob['trained_on'])}\n")
    print(f"{'split':>6} {'fans':>5} {'raw':>8} {'sigma':>7} {'centred':>9} {'sigma':>7} "
          f"{'spread':>8} {'chance':>7}")
    out = {}
    for split in args.splits:
        root = (args.latents or preset.root / "latents" / blob["encoder"]) / split
        s = k_way_action_matching(model, preset.root / "transitions" / split, root,
                                  stats, args.device, args.max_fans)
        out[split] = s
        if not s["fans"]:
            raise SystemExit(
                f"{split}: no patient could be scored -- the cache at {root} does not "
                f"hold the successors of the fans this run would score "
                f"({len(s.get('patients_skipped', []))} patients skipped). Re-cache with "
                "`--frames fans --max-frames N` where N is at least --max-fans / patients.")
        print(f"{split:>6} {s['fans']:5d} {100 * s['raw']:7.1f}% {s['raw_sigma']:+7.1f} "
              f"{100 * s['centred']:8.1f}% {s['centred_sigma']:+7.1f} "
              f"{100 * s['spread'] / s['truth_spread']:7.0f}% {100 * s['chance']:6.1f}%")
    print("\nsigma is distance from chance in standard errors; below ~2 is not a result.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
