"""One-step action ranking: the selection metric, with the planner taken out.

This is the task question compressed to a single step -- *of these K actions, which one
moves the probe closer to L4?* -- and it is what a world model has to answer thousands of
times inside a planner. Scoring it directly, offline, has three advantages over reading it
off a closed-loop run:

* a closed-loop score mixes the model, the cost, the planner and the planner's
  hyper-parameters. Here only the model and the cost are in play, so a difference can be
  attributed;
* it is deterministic and it runs on stored data in seconds, which is what makes a sweep
  of ablations and a patient-count curve affordable at all;
* the candidate sets already exist. They are the counterfactual branch fans, generated for
  exactly this.

Not a replacement for closed loop. A single step never tests compounding error over a
horizon, and the fans are drawn uniformly rather than from the states a policy would
actually reach.

**Two knobs, and they answer different questions.**

``--true-next`` replaces the predictor's ``ẑ(a)`` with the frame that actually resulted.
Whatever is left is the *cost*, measured with the predictor removed -- the ceiling any
predictor could reach under this way of reading the latents. A predictor cannot be blamed
for a cost that scores at chance with perfect prediction, and it cannot be credited for
one either.

``--readouts`` is the way of reading. ``l2`` is what both published baselines plan with;
the others each remove one thing that could be drowning the pose signal. See
:func:`deepusnav.ranking.readout` for what each one assumes.

**Where the numbers may honestly be read.** `image_goal` needs a picture of the goal, and
on a held-out patient that picture does not exist -- it is rendered from the patient's own
segmentation. Every arm here that uses ``goals/`` is therefore an **oracle upper bound**
for a deployable method, not a deployable number.

Usage::

    # the cost, with the predictor taken out, on the development hold-out
    python scripts/experiments/rank_actions.py --mode main --splits train --dev-holdout \\
        --latents data/out/main/latents_wm/vjepa2_vitl --true-next

    # a trained predictor, every readout
    python scripts/experiments/rank_actions.py results/grid/*.pt --mode main --splits val
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.models.world_model import LatentWorldModel, load_weights
from deepusnav.models.world_model_data import ActionStats, CachedLatents
from deepusnav.modes import MODES, get_mode
from deepusnav.ranking import (
    READOUTS,
    Scoreboard,
    iter_shards,
    readout,
    reliable,
)


def load_goal(goals: Path, pid: str, device: str) -> torch.Tensor:
    return torch.from_numpy(
        np.load(goals / f"{pid}.npy").astype(np.float32)).to(device)


@torch.no_grad()
def score(split: str, preset, args, checkpoints: list[Path]) -> dict:
    """Every arm, on one shared set of fans."""
    latents = Path(args.latents) / split if args.latents else None
    only = split_lib.dev_holdout(split_lib.load(preset.split)) if args.dev_holdout else args.only

    models = []
    for path in checkpoints:
        blob = torch.load(path, map_location=args.device, weights_only=False)
        model = LatentWorldModel(**blob["config"]).to(args.device)
        load_weights(model, blob["state_dict"])
        model.eval()
        root = latents or preset.root / "latents" / blob["encoder"] / split
        models.append((path.stem, model, ActionStats.from_dict(blob["action_stats"]), root))

    root = latents or (models[0][3] if models else None)
    if root is None:
        raise SystemExit("--latents is required when no checkpoint is given")
    cache = CachedLatents(root)
    goals = root / "goals"
    if not goals.exists():
        raise SystemExit(f"{goals} missing -- re-run cache_latents.py with --goals")

    board = Scoreboard()
    rng = np.random.default_rng(0)
    shards = iter_shards(preset.root / "transitions" / split, only=only,
                         available=cache.patients, max_fans=args.max_fans)
    for pid, _batch, fans in shards:
        z_goal_raw = load_goal(goals, pid, args.device)
        if args.true_next:
            try:
                cache.rows(pid, fans[0].next_index[:1])
            except KeyError:
                raise SystemExit(
                    f"--true-next needs the successor frames and {root} holds only the "
                    "anchors. Re-cache this split with `--frames all`.") from None
        for fan in fans:
            # The same fan scored against position error alone as well. A coordinate cost
            # has no rotation term at all, so a table that mixes the two reads a
            # structural handicap as a difference between methods; both columns are
            # reported and `rank_position_cost.py` uses the same `|pos_only` suffix.
            position_only = dataclasses.replace(
                fan, truth=_batch.next_pos_error_mm[fan.edges])
            z_now_raw = cache.gather(pid, np.array([fan.anchor]))[0].to(args.device)
            if args.true_next:
                z_next = cache.gather(pid, fan.next_index).to(args.device)
                for name in args.readouts:
                    c = readout(name, z_next, z_goal_raw, z_now_raw).cpu().numpy()
                    board.add(f"true/{name}", fan, c)
                    board.add(f"true/{name}|pos_only", position_only, c)
            for stem, model, stats, _ in models:
                # Compare in the space the model was *trained* to predict in. The
                # V-JEPA 2-AC recipe carries `normalize_reps`, so its `predicted` comes
                # back layer-normed while the cached goal on disk is raw -- measuring one
                # against the other is a unit mismatch, and it is the recipe-specific half
                # of a two-recipe comparison. DINO-WM's `_norm` is the identity.
                z_goal, z_now = model._norm(z_goal_raw), model._norm(z_now_raw)
                action = torch.from_numpy(stats.normalize(fan.actions))
                action = action[:, None].expand(-1, 2, -1).to(args.device)
                # The successor frame is only a placeholder for the window's second slot;
                # the prediction is read from the first, so no future information reaches it.
                window = z_now[None, None].expand(len(fan), 2, -1, -1)
                z_hat = model(window, action).predicted[:, -1]
                for name in args.readouts:
                    c = readout(name, z_hat, z_goal, z_now).cpu().numpy()
                    board.add(f"{stem}/{name}", fan, c)
                    board.add(f"{stem}/{name}|pos_only", position_only, c)
            # A model that predicts no change scores every action identically, so its
            # ranking is arbitrary -- the floor any cost has to clear.
            c = rng.random(len(fan))
            board.add("random", fan, c)
            board.add("random|pos_only", position_only, c)
            # **The control the predicted arms need.** A predictor whose output is shrunk
            # towards the conditional mean -- these span 12-18 % of the true successors'
            # spread -- makes the distance to any fixed goal depend mostly on how far the
            # candidate sits from that mean, which is monotone in the size of the action.
            # So "prefer the biggest step" is a policy that uses no image, no goal and no
            # model, and if it matches a cost's Top-1 then that Top-1 is not evidence
            # about the cost. Both signs are scored because which one helps depends on
            # whether the probe usually starts far from the target.
            size = np.linalg.norm(fan.actions, axis=1)
            board.add("action_size", fan, -size)
            board.add("action_size|pos_only", position_only, -size)
            board.add("action_size_small", fan, size)
            board.add("action_size_small|pos_only", position_only, size)
    return board.table(n_boot=args.n_boot)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*", type=Path)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--splits", nargs="*", default=["val"])
    ap.add_argument("--true-next", action="store_true",
                    help="also score the readouts on the TRUE successor latents, taking "
                         "the predictor out of the equation. Needs `--frames all`.")
    ap.add_argument("--readouts", nargs="*", default=["l2"], choices=READOUTS)
    ap.add_argument("--only", nargs="*", default=None, metavar="PID",
                    help="score exactly these patients")
    ap.add_argument("--dev-holdout", action="store_true",
                    help="score `splits.dev_holdout()` -- the training subjects reserved "
                         "for method development. Keeps val/test unread while a method is "
                         "still being chosen.")
    ap.add_argument("--max-fans", type=int, default=0,
                    help="cap the candidate sets per split, spread evenly over patients")
    ap.add_argument("--latents", type=Path, default=None,
                    help="the latent cache root; defaults to the checkpoint's encoder")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    preset = get_mode(args.mode)
    out: dict = {}
    header = (f"{'arm':>34} {'split':>6} {'fans':>7} {'pat':>4} {'top-1':>8} "
              f"{'excess 95% CI':>18} {'AUC':>7} {'r_within':>19} {'r_btw':>7}")
    print(header)
    print("-" * len(header))
    for split in args.splits:
        table = score(split, preset, args, args.checkpoints)
        out[split] = table
        for name, s in table.items():
            lo, hi = s["top1_ci"]
            rlo, rhi = s["r_within_ci"]
            # `?` rather than `*` when the patient sample cannot support an interval:
            # a two-patient bootstrap produces a narrow one, which reads as confidence.
            star = "?" if not reliable(s) else ("*" if rlo > 0 or rhi < 0 else " ")
            print(f"{name:>34} {split:>6} {s['fans']:7d} {s['patients']:4d} "
                  f"{100 * s['top1']:7.1f}% "
                  f"[{100 * (lo - s['chance_top1']):+6.2f},{100 * (hi - s['chance_top1']):+6.2f}]pp "
                  f"{s['auc']:7.3f} "
                  f"{s['r_within']:+7.4f}[{rlo:+.3f},{rhi:+.3f}]{star}"
                  f"{s['r_between']:+7.3f}")
    print("\nchance top-1 = 1/K. Intervals are 95 % patient-level bootstrap; `excess` is "
          "top-1 minus chance,\nso an interval containing 0 is a null result. `*` marks a "
          "within-fan correlation whose interval\nexcludes 0 -- the only scale a planner's "
          "decision rests on. `r_btw` is between fans: knowing\nroughly where you are, "
          "which is not the same question. `?` means too few patients to resample: the\n"
          "interval is arithmetic, not evidence.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
