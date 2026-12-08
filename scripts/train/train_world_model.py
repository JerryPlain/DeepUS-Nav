"""Train the action-conditioned predictor on cached latents, with its two sanity gates.

Two runs must happen before any number from this model is worth reading, and both are
here rather than in a notebook because both are easy to skip and expensive to skip:

``--overfit N``
    Fit N windows until the loss collapses. The frames in a window are fixed uint8 arrays,
    so their speckle is memorisable and the floor really is near zero. A run that cannot
    reach it has a bug -- in the model, the assembly or the loader -- and no amount of data
    will fix it. This is a test of the code, not of the science.

``--branch-gate``
    Does the predictor use the action at all? Not answerable by shuffling actions during
    training, which is what this script did first and which was uninformative for a
    reason worth writing down: in a rollout, every visual history occurs **once**, so the
    history alone already determines the target and the action is redundant. A model that
    ignores it loses nothing, and a shuffled-action control therefore matches the honest
    run however well or badly either does. Measured on debug: 0.95368 against 0.95625.

    The branch fans are the data where that degeneracy does not hold -- one anchor, K
    actions, K different outcomes, so *only* the action separates them. The gate predicts
    `z-hat` for each of the K actions from the same anchor and asks which true successor
    each prediction is closest to. Chance is `1/K`. A predictor at chance is predicting
    "the next frame resembles the last", which scores respectably on latent MSE and is
    worthless for ranking candidate actions -- the one thing this model exists to do.

On full data the honest loss does *not* go to zero, and should not be read as failure:
speckle is redrawn every frame on purpose (frozen speckle would be a position fingerprint
and would wreck the cross-patient claim), so part of the target is unpredictable by
construction. Measured on debug, roughly 62 % of the latent distance an action produces is
at the speckle floor. Latent loss is a diagnostic here, never the selection metric.

Usage::

    python scripts/train/train_world_model.py --overfit 16 --epochs 300
    python scripts/train/train_world_model.py --branches --shuffle-actions
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from deepusnav.models.world_model import (
    LatentWorldModel,
    k_way_action_matching,
    load_weights,
)
from deepusnav.models.world_model_data import (
    ActionStats,
    BranchWindowDataset,
    CachedLatents,
    FrameCoordinates,
    USTrajDataset,
    shard_paths,
)
from deepusnav import splits as split_lib
from deepusnav.modes import MODES, get_mode


def collate(items: list[dict], cache: CachedLatents,
            coords: FrameCoordinates | None = None, input_coord: bool = False) -> dict:
    """Replace each window's pixels with its cached latents, keeping everything else.

    When a coordinate cache is given, every window also carries the anatomy coordinate of
    each of its frames -- looked up with the *same* ``(patient, frame_index)`` pair that
    fetched the latent, in the same expression, so the two cannot come from different
    frames without this line being wrong on its face.
    """
    frames = [(i["patient"], i["frame_index"].numpy()) for i in items]
    batch = {"visual": torch.stack([cache.gather(p, f) for p, f in frames]),
             "action": torch.stack([i["action"] for i in items]),
             "patient": [i["patient"] for i in items]}
    if coords is not None:
        batch["coord"] = torch.stack([coords.gather(p, f) for p, f in frames])
        if input_coord:
            # The window's *first* frame, held across every frame in it. At plan time only
            # the frame being planned from has a measured coordinate -- the rest are
            # imagined -- so training sees exactly the input pattern inference will.
            t = batch["coord"].shape[1]
            batch["proprio"] = batch["coord"][:, :1].expand(-1, t, -1).contiguous()
    return batch


def interleave(loaders: list) -> list:
    """One epoch's batches, taken round-robin so every step sees both window kinds.

    Concatenating instead would put all the rollout windows first and all the branch
    windows last, and the optimiser would spend the end of each epoch being told only
    what branches teach.
    """
    iterators = [iter(loader) for loader in loaders]
    batches, alive = [], list(range(len(iterators)))
    while alive:
        for i in list(alive):
            try:
                batches.append(next(iterators[i]))
            except StopIteration:
                alive.remove(i)
    return batches


def run_epoch(model, loaders, optimiser, device, *, shuffle_actions: bool,
              shuffle_coords: bool, generator: torch.Generator) -> tuple[float, float | None]:
    """``(mean total loss, mean auxiliary coordinate loss)``; the second is None off M3.

    Both are reported because the total is not readable on its own once lambda is nonzero:
    a run whose latent term crept up while its coordinate term collapsed would show a
    falling total and would be the opposite of what M3 is for.
    """
    model.train()
    total, coord_total, seen = 0.0, 0.0, 0
    for batch in interleave(loaders):
        visual = batch["visual"].to(device)
        action = batch["action"].to(device)
        # A batch carries `coord` whenever the coordinate cache is open, which the input
        # arm needs for its proprio; only an arm with a head can take it as a *target*.
        coord = (batch["coord"].to(device)
                 if "coord" in batch and model.coord_head is not None else None)
        proprio = batch["proprio"].to(device) if "proprio" in batch else None
        if model.proprio_dim != 1 and proprio is None:
            raise SystemExit(
                "the predictor takes a coordinate input but this batch carries none; the "
                "atlas-as-input arm would train with its atlas missing")
        if model.coord_head is not None and coord is None:
            # The model tolerates this -- inference has no ground truth -- so the run that
            # would be wrong has to catch it here. A training epoch with a head and no
            # targets is an M3 run that quietly became the baseline.
            raise SystemExit(
                "a coordinate head is built but this batch carries no targets; the "
                "auxiliary loss would be skipped and the run would still be labelled M3")
        if shuffle_actions:
            # Permute across the batch, not within a window: each window keeps a coherent
            # action *sequence*, it is simply the wrong one. Shuffling within would also
            # destroy the sequence's own statistics and confound the comparison.
            #
            # Only meaningful with --branches. On rollout windows the control is vacuous
            # (each history occurs once, so the action is redundant and permuting it costs
            # nothing -- measured at 0.95368 honest against 0.95625 shuffled). On branch
            # windows one anchor carries K actions and K targets, so a permuted action
            # leaves the model predicting the per-anchor mean and pinned at that residual,
            # which on the debug split is 0.705 against the 0.144 an honest run reaches.
            action = action[torch.randperm(len(action), generator=generator)]
        if shuffle_coords:
            # **The wrong-atlas control.** Same head, same lambda, same parameters, same
            # windows, same number of steps -- the coordinate a window is asked to predict
            # is simply another window's. Permuted across the batch like the action above,
            # so each window still gets a coherent coordinate *trajectory* through the
            # anatomy; what is removed is only its correspondence to the frame that was
            # rendered. Without it, "the auxiliary loss helped" cannot be separated from
            # "a second regression head and its gradient helped", which is a claim about
            # regularisation and not about anatomy.
            #
            # The proprio slot is permuted with the same draw, so the input arm's control
            # is the same control: whatever the atlas feeds, it is fed the wrong one.
            order = torch.randperm(len(coord), generator=generator)
            coord = coord[order]
            if proprio is not None:
                proprio = proprio[order]
        out = model(visual, action, proprio=proprio, coord=coord)
        optimiser.zero_grad(set_to_none=True)
        out.loss.backward()
        optimiser.step()
        total += out.loss.detach().item() * len(visual)
        if out.coord_loss is not None:
            coord_total += out.coord_loss.detach().item() * len(visual)
        seen += len(visual)
    return (total / max(seen, 1),
            coord_total / max(seen, 1) if model.coord_head is not None else None)


@torch.no_grad()
def evaluate(model, loaders, device) -> float:
    model.eval()
    total, seen = 0.0, 0
    for batch in interleave(loaders if isinstance(loaders, list) else [loaders]):
        out = model(batch["visual"].to(device), batch["action"].to(device),
                    proprio=batch["proprio"].to(device) if "proprio" in batch else None,
                    coord=(batch["coord"].to(device)
                           if "coord" in batch and model.coord_head is not None else None))
        total += out.loss.item() * len(batch["visual"])
        seen += len(batch["visual"])
    return total / max(seen, 1)


def run_signature(args) -> dict:
    """What a snapshot must agree with before it is resumed.

    Resuming a different run -- another lambda, another population, another seed -- would
    finish it under this run's name. So the arguments that define the run travel with the
    snapshot and are compared, and a mismatch refuses rather than continues.
    """
    keys = ("mode", "encoder", "recipe", "n_frames", "frameskip", "branches", "dropout",
            "epochs", "windows_per_epoch", "batch_size", "lr", "warmup", "seed",
            "aux_coord", "aux_coord_detach", "input_coord", "coord_frame",
            "holdout_dev", "overfit", "shuffle_actions", "shuffle_coords")
    sig = {k: getattr(args, k) for k in keys}
    for k in ("latents", "patients_file", "init", "coords"):
        v = getattr(args, k)
        sig[k] = str(v) if v is not None else None
    return sig


def write_snapshot(path: Path, *, model, optimiser, schedule, generator, epoch: int,
                   history: list, coord_history: list, signature: dict) -> None:
    """Atomically: a snapshot half-written when the node dies is worse than none."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                "schedule": schedule.state_dict(), "generator": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (torch.cuda.get_rng_state_all()
                             if torch.cuda.is_available() else None),
                "epoch": epoch, "history": history, "coord_history": coord_history,
                "signature": signature}, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--encoder", default="dinov2_vits14")
    ap.add_argument("--recipe", choices=("dino_wm", "vjepa2_ac"), default="dino_wm",
                    help="which published training objective; the encoder is chosen "
                         "separately, so the two can be crossed")
    ap.add_argument("--n-frames", type=int, default=None,
                    help="DINO-WM: 4 (H + 1). V-JEPA 2-AC: 8, its released config")
    ap.add_argument("--frameskip", type=int, default=1)
    ap.add_argument("--overfit", type=int, default=0,
                    help="fit this many windows only; 0 trains on the split")
    ap.add_argument("--shuffle-actions", action="store_true",
                    help="train against permuted actions -- informative only together "
                         "with --branches; see the module docstring")
    ap.add_argument("--branch-gate", action="store_true",
                    help="after training, score K-way action matching on the branch fans")
    ap.add_argument("--dropout", type=float, default=0.1,
                    help="upstream's 0.1; use 0 for an overfit run, where it fights the test")
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--gate-fans", type=int, default=0,
                    help="cap the fans the branch gate scores per split; 0 uses all")
    ap.add_argument("--branches", action="store_true",
                    help="train on branch edges as well; without this the action carries "
                         "no gradient (see --branch-gate)")
    ap.add_argument("--save", type=Path, default=None, help="write the trained weights here")
    ap.add_argument("--checkpoint-every", type=int, default=5, metavar="EPOCHS",
                    help="write a resumable snapshot beside --save this often; a rerun "
                         "with the same --save continues from it. 0 disables")
    ap.add_argument("--overwrite", action="store_true",
                    help="retrain even if --save already exists. Without this a finished "
                         "run is never redone: the weights are loaded and only the gate "
                         "and the report are (re)produced")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--windows-per-epoch", type=int, default=0,
                    help="sample this many training windows an epoch instead of every "
                         "one; 0 uses the whole set. Split between the rollout and "
                         "branch sets in proportion to their sizes, so the mix is "
                         "unchanged, and redrawn each epoch.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None,
                    help="peak learning rate; defaults to the recipe's own")
    ap.add_argument("--warmup", type=float, default=None,
                    help="fraction of epochs spent warming up; defaults to the recipe's")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-patients", type=int, default=0,
                    help="refuse to start unless the cache holds at least this many "
                         "patients. A job chained after a cache with afterany would "
                         "otherwise train quietly on whatever happened to finish.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--patients-file", type=Path, default=None, metavar="TXT",
                    help="one subject id a line: train on exactly these and fail if any is "
                         "missing from the cache. Arms that are meant to differ in one "
                         "thing must not differ in their population, and a cache that is "
                         "still being built hands a different set to a job that starts ten "
                         "minutes later -- silently, and in a way no output shows")
    ap.add_argument("--init", type=Path, default=None, metavar="CKPT",
                    help="start from this checkpoint's weights instead of from scratch. "
                         "What makes M3 a statement about *the selected* predictor rather "
                         "than about a differently-trained one: the baseline row, the M3 "
                         "row and the control row are then the same model, continued "
                         "three ways. The coordinate head is new either way -- the "
                         "released checkpoints have none -- and every other tensor must "
                         "match, so a checkpoint from another recipe fails here")
    ap.add_argument("--holdout-dev", action="store_true",
                    help="train on `dev_pool` only, leaving the forty `dev_holdout` "
                         "subjects unseen. Needed whenever a checkpoint's own read-out is "
                         "going to be *selected* on something -- lambda, an architecture "
                         "-- because the frozen-head methods it is compared against were "
                         "fitted the same way, and because selecting on val would spend "
                         "the split the final numbers come from")
    ap.add_argument("--aux-coord", type=float, default=0.0, metavar="LAMBDA",
                    help="M3: add lambda * MSE(coord_head(z_hat), u_next) to the loss, so "
                         "the atlas shapes the predictor's representation instead of "
                         "being read off a frozen one. 0 disables the head entirely")
    ap.add_argument("--input-coord", action="store_true",
                    help="atlas as an INPUT: feed each window's first-frame canonical "
                         "coordinate into the predictor's proprio slot, held across the "
                         "window. Teacher-forced with the true coordinate, as "
                         "arXiv:2404.09927 feeds a registered atlas as RL state; scored "
                         "later with both the true and the localiser's coordinate. May be "
                         "combined with --aux-coord")
    ap.add_argument("--aux-coord-detach", action="store_true",
                    help="M3's control: fit the same head on the same windows for the "
                         "same steps, but cut the gradient into the predictor. Run it at "
                         "the same --aux-coord as M3; the two then differ in one thing")
    ap.add_argument("--shuffle-coords", action="store_true",
                    help="the WRONG-ATLAS control: permute the coordinate targets (and the "
                         "proprio input) across the batch, so the auxiliary task keeps its "
                         "head, its lambda, its parameters and its gradient and loses only "
                         "the anatomy. Required before an --aux-coord gain can be "
                         "attributed to the atlas rather than to having a second head")
    ap.add_argument("--coord-frame", default="spine_cpr",
                    help="which canonical frame the auxiliary target is expressed in")
    ap.add_argument("--coords", type=Path, default=None,
                    help="the coordinate cache; defaults to "
                         "<mode root>/coords/<coord-frame>")
    ap.add_argument("--latents", type=Path, default=None,
                    help="the latent cache to train on; defaults to "
                         "<mode root>/latents/<encoder>")
    args = ap.parse_args()

    # The two published objectives, each as its publication and released config specify.
    # Kept as data rather than as branches so that "which recipe" is one recorded string,
    # and so that crossing an encoder with the other method's objective costs nothing.
    RECIPES = {
        # latent MSE, teacher forcing only, raw features (`visual_world_model.py:229`)
        # `predictor_lr: 5e-4`, constant (conf/train.yaml). No warmup upstream.
        "dino_wm": {"loss_kind": "mse", "auto_steps": 0, "normalize_reps": False,
                    "depth": 6, "heads": 16, "mlp_dim": 2048, "n_frames": 4,
                    "lr": 5e-4, "warmup": 0.0},
        # latent L1 + a two-step autoregressive term, both on layer-normed features
        # (`droid-256px-8f.yaml`: loss_exp 1.0, auto_steps 2, normalize_reps true;
        # pred_depth 24, pred_num_heads 16). Eight frames, the released setting.
        # `lr: 4.25e-4`, `warmup: 15` of `epochs: 315` (~5 %), annealed to `final_lr: 0`.
        # A 310 M predictor at 1e-3 with no warmup was the likely reason its overfit gate
        # did not collapse, so the schedule travels with the recipe rather than being a
        # flag someone remembers to pass.
        "vjepa2_ac": {"loss_kind": "l1", "auto_steps": 2, "normalize_reps": True,
                      "depth": 24, "heads": 16, "mlp_dim": 4096, "n_frames": 8,
                      "checkpointing": True, "lr": 4.25e-4, "warmup": 0.05},
    }
    recipe = dict(RECIPES[args.recipe])
    n_frames = args.n_frames if args.n_frames is not None else recipe.pop("n_frames")
    recipe.pop("n_frames", None)
    args.n_frames = n_frames
    if args.lr is None:
        args.lr = recipe.pop("lr")
    recipe.pop("lr", None)
    if args.warmup is None:
        args.warmup = recipe.pop("warmup")
    recipe.pop("warmup", None)

    torch.manual_seed(args.seed)
    preset = get_mode(args.mode)
    transitions = preset.root / "transitions"
    latents = args.latents or preset.root / "latents" / args.encoder

    cache = CachedLatents(latents / "train")
    n_patches, feature_dim = cache.shape
    # Train on exactly the patients the cache can answer for. A cache is built patient by
    # patient and resumes, so a run started against a half-built one would otherwise die
    # on the first window of the first missing patient -- or, if the split were reordered,
    # train on a different set than it reported.
    pids = cache.patients
    if args.patients_file:
        wanted = [line.strip() for line in args.patients_file.read_text().splitlines()
                  if line.strip() and not line.startswith("#")]
        absent = sorted(set(wanted) - set(pids))
        if absent:
            raise SystemExit(
                f"{args.patients_file} names {len(wanted)} subjects; {len(absent)} of them "
                f"are not in {latents / 'train'} (first: {absent[:5]}). Finish the cache, "
                "or write a file naming the set that exists -- training on 'whatever was "
                "ready' is how two arms end up with different populations.")
        pids = [p for p in pids if p in set(wanted)]
        print(f"--patients-file: {len(pids)} subjects, pinned")
    if args.holdout_dev:
        pool = set(split_lib.dev_pool(split_lib.load(preset.split)))
        kept = [p for p in pids if p in pool]
        if not kept:
            raise SystemExit(
                f"--holdout-dev leaves nothing to train on: none of the {len(pids)} "
                f"cached patients is in dev_pool. Wrong split file, or a cache built "
                "from the holdout.")
        print(f"--holdout-dev: {len(kept)} of {len(pids)} cached patients "
              f"({len(pids) - len(kept)} held out)")
        pids = kept
    if args.min_patients and len(pids) < args.min_patients:
        raise SystemExit(
            f"{latents / 'train'} holds {len(pids)} patients, fewer than the "
            f"{args.min_patients} this run asked for. Training on a part-built cache "
            "would report a full-scale number from a fraction of the population; "
            "finish the cache and resubmit.")
    stats = ActionStats.fit(shard_paths(transitions / "train", pids))

    init_blob, init_meta = None, None
    if args.init:
        init_blob = torch.load(args.init, map_location="cpu", weights_only=False)
        # **Before the loaders, not after.** The action statistics have to come from the
        # checkpoint, or every action in a continued run is on a different scale from the
        # weights that learned to read it -- and the datasets normalise at construction,
        # so replacing `stats` later would change only what gets saved.
        stats = ActionStats.from_dict(init_blob["action_stats"])
        init_meta = {"path": str(args.init), "recipe": init_blob.get("recipe"),
                     "encoder": init_blob.get("encoder"),
                     "patients": len(init_blob.get("fitted_on") or []) or None}
        print(f"continuing from {args.init} "
              f"({init_blob.get('recipe')}/{init_blob.get('encoder')}), "
              "action statistics taken from the checkpoint")

    if args.shuffle_coords and not (args.aux_coord or args.input_coord):
        raise SystemExit(
            "--shuffle-coords with neither --aux-coord nor --input-coord: there is no "
            "atlas in this run to make wrong, and the flag would name a control that the "
            "run does not implement")
    coords = None
    if args.aux_coord or args.input_coord:
        coord_root = args.coords or preset.root / "coords" / args.coord_frame
        coords = FrameCoordinates(coord_root / "train")
        # The auxiliary loss must cover every patient the latent cache covers. A patient
        # present in one and absent from the other would either crash mid-epoch or, worse,
        # quietly train part of the population without the supervision the run is named
        # after.
        missing = sorted(set(pids) - set(coords.patients))
        if missing:
            raise SystemExit(
                f"{coord_root / 'train'} has no coordinates for {len(missing)} of the "
                f"{len(pids)} patients being trained on (first: {missing[:5]}). Run "
                f"scripts/data/cache_coordinates.py --mode {args.mode} "
                f"--frame {args.coord_frame} first.")
        if coords.frame and coords.frame != args.coord_frame:
            raise SystemExit(
                f"{coord_root} was written in the {coords.frame!r} frame but this run "
                f"asked for {args.coord_frame!r}. The same probe pose has different "
                "coordinates in each; they are not interchangeable.")

    # DINO-WM packs an action with every frame; V-JEPA 2-AC conditions on the n-1
    # transitions. `assemble` needs one action per frame either way, so the exit action is
    # supplied for both -- it is excluded from the loss, and taking the real one rather
    # than a pad keeps rollout-time behaviour identical to training.
    # `collate` swaps every window's pixels for its cached latents, so decoding the
    # pixels at all would be 200 GB of RAM spent on arrays that are immediately dropped.
    rollouts = USTrajDataset(transitions / "train", n_frames=args.n_frames,
                             frameskip=args.frameskip, exit_action=True, stats=stats,
                             pids=pids, with_images=False)
    if args.overfit:
        picked = torch.randperm(len(rollouts),
                                generator=torch.Generator().manual_seed(args.seed))
        rollouts = Subset(rollouts, picked[:args.overfit].tolist())
    sets = {"rollout": rollouts}
    if args.branches:
        sets["branch"] = BranchWindowDataset(transitions / "train", stats=stats,
                                             pids=pids, with_images=False)
    # A window budget, not an epoch count, is what makes the two recipes comparable at
    # this scale. The V-JEPA 2-AC predictor is 310 M parameters over 8-frame windows and
    # runs ~20x slower a window than DINO-WM's 52 M over 4; giving both "100 epochs" would
    # hand one of them twenty times the optimiser steps and call the difference a recipe.
    # `--windows-per-epoch` fixes what each sees, and the split across the two window
    # kinds keeps their ratio -- which `interleave` relies on -- exactly as it was.
    total_windows = sum(len(d) for d in sets.values())
    loaders = []
    for d in sets.values():
        share = (max(1, round(args.windows_per_epoch * len(d) / max(total_windows, 1)))
                 if args.windows_per_epoch else 0)
        sampler = (RandomSampler(d, replacement=False, num_samples=min(share, len(d)))
                   if share else None)
        loaders.append(DataLoader(d, batch_size=args.batch_size,
                                  shuffle=sampler is None, sampler=sampler,
                                  collate_fn=lambda items: collate(
                                      items, cache, coords, args.input_coord)))

    coord_cfg = {"coord_dim": 3 if args.aux_coord else 0,
                 "coord_weight": args.aux_coord,
                 "coord_detach": bool(args.aux_coord_detach),
                 "proprio_dim": 3 if args.input_coord else 1}
    model = LatentWorldModel(feature_dim=feature_dim, n_patches=n_patches,
                             n_frames=args.n_frames, dropout=args.dropout,
                             action_dim=3 * args.frameskip,
                             **recipe, **coord_cfg).to(args.device)
    if coords is not None:
        # Over the training patients only, and over whole patients rather than over the
        # sampled windows: a per-epoch resample would move the standardisation with it and
        # make the reported coordinate loss incomparable between epochs.
        mean, std = coords.statistics(pids)
        if model.coord_head is not None:
            model.coord_head.set_normalisation(mean.to(args.device), std.to(args.device))
            print(f"aux coord: lambda={args.aux_coord} frame={args.coord_frame} "
                  f"{'DETACHED (control arm)' if args.aux_coord_detach else 'into predictor'}"
                  f"{'   [COORDS SHUFFLED -- wrong-atlas control]' if args.shuffle_coords else ''}"
                  f"   u mean {mean.tolist()} std {std.tolist()}")
        if args.input_coord:
            model.set_proprio_normalisation(mean.to(args.device), std.to(args.device))
            print(f"input coord: the window's first-frame {args.coord_frame} coordinate, "
                  "held, into the proprio slot")
    if init_blob is not None:
        shape_of = {k: tuple(v.shape) for k, v in init_blob["state_dict"].items()}
        clash = {k: (shape_of[k], tuple(v.shape))
                 for k, v in model.state_dict().items()
                 if k in shape_of and shape_of[k] != tuple(v.shape)}
        if clash:
            raise SystemExit(
                f"{args.init} does not have this model's shapes: {list(clash)[:6]} "
                f"(checkpoint {[v[0] for v in clash.values()][:3]} against "
                f"{[v[1] for v in clash.values()][:3]}). Continuing training across a "
                "shape or recipe change is not a continuation.")
        # `strict=False` covers exactly one thing: the coordinate head, which the released
        # checkpoints predate. Anything else missing or unexpected is reported rather than
        # absorbed -- a predictor that silently kept its random initialisation would be a
        # from-scratch run wearing a fine-tune's label, and would look like a weak M3.
        report = model.load_state_dict(init_blob["state_dict"], strict=False)
        stray = list(report.unexpected_keys)
        missing = [k for k in report.missing_keys if not k.startswith("coord_head.")]
        if stray or missing:
            raise SystemExit(
                f"{args.init} does not fit this model: missing {missing[:6]}, "
                f"unexpected {stray[:6]}")
        init_meta["new_tensors"] = len(report.missing_keys)
        print(f"  loaded; {len(report.missing_keys)} new tensors (the coordinate head)")

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Linear warmup then cosine decay to zero, which is upstream's shape for the V-JEPA
    # recipe and a no-op for DINO-WM's (warmup 0, and the cosine over a short run is close
    # enough to constant that it does not change what the gate measures).
    warmup_epochs = max(0, round(args.warmup * args.epochs))

    def lr_at(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(warmup_epochs, 1)
        if not warmup_epochs:
            return 1.0
        progress = (epoch - warmup_epochs) / max(args.epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_at)
    generator = torch.Generator().manual_seed(args.seed)

    print(f"recipe={args.recipe} encoder={args.encoder} lr={args.lr:.2e} "
          f"warmup={warmup_epochs}/{args.epochs} epochs", flush=True)
    print(f"{len(pids)} patients"
          + (f", sampling {args.windows_per_epoch} windows an epoch of "
             f"{total_windows}" if args.windows_per_epoch else ""))
    print("  ".join(f"{name}: {len(d)} windows" for name, d in sets.items())
          + f"   |  {args.n_frames} frames, {n_patches} patches x {feature_dim}-d, "
            f"predictor {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M"
          + ("   [ACTIONS SHUFFLED]" if args.shuffle_actions else ""))

    history, coord_history, started = [], [], time.perf_counter()
    first_epoch = 0
    snapshot = args.save.with_name(args.save.stem + ".partial.pt") if args.save else None
    finished = bool(args.save and args.save.exists() and not args.overwrite)
    if finished:
        # Never retrain a run that is on disk. The weights are what they are; only the
        # gate and the report below are reproduced, which is what a job that died *after*
        # saving needs.
        blob = torch.load(args.save, map_location=args.device, weights_only=False)
        load_weights(model, blob["state_dict"])
        print(f"{args.save} already exists -- not retraining (pass --overwrite to). "
              "Running the gate and writing the report only.", flush=True)
        first_epoch = args.epochs
    elif snapshot and snapshot.exists():
        blob = torch.load(snapshot, map_location=args.device, weights_only=False)
        mine = run_signature(args)
        theirs = blob.get("signature", {})
        differ = {k: (theirs.get(k), v) for k, v in mine.items() if theirs.get(k) != v}
        if differ:
            raise SystemExit(
                f"{snapshot} belongs to a different run: {differ}. Resuming it would "
                "finish that run under this one's name. Delete it, or change --save.")
        model.load_state_dict(blob["model"])
        optimiser.load_state_dict(blob["optimiser"])
        schedule.load_state_dict(blob["schedule"])
        generator.set_state(blob["generator"])
        torch.set_rng_state(blob["torch_rng"])
        if blob.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(blob["cuda_rng"])
        history, coord_history = list(blob["history"]), list(blob["coord_history"])
        first_epoch = int(blob["epoch"]) + 1
        print(f"resuming from {snapshot}: {first_epoch} of {args.epochs} epochs done",
              flush=True)

    for epoch in range(first_epoch, args.epochs):
        loss, coord_loss = run_epoch(model, loaders, optimiser, args.device,
                                     shuffle_actions=args.shuffle_actions,
                                     shuffle_coords=args.shuffle_coords,
                                     generator=generator)
        schedule.step()
        history.append(loss)
        if coord_loss is not None:
            coord_history.append(coord_loss)
        if snapshot and args.checkpoint_every and (epoch + 1) % args.checkpoint_every == 0:
            write_snapshot(snapshot, model=model, optimiser=optimiser, schedule=schedule,
                           generator=generator, epoch=epoch, history=history,
                           coord_history=coord_history, signature=run_signature(args))
        if epoch < 3 or (epoch + 1) % max(1, args.epochs // 10) == 0:
            print(f"  epoch {epoch + 1:4d}   loss {loss:.5f}   "
                  + (f"coord {coord_loss:.5f}   " if coord_loss is not None else "")
                  + f"lr {schedule.get_last_lr()[0]:.2e}   "
                    f"{time.perf_counter() - started:6.1f}s", flush=True)

    final = evaluate(model, loaders, args.device)
    if history:
        print(f"\nfirst {history[0]:.5f} -> last {history[-1]:.5f} "
              f"(eval mode {final:.5f}), {history[0] / max(final, 1e-12):.0f}x reduction")
    else:
        print(f"\neval mode {final:.5f} (weights loaded, no training this run)")
    if coord_history:
        # In standardised units, so 1.0 is what predicting the population mean scores and
        # anything at or above it means the head learned nothing about *this* frame.
        print(f"coord loss {coord_history[0]:.4f} -> {coord_history[-1]:.4f} "
              f"(1.0 = predicting the training mean)")

    if args.save and not finished:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        # The action statistics travel with the weights: a checkpoint scored under other
        # statistics is scored on other actions.
        torch.save({"state_dict": model.state_dict(), "action_stats": stats.to_dict(),
                    "config": {"feature_dim": feature_dim, "n_patches": n_patches,
                               "n_frames": args.n_frames, "dropout": args.dropout,
                               "action_dim": 3 * args.frameskip, **recipe, **coord_cfg},
                    "encoder": args.encoder, "recipe": args.recipe,
                    # Which weights this one continued from, so a later table can say
                    # "the same predictor, continued" and be checkable.
                    "initialised_from": init_meta,
                    # Which canonical frame the head speaks, alongside the head itself.
                    # Three floats out of a coordinate head are uninterpretable without it.
                    "coord_frame": (args.coord_frame
                                    if args.aux_coord or args.input_coord else None),
                    "input_coord": bool(args.input_coord),
                    # A wrong-atlas checkpoint and a real one are the same size and the
                    # same architecture; only this says which is which.
                    "shuffle_coords": bool(args.shuffle_coords),
                    # The subject ids, not just how many. A later script has to be able to
                    # assert it is not scoring this checkpoint on a patient it was trained
                    # on, and "292 patients" does not let it.
                    "fitted_on": list(pids),
                    "trained_on": sorted(sets)}, args.save)
        print(f"weights -> {args.save}")
        if snapshot and snapshot.exists():
            snapshot.unlink()          # the final file supersedes it

    gate = None
    if args.branch_gate:
        # Both splits, because they answer different questions. `train` says whether
        # action-conditioning was learned at all -- rollout-only training scores at chance
        # here, on its own data. `val` says whether it survives an unseen patient. A model
        # that learns and does not transfer needs more patients; one that does not learn
        # needs different data, and only scoring both tells them apart.
        gate = {split: k_way_action_matching(
                    model, transitions / split, latents / split, stats, args.device,
                    max_fans=args.gate_fans)
                for split in ("train", args.eval_split)}
        print("\nK-way action matching (sigma is distance from chance in standard errors;"
              " below ~2 is not a result)")
        for split, g in gate.items():
            if not g.get("fans"):
                # The gate needs each fan's K *successors*, which a split cached for
                # ranking alone does not hold -- `--frames anchors` keeps the anchors and
                # nothing else. Say so and carry on: the weights are already saved, and
                # failing here would throw away the run over a diagnostic.
                print(f"  {split:>5}: no fan in this split is fully cached "
                      f"(skipped {len(g.get('patients_skipped', []))} patients) -- "
                      "cache it with --frames all to score the gate here")
                continue
            print(f"  {split:>5}: raw {100 * g['raw']:5.1f}% ({g['raw_sigma']:+.1f}s)   "
                  f"centred {100 * g['centred']:5.1f}% ({g['centred_sigma']:+.1f}s)   "
                  f"spread {100 * g['spread_fraction']:.0f}% of the truth's   "
                  f"chance {100 * g['chance']:.0f}%   n={g['assignments']}")
        # **A split that was not scored did not fail.** Defaulting the missing sigma to
        # -inf reads an unscored split as a failed one, and the verdict then explains it:
        # every arm whose val holds anchors only printed "DOES NOT TRANSFER -- a
        # patient-count problem", a causal claim about data nobody collected. Absent and
        # zero are different, and only the split that was measured may be judged.
        def sigma(split):
            g = gate[split]
            return g.get("centred_sigma") if g.get("fans") else None

        learned, transferred = sigma("train"), sigma(args.eval_split)
        if learned is None:
            verdict = ("NOT MEASURED -- no fully cached fan in train; re-cache it with "
                       "--frames all before reading anything into this run")
        elif learned <= 3:
            verdict = ("NOT LEARNED -- at chance on its own training data; the action "
                       "carries no gradient")
        elif transferred is None:
            verdict = (f"LEARNED; TRANSFER NOT MEASURED -- no fully cached fan in "
                       f"{args.eval_split}, so this run says nothing about an unseen "
                       f"patient either way")
        elif transferred > 3:
            verdict = "PASS -- conditioned on the action, and it transfers"
        else:
            verdict = ("LEARNED BUT DOES NOT TRANSFER -- a patient-count problem, not a "
                       "data-recipe one")
        print("  verdict: " + verdict)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "args": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
            "windows": {name: len(d) for name, d in sets.items()},
            "history": history, "coord_history": coord_history or None,
            "final_eval": final,
            "branch_gate": gate,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
