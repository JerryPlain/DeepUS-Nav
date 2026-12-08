"""A2b: train the read-out head on the ordering it is actually judged by.

The A0 head is fitted with coordinate MSE, which optimises **absolute** position. The
planner never asks for absolute position -- it asks which of eight candidates from one
anchor is best, and R3 showed why the two are not the same objective: only 13.5 % of the
squared error is a per-patient constant that would cancel inside a fan, so driving the
absolute millimetres down leaves the ranking almost untouched. R4 then bounded what is
available: with the *true* coordinate and the deployable population target the ranking
reaches AUC 0.898, and the fitted head delivers 0.526. The whole gap is the head.

So this fits the same architecture on the same frozen features with the ordering in the
loss:

    L = L_coord + lambda * L_rank

``L_rank`` is RankNet over the pairs inside one fan -- for every pair whose true costs
differ, the logistic loss on the difference of predicted costs. Predicted cost is the
distance from the head's coordinate to the population target, which is the cost that will
actually be deployed, so the head is trained against its own downstream use rather than
against a proxy.

**Three details that decide whether the number means anything.**

*The cost is standardised inside each fan before the pairwise term.* AUC is invariant to
any monotone rescaling of a fan's costs, so a loss that is not would be spending capacity
on the part of the signal the metric discards -- and fans differ enormously in how far they
are from the target, which would otherwise dominate the gradient.

*Canonical distance is scaled into millimetres per patient.* ``from_canonical`` is
anisotropic and differs between subjects, so ranking by raw canonical distance is not
ranking by anatomical distance. The local scale at the target is estimated once per patient
by finite differences and applied as a diagonal weight.

*The coordinate term stays.* Dropping it lets the head satisfy the ranking with coordinates
that are ordered correctly and located nowhere, which would rank well here and be useless
to a planner that also has to stop.

Usage::

    python scripts/train/train_position_head.py --features cache.npz --extract
    python scripts/train/train_position_head.py --features cache.npz --lambda-rank 1.0 \\
        --out results/atlas/heads/vjepa2_vitl__grid4x4__rank.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.models.atlas_probe import (
    PositionHead,
    SpatialTokenHead,
    frame_coordinates,
    representation,
    save_head,
)
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.modes import get_mode
from deepusnav.ranking import iter_shards, rank_loss


def local_scale_mm(frame, u: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """Millimetres per canonical unit, per axis, at ``u``.

    A first-order stand-in for the Jacobian of ``from_canonical``. The frame is
    anisotropic and patient-specific -- the long axis is normalised over the lumbar span
    and the lateral one over the body width -- so a Euclidean distance in canonical units
    is not a distance in anatomy, and ranking by it ranks the wrong thing.
    """
    base = np.asarray(frame.from_canonical(u))
    out = np.empty(3)
    for axis in range(3):
        shifted = u.copy()
        shifted[axis] += step
        out[axis] = np.linalg.norm(np.asarray(frame.from_canonical(shifted)) - base) / step
    return out


def extract(args) -> dict:
    """One pass over the development pool, writing fan-grouped features to disk.

    Grouped by fan on purpose: the pairwise term only has meaning inside one, and a
    shuffled frame-level cache cannot reconstruct the grouping afterwards.
    """
    preset = get_mode(args.mode)
    split = split_lib.load(preset.split)
    pool = split_lib.dev_pool(split)
    target = json.loads(Path(args.atlas_target).read_text())
    mu = np.asarray(target["mu"], dtype=float)

    cache = CachedLatents(Path(args.latents) / args.split)
    xs, fan_id, owner, cost, coord, scale = [], [], [], [], [], []
    n_fans = 0
    for pid, batch, fans in iter_shards(preset.root / "transitions" / args.split,
                                        only=pool, available=cache.patients,
                                        max_fans=args.fans_per_patient * len(pool)):
        patient = load_population(str(preset.patients), [pid])[0]
        frame = patient_frame(patient, target["frame"])
        s = local_scale_mm(frame, mu)

        wanted = np.unique(np.concatenate([f.next_index for f in fans]))
        row_of = {int(f): i for i, f in enumerate(wanted)}
        feats = np.concatenate([
            representation(cache.gather(pid, wanted[i:i + args.chunk]).numpy(), args.rep)
            for i in range(0, len(wanted), args.chunk)]).astype(np.float16)
        _, u_true = frame_coordinates(batch, patient, target["frame"], keep=wanted)

        for fan in fans:
            rows = np.array([row_of[int(f)] for f in fan.next_index])
            xs.append(feats[rows])
            coord.append(u_true[rows])
            # Position error alone: a coordinate has no rotation term, and R3 measured
            # what mixing them in costs.
            cost.append(batch.next_pos_error_mm[fan.edges].astype(np.float32))
            fan_id.append(np.full(len(rows), n_fans, dtype=np.int32))
            owner.append(np.full(len(rows), len(scale), dtype=np.int32))
            n_fans += 1
        scale.append(s)
        print(f"  {pid}: {len(fans)} fans, {len(wanted)} frames "
              f"(scale {np.round(s, 1).tolist()} mm/unit)", flush=True)

    # The token grid is 512 KB a frame against 32 KB for `grid4x4`, so it goes to its own
    # `.npy` and is memory-mapped at training time. An `.npz` cannot be mapped, and a
    # 20 GB array that has to be decompressed into RAM is the difference between this
    # running and not.
    x = np.concatenate(xs)
    np.save(Path(str(args.features) + ".x.npy"), x)
    del xs, x
    blob = {"u": np.concatenate(coord).astype(np.float32),
            "cost": np.concatenate(cost), "fan": np.concatenate(fan_id),
            "owner": np.concatenate(owner), "scale": np.stack(scale).astype(np.float32),
            "mu": mu.astype(np.float32), "frame": target["frame"], "rep": args.rep}
    Path(args.features).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.features, **blob)
    blob["x"] = np.load(Path(str(args.features) + ".x.npy"), mmap_mode="r")
    print(f"\n{n_fans} fans, {len(blob['u'])} frames -> {args.features}"
          f" (+ .x.npy, {blob['x'].nbytes / 1e9:.1f} GB)")
    return blob


def train(blob: dict, args) -> PositionHead:
    device = args.device
    # Kept on the host and moved a batch at a time: the token grid does not fit on the
    # card, and `grid4x4` did only because it had already thrown 15/16 of the grid away.
    x_all = blob["x"]
    on_gpu = x_all.nbytes < 8e9
    x = (torch.from_numpy(np.ascontiguousarray(x_all).astype(np.float32)).to(device)
         if on_gpu else None)
    y = torch.from_numpy(blob["u"]).to(device)
    truth = torch.from_numpy(blob["cost"]).to(device)
    fan = torch.from_numpy(blob["fan"].astype(np.int64)).to(device)
    owner = torch.from_numpy(blob["owner"].astype(np.int64)).to(device)
    scale = torch.from_numpy(blob["scale"]).to(device)
    mu = torch.from_numpy(blob["mu"]).to(device)

    # A value head outputs the cost directly, with no coordinate in between. It is the
    # most permissive read-out there is, so it separates "the single frame does not carry
    # this information" from "a coordinate is the wrong thing to read out of it" -- and
    # only the first of those is a reason to give up on single-frame localisation.
    value = args.head_kind == "value"
    torch.manual_seed(args.seed)
    sample = torch.from_numpy(np.asarray(x_all[:4096]).astype(np.float32))
    out_dim = 1 if value else 3
    if args.head_arch == "spatial":
        head = SpatialTokenHead(x_all.shape[-1], x_all.shape[1], args.hidden,
                                out_dim).to(device)
        head.set_normalisation(sample.mean((0, 1)), sample.std((0, 1)))
    else:
        head = PositionHead(x_all.shape[1], args.hidden, out_dim).to(device)
        head.set_normalisation(sample.mean(0, keepdim=True), sample.std(0, keepdim=True))
    del sample
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    # Rows for each fan, precomputed once. The naive `isin(fan, picked)` inside the loop
    # is a 100 000 x 64 comparison every step and would dominate the run; with K constant
    # -- which the extractor guarantees, every fan is a full branch fan -- the rows of a
    # fan are one contiguous block and this is a reshape.
    order_by_fan = torch.argsort(fan, stable=True)
    counts = torch.bincount(fan)
    if not bool((counts == counts[0]).all()):
        raise SystemExit(
            f"fans have {counts.min()}..{counts.max()} candidates; this loop assumes a "
            "constant K. Re-extract, or restore the index-based batching.")
    rows_of_fan = order_by_fan.view(len(counts), int(counts[0]))

    fans = torch.arange(len(counts), device=device)
    per_batch = max(1, args.batch_fans)
    for epoch in range(args.epochs):
        order = fans[torch.randperm(len(fans), device=device)]
        totals = np.zeros(2)
        for start in range(0, len(order), per_batch):
            picked = order[start:start + per_batch]
            idx = rows_of_fan[picked].reshape(-1)
            batch = (x[idx] if on_gpu else torch.from_numpy(
                np.asarray(x_all[idx.cpu().numpy()]).astype(np.float32)).to(device))
            out = head(batch)
            if value:
                # nothing to regress a coordinate against; the ordering is the whole
                # objective, and the scale of the output is free because `rank_loss`
                # standardises inside each fan anyway.
                coord = torch.zeros((), device=device)
                c = out.squeeze(-1)
            else:
                coord = nn.functional.mse_loss(out, y[idx])
                # the deployable cost: distance to the population target, in this
                # patient's millimetres rather than in canonical units.
                # `norm` is not differentiable at zero and the head can put a coordinate
                # exactly on the target, so the clamp goes inside the square root.
                c = ((out - mu) * scale[owner[idx]]).pow(2).sum(1).clamp_min(1e-12).sqrt()
            # renumber the fans present in this batch so index_add_ stays small
            _, local = torch.unique(fan[idx], return_inverse=True)
            rank = rank_loss(c, truth[idx], local, args.temperature)
            loss = coord + args.lambda_rank * rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            totals += [coord.detach().item(), rank.detach().item()]
        schedule.step()
        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
            steps = max(1, int(np.ceil(len(order) / per_batch)))
            print(f"  epoch {epoch:3d}  coord {totals[0] / steps:.5f}  "
                  f"rank {totals[1] / steps:.4f}", flush=True)
    head.eval()
    return head


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--extract", action="store_true",
                    help="build the fan-grouped feature cache before training")
    ap.add_argument("--mode", default="main")
    ap.add_argument("--split", default="train")
    ap.add_argument("--latents", type=Path,
                    default=Path("data/out/main/latents_wm/vjepa2_vitl"))
    ap.add_argument("--atlas-target", type=Path,
                    default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--rep", default="grid4x4")
    ap.add_argument("--fans-per-patient", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-fans", type=int, default=64)
    ap.add_argument("--head-arch", choices=("mlp", "spatial"), default="mlp",
                    help="`mlp` flattens whatever representation it is given. `spatial` "
                         "keeps the patch grid: a shared token MLP, a position embedding "
                         "and attention pooling. Every read-out measured so far was `mlp` "
                         "on `grid4x4`, which pools the grid 16-fold before the head sees "
                         "it -- so `spatial` on `tokens` is what says whether that pooling "
                         "was throwing the signal away.")
    ap.add_argument("--head-kind", choices=("coord", "value"), default="coord",
                    help="`coord` predicts a canonical position and the cost is the "
                         "distance to the population target. `value` predicts the cost "
                         "itself -- no coordinate, no target, maximum freedom -- which is "
                         "what says whether a single frame carries the ordering at all.")
    ap.add_argument("--lambda-rank", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.extract:
        blob = extract(args)
    else:
        blob = dict(np.load(args.features, allow_pickle=True))
        blob["x"] = np.load(Path(str(args.features) + ".x.npy"), mmap_mode="r")
    if args.out is None:
        return
    blob = {k: (v.item() if getattr(v, "ndim", 1) == 0 else v) for k, v in blob.items()}
    print(f"\ntraining on {len(np.unique(blob['fan']))} fans, {len(blob['x'])} frames, "
          f"lambda_rank={args.lambda_rank}")
    head = train(blob, args)
    split = split_lib.load(get_mode(args.mode).split)
    save_head(args.out, head,
              encoder="vjepa2_vitl", representation=str(blob["rep"]),
              frame=str(blob["frame"]), fitted_on=split_lib.dev_pool(split),
              heldout=split_lib.dev_holdout(split), mode=args.mode,
              output=args.head_kind, arch_note=args.head_arch,
              objective=("ranknet" if args.head_kind == "value"
                         else f"coord + {args.lambda_rank} * ranknet"),
              epochs=args.epochs, lr=args.lr, seed=args.seed)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
