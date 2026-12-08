"""Behaviour-cloning baseline: labels, then training.

    # 1. expert labels for the cached feature rows (CPU, no encoder)
    python scripts/train/train_bc_policy.py labels \
        --features results/atlas/features/vjepa2_vitl__grid4x4.npz \
        --out results/bc/vjepa2_vitl__grid4x4__labels.npz
    # 2. fit the head (GPU)
    python scripts/train/train_bc_policy.py train \
        --features results/atlas/features/vjepa2_vitl__grid4x4.npz \
        --labels results/bc/vjepa2_vitl__grid4x4__labels.npz \
        --out results/bc/vjepa2_vitl__grid4x4__bc.pt

**Data.** The inputs are exactly the rows of the metric head's feature cache: the frames of
50 fans per patient on the 252-patient development pool (`splits.dev_pool`), through the
frozen encoder and ``grid4x4``. `labels` walks the transitions in the order
`train_position_head.py --extract` wrote those rows, reconstructs each frame's command,
and asserts its canonical coordinate equals the cached ``u`` row for row -- so a label can
never sit beside another frame's feature. No val or test patient is read.

**Label.** `OracleGeometryPolicy`'s action at that frame: ``clip((goal - command) /
action_scale, -1, 1)`` with the angle wrapped -- SonoGym's proportional expert under the
task's limits. Far from the goal it saturates to the direction; within one step it is the
exact offset.

**Selection.** Early stopping on 10 % of the pool's patients, drawn by seed. Nothing is
chosen on val; the closed loop on val is the evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.anatomy.patient import load_population
from deepusnav.envs import NavTask
from deepusnav.models.atlas_probe import frame_coordinates
from deepusnav.models.bc_policy import BCHead, save_bc_head
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.modes import get_mode
from deepusnav.probe.surface_cmd import SONOGYM_ACTION_SCALE
from deepusnav.ranking import iter_shards
from deepusnav.us.reslice import LinearArrayGeometry


def labels(args) -> None:
    preset = get_mode(args.mode)
    split = split_lib.load(preset.split)
    pool = split_lib.dev_pool(split)
    target = json.loads(Path(args.atlas_target).read_text())
    cached = np.load(args.features, allow_pickle=True)
    cache = CachedLatents(Path(args.latents) / "train")
    task = NavTask()
    geometry = LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)
    scale = np.asarray(SONOGYM_ACTION_SCALE, dtype=float)

    ys, us, owner = [], [], []
    for pid, batch, fans in iter_shards(preset.root / "transitions" / "train",
                                        only=pool, available=cache.patients,
                                        max_fans=args.fans_per_patient * len(pool)):
        patient = load_population(str(preset.patients), [pid])[0]
        wanted = np.unique(np.concatenate([f.next_index for f in fans]))
        row_of = {int(f): i for i, f in enumerate(wanted)}
        _, u_true = frame_coordinates(batch, patient, target["frame"], keep=wanted)
        command = np.zeros((len(batch.images), 3))
        command[batch.anchor_index] = batch.command
        command[batch.next_index] = batch.next_command
        goal = task.goal_command(patient, geometry).as_array()
        for fan in fans:
            idx = np.asarray(fan.next_index)
            want = goal[None, :] - command[idx]
            want[:, 2] = (want[:, 2] + np.pi) % (2 * np.pi) - np.pi
            ys.append(np.clip(want / scale, -1.0, 1.0).astype(np.float32))
            us.append(u_true[[row_of[int(f)] for f in idx]].astype(np.float32))
            owner += [pid] * len(idx)
        print(f"  {pid}: {len(fans)} fans", flush=True)

    y, u = np.concatenate(ys), np.concatenate(us)
    if u.shape != cached["u"].shape or not np.allclose(u, cached["u"], atol=1e-4):
        bad = np.abs(u - cached["u"]).max() if u.shape == cached["u"].shape else u.shape
        raise SystemExit(f"rows do not align with {args.features}: {bad}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, y=y, owner=np.asarray(owner), pool=np.asarray(pool))
    sat = (np.abs(y) >= 0.999).mean(axis=0)
    print(f"{len(y)} rows from {len(set(owner))} patients aligned with the cache; "
          f"saturated share per axis x/z/alpha {np.round(sat, 3).tolist()} -> {args.out}")


def train(args) -> None:
    lab = np.load(args.labels, allow_pickle=True)
    y, owner = lab["y"], lab["owner"]
    meta_npz = np.load(args.features, allow_pickle=True)
    x = np.load(str(args.features) + ".x.npy", mmap_mode="r")
    assert len(x) == len(y), (x.shape, y.shape)
    rng = np.random.default_rng(args.seed)
    patients = np.unique(owner)
    held = set(rng.choice(patients, max(1, round(args.holdout_frac * len(patients))), replace=False))
    va = np.array([o in held for o in owner])
    tr = ~va
    dev = args.device
    X = torch.from_numpy(np.asarray(x, dtype=np.float16)).to(dev)
    Y = torch.from_numpy(y).to(dev)
    tr_i, va_i = torch.from_numpy(np.flatnonzero(tr)).to(dev), torch.from_numpy(np.flatnonzero(va)).to(dev)

    head = BCHead(x.shape[1], args.hidden, args.dropout).to(dev)
    with torch.no_grad():
        mean = torch.zeros(x.shape[1], device=dev, dtype=torch.float64)
        sq = torch.zeros_like(mean)
        for c in torch.split(tr_i, 4096):
            b = X[c].double(); mean += b.sum(0); sq += (b * b).sum(0)
        mean /= len(tr_i); std = (sq / len(tr_i) - mean ** 2).clamp_min(1e-8).sqrt()
        head.mean.copy_(mean.float()); head.std.copy_(std.float())
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def evaluate(idx):
        head.eval(); out = []
        with torch.no_grad():
            for c in torch.split(idx, 8192):
                out.append(head(X[c].float()))
        p = torch.cat(out); t = Y[idx]
        mse = float(((p - t) ** 2).mean())
        sign = ((torch.sign(p) == torch.sign(t)) | (t.abs() < 0.05)).float().mean(0).tolist()
        return mse, sign

    base = float(((Y[va_i] - Y[tr_i].mean(0)) ** 2).mean())
    best, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(args.epochs):
        head.train()
        perm = tr_i[torch.randperm(len(tr_i), device=dev)]
        for c in torch.split(perm, args.batch_size):
            loss = ((head(X[c].float()) - Y[c]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        mse, sign = evaluate(va_i)
        history.append({"epoch": epoch, "holdout_mse": mse, "holdout_sign_acc": sign})
        print(f"epoch {epoch:3d}  holdout mse {mse:.4f} (mean-label {base:.4f})  "
              f"sign acc x/z/alpha {np.round(sign, 3).tolist()}", flush=True)
        if mse < best - 1e-4:
            best, stale = mse, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    head.load_state_dict(best_state)
    mse, sign = evaluate(va_i)
    meta = {"encoder": str(args.encoder), "representation": str(meta_npz["rep"]),
            "features": str(args.features), "labels": str(args.labels),
            "fitted_on": sorted(set(owner.tolist()) - held), "early_stop_on": sorted(held),
            "holdout_mse": mse, "holdout_mean_label_mse": base, "holdout_sign_acc": sign,
            "history": history, "args": {k: str(v) for k, v in vars(args).items()}}
    save_bc_head(head, args.out, meta)
    args.out.with_suffix(".json").write_text(json.dumps({k: v for k, v in meta.items()
                                                         if k not in ("fitted_on", "early_stop_on")},
                                                        indent=2) + "\n")
    print(f"best holdout mse {mse:.4f} vs mean-label {base:.4f}; sign acc {np.round(sign, 3).tolist()} -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("labels", "train"))
    ap.add_argument("--features", type=Path, default=Path("results/atlas/features/vjepa2_vitl__grid4x4.npz"))
    ap.add_argument("--labels", type=Path, default=Path("results/bc/vjepa2_vitl__grid4x4__labels.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="main")
    ap.add_argument("--latents", type=Path, default=Path("data/out/main/latents_wm/vjepa2_vitl"))
    ap.add_argument("--atlas-target", type=Path, default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--fans-per-patient", type=int, default=50)
    ap.add_argument("--encoder", default="vjepa2_vitl")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    labels(args) if args.stage == "labels" else train(args)


if __name__ == "__main__":
    main()
