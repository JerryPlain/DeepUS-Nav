"""Route B: fit the metric head and build the index `retrieval` looks positions up in.

`train_position_head.py` fits a map from a frozen latent to a coordinate. This fits a map
from the same frozen latent into a space where **Euclidean distance is anatomical
millimetres**, and then indexes the training frames in it. A query's position is not
predicted at all -- it is the coordinates of its nearest indexed neighbours.

The two are worth separating because they fail differently. A regression can drift to a
coordinate no patient occupies; retrieval can only ever answer with somewhere the training
set has been, so its error is "the wrong patient's anatomy" rather than "nowhere". R7's
frozen-representation diagnosis -- five read-out families all in 0.49-0.55 AUC -- was
argued to be a property of the representation and not of the head, and every one of those
five was a regression. Retrieval is the one read-out that does not regress, so it is the
one that can still separate those two explanations.

**The objective.** For a pair of frames,

    L = ( ||f(x_i) - f(x_j)|| - ||(u_i - u_j) * s|| )^2,

with `s` the *population mean* canonical-to-mm scale. Population mean rather than
per-patient: the target has to be one global metric, and a distance whose units change with
whichever patient a pair happens to straddle is not one -- it would not even satisfy the
triangle inequality, so no embedding could realise it.

**Provenance.** AdLocUI (MICCAI 2022, arXiv:2209.05477) trains a network to predict where a
2D slice lies in a 3D atlas. Retrieval for neck ultrasound (arXiv:2412.07741) puts the probe
location into a contrastive loss. This one regresses the distance between two frames, which
has no temperature and no positive/negative threshold to choose, and leaves the embedding in
the millimetres the rest of this comparison already reports.

**The held-out check ships with the artefact.** A tenth of the pool's *patients* are kept
out of both the training pairs and the bank, and the retrieval error reported at the end is
measured on them. It describes the head and bank that are actually saved -- not a variant
of them -- which is the only version of that number worth recording.

Usage::

    # the feature cache is `train_position_head.py`'s; build it there if it is missing
    python scripts/train/train_position_head.py --features results/atlas/features/f.npz \\
        --extract --latents data/out/main/latents_wm/vjepa2_vitl
    python scripts/train/train_metric_head.py \\
        --features results/atlas/features/f.npz \\
        --out results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.models.atlas_probe import (
    MetricHead,
    retrieve_coordinates,
    save_metric_index,
)
from deepusnav.modes import get_mode


def flat(x) -> np.ndarray:
    """``(N, ...) -> (N, D)``. The bank and the head both want one vector per frame."""
    x = np.asarray(x)
    return x.reshape(len(x), -1)


def pair_loss(z: torch.Tensor, u: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Mean squared error between embedded distance and anatomical distance, in mm.

    Every ordered pair in the batch, upper triangle only. `cdist` on the embedding rather
    than an explicit difference so the memory stays O(B^2) in scalars and not in the
    embedding dimension.
    """
    want = torch.cdist(u * scale, u * scale)
    got = torch.cdist(z, z)
    iu = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
    return torch.nn.functional.mse_loss(got[iu[0], iu[1]], want[iu[0], iu[1]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True,
                    help="the fan-grouped cache written by train_position_head.py --extract")
    ap.add_argument("--encoder", default="vjepa2_vitl",
                    help="recorded in the index; it decides which latents may query it")
    ap.add_argument("--mode", default="main")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256, metavar="FRAMES",
                    help="frames per step; the loss sees all B(B-1)/2 pairs among them")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bank", type=int, default=100_000, metavar="FRAMES",
                    help="how many indexed frames to keep, sampled evenly over the pool")
    ap.add_argument("--k", type=int, default=8, help="neighbours averaged per query")
    ap.add_argument("--check-frac", type=float, default=0.1,
                    help="fraction of pool PATIENTS held out of training and of the bank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    blob = dict(np.load(args.features, allow_pickle=True))
    x_all = np.load(Path(str(args.features) + ".x.npy"), mmap_mode="r")
    u_all = blob["u"].astype(np.float32)
    owner = blob["owner"].astype(np.int64)
    # One global metric, as the docstring argues: the mean over the pool's patients of the
    # per-patient millimetres-per-canonical-unit that `extract` measured at the target.
    scale = blob["scale"].astype(np.float32).mean(axis=0)
    rep, frame = str(blob["rep"]), str(blob["frame"])
    print(f"{len(u_all)} frames, {owner.max() + 1} patients, rep={rep} frame={frame}\n"
          f"population scale {np.round(scale, 1).tolist()} mm per canonical unit")

    rng = np.random.default_rng(args.seed)
    patients = np.arange(owner.max() + 1)
    n_check = max(1, int(round(args.check_frac * len(patients))))
    check_ids = set(rng.choice(patients, size=n_check, replace=False).tolist())
    is_check = np.isin(owner, list(check_ids))
    fit_rows = np.flatnonzero(~is_check)
    check_rows = np.flatnonzero(is_check)
    print(f"{len(patients) - n_check} patients to fit and index, {n_check} held out "
          f"({len(fit_rows)} and {len(check_rows)} frames)")

    device = args.device
    torch.manual_seed(args.seed)
    head = MetricHead(flat(x_all[:2]).shape[1], args.hidden, args.embed_dim).to(device)
    sample = torch.from_numpy(flat(np.asarray(x_all[:4096])).astype(np.float32))
    head.set_normalisation(sample.mean(0), sample.std(0))
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    s = torch.from_numpy(scale).to(device)

    head.train()
    for step in range(args.steps):
        rows = np.sort(rng.choice(fit_rows, size=min(args.batch, len(fit_rows)),
                                  replace=False))
        xb = torch.from_numpy(flat(np.asarray(x_all[rows])).astype(np.float32)).to(device)
        ub = torch.from_numpy(u_all[rows]).to(device)
        loss = pair_loss(head(xb), ub, s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == args.steps - 1:
            # RMSE in millimetres between the embedded distance and the real one: the
            # objective in the units it is expressed in, so it can be read against the
            # 34 mm that separates adjacent lumbar levels.
            print(f"  step {step:5d}  pair RMSE {loss.item() ** 0.5:7.2f} mm", flush=True)

    head.eval()
    # The bank: evenly over the fitting patients rather than over frames, so a patient with
    # more cached frames does not get more of the index than the others.
    take = fit_rows if len(fit_rows) <= args.bank else np.sort(
        rng.choice(fit_rows, size=args.bank, replace=False))
    bank_z = np.concatenate([head.embed(flat(np.asarray(x_all[take[i:i + 4096]])))
                             for i in range(0, len(take), 4096)])
    bank_u = u_all[take]
    print(f"bank: {len(bank_z)} frames x {bank_z.shape[1]} dims")

    q = check_rows if len(check_rows) <= 20_000 else np.sort(
        rng.choice(check_rows, size=20_000, replace=False))
    qz = np.concatenate([head.embed(flat(np.asarray(x_all[q[i:i + 4096]])))
                         for i in range(0, len(q), 4096)])
    u_hat = retrieve_coordinates(bank_z, bank_u, qz, k=args.k, device=device)
    err = np.linalg.norm((u_hat - u_all[q]) * scale, axis=1)
    print(f"\nheld-out retrieval, {len(q)} frames from {n_check} unseen patients:\n"
          f"  median {np.median(err):6.1f} mm   mean {err.mean():6.1f} mm   "
          f"90th {np.percentile(err, 90):6.1f} mm")
    print("  read against 34 mm between adjacent lumbar levels: above it, the index "
          "cannot name the level.")

    if args.out is None:
        print("\nno --out; nothing saved")
        return
    split = split_lib.load(get_mode(args.mode).split)
    pool = split_lib.dev_pool(split)
    # The cache numbers its patients in the order `extract` walked them: sorted shards of
    # the pool that were in the latent cache. That is only a name for a patient if every
    # pool patient was cached, so the correspondence is checked rather than assumed.
    if int(owner.max()) + 1 != len(pool):
        raise SystemExit(
            f"the feature cache holds {int(owner.max()) + 1} patients but the pool has "
            f"{len(pool)}; owner ids cannot be mapped to subjects, so the index cannot "
            "record which patient each bank row came from. Re-extract with every pool "
            "patient cached.")
    owner_pids = sorted(pool)
    save_metric_index(
        args.out, head, bank_z, bank_u,
        encoder=args.encoder, representation=rep, frame=frame,
        # The bank's patients are a subset of the pool, and the leak assertion has to be
        # able to name them; the check patients are recorded too, because they are in
        # neither the head nor the bank and a later run may reuse them.
        fitted_on=pool, checked_on=sorted(int(i) for i in check_ids),
        checked_pids=sorted(owner_pids[i] for i in check_ids),
        # Which cache rows the bank is, and whose frames they are. The localisation
        # benchmark (`scripts/atlas/localise.py`) scores every other read-out against the
        # *same* bank rows -- raw-encoder neighbours, the oracle neighbour in canonical
        # space -- and counts how many patients a query's neighbours came from; neither is
        # possible from coordinates alone.
        bank_rows=take.astype(np.int64), bank_owner=owner[take].astype(np.int32),
        owner_pids=owner_pids, features=str(args.features),
        mode=args.mode, k=args.k, embed_dim=args.embed_dim, steps=args.steps,
        lr=args.lr, seed=args.seed, scale_mm_per_unit=scale.tolist(),
        heldout_median_mm=float(np.median(err)), heldout_mean_mm=float(err.mean()))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
