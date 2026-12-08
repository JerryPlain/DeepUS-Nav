"""Can a *learned* map recover anatomical position from a frozen latent, across patients?

`probe_retrieval.py` asked whether nearest-neighbour in raw encoder space finds the
same anatomical place on a new patient. It does not: 58-65 mm against an achievable 5.6 mm
and a chance of 81 mm, barely ahead of raw pixels. That rules out the atlas as originally
sketched -- averaging frozen latents into `Z_A[u]` and looking up by cosine similarity --
but it does not answer the question that decides whether the atlas is possible at all:

    **is the position information in the latent, merely not along the direction cosine
    similarity looks in?**

A regression probe answers exactly that, and it is the cleanest form of the question: fit a
small head `g` from the frozen latent to the canonical coordinate, on training patients
only, and measure the error on patients it has never seen. It is also the right thing to
run *first*, because retrieval is strictly harder -- a prototype lookup has to place the
frame and match a stored average -- so a representation that fails here cannot succeed
there. Published work doing the supervised half of this in ultrasound: AdLocUI (MICCAI 2022,
arXiv:2209.05477) regresses 2D frames into a 3D fetal-brain atlas; the intra-sweep
retrieval work (IJCARS 2025, arXiv:2412.07741) adds probe location to a contrastive
objective and reports that it is what makes the embedding useful.

Read three numbers together:

``train``    fit quality on the patients the head was fitted on. High and only high means
             the head memorised subjects rather than learning anatomy.
``val/test`` the number that matters.
``chance``   predicting the training mean for every frame. Anything near it is nothing.

The lordosis correction is a curved planar reformation -- straightening the spine about a
polynomial through the vertebral body centres -- which is standard in spine imaging:
"Automated curved planar reformation of 3D spine images", Physics in Medicine & Biology
50(19):4527-4540, 2005, doi:10.1088/0031-9155/50/19/007. That reformation moves voxels for
viewing; this one moves coordinates so that an atlas indexed by them names the same anatomy
on every patient.

Usage::

    python scripts/experiments/probe_position.py --encoders dinov2_vits14 vjepa2_vitl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deepusnav import splits as split_lib
from deepusnav.anatomy.patient import load_population
from deepusnav.envs import TransitionBatch
from deepusnav.models.atlas_probe import (
    PositionHead,
    canonical_error_mm,
    frame_coordinates,
    load_cached_latents,
    representation,
    save_head,
)
from deepusnav.modes import MODES, get_mode


def subset(data: dict, n_patients: int) -> dict:
    """Keep the first `n_patients` subjects. Held out *by patient*, never by frame."""
    keep = np.isin(data["owner"], np.arange(n_patients))
    return {"x": data["x"][keep], "u": data["u"][keep], "world": data["world"][keep],
            "owner": data["owner"][keep], "pids": data["pids"][:n_patients]}


def collect(split: str, preset, encoder: str, frame_kind: str, kind: str,
            only: list[str] | None = None) -> dict:
    """Features, canonical coordinates and world positions for one split."""
    root = preset.root / "transitions" / split
    latents = preset.root / "latents" / encoder / split
    x, u, world, pids, owner = [], [], [], [], []
    for path in sorted(root.glob("*.npz")):
        if only is not None and path.stem not in only:
            continue
        z_path = latents / f"{path.stem}.npy"
        if not z_path.exists():
            continue
        batch = TransitionBatch.load(path)
        patient = load_population(str(preset.patients), [path.stem])[0]
        # A subsampled cache stores which frames it kept; `frame_coordinates` honours that
        # index, because pairing features with the wrong positions produces a plausible
        # number measuring nothing.
        cached_z, keep = load_cached_latents(latents, path.stem, len(batch.images))
        w, coords = frame_coordinates(batch, patient, frame_kind, keep)
        x.append(representation(cached_z, kind))
        u.append(coords)
        world.append(w)
        owner += [len(pids)] * len(w)
        pids.append(path.stem)
    if not pids:
        raise SystemExit(f"no cached patients under {latents}")
    return {"x": np.concatenate(x), "u": np.concatenate(u).astype(np.float32),
            "world": np.concatenate(world), "owner": np.array(owner), "pids": pids}


def probe_error(predicted_u: np.ndarray, data: dict, preset, frame_kind: str) -> np.ndarray:
    """Per-frame error in millimetres, grouped by which patient each frame belongs to."""
    out = np.empty(len(predicted_u))
    for index, pid in enumerate(data["pids"]):
        mask = data["owner"] == index
        patient = load_population(str(preset.patients), [pid])[0]
        out[mask] = canonical_error_mm(predicted_u[mask], data["world"][mask],
                                       patient, frame_kind)
    return out


def fit_head(train: dict, *, hidden: int, epochs: int, lr: float, seed: int,
             device: str) -> nn.Module:
    """A small MLP from frozen features to canonical position.

    Deliberately small and deliberately fitted on train patients only. Inputs are
    standardised with the training split's own statistics -- using the evaluation split's
    would leak a population quantity across the split the whole claim rests on.
    """
    torch.manual_seed(seed)
    x = torch.from_numpy(train["x"]).to(device)
    mean, std = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-6)
    y = torch.from_numpy(train["u"]).to(device)

    # Same stack, same order, same seed as the loose `nn.Sequential` this replaced, so the
    # published patient-count curve is reproducible. What is different is that the
    # standardisation is a buffer inside the module rather than an attribute beside it,
    # which is what makes the head survive being written to disk.
    head = PositionHead(x.shape[1], hidden).to(device)
    head.set_normalisation(mean, std)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=device)
        for start in range(0, len(x), 256):
            idx = perm[start:start + 256]
            loss = nn.functional.mse_loss(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    head.eval()
    return head


@torch.no_grad()
def predict(head: PositionHead, data: dict, device: str) -> np.ndarray:
    x = torch.from_numpy(data["x"]).to(device)
    return head(x).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--encoders", nargs="*", default=["dinov2_vits14", "vjepa2_vitl"])
    ap.add_argument("--reps", nargs="*", default=["pooled", "grid4x4"])
    ap.add_argument("--frame", default="spine_cpr",
                    choices=("body_box", "spine_affine", "spine_cpr"))
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--holdout", type=int, default=0,
                    help="carve this many held-out patients out of `train` and evaluate "
                         "on them instead of on val/test, which stay untouched while the "
                         "method is still being chosen")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-patients", nargs="*", type=int, default=None,
                    help="sweep the training population, to separate 'the latent has no "
                         "position' from 'this many subjects cannot teach the invariance'")
    ap.add_argument("--save-head", type=Path, default=None, metavar="DIR",
                    help="write each fitted head to DIR, with the encoder, representation, "
                         "coordinate frame and fitted subjects recorded beside it. Without "
                         "this the probe reports a number and discards the map that "
                         "produced it, so any later use of that map means refitting and "
                         "hoping the configuration matched.")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    preset = get_mode(args.mode)
    results: dict = {}
    if args.holdout:
        args.splits = ["heldout"]
    print(f"frame={args.frame}  head={args.hidden}x2  epochs={args.epochs}"
          + (f"  holdout={args.holdout} train patients" if args.holdout else "") + "\n")
    print(f"{'encoder / rep':>26} {'n_pat':>4} {'train':>11} " +
          "".join(f"{s:>11}" for s in args.splits) + f"{'chance':>11}")

    for encoder in args.encoders:
        if not (preset.root / "latents" / encoder / "train" / "cache.json").exists():
            print(f"{encoder}: no cache, skipped")
            continue
        for kind in args.reps:
            pool = collect("train", preset, encoder, args.frame, kind)
            if args.holdout:
                # A nested split inside `train`. The real val/test are not read here on
                # purpose: this probe is being used to choose the method, and a choice made
                # with a val number in view is a choice fitted to val.
                #
                # The set comes from `splits`, not from `pool["pids"][-n:]`. Those agree
                # only while every training subject is cached, and seventeen of them are
                # not in the world-model cache -- so the same expression names a different
                # forty depending on which directory it is asked about, and the head and
                # the ranking would then disagree about who was held out.
                named = split_lib.dev_holdout(split_lib.load(preset.split), args.holdout)
                cached = set(pool["pids"])
                held = [q for q in named if q in cached]
                if len(held) != len(named):
                    print(f"  {len(named) - len(held)} of the {len(named)} held-out "
                          f"subjects are not in this cache", flush=True)
                fit = [q for q in pool["pids"] if q not in set(named)]
                evaluation = {"heldout": collect("train", preset, encoder, args.frame,
                                                 kind, only=held)}
                everything = collect("train", preset, encoder, args.frame, kind, only=fit)
                held = list(held)
            else:
                held = []
                everything = pool
                evaluation = {s: collect(s, preset, encoder, args.frame, kind)
                              for s in args.splits}
            counts = args.n_patients or [len(everything["pids"])]
            counts = [n for n in counts if n <= len(everything["pids"])]
            for n in counts:
                train = subset(everything, n)
                head = fit_head(train, hidden=args.hidden, epochs=args.epochs, lr=args.lr,
                                seed=args.seed, device=args.device)
                if args.save_head:
                    save_head(args.save_head / f"{encoder}__{kind}__n{n}.pt", head,
                              encoder=encoder, representation=kind, frame=args.frame,
                              fitted_on=list(train["pids"]), heldout=held,
                              mode=args.mode, epochs=args.epochs, lr=args.lr,
                              seed=args.seed)
                row = {"n_patients": n, "train": float(np.median(
                    probe_error(predict(head, train, args.device), train, preset,
                                args.frame)))}
                for split, data in evaluation.items():
                    row[split] = float(np.median(
                        probe_error(predict(head, data, args.device), data,
                                    preset, args.frame)))
                    # Predicting the training mean for everything: the floor a fitted head
                    # has to clear before any of its error is worth interpreting.
                    flat = np.repeat(train["u"].mean(0, keepdims=True), len(data["u"]), 0)
                    row["chance"] = float(np.median(
                        probe_error(flat, data, preset, args.frame)))
                results[f"{encoder}/{kind}/n{n}"] = row
                label = f"{encoder} {kind}" if n == counts[0] else ""
                print(f"{label:>26} {n:4d} {row['train']:9.1f}mm " +
                      "".join(f"{row[s]:9.1f}mm" for s in args.splits) +
                      f"{row['chance']:9.1f}mm")

    print("\nmedian error in the frame's own patient's millimetres. For reference, "
          "nearest-neighbour\nin raw latent space scored 58-65 mm and the achievable "
          "floor (oracle) was 5.6 mm.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
