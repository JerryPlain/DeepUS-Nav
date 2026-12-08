"""Can a frozen encoder say *where on the patient* a frame was taken?

The world-model gates measure whether a latent knows what an action does. The atlas needs
something different and so far unmeasured: whether a latent identifies a **position**, on
a patient the encoder has never seen. Everything the atlas does rests on it -- `Z_A[u]` is
a table of latents indexed by canonical position, and retrieval is a nearest-prototype
lookup in exactly this space. If the lookup is at chance the mechanism cannot work, and no
amount of predictor training would fix it.

The measurement is a nearest-neighbour retrieval with no free parameters. Encode every
frame of the training patients, keep its true canonical coordinate, and for a held-out
frame take the nearest training latent and ask how far that neighbour's position is from
the query's own -- mapped back through the *query* patient's frame, so the error is in
millimetres of that patient's anatomy rather than in dimensionless units.

Three baselines make the number readable:

``chance``   a training frame drawn at random. The floor.
``pixels``   the same retrieval on raw pixels. The raw-pixel diagnostic already measured
             0.91 mm within a patient against 12.47 mm across, versus 13.59 mm chance --
             raw pixels are nearly useless across patients, and any learned representation
             has to beat that to be worth anything.
``within``   the same patient, self excluded. The ceiling for appearance matching, when
             the anatomy is not new.
``oracle``   the nearest training frame **in canonical space**, chosen with the answer in
             hand. Not a method -- the control that separates "the encoder cannot find the
             right neighbour" from "the right neighbour is not in the bank". A learned
             score far above the oracle is a coverage problem and more patients fix it; a
             learned score near chance while the oracle is small is a representation
             problem and more patients will not.

Three representations, because storage decides what an atlas can hold: the full patch grid
is an upper bound no atlas can afford (256 x 1024 per prototype is ~17 TB over a 16k-bucket
grid), a coarsely pooled grid is affordable, and the mean over patches is cheap.

The lordosis correction is a curved planar reformation -- straightening the spine about a
polynomial through the vertebral body centres -- which is standard in spine imaging:
"Automated curved planar reformation of 3D spine images", Physics in Medicine & Biology
50(19):4527-4540, 2005, doi:10.1088/0031-9155/50/19/007. That reformation moves voxels for
viewing; this one moves coordinates so that an atlas indexed by them names the same anatomy
on every patient.

Usage::

    python scripts/experiments/probe_retrieval.py --encoders dinov2_vits14 vjepa2_vitl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deepusnav.anatomy.patient import load_population
from deepusnav.envs import TransitionBatch
from deepusnav.models.atlas_probe import (
    REPRESENTATIONS,
    canonical_error_mm,
    frame_coordinates,
    load_cached_latents,
    representation,
)
from deepusnav.modes import MODES, get_mode


def retrieve(bank: torch.Tensor, query: torch.Tensor, *, exclude_self: bool = False,
             chunk: int = 64) -> np.ndarray:
    """Index of the nearest bank row for each query row, cosine distance."""
    bank = torch.nn.functional.normalize(bank, dim=1)
    query = torch.nn.functional.normalize(query, dim=1)
    out = []
    for start in range(0, len(query), chunk):
        block = query[start:start + chunk] @ bank.T
        if exclude_self:
            for row in range(len(block)):
                block[row, start + row] = -2.0
        out.append(block.argmax(dim=1))
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--encoders", nargs="*", default=["dinov2_vits14", "vjepa2_vitl"])
    ap.add_argument("--query-split", default="val")
    ap.add_argument("--frame", default="body_box",
                    choices=("body_box", "spine_affine", "spine_cpr"),
                    help="which canonical frame defines 'the same anatomical position'")
    ap.add_argument("--representations", nargs="+", choices=REPRESENTATIONS,
                    default=list(REPRESENTATIONS),
                    help="latent layouts to evaluate; omit full_grid for quick QC")
    ap.add_argument("--skip-pixels", action="store_true",
                    help="skip the expensive raw-pixel baseline; useful for cache QC")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    preset = get_mode(args.mode)
    root = preset.root / "transitions"

    def collect(split: str) -> dict:
        out = {"pid": [], "world": [], "u": [], "images": [], "n": []}
        for path in sorted((root / split).glob("*.npz")):
            batch = TransitionBatch.load(path)
            patient = load_population(str(preset.patients), [path.stem])[0]
            world, u = frame_coordinates(batch, patient, args.frame)
            out["pid"].append(path.stem)
            out["world"].append(world)
            out["u"].append(u)
            out["images"].append(batch.images.reshape(len(batch.images), -1))
            out["n"].append(len(batch.images))
        return out

    bank_meta, query_meta = collect("train"), collect(args.query_split)
    bank_u = np.concatenate(bank_meta["u"])
    patients = {p.pid: p for p in load_population(str(preset.patients), query_meta["pid"])}
    print(f"frame={args.frame}   bank: {len(bank_u)} train frames from "
          f"{len(bank_meta['pid'])} patients   "
          f"queries: {sum(query_meta['n'])} from {args.query_split}\n")

    rng = np.random.default_rng(0)
    results: dict[str, dict] = {}

    def score(name: str, per_patient_neighbour_u, tag: str, *, query_world=None) -> None:
        query_world = query_meta["world"] if query_world is None else query_world
        errors = np.concatenate([
            canonical_error_mm(per_patient_neighbour_u[i], query_world[i],
                               patients[pid], args.frame)
            for i, pid in enumerate(query_meta["pid"])])
        results.setdefault(name, {})[tag] = {
            "median_mm": float(np.median(errors)), "mean_mm": float(errors.mean()),
            "p90_mm": float(np.percentile(errors, 90))}

    # --- oracle: the best any retrieval could do against this bank -------------------
    bank_u_t = torch.from_numpy(bank_u.astype(np.float32))
    oracle = []
    for i in range(len(query_meta["pid"])):
        q = torch.from_numpy(query_meta["u"][i].astype(np.float32))
        oracle.append(bank_u[torch.cdist(q, bank_u_t).argmin(dim=1).numpy()])
    score("oracle (nearest in u)", oracle, "cross")

    # --- chance and raw pixels, the two floors -------------------------------------
    score("chance", [bank_u[rng.integers(0, len(bank_u), n)] for n in query_meta["n"]],
          "cross")
    if not args.skip_pixels:
        bank_px = torch.from_numpy(
            np.concatenate(bank_meta["images"]).astype(np.float32) / 255.0)
        neighbours = []
        for i in range(len(query_meta["pid"])):
            q = torch.from_numpy(query_meta["images"][i].astype(np.float32) / 255.0)
            neighbours.append(bank_u[retrieve(bank_px, q)])
        score("pixels", neighbours, "cross")

    # --- each encoder, each representation ------------------------------------------
    for encoder in args.encoders:
        latents = preset.root / "latents" / encoder
        if not (latents / "train" / "cache.json").exists():
            print(f"{encoder}: no cache, skipped")
            continue

        bank_cached = [load_cached_latents(latents / "train", pid, bank_meta["n"][i])
                       for i, pid in enumerate(bank_meta["pid"])]
        query_cached = [load_cached_latents(latents / args.query_split, pid, query_meta["n"][i])
                        for i, pid in enumerate(query_meta["pid"])]
        bank_all = np.concatenate([item[0] for item in bank_cached])
        encoder_bank_u = np.concatenate([bank_meta["u"][i][item[1]]
                                         for i, item in enumerate(bank_cached)])
        encoder_query_u = [query_meta["u"][i][item[1]]
                           for i, item in enumerate(query_cached)]
        encoder_query_world = [query_meta["world"][i][item[1]]
                               for i, item in enumerate(query_cached)]

        # Report the oracle against the exact rows available to this encoder cache. A
        # full-library oracle beside a sampled latent bank understates the coverage floor.
        bank_u_t = torch.from_numpy(encoder_bank_u.astype(np.float32))
        sampled_oracle = [encoder_bank_u[torch.cdist(
            torch.from_numpy(u.astype(np.float32)), bank_u_t).argmin(1).numpy()]
            for u in encoder_query_u]
        score(f"{encoder}/oracle (cached rows)", sampled_oracle, "cross",
              query_world=encoder_query_world)

        for rep_name in args.representations:
            bank_tensor = torch.from_numpy(representation(bank_all, rep_name))
            cross, within = [], []
            for i, (pid, (query_latent, _)) in enumerate(
                    zip(query_meta["pid"], query_cached)):
                q = torch.from_numpy(representation(query_latent, rep_name))
                cross.append(encoder_bank_u[retrieve(bank_tensor, q)])
                # Same-patient ceiling, restricted to the same cached query rows.
                within.append(encoder_query_u[i][retrieve(q, q, exclude_self=True)])
            score(f"{encoder}/{rep_name}", cross, "cross",
                  query_world=encoder_query_world)
            score(f"{encoder}/{rep_name}", within, "within",
                  query_world=encoder_query_world)

    print(f"{'representation':>28} {'cross-patient':>16} {'within-patient':>16}")
    print(f"{'':>28} {'median mm  (p90)':>16} {'median mm  (p90)':>16}")
    for name, tags in results.items():
        c = tags.get("cross", {})
        w = tags.get("within")
        left = f"{c.get('median_mm', float('nan')):7.1f} ({c.get('p90_mm', 0):5.1f})"
        right = f"{w['median_mm']:7.1f} ({w['p90_mm']:5.1f})" if w else " " * 15
        print(f"{name:>28} {left:>16} {right:>16}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
