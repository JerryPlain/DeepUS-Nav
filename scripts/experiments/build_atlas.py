"""R8: build the population occupancy atlas, and measure what it can and cannot separate.

Everything so far has used a *mean* -- one canonical point where L4's standard view sits,
averaged over training subjects. That is enough for a cost and it is not an atlas. This
builds the thing the name refers to: `P(vertebra | canonical position)` over a grid,
averaged from training segmentations only, with zero trained parameters.

**What it decides.** An atlas-grounded cost cannot distinguish L3 from L4 from L5 any
better than the atlas itself does. If neighbouring vertebrae overlap in canonical space
then no localiser, however good, recovers the level -- so this bounds the whole route from
above, independently of R5-R7's finding about the read-out. It is also the comparison that
says whether spine-anchoring was worth it: the same measurements under `body_box`, whose
long axis is the torso rather than the lumbar span.

**Why the numbers may not match the ones in circulation.** The existing figures -- lateral
0.049, A-P 0.083, along the spine 0.098, L3/L4 soft-IoU 0.16 -- were measured on twelve
subjects. This is 252, and only training subjects: an atlas built over everyone carries
held-out anatomy into every downstream number that uses it.

Usage::

    python scripts/experiments/build_atlas.py --frames spine_cpr body_box --out data/out/main/atlas
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import (
    LUMBAR_NAMES,
    atlas_metrics,
    build_population_atlas,
    patient_frame,
    soft_iou,
)
from deepusnav.anatomy.patient import load_population
from deepusnav.modes import get_mode


def mm_per_unit(patients, frame_kind: str, at: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """Population mean millimetres per canonical unit, so a spread can be read in anatomy.

    Canonical units are not comparable between frames -- `body_box` spreads its long axis
    over the whole torso while `spine_cpr` compresses it onto L1..L5 -- so a spread quoted
    in them says nothing across frames, which is exactly the comparison this script makes.
    """
    out = []
    for patient in patients:
        frame = patient_frame(patient, frame_kind)
        base = np.asarray(frame.from_canonical(at))
        row = []
        for axis in range(3):
            shifted = np.array(at, dtype=float)
            shifted[axis] += step
            row.append(np.linalg.norm(np.asarray(frame.from_canonical(shifted)) - base) / step)
        out.append(row)
    return np.mean(out, axis=0)


def report(atlas, patients, frame_kind: str) -> dict:
    metrics = atlas_metrics(atlas)
    channels = metrics["channels"] if "channels" in metrics else metrics
    l4 = channels.get("vertebrae_L4", {})
    scale = mm_per_unit(patients, frame_kind,
                        np.asarray(l4.get("centroid_u", [0.5, 0.5, 0.5]), dtype=float))

    rows = {}
    for name in LUMBAR_NAMES:
        c = channels.get(name)
        if not c:
            continue
        u = np.asarray(c["uncertainty_u"], dtype=float)
        rows[name] = {"centroid_u": c["centroid_u"], "uncertainty_u": u.tolist(),
                      "uncertainty_mm": (u * scale).tolist(),
                      "subject_centroid_std_u": c["subject_centroid_std_u"]}

    # Adjacent-level separability: the quantity a level-aware cost lives or dies on.
    pairs = {}
    for i in range(len(atlas.label_names) - 1):
        a, b = atlas.label_names[i], atlas.label_names[i + 1]
        ca = np.asarray(channels[a]["centroid_u"], dtype=float)
        cb = np.asarray(channels[b]["centroid_u"], dtype=float)
        pairs[f"{a}__{b}"] = {
            "soft_iou": float(soft_iou(atlas.occupancy[i], atlas.occupancy[i + 1])),
            "centre_distance_u": float(np.linalg.norm(ca - cb)),
            "centre_distance_mm": float(np.linalg.norm((ca - cb) * scale)),
        }
    return {"frame": frame_kind, "patients": len(atlas.patient_ids),
            "mm_per_canonical_unit": scale.tolist(), "levels": rows, "adjacent": pairs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="*", default=["spine_cpr", "body_box"])
    ap.add_argument("--mode", default="main")
    ap.add_argument("--grid", nargs=3, type=int, default=[32, 32, 32])
    ap.add_argument("--subjects", type=int, default=0,
                    help="cap the training subjects; 0 uses the whole development pool")
    ap.add_argument("--out", type=Path, default=Path("data/out/main/atlas"))
    ap.add_argument("--json", type=Path, default=Path("results/atlas/atlas_metrics.json"))
    args = ap.parse_args()

    preset = get_mode(args.mode)
    # Training subjects only, and the development pool rather than all of `train`: the
    # localiser and the target were both fitted on this set, and an atlas built over a
    # different one would make the pieces disagree about who was held out.
    pool = split_lib.dev_pool(split_lib.load(preset.split))
    if args.subjects:
        pool = pool[:args.subjects]
    print(f"loading {len(pool)} training subjects", flush=True)
    patients = load_population(str(preset.patients), pool)
    print(f"loaded {len(patients)}", flush=True)

    out: dict = {}
    for frame_kind in args.frames:
        print(f"\nbuilding atlas in {frame_kind} ...", flush=True)
        atlas = build_population_atlas(patients, frame_kind=frame_kind,
                                       grid=tuple(args.grid))
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / f"{frame_kind}.npz",
                            occupancy=atlas.occupancy,
                            label_names=np.array(atlas.label_names),
                            patient_ids=np.array(atlas.patient_ids),
                            centroids_u=atlas.centroids_u)
        out[frame_kind] = report(atlas, patients, frame_kind)

        r = out[frame_kind]
        print(f"  {r['patients']} subjects, "
              f"{np.round(r['mm_per_canonical_unit'], 1).tolist()} mm per unit")
        print(f"  {'level':>16} {'uncertainty (mm): lateral':>26} {'A-P':>8} {'spine':>8}")
        for name, row in r["levels"].items():
            mm = row["uncertainty_mm"]
            print(f"  {name:>16} {mm[0]:26.1f} {mm[1]:8.1f} {mm[2]:8.1f}")
        print(f"  {'adjacent pair':>28} {'soft-IoU':>9} {'centre distance':>16}")
        for pair, v in r["adjacent"].items():
            print(f"  {pair:>28} {v['soft_iou']:9.3f} {v['centre_distance_mm']:13.1f} mm")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwritten to {args.out} and {args.json}")


if __name__ == "__main__":
    main()
