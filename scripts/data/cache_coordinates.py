"""Every frame's anatomy coordinate, cached beside the latents that training reads.

The predictor's auxiliary loss (M3, `train_world_model.py --aux-coord`) needs the canonical
coordinate `u` of the frame it is asked to predict, for every training window, every step.
Computing it inside the loop is not an option: `frame_coordinates` rebuilds a probe pose per
frame from the stored command and the patient's heightmap, which is ~5 s for a patient's
23 100 frames -- fine once, ruinous per batch. So it is done once here, per patient, and the
result is 277 KB a patient.

**Why it is not simply a column in the shard.** `u` is not a property of the frame; it is a
property of the frame *and a choice of canonical frame*. `spine_cpr` and `body_box` assign
different coordinates to the same probe pose, and which one an experiment uses is an
analysis-time decision the generator must not pre-empt (`atlas_probe.frame_coordinates`
says this too). Caching therefore keys on the frame kind: `<out>/<frame>/<split>/<pid>.npy`,
and a run that changes the frame gets a different directory rather than a stale file.

Two arrays a patient, both indexed by *shard frame number* so they line up with
`CachedLatents` without a second index:

``<pid>.npy``        (N, 3) float32 -- canonical coordinate `u`
``<pid>.world.npy``  (N, 3) float32 -- the same pose in the patient's own millimetres

The millimetre copy costs nothing and is what makes an error reportable in units a reader
can check against anatomy (34 mm between adjacent lumbar levels); canonical units are not
comparable across patients and a spread quoted in them means nothing.

Usage::

    python scripts/data/cache_coordinates.py --mode main --splits train val test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from deepusnav.anatomy.patient import load_population
from deepusnav.envs import TransitionBatch
from deepusnav.models.atlas_probe import frame_coordinates
from deepusnav.models.world_model_data import shard_paths
from deepusnav.modes import MODES, get_mode


def cache_split(transitions: Path, patients_root: Path, out: Path, frame: str,
                overwrite: bool = False) -> dict:
    """Write one split's coordinates. Resumable: an existing pair is left alone."""
    out.mkdir(parents=True, exist_ok=True)
    written, skipped, started = [], [], time.perf_counter()
    for shard in shard_paths(transitions):
        pid = shard.stem
        u_path, world_path = out / f"{pid}.npy", out / f"{pid}.world.npy"
        if u_path.exists() and world_path.exists() and not overwrite:
            skipped.append(pid)
            continue
        batch = TransitionBatch.load(shard, with_images=False)
        # Every frame, not only the ones some cache happens to hold. The coordinates are
        # 277 KB a patient against the latents' 4.5 GB, so restricting them to today's
        # latent cache would save nothing and would silently make tomorrow's cache
        # unusable -- the failure would be a KeyError deep in a training run.
        n_frames = int(max(batch.anchor_index.max(), batch.next_index.max())) + 1
        patient = load_population(str(patients_root), [pid])[0]
        world, u = frame_coordinates(batch, patient, frame, keep=np.arange(n_frames))
        np.save(u_path, u.astype(np.float32))
        np.save(world_path, world.astype(np.float32))
        written.append(pid)
        if len(written) % 25 == 0:
            print(f"    {len(written)} written, {time.perf_counter() - started:.0f}s",
                  flush=True)
    return {"written": written, "skipped": skipped,
            "seconds": round(time.perf_counter() - started, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--frame", default="spine_cpr",
                    help="the canonical frame the coordinates are expressed in; the "
                         "atlas target and every probe use spine_cpr")
    ap.add_argument("--out", type=Path, default=None,
                    help="defaults to <mode root>/coords/<frame>")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute patients that are already cached")
    args = ap.parse_args()

    preset = get_mode(args.mode)
    root = args.out or preset.root / "coords" / args.frame
    report = {}
    for split in args.splits:
        transitions = preset.root / "transitions" / split
        if not transitions.exists():
            print(f"  {split}: no shards under {transitions}, skipped")
            continue
        print(f"  {split} -> {root / split}", flush=True)
        report[split] = cache_split(transitions, preset.patients, root / split,
                                    args.frame, overwrite=args.overwrite)
        r = report[split]
        print(f"    {len(r['written'])} written, {len(r['skipped'])} already there, "
              f"{r['seconds']}s")

    # The frame travels with the numbers. A coordinate read back without knowing which
    # canonical frame produced it is three plausible floats meaning nothing.
    (root / "coords.json").write_text(json.dumps(
        {"frame": args.frame, "mode": args.mode,
         "patients": {s: len(r["written"]) + len(r["skipped"]) for s, r in report.items()},
         "source": str(preset.root / "transitions")}, indent=2) + "\n")
    print(f"manifest -> {root / 'coords.json'}")


if __name__ == "__main__":
    main()
