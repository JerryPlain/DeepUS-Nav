"""Do we actually reproduce SonoGym's model-based renderer? Their frames vs ours.

    bash scripts/data/fetch_data.sh mb_reference      # a few episodes, ~10 MB
    python scripts/renderer/mb_parity.py

Vendoring their renderer is only worth something if the images that come out match the
images their benchmark reports numbers on. This is that check, and it is the reason
`ImagingConfig.use_ct` defaults to True.

`use_ct=False` is included as a **negative control**, not as a second pipeline: it swaps
the impedance map from CT to the per-tissue table, which lights up every segmentation
boundary, and it is what tells us this test can detect a mis-wiring at all.

**The comparison is distributional, not per-frame.** Their released episodes record no
probe pose (`observation.state` is all zeros), so there is no way to render the same view
they rendered. What removes most of the confound is *where* the frames come from: their
expert converges on L4, so the last quarter of each episode sits near the goal, and we
sample our poses around each subject's goal command to match. What is left compares
intensity distribution, speckle scale and how much of the frame is bright — enough to
separate "the same renderer" from "a renderer that lights up every segmentation boundary".

Their MB subset is `Isaac-robot-US-guidance-v0-single` (2052 episodes, single patient).
Their navigation config pins that patient to s0010, which we have, so this is the same
anatomy as well as the same renderer.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deepusnav.anatomy.patient import load_population
from deepusnav.envs.usnav_env import NavTask
from deepusnav.evaluation import record
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import SurfaceCommand
from deepusnav.us.reslice import LinearArrayGeometry

MB_SUBSET = "Isaac-robot-US-guidance-v0-single"
MB_PATIENT = "s0010"          # robotic_US_guidance.yaml: id_list: ['s0010']


def load_their_frames(root: Path, tail_frac: float = 0.25, stride: int = 12) -> np.ndarray:
    """Frames from the last ``tail_frac`` of each episode — where the expert has converged."""
    import pyarrow.parquet as pq
    from PIL import Image

    files = sorted(Path(root).rglob("episode_*.parquet"))
    if not files:
        raise SystemExit(
            f"no episodes under {root}. Fetch a few with:\n"
            f"  curl -sL -o ep0.parquet https://huggingface.co/datasets/"
            f"yunkao/SonoGym_lerobot_dataset/resolve/main/{MB_SUBSET}/data/chunk-000/"
            f"episode_000000.parquet"
        )
    out = []
    for f in files:
        recs = pq.read_table(f).to_pydict()["observation.images"]
        for i in range(int(len(recs) * (1 - tail_frac)), len(recs), stride):
            b = recs[i]["bytes"] if isinstance(recs[i], dict) else recs[i]
            out.append(np.asarray(Image.open(io.BytesIO(b)).convert("L"), np.float64) / 255.0)
    return np.stack(out)


def summarise(x: np.ndarray, name: str) -> dict:
    """Statistics that separate image *formation*, not image content."""
    m = uniform_filter(x, (1, 5, 5))
    sd = np.sqrt(np.clip(uniform_filter(x * x, (1, 5, 5)) - m * m, 0, None))
    s = {
        "mean": float(x.mean()),
        "p99": float(np.percentile(x, 99)),
        "dark_frac": float(np.mean(x < 0.02)),
        "local_sd": float(sd.mean()),
        "bright_frac": float(np.mean(x > 0.3)),
    }
    print(f"{name:22s} mean {s['mean']:.3f}   p99 {s['p99']:.3f}   "
          f"dark {s['dark_frac']:.2f}   local-sd {s['local_sd']:.4f}   "
          f"bright(>0.3) {s['bright_frac']:.4f}")
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path,
                    default=Path("data_raw/sonogym_mb_reference"),
                    help=f"downloaded episodes of {MB_SUBSET}")
    # Deliberately not the full population: this is a parity check against SonoGym's
    # *released frames*, which were rendered from their own volumes. Pointing it at our
    # raw-TotalSegmentator assets would compare two things that differ by a one-voxel
    # skin shell and call the difference a renderer disagreement.
    ap.add_argument("--patients", type=Path, default=Path("data/patients_spine"))
    ap.add_argument("--pid", default=MB_PATIENT)
    ap.add_argument("--jitter-mm", type=float, default=3.0,
                    help="spread of our sampled poses around the goal command")
    ap.add_argument("--stride", type=int, default=12,
                    help="frame stride inside each reference episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    theirs = load_their_frames(args.reference, stride=args.stride)
    pop = load_population(args.patients, [args.pid])
    if not pop:
        raise SystemExit(f"{args.pid} not prepared under {args.patients}")
    patient = pop[0]
    hm = patient.heightmap
    goal = NavTask(target="vertebrae_L4").goal_command(patient)
    geom = LinearArrayGeometry()

    rng = np.random.default_rng(args.seed)
    cmds = [SurfaceCommand(goal.x + rng.normal(0, args.jitter_mm),
                           goal.z + rng.normal(0, args.jitter_mm),
                           goal.alpha + rng.normal(0, 0.1))
            for _ in range(len(theirs))]

    print(f"{len(theirs)} frames each, at/near the L4 goal on {patient.pid}, "
          f"geometry {geom.n_ax}x{geom.n_lat} @ {geom.pitch_mm} mm\n")
    ref = summarise(theirs, "SonoGym MB (theirs)")

    rows = {}
    # The last row is a negative control, not an alternative pipeline. Without a variant
    # that visibly fails, "we match them at 0.05" is unfalsifiable.
    variants = [("ours (default, +CT)", {}),
                ("  + truncated voxels", {"truncate_voxels": True}),
                ("  + truncated pose too", {"sonogym_exact": True}),
                ("CONTROL: labels only", {"use_ct": False})]
    for name, kw in variants:
        cfg = ImagingConfig(geometry=geom, randomize=False, device=args.device, **kw)
        imgs = np.stack([
            render_view(patient, c.pose(hm, nearest=cfg.sonogym_exact), cfg,
                        rng=np.random.default_rng(i))[0]
            for i, c in enumerate(cmds)])
        rows[name] = summarise(imgs, name)

    print("\nrelative error against their frames (lower is closer):")
    summary = {}
    for name, s in rows.items():
        err = {k: abs(s[k] - ref[k]) / max(abs(ref[k]), 1e-9) for k in ref}
        worst = max(err, key=err.get)
        summary[name] = {"mean_rel_err": round(float(np.mean(list(err.values()))), 4),
                         "worst_metric": worst, "worst_rel_err": round(float(err[worst]), 4)}
        print(f"  {name:22s} mean of |rel err| {np.mean(list(err.values())):.2f}"
              f"   worst: {worst} {err[worst]:.2f}")

    path = record("mb_parity",
                  {"reference_frame_stats": {k: round(float(v), 4)
                                             for k, v in ref.items()},
                   "variants": summary, "n_frames": len(theirs)},
                  args=args,
                  notes="the labels-only row is a negative control: without a variant that "
                        "visibly fails, a low parity number is unfalsifiable")
    print(f"\nrecorded -> {path}")


if __name__ == "__main__":
    main()
