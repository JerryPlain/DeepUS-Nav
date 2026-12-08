"""The population L4 target: where the atlas says the probe should end up.

The minimal Atlas cost is ``||û - mu_L4||``, and `mu_L4` is the only place population
information enters it. What that vector *is* therefore decides how good the cost can
possibly be, independently of any localiser -- so it is computed here, once, from training
subjects only, and written to a file that both the ranking and the planner read.

**The target is a probe pose, not a vertebra centroid.** Matching the target's `(x, z)`
indices does not put L4 in the image: over all 417 subjects it leaves L4 out of plane by
more than 3 mm on 84 % of them. `NavTask.goal_command` instead solves for the command whose
imaging plane cuts the target, which lifts "L4 is the most visible vertebra" from 63.3 % to
98.3 %. The statistic below is over those solved poses.

**The rotation is not a statistic.** `NavTask.goal_alpha` is a fixed pi for every subject,
so the goal angle has zero population spread and needs no atlas -- what a localiser has to
supply for the angle term is the *current* angle, and the action already says how it
changes.

Usage::

    python scripts/experiments/atlas_target.py --out results/atlas/target_spine_cpr.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.envs import NavTask
from deepusnav.probe.surface_cmd import SurfaceCommand
from deepusnav.us.reslice import LinearArrayGeometry


def local_scale_mm(frame, u: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """Millimetres per canonical unit, per axis, at ``u``.

    The canonical frame is anisotropic -- measured at roughly 350 mm per unit laterally
    against 165 along the spine -- so a Euclidean distance in canonical units is not a
    distance in anatomy, and a cost built on one ranks the wrong thing.

    It is also patient-specific, and a deployed system does not have the patient's frame:
    building it needs their CT. So the *population mean* of this vector is stored with the
    target and used at deployment, which is a training-set statistic like the target
    itself. The spread across subjects is stored beside it so the approximation is
    visible rather than assumed.
    """
    base = np.asarray(frame.from_canonical(u))
    out = np.empty(3)
    for axis in range(3):
        shifted = u.copy()
        shifted[axis] += step
        out[axis] = np.linalg.norm(np.asarray(frame.from_canonical(shifted)) - base) / step
    return out


def goal_in_canonical(pid: str, task: NavTask, geometry, frame_kind: str,
                      patients: str = "data/patients"):
    """One subject's solved L4 goal, in world mm and in canonical coordinates."""
    patient = load_population(patients, [pid])[0]
    command = task.goal_command(patient, geometry)
    world = SurfaceCommand.from_array(command.as_array()).pose(patient.heightmap)[:3, 3]
    frame = patient_frame(patient, frame_kind)
    u = np.asarray(frame.to_canonical(world))
    return u, np.asarray(world), float(command.as_array()[2]), frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default="spine_cpr")
    ap.add_argument("--target", default="vertebrae_L4")
    ap.add_argument("--subjects", type=int, default=0,
                    help="cap the training subjects used; 0 uses the whole dev pool")
    ap.add_argument("--patients", default="data/patients")
    ap.add_argument("--out", type=Path, default=Path("results/atlas/target_spine_cpr.json"))
    args = ap.parse_args()

    geometry = LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)
    task = NavTask(target=args.target)
    split = split_lib.load()
    # Training subjects only. A target estimated with a held-out subject in it is a leak
    # of exactly the quantity the experiment is about.
    pool = split_lib.dev_pool(split)
    if args.subjects:
        pool = pool[:args.subjects]

    coords, angles, used, scales = [], [], [], []
    for pid in pool:
        try:
            u, _, alpha, frame = goal_in_canonical(pid, task, geometry, args.frame,
                                                   args.patients)
        except Exception as exc:                      # a subject without usable landmarks
            print(f"  {pid}: skipped ({type(exc).__name__})", flush=True)
            continue
        coords.append(u)
        angles.append(alpha)
        used.append(pid)
        scales.append(local_scale_mm(frame, u))
    if not coords:
        raise SystemExit("no training subject yielded a goal pose")

    u = np.stack(coords)
    mu, sigma = u.mean(0), np.cov(u.T)
    spread = np.linalg.norm(u - mu, axis=1)
    payload = {
        "frame": args.frame, "target": args.target,
        "n_subjects": len(used), "subjects": used,
        "mu": mu.tolist(), "cov": sigma.tolist(), "std_per_axis": u.std(0).tolist(),
        "spread_median": float(np.median(spread)),
        "spread_p90": float(np.percentile(spread, 90)),
        "alpha_mean": float(np.mean(angles)), "alpha_std": float(np.std(angles)),
        # Millimetres per canonical unit. Deployment has no patient frame, so the cost
        # uses this population mean; the spread says how rough that stand-in is.
        "scale_mm_per_unit": np.mean(scales, axis=0).tolist(),
        "scale_std": np.std(scales, axis=0).tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"\nframe={args.frame}  target={args.target}  subjects={len(used)}")
    print(f"  mu_L4        = {np.round(mu, 4).tolist()}")
    print(f"  std per axis = {np.round(u.std(0), 4).tolist()}   (lateral, A-P, spine)")
    print(f"  |u - mu|     : median {np.median(spread):.4f}  p90 {np.percentile(spread, 90):.4f}")
    print(f"  scale        = {np.round(np.mean(scales, 0), 1).tolist()} "
          f"+/- {np.round(np.std(scales, 0), 1).tolist()} mm per canonical unit")
    print(f"  goal alpha   : {np.mean(angles):.4f} +/- {np.std(angles):.4f} rad "
          f"-- {'constant, needs no atlas' if np.std(angles) < 1e-6 else 'varies'}")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
