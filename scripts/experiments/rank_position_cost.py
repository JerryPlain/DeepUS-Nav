"""Stage 1A: does the localiser have *relative* precision, at the scale a fan asks about?

The position probe's held-out error is 32.4 mm. Inside one candidate fan the eight actions
differ by a median of 9 mm of position error. Read together those two numbers look like a
refutation -- a ruler three times coarser than the thing it has to measure -- but they do
not settle it, because an absolute error decomposes:

    û(p,t) - u(p,t)  =  b(p)  +  e(p,t)

``b(p)`` is whatever this patient is systematically offset by, and it **cancels** when two
candidates from the same anchor are compared. ``e(p,t)`` is per-frame and does not. So:

* if the 32.4 mm is mostly ``b(p)``, an atlas-grounded cost can rank actions well while
  looking hopeless in absolute millimetres, and Version 4's Stage 4 has a route;
* if it is mostly ``e(p,t)``, then driving the absolute error from 32 mm to 20 mm buys
  nothing for ranking, and A1/B0/B1 should be optimising fan-relative precision instead.

This script measures which, and then scores the coordinate cost itself on the same fans
and the same metric `rank_actions.py` uses, so the two land in one table.

**Three arms, and the middle one is the interesting one.**

``oracle_coord``
    The true canonical coordinate instead of a predicted one. Version 4 2.4's third upper
    bound: what an atlas-coordinate cost could do with a *perfect* localiser. If this is
    at chance the problem is the cost's definition, not the localiser.
``atlas_coord``
    The head's coordinate, as deployed.
``atlas_coord_debiased``
    The head's coordinate with that patient's own median offset removed. Not deployable --
    it uses held-out truth to estimate the offset -- and that is the point: it separates
    "the localiser cannot resolve this" from "the localiser is miscalibrated per patient",
    which are different problems with different fixes.

**The goal is the other half, and the three arms above still cheat on it.** They measure
distance to *this patient's own* solved L4 pose, which on a held-out patient is exactly as
unavailable as the goal image the published baseline needs. The deployable target is the
population statistic, and `--atlas-target` adds the two arms that use it:

``oracle_coord@atlas``
    True coordinate, population target. **The atlas target's own ceiling** -- what the cost
    could do with a perfect localiser and the only target a new patient actually gets. If
    this is weak, no localiser can rescue it and the population target itself is the thing
    to fix.
``atlas_coord@atlas``
    Learned coordinate, population target. The fully deployable number, and the only row of
    the main table that is not an upper bound.

Run on `splits.dev_holdout()`, never on val. The head is fitted on `splits.dev_pool()` and
the disjointness is asserted rather than assumed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import zlib
from pathlib import Path

import numpy as np

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.envs import NavTask
from deepusnav.models.atlas_probe import frame_coordinates, load_head, representation
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.modes import MODES, get_mode
from deepusnav.probe.surface_cmd import SurfaceCommand
from deepusnav.ranking import Scoreboard, iter_shards, reliable
from deepusnav.us.reslice import LinearArrayGeometry


def shard_geometry(transitions: Path) -> LinearArrayGeometry:
    """The imaging geometry these transitions were generated with, from their own manifest.

    The goal pose is *solved* against the imaging plane, so it depends on the geometry.
    Hard-coding one here would silently drift from the data the day a sweep changes it,
    and the failure would look like a localiser that got worse.
    """
    metas = sorted(transitions.glob("meta_*.json"))
    if not metas:
        raise SystemExit(f"{transitions} has no meta_*.json; cannot recover the geometry")
    g = json.loads(metas[0].read_text())["imaging"]["geometry"]
    return LinearArrayGeometry(pitch_mm=g["pitch_mm"], n_lat=g["n_lat"], n_ax=g["n_ax"])


def check_goal(batch, goal_cmd, patient, edges, w_pos: float, tol: float = 1e-3) -> None:
    """Assert the recovered goal is the one the stored errors were measured against.

    `pos_error_mm` was written at generation time from the environment's own goal. This
    recomputes it from the goal solved here and compares. A goal that is subtly different
    -- a changed default, a geometry read from the wrong place -- produces a cost that is
    wrong everywhere by a smooth amount, which no ranking metric would flag.
    """
    goal = goal_cmd.as_array()
    spacing = patient.heightmap.spacing_mm[[0, 2]]
    cur = batch.next_command[edges]
    predicted = np.linalg.norm((cur[:, :2] - goal[:2]) * spacing, axis=1)
    stored = batch.next_pos_error_mm[edges]
    worst = float(np.abs(predicted - stored).max())
    if worst > tol:
        raise SystemExit(
            f"{patient.pid}: the goal recovered here disagrees with the goal the shard's "
            f"errors were measured against, by up to {worst:.3f} mm. The cost would be "
            "measured against the wrong target. Check NavTask settings and the geometry.")


def _mahalanobis(d: np.ndarray, precision: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, precision, d), 0.0))


def world_of(commands: np.ndarray, patient) -> np.ndarray:
    return np.stack([SurfaceCommand.from_array(c).pose(patient.heightmap)[:3, 3]
                     for c in commands])


def run(args) -> dict:
    preset = get_mode(args.mode)
    transitions = preset.root / "transitions" / args.split
    head, meta = load_head(args.head, args.device)
    frame_kind, kind = meta["frame"], meta["representation"]
    # A value head emits the cost directly; there is no coordinate to map through a frame,
    # so the localisation decomposition does not apply to it and the oracle arms, which
    # need true coordinates, are unaffected.
    is_value = meta.get("output", "coord") == "value"

    holdout = (split_lib.dev_holdout(split_lib.load(preset.split)) if args.dev_holdout else args.only)
    if holdout is None:
        raise SystemExit("choose subjects with --dev-holdout or --only")
    leaked = sorted(set(holdout) & set(meta["fitted_on"]))
    if leaked:
        raise SystemExit(
            f"this head was fitted on {len(leaked)} of the subjects it is about to be "
            f"scored on: {' '.join(leaked[:8])}. Refit on splits.dev_pool().")

    atlas_mu = None
    if args.atlas_target:
        blob = json.loads(Path(args.atlas_target).read_text())
        if blob["frame"] != frame_kind:
            raise SystemExit(
                f"the atlas target is in {blob['frame']} but the head predicts "
                f"{frame_kind}; the same three numbers name a different place in each")
        leaked_target = sorted(set(holdout) & set(blob["subjects"]))
        if leaked_target:
            raise SystemExit(
                f"the population target was estimated with {len(leaked_target)} of the "
                f"subjects it is about to be scored on: {' '.join(leaked_target[:8])}")
        atlas_mu = np.asarray(blob["mu"], dtype=float)
        # The atlas's own spread about that target. Inverting it turns the cost into a
        # Mahalanobis distance -- "how many target-uncertainties away" rather than "how
        # many millimetres" -- which is what a probabilistic atlas actually says. Scored
        # as an extra arm on the same fans, because the task is still measured in
        # millimetres and down-weighting an axis the atlas is unsure about is a choice
        # that could go either way.
        atlas_precision = (np.linalg.inv(np.asarray(blob["cov"], dtype=float))
                           if "cov" in blob else None)

    cache = CachedLatents(Path(args.latents) / args.split)
    geometry = shard_geometry(transitions)
    task = NavTask(target=args.target)
    board, errors, errors_target = Scoreboard(), [], []
    gains, moved = [], []

    for pid, batch, fans in iter_shards(transitions, only=holdout,
                                        available=cache.patients, max_fans=args.max_fans):
        patient = load_population(str(preset.patients), [pid])[0]
        frame = patient_frame(patient, frame_kind)
        goal_cmd = task.goal_command(patient, geometry)
        check_goal(batch, goal_cmd, patient, np.concatenate([f.edges for f in fans]),
                   args.w_pos)
        goal_mm = SurfaceCommand.from_array(goal_cmd.as_array()).pose(
            patient.heightmap)[:3, 3]
        # The population target, expressed in *this* patient's millimetres. The canonical
        # frame is what carries it across subjects; the distance the cost measures has to
        # be in the anatomy the probe is actually moving through.
        atlas_goal_mm = (None if atlas_mu is None
                         else np.asarray(frame.from_canonical(atlas_mu)))
        if atlas_mu is not None:
            errors_target.append(float(np.linalg.norm(atlas_goal_mm - goal_mm)))

        # One gather per patient, not one per fan: a full-frame cache is a 12 GB memmap on
        # a network filesystem and 2 000 fans is 18 000 four-kilobyte reads otherwise.
        wanted = np.unique(np.concatenate(
            [np.concatenate([[f.anchor], f.next_index]) for f in fans]))
        row_of = {int(f): i for i, f in enumerate(wanted)}
        features = np.concatenate([
            representation(cache.gather(pid, wanted[s:s + args.chunk]).numpy(), kind)
            for s in range(0, len(wanted), args.chunk)])
        predicted = head.predict(features)
        predicted_mm = (None if is_value
                        else np.asarray(frame.from_canonical(predicted)))
        true_mm, _ = frame_coordinates(batch, patient, frame_kind, keep=wanted)

        # b(p) as this patient's median offset. Median rather than mean so that a handful
        # of frames where the head is wildly wrong does not define the whole patient's
        # calibration -- the tail is what a mean would report as the systematic part.
        error = (np.zeros_like(true_mm) if is_value else predicted_mm - true_mm)
        bias = np.median(error, axis=0)
        errors.append({"patient": pid, "n": len(wanted),
                       "bias_mm": bias.tolist(),
                       "total": np.linalg.norm(error, axis=1),
                       "residual": np.linalg.norm(error - bias, axis=1),
                       "axis_total": np.abs(error).mean(0),
                       "axis_residual": np.abs(error - bias).mean(0)})

        for fan in fans:
            rows = np.array([row_of[int(f)] for f in fan.next_index])
            if not is_value:
                # **Local gain.** Inside a fan the candidates are a few millimetres apart,
                # so any error that varies smoothly with position is nearly constant
                # across them and should cancel -- which would make the ranking work. It
                # does not, so the remaining explanation is that the prediction barely
                # moves when the probe does. This regresses the predicted displacement on
                # the true one, within the fan: a gain of 1 is a head that tracks motion
                # at this scale, a gain of 0 is one that returns the same answer whatever
                # the eight candidates did.
                dt = true_mm[rows] - true_mm[rows].mean(0)
                dp = predicted_mm[rows] - predicted_mm[rows].mean(0)
                denominator = float((dt * dt).sum())
                if denominator > 1e-9:
                    gains.append(float((dp * dt).sum() / denominator))
                    moved.append(float(np.linalg.norm(dt, axis=1).mean()))
            learned = ({"value_head": predicted[rows].reshape(-1)} if is_value else {
                "atlas_coord": np.linalg.norm(predicted_mm[rows] - goal_mm, axis=1),
                "atlas_coord_debiased": np.linalg.norm(
                    predicted_mm[rows] - bias - goal_mm, axis=1)})
            arms = {
                "oracle_coord": np.linalg.norm(true_mm[rows] - goal_mm, axis=1),
                **learned,
                **({} if atlas_mu is None else {
                    "oracle_coord@atlas": np.linalg.norm(
                        true_mm[rows] - atlas_goal_mm, axis=1),
                    **({} if is_value else {
                        "atlas_coord@atlas": np.linalg.norm(
                            predicted_mm[rows] - atlas_goal_mm, axis=1),
                        **({} if atlas_precision is None else {
                            "atlas_coord@atlas_maha": _mahalanobis(
                                predicted[rows] - atlas_mu, atlas_precision)}),
                    }),
                }),
                # crc32, not `hash()`: Python randomises string hashing per process
                # unless PYTHONHASHSEED is set, so the control arm would differ between
                # two runs of the same command -- in a repository where every number is
                # supposed to be traceable to a commit.
                "random": np.random.default_rng(
                    zlib.crc32(f"{pid}:{fan.anchor}".encode())).random(len(fan)),
            }
            # The task's own potential mixes position and rotation, and a coordinate cost
            # has no rotation term at all -- inside a fan the candidates span a median 17
            # degrees. Scoring against position alone separates "the localiser cannot
            # resolve this" from "this cost structurally ignores half the objective".
            position_only = dataclasses.replace(
                fan, truth=batch.next_pos_error_mm[fan.edges])
            for name, cost in arms.items():
                board.add(name, fan, cost)
                board.add(f"{name}|pos_only", position_only, cost)

    if not errors:
        raise SystemExit("no held-out patient had both a shard and a cached latent")
    total = np.concatenate([e["total"] for e in errors])
    residual = np.concatenate([e["residual"] for e in errors])
    axes = ("lateral", "ap", "spine")
    localisation = {
        "patients": len(errors), "frames": int(len(total)),
        "median_mm": float(np.median(total)),
        "p90_mm": float(np.percentile(total, 90)),
        "median_after_removing_patient_bias_mm": float(np.median(residual)),
        "p90_after_removing_patient_bias_mm": float(np.percentile(residual, 90)),
        # How much of the squared error a per-patient constant explains. This is the
        # number Gate 1A turns on.
        "bias_share_of_variance": float(
            1 - (residual ** 2).mean() / max((total ** 2).mean(), 1e-12)),
        "per_axis_mm": {a: float(np.mean([e["axis_total"][i] for e in errors]))
                        for i, a in enumerate(axes)},
        "per_axis_after_bias_mm": {a: float(np.mean([e["axis_residual"][i] for e in errors]))
                                   for i, a in enumerate(axes)},
        "per_patient_bias_mm": {e["patient"]: e["bias_mm"] for e in errors},
    }
    if gains:
        g = np.array(gains)
        localisation["local_gain"] = {
            "median": float(np.median(g)), "mean": float(g.mean()),
            "p10": float(np.percentile(g, 10)), "p90": float(np.percentile(g, 90)),
            "fans": len(g), "mean_true_displacement_mm": float(np.mean(moved))}
    if errors_target:
        t = np.array(errors_target)
        localisation["atlas_target_error_mm"] = {
            "median": float(np.median(t)), "p90": float(np.percentile(t, 90)),
            "max": float(t.max()), "patients": len(t)}
    return {"localisation": localisation, "ranking": board.table(n_boot=args.n_boot),
            "head": {k: v for k, v in meta.items() if k != "fitted_on"},
            "fitted_on": len(meta["fitted_on"]), "heldout": sorted(holdout)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--mode", choices=tuple(MODES), default="main")
    ap.add_argument("--split", default="train")
    ap.add_argument("--latents", type=Path, required=True)
    ap.add_argument("--dev-holdout", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--atlas-target", type=Path, default=None,
                    help="scripts/experiments/atlas_target.py output. Adds the two arms that use the "
                         "*population* L4 target instead of this patient's own solved "
                         "goal -- the only ones that are deployable.")
    ap.add_argument("--target", default="vertebrae_L4")
    ap.add_argument("--w-pos", type=float, default=0.03)
    ap.add_argument("--max-fans", type=int, default=8000)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    out = run(args)
    loc = out["localisation"]
    print(f"localisation on {loc['patients']} held-out patients, {loc['frames']} frames\n")
    print(f"  median error                        {loc['median_mm']:7.1f} mm"
          f"   (p90 {loc['p90_mm']:.1f})")
    print(f"  after removing each patient's bias  "
          f"{loc['median_after_removing_patient_bias_mm']:7.1f} mm"
          f"   (p90 {loc['p90_after_removing_patient_bias_mm']:.1f})")
    print(f"  share of squared error that is a per-patient constant: "
          f"{100 * loc['bias_share_of_variance']:.1f}%")
    print("  per axis (mm), before / after removing the bias:")
    for axis in loc["per_axis_mm"]:
        print(f"      {axis:>8}  {loc['per_axis_mm'][axis]:6.1f}  ->  "
              f"{loc['per_axis_after_bias_mm'][axis]:6.1f}")

    if "local_gain" in loc:
        g = loc["local_gain"]
        print(f"\n  local gain over {g['fans']} fans -- predicted displacement regressed "
              f"on true,\n  within a fan whose candidates sit "
              f"{g['mean_true_displacement_mm']:.1f} mm apart on average:\n"
              f"      median {g['median']:.3f}   mean {g['mean']:.3f}   "
              f"p10 {g['p10']:.3f}   p90 {g['p90']:.3f}      (1.0 = tracks the motion)")
    if "atlas_target_error_mm" in loc:
        t = loc["atlas_target_error_mm"]
        print(f"\n  population target vs this patient's own goal, over {t['patients']} "
              f"patients:\n      median {t['median']:.1f} mm   p90 {t['p90']:.1f} mm   "
              f"max {t['max']:.1f} mm")
    header = (f"\n{'arm':>26} {'fans':>7} {'pat':>4} {'top-1':>8} {'excess 95% CI':>18} "
              f"{'AUC':>7} {'r_within':>19}")
    print(header)
    print("-" * (len(header) - 1))
    for name, s in out["ranking"].items():
        lo, hi = s["top1_ci"]
        rlo, rhi = s["r_within_ci"]
        star = "?" if not reliable(s) else ("*" if rlo > 0 or rhi < 0 else " ")
        print(f"{name:>26} {s['fans']:7d} {s['patients']:4d} {100 * s['top1']:7.1f}% "
              f"[{100 * (lo - s['chance_top1']):+6.2f},{100 * (hi - s['chance_top1']):+6.2f}]pp "
              f"{s['auc']:7.3f} {s['r_within']:+7.4f}[{rlo:+.3f},{rhi:+.3f}]{star}")
    print("\n`|pos_only` scores the same cost against position error alone, with the "
          "rotation term\nthe task's potential also contains dropped -- a coordinate cost "
          "has no rotation term.\n`?` means too few patients to resample: the interval is "
          "arithmetic, not evidence.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
