"""Score a recorded run on the rig with the reference closed-loop metrics.

The reference implementation scores a simulated episode from the true distance between
the probe and the target at every step (``deepusnav.envs.protocol.episode_metrics``,
``acquisition_metrics``, ``aggregate``).  On the rig there is no simulator to ask, so
the truth has to be planted: the operator holds the probe over L4 once and records the
robot's pose there (``tools/mark_target.py``).  From then on every tick of a run has a
position error -- the in-plane distance from the probe to that pose -- and the same
functions apply with the same names, thresholds and semantics, so a row here can be read
against a row from ``run_closed_loop.py``.

What the simulator has that the rig does not, and what is done about it:

* ``angle_error`` -- the loop never commands rotation, so ``sonogym_final_rot_error_deg``
  is not reported rather than reported as zero.
* ``target_in_view`` -- the simulator knows whether L4 is in the frame; the rig has no
  such detector.  The proxy is geometric: L4 counts as in view when the probe's final
  in-plane error is within half the atlas window laterally (37.5 mm) and within the
  target tolerance along the spine (20 mm).  Named as a proxy in every output.
* ``reward`` -- none.

Alongside the truth, whatever the loop itself was minimising is summarised separately and
named so it can never be mistaken for a measurement: ``belief_*`` on the atlas route (its
expected distance to the target, in millimetres) and ``wm_cost_*`` on the world-model
route (the appearance goal's latent distance, in no unit at all).  Both are what the
operator watched; neither measures where the probe is, and the truth metrics above are
the only comparison between the two routes.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

#: The reference's thresholds, verbatim (deepusnav.envs.protocol).
FINE_MM = 10.0
COARSE_MM = 20.0
ACQUIRE_MM = 30.0
RETENTION_STEPS = 5
SUCCESS_TIERS_MM = (5.0, 10.0, 20.0, 30.0)
#: The rig's proxy for "the target vertebra is in the last frame".
IN_VIEW_LATERAL_MM = 37.5
IN_VIEW_CRANIO_MM = 20.0


# ------------------------------------------------------------------ the truth ----
def in_plane_axes(calibration: dict | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Unit lateral and cranio-caudal directions in the base frame's XY plane.

    From the surface calibration the run recorded; None when there is none, in which
    case the error is reported as a length only.
    """
    if not calibration:
        return None
    try:
        lat = np.asarray(calibration["surface_lateral_mm"], dtype=float)[:2]
        cra = np.asarray(calibration["surface_cranio_caudal_mm"], dtype=float)[:2]
    except (KeyError, TypeError, ValueError):
        return None
    if np.linalg.norm(lat) < 1e-9 or np.linalg.norm(cra) < 1e-9:
        return None
    return lat / np.linalg.norm(lat), cra / np.linalg.norm(cra)


def position_errors(poses_mm: np.ndarray, target_mm: np.ndarray,
                    axes: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """In-plane error of every recorded pose to the target, and its two components.

    In plane because the probe rides the skin: the Z of a pose is the phantom's surface
    height where the probe happens to be, not a navigation error.
    """
    p = np.atleast_2d(np.asarray(poses_mm, dtype=float))[:, :2]
    t = np.asarray(target_mm, dtype=float)[:2]
    e = p - t
    out = {"pos_error_mm": np.linalg.norm(e, axis=1)}
    if axes is not None:
        lat, cra = axes
        out["lateral_mm"] = e @ lat
        out["cranio_mm"] = e @ cra
    return out


def acquisition_metrics(pos: np.ndarray, radius: float = ACQUIRE_MM,
                        retention_steps: int = RETENTION_STEPS) -> dict:
    """The reference's Task 3A/3B numbers, unchanged: hit, steps to hit, retention over
    the next ``retention_steps``, occupancy, final_within."""
    pos = np.asarray(pos, dtype=float)
    inside = pos <= radius
    first = int(np.flatnonzero(inside)[0]) if inside.any() else -1
    if first >= 0:
        after = inside[first + 1:first + 1 + retention_steps]
        retention = float(after.mean()) if len(after) else float("nan")
    else:
        retention = float("nan")
    tag = f"@{radius:g}mm"
    return {f"ours_hit{tag}": bool(first >= 0), f"ours_steps_to_hit{tag}": first,
            f"ours_retention{tag}": retention, f"ours_occupancy{tag}": float(inside.mean()),
            f"ours_final_within{tag}": bool(inside[-1])}


def episode_metrics(pos_error_mm: np.ndarray, *, lateral_mm: np.ndarray | None = None,
                    cranio_mm: np.ndarray | None = None, success_mm: float = FINE_MM) -> dict:
    """The reference's per-episode metrics on a real trace, same keys where the rig can
    supply the quantity.  ``target_in_view_final`` is the geometric proxy."""
    pos = np.asarray(pos_error_mm, dtype=float)
    if pos.ndim != 1 or len(pos) == 0 or not np.isfinite(pos).all():
        raise ValueError("need a non-empty, finite trace of position errors")
    reached = np.flatnonzero(pos <= success_mm)
    out = {
        "sonogym_final_pos_error_mm": float(pos[-1]),
        "ours_success": bool(len(reached) > 0),
        "ours_steps_to_success": int(reached[0]) if len(reached) else -1,
        "ours_best_pos_error_mm": float(pos.min()),
        "ours_initial_pos_error_mm": float(pos[0]),
        "ours_improvement_mm": float(pos[0] - pos[-1]),
        **acquisition_metrics(pos),
    }
    if cranio_mm is not None:
        # The lateral offset is set by hand before a run is armed, so the two axes are
        # scored apart as well as together. On 2026-09-21 a run passed within 1.2 mm of L4
        # along the spine while 76 mm off it across, and a single planar number says only
        # the second. The best value is a closest approach, not an arrival: read it with
        # the final one. Prefixed rather than replacing anything: `ours_*` stays the plane.
        along = episode_metrics(np.abs(np.asarray(cranio_mm, dtype=float)),
                                success_mm=success_mm)
        out.update({f"cranio_{k}": v for k, v in along.items()
                    if k.startswith(("ours_", "sonogym_"))})
    if lateral_mm is not None and cranio_mm is not None:
        out["final_lateral_mm"] = float(np.asarray(lateral_mm)[-1])
        out["final_cranio_mm"] = float(np.asarray(cranio_mm)[-1])
        out["ours_target_in_view_final"] = bool(
            abs(out["final_lateral_mm"]) <= IN_VIEW_LATERAL_MM
            and abs(out["final_cranio_mm"]) <= IN_VIEW_CRANIO_MM)
        out["target_in_view_is_proxy"] = True
    return out


def aggregate(episodes: list[dict], tiers=SUCCESS_TIERS_MM) -> dict:
    """The reference's aggregate over episodes: success tiers on the best error, median
    steps per tier, best and final error mean/std, level success, acquisition numbers."""
    if not episodes:
        return {}
    pos = np.array([e["sonogym_final_pos_error_mm"] for e in episodes], dtype=float)
    best = np.array([e["ours_best_pos_error_mm"] for e in episodes], dtype=float)
    steps = np.array([e["ours_steps_to_success"] for e in episodes])
    out: dict[str, Any] = {
        "n_episodes": len(episodes),
        "sonogym_final_pos_error_mm": {"mean": float(pos.mean()), "std": float(pos.std())},
    }
    for thr in tiers:
        hit = best <= thr
        out[f"ours_success@{thr:g}mm"] = float(hit.mean())
        got = steps[hit & (steps >= 0)]
        out[f"ours_median_steps@{thr:g}mm"] = float(np.median(got)) if len(got) else None
    out["ours_best_pos_error_mm"] = {"mean": float(best.mean()), "std": float(best.std())}
    out["ours_improvement_mm"] = float(np.mean([e["ours_improvement_mm"] for e in episodes]))
    out["ours_level_success"] = float(np.mean(
        [bool(e.get("ours_target_in_view_final", False)) for e in episodes]))
    tag = f"@{ACQUIRE_MM:g}mm"
    ret = np.array([e[f"ours_retention{tag}"] for e in episodes], dtype=float)
    first = np.array([e[f"ours_steps_to_hit{tag}"] for e in episodes])
    out[f"ours_retention{tag}"] = float(np.nanmean(ret)) if np.isfinite(ret).any() else None
    out[f"ours_occupancy{tag}"] = float(np.mean([e[f"ours_occupancy{tag}"] for e in episodes]))
    out[f"ours_final_within{tag}"] = float(np.mean([e[f"ours_final_within{tag}"] for e in episodes]))
    out[f"ours_median_steps_to_hit{tag}"] = (float(np.median(first[first >= 0]))
                                             if (first >= 0).any() else None)
    return out


# ------------------------------------------------------- the belief's own view ----
def belief_metrics(cost_mm: np.ndarray, tolerance_mm: float = COARSE_MM) -> dict:
    """What the loop was minimising, summarised the same way -- and named so it is never
    mistaken for a measurement."""
    c = np.asarray(cost_mm, dtype=float)
    c = c[np.isfinite(c)]
    if len(c) == 0:
        return {}
    return {"belief_initial_mm": float(c[0]), "belief_best_mm": float(c.min()),
            "belief_final_mm": float(c[-1]), "belief_improvement_mm": float(c[0] - c[-1]),
            "belief_arrived": bool(c[-1] <= tolerance_mm)}


def wm_cost_metrics(cost: np.ndarray) -> dict:
    """The world-model route's own view: the goal cost it was descending.

    A latent distance, not a length -- it is comparable between ticks of one run and
    between runs against the same goal set, and to nothing else.
    """
    c = np.asarray(cost, dtype=float)
    c = c[np.isfinite(c)]
    if len(c) == 0:
        return {}
    return {"wm_cost_initial": float(c[0]), "wm_cost_best": float(c.min()),
            "wm_cost_final": float(c[-1]), "wm_cost_improvement": float(c[0] - c[-1])}


# ------------------------------------------------------------------- one run ----
def load_run(csv_path: Path) -> tuple[list[dict], dict]:
    """The per-tick rows and the json beside them."""
    csv_path = Path(csv_path)
    rows = list(csv.DictReader(csv_path.open()))
    meta_path = csv_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return rows, meta


def _column(rows: list[dict], name: str) -> np.ndarray | None:
    if not rows or name not in rows[0]:
        return None
    try:
        return np.array([float(r[name]) if r[name] not in ("", None) else np.nan for r in rows])
    except ValueError:
        return None


def _planner_label(meta: dict) -> str | None:
    """Which planner drove this run -- the two routes keep their planners in their own
    settings, and a world-model run that reported ``atlas_planner`` would read as an
    atlas run in the ledger."""
    # The recorder drops `_inference_params` from the sidecar once it has built the
    # reference comparison out of it, and keeps the two settings that name the run at the
    # top level. Reading only the dropped block filed a greedy run in the ledger as
    # `wm-cem`, which is a different configuration.
    inf = meta.get("_inference_params") or {}
    # `route` is what the recorder writes; the profile name is the fallback for a run
    # recorded before that key existed. Both world-model profiles are named here rather
    # than imported, so scoring stays free of the operator tools.
    world_model = (meta.get("route") == "world_model"
                   or str(meta.get("model_profile")) in ("dino", "vjepa"))
    if world_model:
        planner = meta.get("wm_planner") or inf.get("wm_planner") or "cem"
        goal = meta.get("wm_goal") or inf.get("wm_goal") or "appearance"
        return f"wm-{planner}-{goal}"
    return meta.get("atlas_planner")


def evaluate_run(csv_path: Path, target: dict | None = None) -> dict:
    """One flat row for one run: facts, the truth-based metrics when a target and poses
    are on record, and the belief's own numbers always."""
    rows, meta = load_run(csv_path)
    csv_path = Path(csv_path)
    row: dict[str, Any] = {
        "run": csv_path.stem,
        "profile": meta.get("model_profile"),
        "planner": _planner_label(meta),
        "rectified": bool((meta.get("rectification") or {}).get("in_effect", False)),
        "steps": int(float(rows[-1]["steps_sent"])) if rows else 0,
        "travel_mm": float(rows[-1]["travel_mm"]) if rows else 0.0,
        "duration_s": float(rows[-1]["t"]) if rows else 0.0,
        "stop_reason": meta.get("stop_reason"),
        "has_target": False,
    }
    cost = _column(rows, "cost_mm")
    if cost is not None:
        row.update(belief_metrics(cost, float(
            (meta.get("auto_jog") or {}).get("stop_within_mm") or COARSE_MM)))
    latent = _column(rows, "cost_latent")
    if latent is not None:
        row.update(wm_cost_metrics(latent))
    target = target or meta.get("target_pose")
    x, y, z = _column(rows, "robot_x_mm"), _column(rows, "robot_y_mm"), _column(rows, "robot_z_mm")
    if target and x is not None and y is not None and np.isfinite(x).any():
        keep = np.isfinite(x) & np.isfinite(y)
        poses = np.stack([x[keep], y[keep], (z if z is not None else np.zeros_like(x))[keep]], 1)
        axes = in_plane_axes(meta.get("surface_calibration"))
        err = position_errors(poses, np.asarray(target["xyz_mm"], dtype=float), axes)
        row.update(episode_metrics(err["pos_error_mm"], lateral_mm=err.get("lateral_mm"),
                                   cranio_mm=err.get("cranio_mm")))
        row["has_target"] = True
        row["target_note"] = target.get("note")
    return row


# ---------------------------------------------------------------- the ledger ----
COLUMNS = ["run", "profile", "planner", "rectified", "steps", "travel_mm", "duration_s",
           "stop_reason", "has_target",
           "sonogym_final_pos_error_mm", "ours_initial_pos_error_mm", "ours_best_pos_error_mm",
           "ours_improvement_mm", "ours_success", "ours_steps_to_success",
           "ours_hit@30mm", "ours_steps_to_hit@30mm", "ours_retention@30mm",
           "ours_occupancy@30mm", "ours_final_within@30mm", "ours_target_in_view_final",
           "final_lateral_mm", "final_cranio_mm",
           "cranio_ours_initial_pos_error_mm", "cranio_ours_best_pos_error_mm",
           "cranio_sonogym_final_pos_error_mm", "cranio_ours_improvement_mm",
           "cranio_ours_success", "cranio_ours_hit@30mm", "cranio_ours_retention@30mm",
           "belief_initial_mm", "belief_best_mm", "belief_final_mm", "belief_improvement_mm",
           "belief_arrived",
           "wm_cost_initial", "wm_cost_best", "wm_cost_final", "wm_cost_improvement"]


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def write_results(rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    """results.csv (one row per run) and results.md (per-profile aggregate in the reference's
    layout, then every run)."""
    out_dir = Path(out_dir)
    csv_path, md_path = out_dir / "results.csv", out_dir / "results.md"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in COLUMNS})

    lines = ["# Closed-loop runs on the rig", "",
             "Scored with the reference's metrics (`deepusnav.envs.protocol`): success tiers on "
             "the best error, `hit`/`retention` at 30 mm, `level` = target in the last frame "
             "(geometric proxy here: |lateral| <= 37.5 mm and |cranio-caudal| <= 20 mm). "
             "`belief_*` is the loop's own expected distance and is not a measurement.", ""]
    profiles = sorted({(r.get("profile"), r.get("planner"), r.get("rectified")) for r in rows},
                      key=lambda k: tuple(str(v) for v in k))
    lines += ["## By configuration", "",
              "| profile | planner | rectified | n | succ@5 | succ@10 | succ@20 | hit@30 | "
              "retain@30 | level | best mm | final mm | gain mm | belief gain mm |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for prof, plan, rect in profiles:
        sel = [r for r in rows if (r.get("profile"), r.get("planner"), r.get("rectified")) == (prof, plan, rect)]
        truth = [r for r in sel if r.get("has_target")]
        agg = aggregate(truth) if truth else {}
        pct = lambda k: f"{100 * agg[k]:.0f}%" if agg.get(k) is not None else "—"
        ms = lambda k: (f"{agg[k]['mean']:.1f}±{agg[k]['std']:.1f}" if agg.get(k) else "—")
        bg = [r["belief_improvement_mm"] for r in sel if "belief_improvement_mm" in r]
        lines.append(
            f"| {prof} | {plan} | {'yes' if rect else 'no'} | {len(sel)} ({len(truth)} with target) | "
            f"{pct('ours_success@5mm')} | {pct('ours_success@10mm')} | {pct('ours_success@20mm')} | "
            f"{pct('ours_success@30mm')} | {pct('ours_retention@30mm')} | {pct('ours_level_success')} | "
            f"{ms('ours_best_pos_error_mm')} | {ms('sonogym_final_pos_error_mm')} | "
            f"{(f'{agg[chr(111)+chr(117)+chr(114)+chr(115)+chr(95)+chr(105)+chr(109)+chr(112)+chr(114)+chr(111)+chr(118)+chr(101)+chr(109)+chr(101)+chr(110)+chr(116)+chr(95)+chr(109)+chr(109)]:+.1f}' if agg else '—')} | "
            f"{(f'{np.mean(bg):+.1f}' if bg else '—')} |")
    lines += ["", "## Every run", "",
              "Two columns per axis: the plane the probe moves in, and the spine axis alone. "
              "The lateral offset is set by hand before arming, and one planar number shows "
              "little else. A small best value can be the probe passing L4: read it with the "
              "final one.", "",
              "| run | profile | rect | steps | planar best/final | along-spine best/final | "
              "planar succ@10 | along-spine succ@10 | along-spine hit@30 | stop | "
              "own view start→end (best) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        # The loop's own view, in whichever currency its route had: millimetres of
        # believed distance, or the world model's unitless goal cost. Never averaged.
        if "belief_initial_mm" in r:
            b = (f"{r['belief_initial_mm']:.0f}→{r['belief_final_mm']:.0f} "
                 f"({r['belief_best_mm']:.0f}) mm")
        elif "wm_cost_initial" in r:
            b = (f"{r['wm_cost_initial']:.2f}→{r['wm_cost_final']:.2f} "
                 f"({r['wm_cost_best']:.2f}) latent")
        else:
            b = "—"
        pair = lambda a, b: (f"{_fmt(r.get(a))}/{_fmt(r.get(b))}" if r.get(a) is not None else "—")
        lines.append(
            f"| {r['run']} | {r.get('profile')} | {'yes' if r.get('rectified') else 'no'} | "
            f"{r.get('steps')} | {pair('ours_best_pos_error_mm', 'sonogym_final_pos_error_mm')} | "
            f"{pair('cranio_ours_best_pos_error_mm', 'cranio_sonogym_final_pos_error_mm')} | "
            f"{_fmt(r.get('ours_success')) or '—'} | {_fmt(r.get('cranio_ours_success')) or '—'} | "
            f"{_fmt(r.get('cranio_ours_hit@30mm')) or '—'} | "
            f"{str(r.get('stop_reason') or '')[:34]} | {b} |")
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path
