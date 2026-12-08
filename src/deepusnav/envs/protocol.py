"""Evaluation protocol: SonoGym's two metrics, plus the two theirs is missing.

SonoGym reports, for navigation, *final 2D position error (projected onto the frontal
plane) and rotation error (around the frontal axis)*, averaged over 100 trials. It
defines **no success threshold** and does **not report step counts** — its episodes are
fixed-length with no success termination, so "how many probe steps" is not a quantity
that exists in its setup.

So :func:`episode_metrics` reports theirs unchanged and adds ours explicitly labelled.
No reported result rests on our additions alone; they exist because "reaches the
target in fewer steps" needs a definition, and inheriting one silently would be worse
than declaring it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


#: Two tiers of success, because the two things this project navigates with do not
#: promise the same precision. FINE is SonoGym-comparable alignment. COARSE is what a
#: population point target can deliver at all: the L4 target's across-subject spread is
#: about 20 / 9 / 15 mm per axis (`results/atlas/target_spine_cpr.json`), so a policy that
#: follows it perfectly still lands ~20 mm off -- `atlas_oracle_coord` measures 26 mm.
#: Judging the atlas on FINE alone would fail it for keeping its own promise.
FINE_MM = 10.0
COARSE_MM = 20.0
#: Task 3A's acquisition radius: the neighbourhood of L4 a population atlas can be asked
#: to reach at all -- its target is 25.9 mm off for the oracle (`atlas_oracle_coord`),
#: and adjacent lumbar levels are 30-34 mm apart. Inside it, alignment is a
#: patient-specific problem the atlas does not claim to solve.
ACQUIRE_MM = 30.0
#: Task 3B: after first entering the acquisition radius, how many of the next steps the
#: probe stays inside it. Separates "passed through" from "recognised and held".
RETENTION_STEPS = 5


@dataclass
class EpisodeTrace:
    """What one closed-loop episode produced."""

    pos_error_mm: list[float] = field(default_factory=list)
    angle_error_rad: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    #: Whether the target vertebra is in the image at all -- the level-scale success a
    #: coarse localiser is answerable for, independent of the millimetre offset.
    target_in_view: list[bool] = field(default_factory=list)
    #: Signed (lateral, cranio-caudal) components of ``pos_error_mm``, and the probe origin
    #: in patient millimetres -- what says which vertebra the probe ended over.
    pos_error_xy_mm: list[list[float]] = field(default_factory=list)
    probe_world_mm: list[list[float]] = field(default_factory=list)
    patient_id: str = ""

    def record(self, info, reward: float = 0.0, target_label: int | None = None) -> None:
        self.pos_error_mm.append(float(info.pos_error_mm))
        xy = getattr(info, "pos_error_xy_mm", None)
        if xy is not None:
            self.pos_error_xy_mm.append([float(v) for v in xy])
        # Where the probe really is: under execution noise `pose` is the robot's belief.
        pose = getattr(info, "true_pose", None)
        if pose is None:
            pose = getattr(info, "pose", None)
        if pose is not None:
            self.probe_world_mm.append([float(v) for v in np.asarray(pose)[:3, 3]])
        self.angle_error_rad.append(float(info.angle_error_rad))
        self.reward.append(float(reward))
        labels = getattr(info, "labels", None)
        self.target_in_view.append(bool(target_label is not None and labels is not None
                                        and bool((np.asarray(labels) == target_label).any())))
        self.patient_id = info.patient_id


def episode_metrics(trace: EpisodeTrace, success_mm: float = 10.0) -> dict:
    """Per-episode metrics. Keys prefixed ``sonogym_`` are theirs, ``ours_`` are not."""
    pos = np.asarray(trace.pos_error_mm)
    ang = np.asarray(trace.angle_error_rad)
    reached = np.flatnonzero(pos <= success_mm)
    return {
        # --- SonoGym's, unchanged ---
        "sonogym_final_pos_error_mm": float(pos[-1]),
        "sonogym_final_rot_error_deg": float(np.degrees(ang[-1])),
        # --- ours, because their protocol has no equivalent ---
        "ours_success": bool(len(reached) > 0),
        "ours_steps_to_success": int(reached[0]) if len(reached) else -1,
        "ours_best_pos_error_mm": float(pos.min()),
        "ours_initial_pos_error_mm": float(pos[0]),
        "ours_improvement_mm": float(pos[0] - pos[-1]),
        "ours_total_reward": float(np.sum(trace.reward)),
        # Task 3A / 3B, on the acquisition radius rather than the alignment tiers.
        **acquisition_metrics(pos),
        # Level-scale: was L4 in the last frame, and for what share of the episode.
        "ours_target_in_view_final": bool(trace.target_in_view[-1]) if trace.target_in_view else False,
        "ours_target_in_view_frac": (float(np.mean(trace.target_in_view))
                                     if trace.target_in_view else 0.0),
        # Per-axis error, per recorded state: x lateral (CT axis 0), y cranio-caudal
        # (CT axis 2, SonoGym's y). Signed, current minus goal.
        **({"ours_pos_error_x_trace_mm": [v[0] for v in trace.pos_error_xy_mm],
            "ours_pos_error_y_trace_mm": [v[1] for v in trace.pos_error_xy_mm]}
           if trace.pos_error_xy_mm else {}),
        **({"ours_probe_world_mm_trace": trace.probe_world_mm} if trace.probe_world_mm else {}),
        "patient_id": trace.patient_id,
    }


def acquisition_metrics(pos: np.ndarray, radius: float = ACQUIRE_MM,
                        retention_steps: int = RETENTION_STEPS) -> dict:
    """Coarse acquisition (3A) and retention (3B) of one trajectory of position errors.

    ``hit``: the error was ever within ``radius``; ``steps_to_hit``: when first.
    ``retention``: of the ``retention_steps`` steps after that first entry, the fraction
    still inside -- a random walk that wanders through the neighbourhood scores low here
    while a policy that recognised it scores high. ``occupancy``: the share of the whole
    episode spent inside. ``final_within``: whether the last step was.
    """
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
            f"ours_final_within{tag}": bool(inside[-1]),
            "ours_pos_error_trace_mm": [float(x) for x in pos]}


def aggregate(episodes: list[dict], success_mm_list=(5.0, 10.0, 20.0, 30.0)) -> dict:
    """Aggregate over trials, keeping the per-patient breakdown.

    Cross-patient is the claim, so a single pooled mean can hide the case where a method
    works on most subjects and fails completely on one. The per-patient table is what
    makes that visible.
    """
    if not episodes:
        return {}
    pos = np.array([e["sonogym_final_pos_error_mm"] for e in episodes])
    rot = np.array([e["sonogym_final_rot_error_deg"] for e in episodes])
    best = np.array([e["ours_best_pos_error_mm"] for e in episodes])
    steps = np.array([e["ours_steps_to_success"] for e in episodes])

    out = {
        "n_episodes": len(episodes),
        "sonogym_final_pos_error_mm": {"mean": float(pos.mean()), "std": float(pos.std())},
        "sonogym_final_rot_error_deg": {"mean": float(rot.mean()), "std": float(rot.std())},
    }
    for thr in success_mm_list:
        hit = best <= thr
        out[f"ours_success@{thr:g}mm"] = float(hit.mean())
        got = steps[hit & (steps >= 0)]
        out[f"ours_median_steps@{thr:g}mm"] = float(np.median(got)) if len(got) else None
    out["ours_best_pos_error_mm"] = {"mean": float(best.mean()), "std": float(best.std())}
    out["ours_level_success"] = float(np.mean([bool(e.get("ours_target_in_view_final", False))
                                               for e in episodes]))
    tag = f"@{ACQUIRE_MM:g}mm"
    if all(f"ours_hit{tag}" in e for e in episodes):
        ret = np.array([e[f"ours_retention{tag}"] for e in episodes], dtype=float)
        first = np.array([e[f"ours_steps_to_hit{tag}"] for e in episodes])
        out[f"ours_retention{tag}"] = float(np.nanmean(ret)) if np.isfinite(ret).any() else None
        out[f"ours_occupancy{tag}"] = float(np.mean([e[f"ours_occupancy{tag}"] for e in episodes]))
        out[f"ours_final_within{tag}"] = float(np.mean([e[f"ours_final_within{tag}"] for e in episodes]))
        out[f"ours_median_steps_to_hit{tag}"] = (float(np.median(first[first >= 0]))
                                                 if (first >= 0).any() else None)

    per = {}
    for pid in sorted({e["patient_id"] for e in episodes}):
        sel = [e for e in episodes if e["patient_id"] == pid]
        p = np.array([e["sonogym_final_pos_error_mm"] for e in sel])
        b = np.array([e["ours_best_pos_error_mm"] for e in sel])
        per[pid] = {"n": len(sel), "final_pos_error_mm": float(p.mean()),
                    "success@10mm": float((b <= 10.0).mean())}
    out["per_patient"] = per
    return out


def decision_accuracy(pred_scores: np.ndarray, true_improvement: np.ndarray,
                      group: np.ndarray) -> dict:
    """One-step decision accuracy — the main-line metric, no environment needed.

    Given K candidate actions from the same state, does the model rank the helpful ones
    above the unhelpful ones?  This is what a look-ahead planner does in one step, so it
    upper-bounds the planner while being measurable offline.

    Reported instead of latent MSE on purpose: a collapsed predictor, which outputs a
    constant latent, has the best latent MSE obtainable and zero decision accuracy.

    ``pred_scores``  higher = the model thinks this action is better
    ``true_improvement``  did the action actually reduce the distance to the target
    ``group``  which state each candidate belongs to
    """
    pred_scores = np.asarray(pred_scores, dtype=float)
    true_improvement = np.asarray(true_improvement, dtype=bool)
    group = np.asarray(group)

    top1, pairwise_ok, pairwise_n, usable = [], 0, 0, 0
    for g in np.unique(group):
        m = group == g
        s, t = pred_scores[m], true_improvement[m]
        if t.all() or not t.any():
            continue  # no discrimination possible from this state
        usable += 1
        top1.append(bool(t[np.argmax(s)]))
        pos, neg = s[t], s[~t]
        pairwise_ok += int((pos[:, None] > neg[None, :]).sum())
        pairwise_n += pos.size * neg.size

    return {
        "top1_accuracy": float(np.mean(top1)) if top1 else float("nan"),
        "pairwise_auc": pairwise_ok / pairwise_n if pairwise_n else float("nan"),
        "n_states_scored": usable,
        "n_states_skipped": int(len(np.unique(group)) - usable),
        "chance_top1": float(true_improvement.mean()),
    }
