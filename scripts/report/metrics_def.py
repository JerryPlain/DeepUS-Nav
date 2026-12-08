"""Every reported closed-loop metric, defined once.

`full_results.py` and `split_consistency.py` import this module so that a metric carries the
same definition in every table. The definitions match `comparison_table.py` (the main-text
table), `episodes.py` (dwell, hit, best, final-5, occupancy) and `fine_metrics.py`
(leave-after-reaching, L4 in view); `results/fine_metrics.md` documents them in prose.

Each episode has 81 recorded states d_0..d_80: the distance, projected onto the frontal plane,
between the probe and the patient-specific target probe position whose imaging plane passes
through L4. Aggregation is always episode -> patient -> cohort: within a patient, errors and
times take the median and indicators and progress take the mean (`MEDIAN_WITHIN`); across
patients, the mean, except time and steps-to-dwell, which take the median (`MEDIAN_ACROSS`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episodes import episode_row  # noqa: E402

REACH_MM = 30.0

# key: (label, unit, higher is better, group)
METRICS = {
    # Endpoint: where the episode ends.
    "final":        ("Final error (d80)", "mm", False, "endpoint"),
    "final5":       ("Final-5 error", "mm", False, "endpoint"),
    "net":          ("Net progress (d0 - d80)", "mm", True, "endpoint"),
    "f20":          ("Final within 20 mm", "%", True, "endpoint"),
    "f30":          ("Final within 30 mm", "%", True, "endpoint"),
    "l4_final":     ("L4 in final image", "%", True, "endpoint"),
    # Acquisition: whether and how close the probe gets.
    "reach30":      ("30-mm reach (starts > 30 mm)", "%", True, "acquisition"),
    "progress":     ("Progress (d0 - min d)", "mm", True, "acquisition"),
    "within10":     ("Within 10 mm", "%", True, "acquisition"),
    "hit20":        ("Within 20 mm", "%", True, "acquisition"),
    "hit30":        ("Within 30 mm", "%", True, "acquisition"),
    "best":         ("Best error", "mm", False, "acquisition"),
    # Retention: whether it stays.
    "dwell20":      ("Dwell@20", "%", True, "retention"),
    "dwell30":      ("Dwell@30", "%", True, "retention"),
    "leave":        ("Left 30 mm after reaching", "%", False, "retention"),
    "occ30":        ("Occupancy@30", "%", True, "retention"),
    "l4_view":      ("L4 in view (share of states)", "%", True, "retention"),
    "steps_dwell":  ("Steps to dwell@30", "steps", False, "retention"),
    # Cost and orientation.
    "time":         ("Time per step", "s", False, "cost"),
    "rot":          ("Final rotation error", "deg", False, "cost"),
}
AXIS_METRICS = {
    "ax_x":         ("Lateral error (final-5)", "mm", False, "axes"),
    "ax_y":         ("Cranio-caudal error (final-5)", "mm", False, "axes"),
    "level_same":   ("At target level", "%", True, "axes"),
    "level_adj":    ("Adjacent level", "%", False, "axes"),
    "level_far":    (">= 2 levels away", "%", False, "axes"),
}
ALL_METRICS = {**METRICS, **AXIS_METRICS}
GROUPS = {
    "endpoint": "Endpoint accuracy",
    "acquisition": "Target acquisition",
    "retention": "Retention",
    "cost": "Cost and orientation",
    "axes": "Per-axis (test re-run only)",
}
MEDIAN_WITHIN = {"final", "final5", "best", "time", "rot", "steps_dwell", "ax_x", "ax_y", "init"}
MEDIAN_ACROSS = {"time", "steps_dwell"}


def is_pct(key: str) -> bool:
    return ALL_METRICS[key][1] == "%"


def episode(m: dict, spine=None) -> dict:
    """All metrics of one episode from its ledger `metrics` record."""
    pos = np.asarray(m["ours_pos_error_trace_mm"], dtype=float)
    row = episode_row(m)
    reached = pos.min() <= REACH_MM
    out = {
        "final": pos[-1], "final5": row["final5_mm"], "net": pos[0] - pos[-1],
        "f20": float(pos[-1] <= 20), "f30": float(pos[-1] <= 30),
        "l4_final": float(m["ours_target_in_view_final"]) if "ours_target_in_view_final" in m else np.nan,
        "reach30": float(pos[1:].min() <= REACH_MM) if pos[0] > REACH_MM else np.nan,
        "progress": pos[0] - pos.min(),
        "within10": row["hit@10"], "hit20": row["hit@20"], "hit30": row["hit@30"], "best": row["best_mm"],
        "dwell20": row["dwell@20"], "dwell30": row["dwell@30"],
        "leave": float(pos[-1] > REACH_MM) if reached else np.nan,
        "occ30": row["occupancy@30"], "l4_view": row["in_view_frac"],
        "steps_dwell": float(row["steps_to_dwell"]) if row["steps_to_dwell"] >= 0 else np.nan,
        "time": row["s_per_step"], "rot": row["rot_final_deg"],
        "init": pos[0], "fine": float(m.get("ours_fine_stage_frac", np.nan)),
    }
    if spine is not None and "ours_pos_error_x_trace_mm" in m:
        from axis_table import episode as axis_episode  # local: needs the anatomy on disk
        e = axis_episode(m, spine)
        out.update(ax_x=e["final5_x"], ax_y=e["final5_y"], level_same=e["final_same"],
                   level_adj=e["final_adjacent"], level_far=e["final_far"])
    return out


def summarise(episodes: list[dict]) -> dict[str, dict]:
    """patient -> metric -> within-patient summary."""
    by: dict[str, list[dict]] = {}
    for e in episodes:
        by.setdefault(e["patient"], []).append(e)
    out = {}
    for pid, eps in by.items():
        d = {}
        for k in eps[0]:
            if k == "patient":
                continue
            v = np.asarray([e[k] for e in eps], dtype=float)
            if not np.isfinite(v).any():
                d[k] = np.nan
            else:
                d[k] = float(np.nanmedian(v) if k in MEDIAN_WITHIN else np.nanmean(v))
        out[pid] = d
    return out


def cohort(table: dict[str, dict], key: str) -> float:
    v = np.asarray([t[key] for t in table.values()], dtype=float)
    if not np.isfinite(v).any():
        return float("nan")
    return float(np.nanmedian(v) if key in MEDIAN_ACROSS else np.nanmean(v))


def boot_ci(table: dict[str, dict], key: str, rng, n_boot: int = 2000) -> tuple[float, float]:
    v = np.asarray([t[key] for t in table.values()], dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    draws = v[rng.integers(0, len(v), (n_boot, len(v)))]
    stats = np.median(draws, axis=1) if key in MEDIAN_ACROSS else draws.mean(axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired(a: dict, b: dict, key: str, rng, n_boot: int = 2000, pids=None) -> dict:
    """A - B over patients present and finite in both; patient-paired cluster bootstrap."""
    pids = sorted(a) if pids is None else pids
    pids = [p for p in pids if p in b and np.isfinite(a[p][key]) and np.isfinite(b[p][key])]
    d = np.array([a[p][key] - b[p][key] for p in pids], dtype=float)
    if len(d) == 0:
        return {"n": 0, "diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "d": d}
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"n": len(pids), "diff": float(d.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p": float(min(1.0, p)), "d": d}


def main() -> None:
    """Print the metric table this module defines, so the definitions are readable
    without opening the file. Every reported number comes from one of these keys."""
    argparse.ArgumentParser(
        description="The reported metrics: key, label, unit and direction.",
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for group, title in GROUPS.items():
        print(f"\n{title}")
        for key, (label, unit, higher, grp) in ALL_METRICS.items():
            if grp == group:
                print(f"  {key:12s} {label:34s} {unit:4s} {'higher' if higher else 'lower'} is better")


if __name__ == "__main__":
    main()
