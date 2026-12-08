"""Closed-loop tables from per-episode ledgers, and the per-episode metrics they use.

    python scripts/report/episodes.py results/runs/val/step1_frozen_wm \
        --out results/runs/val/step1_frozen_wm/table.md
    python scripts/report/episodes.py results/runs/test/step2 \
        --pairs G1:B0 M2:M0 M2:G1 --alias G1=step2_retrieval_belief_cem__test:retrieval_belief_cem ...

Every number is computed here from ``ours_pos_error_trace_mm`` and nothing is read from the
aggregates, so a ledger written before a metric existed still yields it. The unit is the
patient: an episode's flags and errors are first pooled within its patient (mean of flags,
median of errors), then averaged across patients, and the interval resamples patients
(cluster bootstrap). ``--pairs`` gives paired differences on the primary metric with a
bootstrap CI, a two-sided bootstrap p and Holm across the pairs. Rotation is listed but is not to be read
(the goal angle is the clamp bound).

Metric definitions:
  dwell@30       at least 5 consecutive env steps with position error <= 30 mm (PRIMARY)
  dwell@20       the same at 20 mm -- the tier a population target cannot promise
  hit@r          the error was ever <= r
  best           min error over the trajectory; compare against `random`, never `no_op`
  final5/final10 median of the last 5/10 errors -- reported, never a verdict: no method
                 converges, and every row lands within noise of `no_op`
  occupancy@30   share of steps with error <= 30 mm
  in-view        share of steps with L4 in the image
  fine%          share of steps the two-stage method spent in its fine stage; blank for
                 every other policy. A null C3 with a near-zero fine% is a different
                 finding from a null with a large one
  steps_to_dwell index of the first qualifying run, -1 if none; read against
                 `oracle_geometry` (median 12 steps). SPL is not computed: the ledger does
                 not store path length.

Floors are not zero (val, 80 steps): `random` scores dwell@30 0.21, hit@30 0.24;
`no_op` 0.15 / 0.15. Read every effect against `random`.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", "All-NaN slice")
warnings.filterwarnings("ignore", "Mean of empty slice")

#: The primary metric: 30 mm because that is the
#: radius a population target can support -- it sits ~26 mm from the patient's own L4 --
#: and five steps because a sweep over the run length is flat from 3 to 15 while the
#: separation from `random` decays beyond it. `DWELL_STEPS` is `protocol.RETENTION_STEPS`,
#: which predates this protocol, so the run length was not chosen for these tables.
#: The name is literal: five consecutive steps inside the ball, *not* "stabilised" --
#: measured, the error still swings ~9 mm inside a qualifying window.
DWELL_MM, DWELL_STEPS = 30.0, 5
FLAGS = ("dwell@30", "dwell@20", "hit@30", "hit@20", "hit@10")
ERRORS = ("best_mm", "final5_mm", "final10_mm", "occupancy@30", "s_per_step", "rot_final_deg")


def _dwell(pos: np.ndarray, mm: float, k: int = DWELL_STEPS) -> int:
    """First step of the first run of ``k`` consecutive steps within ``mm``; -1 if none."""
    inside = pos <= mm
    runs = [i for i in range(len(inside) - k + 1) if inside[i:i + k].all()]
    return runs[0] if runs else -1


def episode_row(m: dict) -> dict:
    pos = np.asarray(m["ours_pos_error_trace_mm"], dtype=float)
    first = _dwell(pos, DWELL_MM)
    return {
        "patient": m["patient_id"],
        "dwell@30": float(first >= 0), "dwell@20": float(_dwell(pos, 20.0) >= 0),
        "steps_to_dwell": first,
        "hit@30": float(pos.min() <= 30), "hit@20": float(pos.min() <= 20), "hit@10": float(pos.min() <= 10),
        "best_mm": float(pos.min()), "final5_mm": float(np.median(pos[-5:])),
        "final10_mm": float(np.median(pos[-10:])),
        "occupancy@30": float((pos <= DWELL_MM).mean()),
        "in_view_frac": float(m.get("ours_target_in_view_frac", np.nan)),
        "fine_frac": float(m.get("ours_fine_stage_frac", np.nan)),
        "s_per_step": float(m.get("ours_wall_s_per_step", np.nan)),
        "rot_final_deg": float(m.get("sonogym_final_rot_error_deg", np.nan)),
        "n_steps": len(pos) - 1,
    }


def per_patient(rows: list[dict]) -> dict[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["patient"]].append(r)
    out = {}
    for pid, rs in by.items():
        d = {k: float(np.mean([r[k] for r in rs])) for k in FLAGS + ("occupancy@30", "in_view_frac", "fine_frac")}
        for k in ("best_mm", "final5_mm", "final10_mm", "s_per_step", "rot_final_deg"):
            d[k] = float(np.nanmedian([r[k] for r in rs]))
        got = [r["steps_to_dwell"] for r in rs if r["steps_to_dwell"] >= 0]
        d["steps_to_dwell"] = float(np.median(got)) if got else np.nan
        out[pid] = d
    return out


def boot_mean(values: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), (n_boot, len(values)))
    means = np.nanmean(values[idx], axis=1)
    return float(np.nanmean(values)), float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))


def paired(a: dict, b: dict, metric: str, n_boot: int, rng) -> dict:
    pids = sorted(set(a) & set(b))
    if len(pids) != len(a) or len(pids) != len(b):
        raise SystemExit(f"pair is not on the same patients: {len(a)} vs {len(b)}, {len(pids)} shared")
    d = np.array([a[p][metric] - b[p][metric] for p in pids])
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(axis=1)
    # Two-sided bootstrap p: how often the resampled mean falls on the other side of zero.
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"n": len(pids), "effect": float(d.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p": float(min(1.0, p))}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps); m = len(ps); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i]); adj[i] = min(1.0, running)
    return adj


def load(dirs: list[Path]) -> dict[str, list[dict]]:
    tables = {}
    for d in dirs:
        for f in sorted(d.glob("*.episodes.jsonl")):
            rows = defaultdict(list)
            for line in f.read_text().splitlines():
                e = json.loads(line)
                if "ours_pos_error_trace_mm" in e["metrics"]:
                    rows[e["policy"]].append(episode_row(e["metrics"]))
            for pol, rs in rows.items():
                tables[f"{f.name.replace('.episodes.jsonl', '')}:{pol}"] = rs
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--primary", default="dwell@30")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B, names as listed or via --alias")
    ap.add_argument("--alias", nargs="*", default=[], help="SHORT=<stem>:<policy>")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tables = load(args.dirs)
    if not tables:
        raise SystemExit("no ledgers found")
    alias = dict(a.split("=", 1) for a in args.alias)
    lines = ["| row | patients | episodes | " + " | ".join(FLAGS)
             + " | best mm | final-5 mm | final-10 mm | occ@30 | in-view | fine% | steps→dwell | s/step | rot° |",
             "|---|---:|---:|" + "---:|" * (len(FLAGS) + 9)]
    pp = {}
    for name, rows in tables.items():
        pat = per_patient(rows); pp[name] = pat
        cells = []
        for k in FLAGS:
            m, lo, hi = boot_mean([pat[p][k] for p in pat], args.n_boot, rng)
            cells.append(f"{100*m:.0f} [{100*lo:.0f}, {100*hi:.0f}]")
        for k in ("best_mm", "final5_mm", "final10_mm"):
            m, lo, hi = boot_mean([pat[p][k] for p in pat], args.n_boot, rng)
            cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}]")
        occ, _, _ = boot_mean([pat[p]["occupancy@30"] for p in pat], args.n_boot, rng)
        cells.append(f"{100*occ:.0f}")
        iv = np.nanmean([pat[p]["in_view_frac"] for p in pat])
        cells.append("—" if np.isnan(iv) else f"{100*iv:.0f}")
        ff = np.nanmean([pat[p]["fine_frac"] for p in pat])
        cells.append("—" if np.isnan(ff) else f"{100*ff:.0f}")
        sts = [pat[p]["steps_to_dwell"] for p in pat if not np.isnan(pat[p]["steps_to_dwell"])]
        cells.append(f"{np.median(sts):.0f}" if sts else "—")
        spp = np.nanmedian([pat[p]["s_per_step"] for p in pat])
        cells.append("—" if np.isnan(spp) else f"{spp:.2f}")
        cells.append(f"{np.nanmedian([pat[p]['rot_final_deg'] for p in pat]):.0f}")
        lines.append(f"| {name} | {len(pat)} | {len(rows)} | " + " | ".join(cells) + " |")
    if args.pairs:
        res = []
        for pr in args.pairs:
            a, b = pr.split(":")
            a, b = alias.get(a, a), alias.get(b, b)
            res.append((pr, paired(pp[a], pp[b], args.primary, args.n_boot, rng)))
        adj = holm([r["p"] for _, r in res])
        lines += ["", f"Paired contrasts on {args.primary} (patient-level, {args.n_boot} bootstraps):", "",
                  "| contrast | n | effect | 95% CI | p | Holm p |", "|---|---:|---:|---:|---:|---:|"]
        for (pr, r), h in zip(res, adj):
            lines.append(f"| {pr} | {r['n']} | {r['effect']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.3f} | {h:.3f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(text)


if __name__ == "__main__":
    main()
