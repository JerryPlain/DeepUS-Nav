"""Finer closed-loop and localisation tables, from the ledgers the other result tables already read.

    python scripts/report/fine_metrics.py --out results/tables/fine_metrics_tables.md

Nothing here needs a re-run: every column is a function of ``ours_pos_error_trace_mm`` or of
keys the original ledgers already hold (``ours_target_in_view_final``/``_frac``, the rendered
label map), and the localisation block reads the existing localisation JSONs.

Closed-loop columns (per episode, then mean over episodes within patient, then over patients):
  hit@20            error ever <= 20 mm
  steps->dwell@30   first step of the first 5-step run within 30 mm, median over patients of
                    the within-patient median; successful episodes only. Floors score 0
                    because some starts are already inside 30 mm
  leave after hit   among episodes that ever came within 30 mm, the share whose last state is
                    outside it
  final <= 30       the last recorded state is within 30 mm
  L4 in final image the L4 label appears anywhere in the last rendered frame -- a level-scale
                    outcome independent of the millimetre offset
  L4 in view        share of recorded states whose frame shows L4

Contrasts are post-hoc (chosen after the primary ones, no multiplicity correction): patient-paired
cluster bootstrap, 2000 resamples, seed 0, two-sided bootstrap p. Episodes without a hit
are excluded from "leave after hit", so its n can be below the cohort.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episodes import episode_row, per_patient  # noqa: E402

RUNS = {
    "test": [
        ("Oracle geometry", "O", "test_final_floors__test", "oracle_geometry"),
        ("Random", "R", "test_final_floors__test", "random"),
        ("No motion", "N", "test_final_floors__test", "no_op"),
        ("World model (WM)", "WM", "step1_vjepa2_dino_wm_h1__test", "atlas_goal_image"),
        ("WM, H = 3", "H3", "step1_vjepa2_dino_wm_h3__test", "atlas_goal_image"),
        ("WM, patient-specific goal image", "IMG", "step1_vjepa2_dino_wm_image_goal_h1__test", "image_goal"),
        ("Representative atlas, single frame (C0)", "C0", "test_final_c0_single__test", "retrieval_single_cem"),
        ("Representative atlas, 3-frame belief (C1)", "C1", "test_final_c1_belief__test", "retrieval_belief_cem"),
        ("Two-stage Atlas → WM (C3)", "C3", "test_final_c3_twostage_s20__test", "atlas_two_stage"),
        ("Two-stage, stand still (STOP)", "STOP", "test_explor_stop_s20__test", "atlas_two_stage_stop"),
        ("Fused (C2)", "C2", "test_explor_c2_fused_l1__test", "atlas_goal_image_fused"),
    ],
    "val": [
        ("Random", "R", "step1_reach80__val", "random"),
        ("No motion", "N", "step1_reach80__val", "no_op"),
        ("World model (WM)", "WM", "step1_vjepa2_dino_wm_h1__val", "atlas_goal_image"),
        ("Representative atlas, single frame (C0)", "C0", "valc_c0_single__val", "retrieval_single_cem"),
        ("Representative atlas, 3-frame belief (C1)", "C1", "step2_g1_belief_cem__val", "retrieval_belief_cem"),
        ("Two-stage Atlas → WM (C3)", "C3", "valconf_c3_twostage_s20__val", "atlas_two_stage"),
        ("Two-stage, stand still (STOP)", "STOP", "valconf_stop_s20__val", "atlas_two_stage_stop"),
        ("Fused (C2)", "C2", "valconf_c2_fused_l1__val", "atlas_goal_image_fused"),
    ],
}
MAIN_ROWS = ("O", "R", "N", "WM", "C0", "C1", "C3", "C2")
MAIN_PAIRS = (("C0", "WM"), ("C1", "WM"), ("C3", "C0"), ("C3", "C1"))
SECONDARY_PAIRS = (("STOP", "C1"), ("C2", "C1"), ("H3", "WM"), ("IMG", "WM"))
FINE = ("hit20", "leave", "final30", "l4final", "inview")
LOC = "results/runs/{split}/task2b_atlas_integration/localisation/vjepa2_vitl__grid4x4.json"
LEVELS = ("L1", "L2", "L3", "L4", "L5")


def load(root: Path, split: str, stem: str, policy: str) -> dict[str, dict]:
    eps, rows = defaultdict(list), []
    for line in (root / split / "ledgers" / f"{stem}.episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["policy"] != policy:
            continue
        m = r["metrics"]
        pos = np.asarray(m["ours_pos_error_trace_mm"], dtype=float)
        rows.append(episode_row(m))
        hit = pos.min() <= 30
        eps[m["patient_id"]].append({
            "hit20": float(pos.min() <= 20), "final30": float(pos[-1] <= 30),
            "leave": float(pos[-1] > 30) if hit else np.nan,
            "l4final": float(m["ours_target_in_view_final"]),
            "inview": float(m["ours_target_in_view_frac"])})
    base = per_patient(rows)
    out = {}
    for pid, es in eps.items():
        d = {k: (float(np.nanmean(v)) if np.isfinite(v := [e[k] for e in es]).any() else np.nan)
             for k in FINE}
        d["steps_to_dwell"] = base[pid]["steps_to_dwell"]
        out[pid] = d
    return out


def boot(v: np.ndarray, rng, n: int) -> tuple[float, float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), min(1.0, p)


def pct_ci(v, rng, n) -> str:
    m, lo, hi, _ = boot(v, rng, n)
    return f"{100 * m:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def contrast(a: dict, b: dict, key: str, rng, n) -> str:
    d = np.array([a[p][key] - b[p][key] for p in sorted(a)])
    m, lo, hi, p = boot(d, rng, n)
    ps = "< 0.001" if p < 0.001 else f"{p:.3f}"
    s = f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}], p {ps}"
    return f"**{s}**" if p < 0.05 else s


def method_table(tables: dict, specs, codes, rng, n) -> list[str]:
    lines = ["| Method | hit@20 ↑ | steps→dwell@30 | leave after hit@30 (%) ↓ | final ≤ 30 mm (%) ↑ | "
             "L4 in final image (%) ↑ | L4 in view (% steps) ↑ |",
             "|---|---|---|---|---|---|---|"]
    for label, code, _, _ in specs:
        if code not in codes:
            continue
        t = tables[code]
        col = {k: np.array([t[p][k] for p in sorted(t)]) for k in FINE + ("steps_to_dwell",)}
        lines.append(f"| {label} | {pct_ci(col['hit20'], rng, n)} | {np.nanmedian(col['steps_to_dwell']):.0f} | "
                     f"{100 * np.nanmean(col['leave']):.0f} | {100 * col['final30'].mean():.0f} | "
                     f"{pct_ci(col['l4final'], rng, n)} | {100 * col['inview'].mean():.0f} |")
    return lines


def contrast_table(tabs: dict, pairs, rng, n) -> list[str]:
    splits = [s for s in ("test", "val") if s in tabs]
    lines = ["| Contrast | Split | L4 in final image (pp) | final ≤ 30 mm (pp) | leave after hit@30 (pp) | hit@20 (pp) |",
             "|---|---|---|---|---|---|"]
    for a, b in pairs:
        for s in splits:
            t = tabs[s]
            if a not in t or b not in t:
                continue
            lines.append(f"| {a} − {b} | {s} | " + " | ".join(
                contrast(t[a], t[b], k, rng, n) for k in ("l4final", "final30", "leave", "hit20")) + " |")
    return lines


def localisation(root: Path, rng) -> list[str]:
    blobs = {s: json.loads(Path(LOC.format(split=s)).read_text()) for s in ("val", "test")}
    lines = ["| Read-out | Split | median (mm) | mean | P90 | R@10 (%) | R@20 (%) | R@30 (%) | level acc (%) | ±1 level (%) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    names = [("Oracle nearest neighbour", "oracle_nn"), ("Random bank rows (k = 8)", "chance/k8"),
             ("Raw encoder retrieval (k = 8)", "raw/k8"), ("Coordinate regression", "coord"),
             ("Metric-head retrieval (k = 1)", "metric/k1"), ("**Metric-head retrieval (k = 8)**", "metric/k8"),
             ("Metric head, shuffled bank", "metric/k8/shuffled_bank")]
    for label, key in names:
        for s in ("val", "test"):
            m = blobs[s]["methods"][key]
            lo, hi = m["median_mm_ci"]
            llo, lhi = m["level_acc_ci"]
            lines.append(f"| {label} | {s} | {m['median_mm']:.1f} [{lo:.1f}, {hi:.1f}] | {m['mean_mm']:.1f} | "
                         f"{m['p90_mm']:.1f} | {100 * m['recall@10mm']:.1f} | {100 * m['recall@20mm']:.1f} | "
                         f"{100 * m['recall@30mm']:.1f} | {100 * m['level_acc']:.1f} [{100 * llo:.1f}, {100 * lhi:.1f}] | "
                         f"{100 * m['level_within_1']:.1f} |")
    lines += ["", "Paired on identical frames (mean over patients of the per-patient median difference):", "",
              "| Contrast | Val (mm) | Val patients improved | Test (mm) | Test patients improved |", "|---|---|---|---|---|"]
    for key in blobs["test"]["paired"]:
        cells = []
        for s in ("val", "test"):
            v = blobs[s]["paired"][key]
            cells += [f"{v['mean_of_patient_median_diff_mm']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]",
                      f"{v['patients_improved']}/{v['patients']}"]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", "Neighbour diagnostics (k = 8):", "",
              "| Space | Split | distinct patients among 8 | dominant patient's weight (%) | neighbour spread median / P90 (mm) |",
              "|---|---|---|---|---|"]
    for space, label in (("metric", "Metric head"), ("raw", "Raw encoder")):
        for s in ("val", "test"):
            v = blobs[s]["neighbours"][space]
            lines.append(f"| {label} | {s} | {v['distinct_patients_mean']:.1f} | {100 * v['max_patient_share_mean']:.0f} | "
                         f"{v['spread_mm_median']:.1f} / {v['spread_mm_p90']:.1f} |")
    conf = np.asarray(blobs["test"]["methods"]["metric/k8"]["level_confusion"], dtype=float)
    conf = 100 * conf / conf.sum(axis=1, keepdims=True)
    lines += ["", "Level confusion, metric head k = 8, test (rows true level, % of that row):", "",
              "| True \\ assigned | " + " | ".join(LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for i, row in enumerate(conf):
        lines.append(f"| {LEVELS[i]} | " + " | ".join(
            f"**{v:.1f}**" if i == j else f"{v:.1f}" for j, v in enumerate(row)) + " |")
    return lines


#: Initial planar distance bins (mm). Starts inside 30 mm already satisfy dwell@30 if the
#: probe merely stays, which is why `No motion` scores there; the method-relevant bins
#: are the far ones.
START_EDGES = (30.0, 45.0, 60.0)
START_ROWS = {"test": ("R", "N", "WM", "C0", "C1", "C3", "C2"), "val": ("R", "N", "WM", "C0", "C1", "C3", "C2")}


def by_start(root: Path) -> list[str]:
    """dwell@30 by the episode's initial distance, episode level (a patient's three episodes
    can fall in different bins). Descriptive only: no interval, no test."""
    names = ["≤ 30", "30–45", "45–60", "> 60"]
    lines = []
    for split in ("test", "val"):
        specs = [s for s in RUNS[split] if s[1] in START_ROWS[split]]
        cells, counts = {}, None
        for label, code, stem, pol in specs:
            bins = defaultdict(list)
            for line in (root / split / "ledgers" / f"{stem}.episodes.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["policy"] != pol:
                    continue
                m = r["metrics"]
                b = int(np.searchsorted(START_EDGES, m["ours_pos_error_trace_mm"][0], side="left"))
                bins[b].append(episode_row(m)["dwell@30"])
            counts = counts or [len(bins[i]) for i in range(len(names))]
            cells[label] = [f"{100 * np.mean(bins[i]):.0f}" if bins[i] else "—" for i in range(len(names))]
        lines += [f"**{split}** (episodes: " + ", ".join(f"{n} mm {c}" for n, c in zip(names, counts)) + ")", "",
                  "| Method | " + " | ".join(f"initial {n} mm" for n in names) + " |",
                  "|---|" + "---|" * len(names)]
        lines += [f"| {label} | " + " | ".join(v) + " |" for label, v in cells.items()]
        lines.append("")
    return lines[:-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    tabs = {s: {code: load(args.root, s, stem, pol) for _, code, stem, pol in specs}
            for s, specs in RUNS.items()}
    sections = {
        "M1b": method_table(tabs["test"], RUNS["test"], MAIN_ROWS, rng, args.n_boot),
        "M2b": contrast_table(tabs, MAIN_PAIRS, rng, args.n_boot),
        "M3b": localisation(args.root, rng),
        "C9_test": method_table(tabs["test"], RUNS["test"], {c for _, c, _, _ in RUNS["test"]}, rng, args.n_boot),
        "C9_val": method_table(tabs["val"], RUNS["val"], {c for _, c, _, _ in RUNS["val"]}, rng, args.n_boot),
        "C9_pairs": contrast_table(tabs, SECONDARY_PAIRS, rng, args.n_boot),
    }
    # Last, and without the bootstrap generator, so adding it leaves every interval above
    # exactly as it was.
    sections["C9_by_start"] = by_start(args.root)
    text = "\n\n".join(f"<!-- {k} -->\n" + "\n".join(v) for k, v in sections.items())
    print(text)
    if args.out:
        args.out.write_text("<!-- Generated by scripts/report/fine_metrics.py. Do not edit by hand. -->\n\n"
                            + text + "\n")
        args.out.with_suffix(".sections.json").write_text(json.dumps(sections, ensure_ascii=False, indent=1))
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
