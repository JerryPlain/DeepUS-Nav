"""The comparison table: the world-model and atlas controllers on the same episodes.

    python scripts/report/comparison_table.py --out results/tables/comparison

Writes ``<out>.md`` (for checking), ``<out>.tex`` (a LaTeX version) and ``<out>.json`` (every
number, test and validation). One generator, one seed, one pass, so every quoted interval is
identical.

Definitions (per episode, then summarised within patient, then averaged across patients):
  final error      last recorded distance d_80; value column is mean +- s.d. over episodes as in
                   SonoGym, the paired difference uses within-patient medians
  net progress     d_0 - d_80, within-patient mean
  final <= 20 mm   d_80 <= 20, within-patient mean
  L4 in final      the L4 label appears in the last rendered image
  30-mm reach      among episodes starting outside 30 mm, min_{t>=1} d_t <= 30
  within 10 mm     min_t d_t <= 10 (hit@10)
  dwell@r          at least five consecutive recorded states with d_t <= r
  left after 30 mm among episodes that came within 30 mm, d_80 > 30
  time             wall seconds per simulation step, median over patients of within-patient medians
                   (as `episodes.py`)
  per-axis         median |x| / |y| over the last five states and whether |y| is below half the
                   patient's mean L1-L5 spacing; test re-run only (`axis_table.py`)
Differences are atlas minus world model over patients, paired cluster bootstrap, two-sided p.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axis_table import Spine, episode as axis_episode  # noqa: E402
from episodes import episode_row  # noqa: E402

RUNS = {
    "test": {"WM": ("results/test/ledgers/step1_vjepa2_dino_wm_h1__test.episodes.jsonl", "atlas_goal_image"),
             "Atlas": ("results/test/ledgers/test_final_c0_single__test.episodes.jsonl", "retrieval_single_cem")},
    "val": {"WM": ("results/val/ledgers/step1_vjepa2_dino_wm_h1__val.episodes.jsonl", "atlas_goal_image"),
            "Atlas": ("results/val/ledgers/valc_c0_single__val.episodes.jsonl", "retrieval_single_cem")},
}
AXES = {"WM": ("results/test/axes_ledgers/axes_wm_h1__test.episodes.jsonl", "atlas_goal_image"),
        "Atlas": ("results/test/axes_ledgers/axes_c0_single__test.episodes.jsonl", "retrieval_single_cem")}

# (key, label, unit, direction, group) in table order.
ROWS = [
    ("final", "Final error", "mm", "down", "Endpoint accuracy"),
    ("net", "Net progress", "mm", "up", "Endpoint accuracy"),
    ("f20", "Final within 20 mm", "%", "up", "Endpoint accuracy"),
    ("l4", "L4 in final image", "%", "up", "Endpoint accuracy"),
    ("reach30", "30-mm reach", "%", "up", "Target acquisition and retention"),
    ("hit10", "Within 10 mm", "%", "up", "Target acquisition and retention"),
    ("dw20", "dwell@20", "%", "up", "Target acquisition and retention"),
    ("dw30", "dwell@30", "%", "up", "Target acquisition and retention"),
    ("leave", "Left 30 mm after reaching", "%", "down", "Target acquisition and retention"),
    ("ax_y", "Cranio-caudal error", "mm", "down", "Spatial accuracy and efficiency"),
    ("ax_x", "Lateral error", "mm", "down", "Spatial accuracy and efficiency"),
    ("level", "At target level", "%", "up", "Spatial accuracy and efficiency"),
    ("time", "Time per step", "s", "down", "Spatial accuracy and efficiency"),
]
PCT = {k for k, _, u, _, _ in ROWS if u == "%"}
MEDIAN_WITHIN = {"final", "time", "ax_x", "ax_y"}


def load(path: str, policy: str) -> tuple[dict, list]:
    by, finals = defaultdict(list), []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["policy"] != policy:
            continue
        m = r["metrics"]
        pos = np.asarray(m["ours_pos_error_trace_mm"], dtype=float)
        row = episode_row(m)
        finals.append(pos[-1])
        by[r["patient"]].append({
            "final": pos[-1], "net": pos[0] - pos[-1], "f20": float(pos[-1] <= 20),
            "l4": float(m["ours_target_in_view_final"]),
            "reach30": float(pos[1:].min() <= 30) if pos[0] > 30 else np.nan,
            "hit10": row["hit@10"], "dw20": row["dwell@20"], "dw30": row["dwell@30"],
            "leave": float(pos[-1] > 30) if pos.min() <= 30 else np.nan,
            "time": row["s_per_step"]})
    return by, finals


def summarise(by: dict) -> dict[str, dict]:
    out = {}
    for pid, eps in by.items():
        d = {}
        for k in eps[0]:
            v = np.asarray([e[k] for e in eps], dtype=float)
            if not np.isfinite(v).any():
                d[k] = np.nan
            else:
                d[k] = float(np.nanmedian(v) if k in MEDIAN_WITHIN else np.nanmean(v))
        out[pid] = d
    return out


def load_axes(spine: Spine) -> dict[str, dict]:
    tables = {}
    for code, (path, policy) in AXES.items():
        by = defaultdict(list)
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r["policy"] != policy:
                continue
            e = axis_episode(r["metrics"], spine)
            by[r["patient"]].append({"ax_x": e["final5_x"], "ax_y": e["final5_y"], "level": e["final_same"]})
        tables[code] = summarise(by)
    return tables


def paired(a: dict, b: dict, key: str, rng, n_boot: int) -> dict:
    pids = [p for p in sorted(a) if p in b and np.isfinite(a[p][key]) and np.isfinite(b[p][key])]
    d = np.array([a[p][key] - b[p][key] for p in pids])
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"n": len(pids), "diff": float(d.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p": float(min(1.0, p))}


def patient_mean(t: dict, key: str) -> float:
    return float(np.nanmean([v[key] for v in t.values()]))


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/tables/comparison"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    result = {}
    for split, runs in RUNS.items():
        tables, finals = {}, {}
        for code, (path, policy) in runs.items():
            by, fin = load(path, policy)
            tables[code], finals[code] = summarise(by), fin
        res = {"values": {}, "diff": {}}
        for key, *_ in ROWS:
            if key.startswith("ax_") or key == "level":
                continue
            if key == "final":
                res["values"][key] = {c: {"mean": float(np.mean(finals[c])), "sd": float(np.std(finals[c]))} for c in runs}
            elif key == "time":
                # As `episodes.py`: the median over patients of the within-patient median.
                res["values"][key] = {c: float(np.nanmedian([v[key] for v in tables[c].values()])) for c in runs}
            else:
                res["values"][key] = {c: patient_mean(tables[c], key) for c in runs}
            if key != "time":
                res["diff"][key] = paired(tables["Atlas"], tables["WM"], key, rng, args.n_boot)
        res["patients"] = len(tables["WM"])
        result[split] = res

    axes = load_axes(Spine("main"))
    for key in ("ax_y", "ax_x", "level"):
        result["test"]["values"][key] = {c: patient_mean(axes[c], key) for c in axes}
        result["test"]["diff"][key] = paired(axes["Atlas"], axes["WM"], key, rng, args.n_boot)

    # Markdown, for checking against the text.
    md = ["| Group | Metric | World model | Representative atlas | Δ test [95 % CI], p | Δ val, p |", "|---|---|---|---|---|---|"]
    for key, label, unit, direction, group in ROWS:
        s = 100 if key in PCT else 1
        tv = result["test"]["values"][key]
        if key == "final":
            vals = [f"{tv[c]['mean']:.1f} ± {tv[c]['sd']:.1f}" for c in ("WM", "Atlas")]
        else:
            vals = [f"{s * tv[c]:.{2 if key == 'time' else 1}f}" for c in ("WM", "Atlas")]
        td = result["test"]["diff"].get(key)
        vd = result["val"]["diff"].get(key)
        tcell = "—" if td is None else f"{s * td['diff']:+.1f} [{s * td['lo']:+.1f}, {s * td['hi']:+.1f}], {fmt_p(td['p'])}"
        vcell = "—" if vd is None else f"{s * vd['diff']:+.1f}, {fmt_p(vd['p'])}"
        md.append(f"| {group} | {label} ({unit}) | {vals[0]} | {vals[1]} | {tcell} | {vcell} |")

    # LaTeX.
    arrow = {"up": r"$\uparrow$", "down": r"$\downarrow$"}
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{World-model and atlas controllers on the 83 test patients. $\Delta$: atlas minus"
           r" world model, paired patient-level bootstrap (2,000 resamples). Final error:"
           r" mean\,$\pm$\,s.d.\ over episodes, as in SonoGym; its $\Delta$ uses within-patient"
           r" medians. All other values are averaged within and then across patients.}",
           r"\label{tab:comparison}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
           r"\renewcommand{\arraystretch}{1.08}",
           r"\begin{tabularx}{\columnwidth}{@{}Xccc@{}}", r"\toprule",
           r"Metric & World model & Representative atlas & $\Delta$ [95\% CI], $p$ \\", r"\midrule"]
    group = None
    for key, label, unit, direction, grp in ROWS:
        if grp != group:
            if group is not None:
                tex.append(r"\midrule")
            tex.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{grp}}}}} \\")
            group = grp
        s = 100 if key in PCT else 1
        tv = result["test"]["values"][key]
        unit_tex = r"\%" if unit == "%" else unit
        mark = {"dw30": r"$^{\dagger}$", "ax_y": r"$^{\ddagger}$", "ax_x": r"$^{\ddagger}$", "level": r"$^{\ddagger}$"}.get(key, "")
        name = label.replace("dwell@", r"dwell@").replace("30-mm", "30-mm").replace("20 mm", r"20~mm").replace("30 mm", r"30~mm").replace("10 mm", r"10~mm")
        if key == "final":
            cells = [rf"{tv[c]['mean']:.1f}\,$\pm$\,{tv[c]['sd']:.1f}" for c in ("WM", "Atlas")]
        else:
            cells = [f"${s * tv[c]:.{2 if key == 'time' else 1}f}$" if s * tv[c] < 0
                     else f"{s * tv[c]:.{2 if key == 'time' else 1}f}" for c in ("WM", "Atlas")]
        td = result["test"]["diff"].get(key)
        dcell = "--" if td is None else (rf"${s * td['diff']:+.1f}$ [${s * td['lo']:+.1f}$, ${s * td['hi']:+.1f}$], {fmt_p(td['p']).replace('<', '$<$')}")
        tex.append(rf"{name}{mark} ({unit_tex}) {arrow[direction]} & {cells[0]} & {cells[1]} & {dcell} \\")
    tex += [r"\bottomrule", r"\end{tabularx}", r"\par\smallskip",
            r"\begin{minipage}{\columnwidth}\footnotesize",
            r"30-mm reach: episodes starting outside 30~mm. Left 30~mm after reaching: among episodes"
            r" that came within 30~mm, the share whose final state lay outside it."
            r" $^{\dagger}$Primary; Holm-corrected $p=0.068$."
            r" $^{\ddagger}$Test re-run with per-step positions logged (last five states); target level:"
            r" cranio-caudal error below half of the patient's mean L1--L5 spacing."
            r" Time was measured in simulation.",
            r"\end{minipage}", r"\end{table}"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text("<!-- Generated by scripts/report/comparison_table.py. -->\n\n" + "\n".join(md) + "\n")
    args.out.with_suffix(".tex").write_text("% Generated by scripts/report/comparison_table.py.\n" + "\n".join(tex) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print("\n".join(md))
    print(f"-> {args.out}.{{md,tex,json}}")


if __name__ == "__main__":
    main()
