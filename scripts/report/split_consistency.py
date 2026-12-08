"""Do val and test agree? Each contrast on both splits, their difference, and the pool.

    python scripts/report/split_consistency.py --out results/val_test_consistency.md

A contrast significant on one split and not the other is not by itself a disagreement:
the two estimates carry their own sampling error. The question is whether the *difference*
between the splits excludes zero. Both splits are resampled independently (patient
cluster bootstrap within each), so the test-minus-val difference gets its own interval;
the pool treats the 125 patients as one cohort. Metric definitions and aggregation come from
`metrics_def.py`, so every metric here means what it means in the other report tables.

Verdict per contrast and metric:
  both      significant on both splits (p < 0.05) in the same direction, split difference n.s.
  same      same direction, split difference n.s., not significant on both
  opposite  opposite signs, split difference n.s. (underpowered rather than contradictory)
  DIFFER    split difference excludes zero
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_def import ALL_METRICS, GROUPS, episode, paired, summarise  # noqa: E402

LEDGERS = {
    "val": {"WM": ("step1_vjepa2_dino_wm_h1__val", "atlas_goal_image"),
            "C0": ("valc_c0_single__val", "retrieval_single_cem"),
            "C1": ("step2_g1_belief_cem__val", "retrieval_belief_cem"),
            "C3": ("valconf_c3_twostage_s20__val", "atlas_two_stage"),
            "C2": ("valconf_c2_fused_l1__val", "atlas_goal_image_fused"),
            "STOP": ("valconf_stop_s20__val", "atlas_two_stage_stop")},
    "test": {"WM": ("step1_vjepa2_dino_wm_h1__test", "atlas_goal_image"),
             "C0": ("test_final_c0_single__test", "retrieval_single_cem"),
             "C1": ("test_final_c1_belief__test", "retrieval_belief_cem"),
             "C3": ("test_final_c3_twostage_s20__test", "atlas_two_stage"),
             "C2": ("test_explor_c2_fused_l1__test", "atlas_goal_image_fused"),
             "STOP": ("test_explor_stop_s20__test", "atlas_two_stage_stop")},
}
CONTRASTS = [("C0", "WM"), ("C1", "WM"), ("C1", "C0"), ("C3", "C0"), ("C3", "C1"),
             ("STOP", "C1"), ("C3", "STOP"), ("C2", "C1"), ("C2", "C3")]
DEFAULT_METRICS = ["final5", "final", "net", "f20", "l4_final",
                   "reach30", "within10", "dwell20", "dwell30", "leave"]
MARK = {"both": "●●", "same": "●", "opposite": "○", "DIFFER": "✗"}


def load(root: Path, split: str) -> tuple[dict, dict]:
    tables, initial = {}, {}
    for code, (stem, policy) in LEDGERS[split].items():
        eps = []
        for line in (root / split / "ledgers" / f"{stem}.episodes.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["policy"] != policy:
                continue
            e = episode(r["metrics"])
            e["patient"] = r["patient"]
            eps.append(e)
        tables[code] = summarise(eps)
    initial = {p: v["init"] for p, v in tables["C1"].items()}
    return tables, initial


def boot(d: np.ndarray, rng, n: int) -> np.ndarray:
    return d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)


def summary(point: float, means: np.ndarray) -> dict:
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"effect": point, "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p": float(min(1.0, p))}


def fmt(s: dict, metric: str) -> str:
    k = 100 if ALL_METRICS[metric][1] == "%" else 1
    p = "< 0.001" if s["p"] < 0.001 else f"{s['p']:.3f}"
    return f"{k * s['effect']:+.1f} [{k * s['lo']:+.1f}, {k * s['hi']:+.1f}], p {p}"


def verdict(row: dict) -> str:
    sd, v, t = row["split_diff"], row["val"], row["test"]
    if sd["lo"] > 0 or sd["hi"] < 0:
        return "DIFFER"
    if np.sign(v["effect"]) != np.sign(t["effect"]) and v["effect"] != 0 and t["effect"] != 0:
        return "opposite"
    if v["p"] < 0.05 and t["p"] < 0.05:
        return "both"
    return "same"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    val, val_init = load(args.root, "val")
    test, test_init = load(args.root, "test")
    blob, verdicts = {}, {}
    for metric in args.metrics:
        for a, b in CONTRASTS:
            rng = np.random.default_rng(args.seed)
            pv = paired(val[a], val[b], metric, rng, 1)["d"]
            pt = paired(test[a], test[b], metric, rng, 1)["d"]
            mv, mt = boot(pv, rng, args.n_boot), boot(pt, rng, args.n_boot)
            dp = np.concatenate([pv, pt])
            row = {"val": summary(float(pv.mean()), mv), "test": summary(float(pt.mean()), mt),
                   "split_diff": summary(float(pt.mean() - pv.mean()), mt - mv),
                   "pooled": summary(float(dp.mean()), boot(dp, rng, args.n_boot)),
                   "n": {"val": len(pv), "test": len(pt)}}
            row["verdict"] = verdict(row)
            blob[f"{metric}:{a}-{b}"] = row
            verdicts[(metric, a, b)] = row["verdict"]

    names = {m: ALL_METRICS[m][0] for m in args.metrics}
    lines = [
        "# Consistency between val and test", "",
        "<!-- Generated by scripts/report/split_consistency.py. Do not edit by hand. -->", "",
        f"val {len(val['C1'])} patients, test {len(test['C1'])} patients; patient-level paired "
        f"cluster bootstrap within each split ({args.n_boot} resamples, seed {args.seed}). "
        "**Split difference** = test effect − val effect, with each split resampled independently; "
        "only an interval that excludes 0 means the two truly disagree. **Pooled** = the 125 "
        "patients as one cohort. Metric definitions are in `fine_metrics.md`; differences of "
        "percentage metrics are in percentage points, errors and progress in mm. All analyses "
        "are post hoc, with no multiple-comparison correction.", "",
        "## Overview", "",
        "●● significant on both splits, same direction; ● same direction, split difference n.s. "
        "(at least one split n.s.); ○ opposite directions but split difference n.s. (underpowered, "
        "not a contradiction); ✗ split difference significant (a real disagreement).", "",
        "| Contrast | " + " | ".join(names[m] for m in args.metrics) + " |",
        "|---|" + "---|" * len(args.metrics),
    ]
    for a, b in CONTRASTS:
        lines.append(f"| {a} − {b} | " + " | ".join(MARK[verdicts[(m, a, b)]] for m in args.metrics) + " |")
    n_differ = sum(v == "DIFFER" for v in verdicts.values())
    lines += ["", f"Of {len(verdicts)} contrast × metric combinations, {n_differ} have a significant "
              "split difference.", ""]

    for group in ("endpoint", "acquisition", "retention"):
        metrics = [m for m in args.metrics if ALL_METRICS[m][3] == group]
        if not metrics:
            continue
        lines += [f"## {GROUPS[group]}", ""]
        for metric in metrics:
            unit = "pp" if ALL_METRICS[metric][1] == "%" else ALL_METRICS[metric][1]
            lines += [f"### {names[metric]} ({unit})", "",
                      "| Contrast | Val | Test | Split difference (test − val) | Pooled, 125 patients "
                      "| Verdict |",
                      "|---|---|---|---|---|---|"]
            for a, b in CONTRASTS:
                row = blob[f"{metric}:{a}-{b}"]
                lines.append(f"| {a} − {b} | {fmt(row['val'], metric)} | {fmt(row['test'], metric)} | "
                             f"{fmt(row['split_diff'], metric)} | {fmt(row['pooled'], metric)} | {MARK[row['verdict']]} |")
            lines.append("")

    # Is test simply easier? Initial distance per patient (identical across methods), and
    # C3 - C1 within tertiles of it, cut on the pooled cohort.
    iv, it = np.array(list(val_init.values())), np.array(list(test_init.values()))
    cuts = np.percentile(np.concatenate([iv, it]), [100 / 3, 200 / 3])
    fine = {s: np.nanmean([t["C3"][p]["fine"] for p in t["C3"]]) for s, t in (("val", val), ("test", test))}
    lines += ["## Difficulty: is test simply easier?", "",
              f"Median initial distance (within-patient median): val {np.median(iv):.1f} mm, "
              f"test {np.median(it):.1f} mm. Share of C3 steps in the fine stage: "
              f"val {100 * fine['val']:.0f} %, test {100 * fine['test']:.0f} %.", "",
              f"C3 − C1 Dwell@30 (pp) within tertiles of the initial distance, cut on the pooled "
              f"cohort ({cuts[0]:.1f} / {cuts[1]:.1f} mm):", "",
              "| Initial distance | Val n | Val C3 − C1 | Test n | Test C3 − C1 | Pooled |",
              "|---|---|---|---|---|---|"]
    for name, lo, hi in (("near", -np.inf, cuts[0]), ("middle", cuts[0], cuts[1]),
                         ("far", cuts[1], np.inf)):
        cells, pooled = [], []
        for tab, init in ((val, val_init), (test, test_init)):
            pids = sorted(p for p, v in init.items() if lo < v <= hi)
            d = np.array([tab["C3"][p]["dwell30"] - tab["C1"][p]["dwell30"] for p in pids])
            pooled.append(d)
            cells += [str(len(pids)), f"{100 * d.mean():+.1f}" if len(d) else "—"]
        dp = np.concatenate(pooled)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {100 * dp.mean():+.1f} |")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
        args.out.with_suffix(".json").write_text(json.dumps(blob, indent=2) + "\n")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
