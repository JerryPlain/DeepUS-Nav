"""Every method x every metric, on test and validation, with the paired contrasts.

    python scripts/report/full_results.py --out results/tables/full_results

Writes ``<out>.json`` (every number) and ``<out>.md`` (grouped tables). Metric definitions and
aggregation come from `metrics_def.py`. A run whose ledger is missing or incomplete stays in
the output as a row of empty cells, so pending experiments appear as blanks and fill in on the
next run without editing anything.

Intervals are patient-level cluster bootstrap (2,000 resamples) with a fresh generator seeded
identically for every estimate, so a number does not depend on which other rows were computed.
The main-text table keeps the numbers of `comparison_table.py`; its intervals were drawn from
one sequential generator and can differ from these in the first decimal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from axis_table import Spine  # noqa: E402
from metrics_def import (ALL_METRICS, GROUPS, METRICS, boot_ci, cohort, episode, is_pct,  # noqa: E402
                         paired, summarise)

T, V, V20, AX = ("results/test/ledgers", "results/val/ledgers",
                 "results/val/ledgers_20pat", "results/test/axes_ledgers")

# (code, label, split, ledger stem, policy, expected episodes, section)
RUNS = [
    # ---------------- test, 83 patients ----------------
    ("O", "Oracle geometry", "test", f"{T}/test_final_floors__test", "oracle_geometry", 249, "test_main"),
    ("R", "Random actions", "test", f"{T}/test_final_floors__test", "random", 249, "test_main"),
    ("N", "No motion", "test", f"{T}/test_final_floors__test", "no_op", 249, "test_main"),
    ("WM", "Selected world model (V-JEPA 2 + DINO-WM)", "test", f"{T}/step1_vjepa2_dino_wm_h1__test", "atlas_goal_image", 249, "test_main"),
    ("C0", "Representative atlas (single frame)", "test", f"{T}/test_final_c0_single__test", "retrieval_single_cem", 249, "test_main"),
    ("C1", "Representative atlas, three-frame belief", "test", f"{T}/test_final_c1_belief__test", "retrieval_belief_cem", 249, "test_main"),
    ("H3", "World model, horizon 3", "test", f"{T}/step1_vjepa2_dino_wm_h3__test", "atlas_goal_image", 249, "test_wm_design"),
    ("IMG", "World model, patient-specific goal image", "test", f"{T}/step1_vjepa2_dino_wm_image_goal_h1__test", "image_goal", 249, "test_wm_design"),
    ("C3", "Two-stage atlas -> world model (20 mm)", "test", f"{T}/test_final_c3_twostage_s20__test", "atlas_two_stage", 249, "test_integration"),
    ("STOP", "Two-stage, stand still (20 mm)", "test", f"{T}/test_explor_stop_s20__test", "atlas_two_stage_stop", 249, "test_integration"),
    ("C2", "Fused atlas + world model (lambda = 1)", "test", f"{T}/test_explor_c2_fused_l1__test", "atlas_goal_image_fused", 249, "test_integration"),
    # ---------------- validation, 42 patients ----------------
    ("O", "Oracle geometry", "val", f"{V}/step1_reach80__val", "oracle_geometry", 126, "val_main"),
    ("R", "Random actions", "val", f"{V}/step1_reach80__val", "random", 126, "val_main"),
    ("N", "No motion", "val", f"{V}/step1_reach80__val", "no_op", 126, "val_main"),
    ("WM", "Selected world model (V-JEPA 2 + DINO-WM)", "val", f"{V}/step1_vjepa2_dino_wm_h1__val", "atlas_goal_image", 126, "val_main"),
    ("C0", "Representative atlas (single frame)", "val", f"{V}/valc_c0_single__val", "retrieval_single_cem", 126, "val_main"),
    ("C1", "Representative atlas, three-frame belief", "val", f"{V}/step2_g1_belief_cem__val", "retrieval_belief_cem", 126, "val_main"),
    ("WM_D_DWM", "DINOv2 + DINO-WM", "val", f"{V}/step1_dinov2_dino_wm_h1__val", "atlas_goal_image", 126, "val_selection"),
    ("WM_D_AC", "DINOv2 + V-JEPA 2-AC", "val", f"{V}/step1_dinov2_vjepa2_ac_h1__val", "atlas_goal_image", 126, "val_selection"),
    ("WM_V_AC", "V-JEPA 2 + V-JEPA 2-AC", "val", f"{V}/step1_vjepa2_vjepa2_ac_h1__val", "atlas_goal_image", 126, "val_selection"),
    ("N1", "Shuffled motion map", "val", f"{V}/valc_c2_wrong_motion__val", "retrieval_belief_wrong_motion_cem", 126, "val_ablation"),
    ("N2", "Shuffled bank coordinates", "val", f"{V}/valc_c3_wrong_bank__val", "retrieval_belief_wrong_cem", 126, "val_ablation"),
    ("O1", "No odometry", "val", f"{V}/step2_no_odometry__val", "retrieval_belief_no_odometry_cem", 126, "val_ablation"),
    ("O2", "World-model odometry", "val", f"{V}/step2_wm_odometry__val", "retrieval_belief_wm_odometry_cem", 126, "val_ablation"),
    ("C3", "Two-stage atlas -> world model (20 mm)", "val", f"{V}/valconf_c3_twostage_s20__val", "atlas_two_stage", 126, "val_integration"),
    ("STOP", "Two-stage, stand still (20 mm)", "val", f"{V}/valconf_stop_s20__val", "atlas_two_stage_stop", 126, "val_integration"),
    ("C2", "Fused atlas + world model (lambda = 1)", "val", f"{V}/valconf_c2_fused_l1__val", "atlas_goal_image_fused", 126, "val_integration"),
    ("B1", "World model + per-candidate atlas retrieval", "val", f"{V}/valb_atlas_retrieval__val", "atlas_retrieval", 126, "val_per_candidate"),
    ("B3", "True-successor retrieval (greedy, 8 candidates)", "val", f"{V}/valb_oracle_image__val", "atlas_retrieval_oracle_image", 126, "val_per_candidate"),
    ("C0_DINO", "Representative atlas, DINOv2 encoder", "val", f"{V}/valenc_c0_single_dinov2__val", "retrieval_single_cem", 126, "val_encoder"),
    ("AUX1", "World model + anatomical supervision (lambda = 1)", "val", f"{V}/auxwm_m3_l1.0_h1__val", "atlas_goal_image", 126, "val_aux"),
    ("CTL1", "Control: detached coordinate head (lambda = 1)", "val", f"{V}/auxwm_control_l1.0_h1__val", "atlas_goal_image", 126, "val_aux"),
    ("AUX03", "World model + anatomical supervision (lambda = 0.3)", "val", f"{V}/auxwm_m3_l0.3_h1__val", "atlas_goal_image", 126, "val_aux"),
    ("CTL03", "Control: detached coordinate head (lambda = 0.3)", "val", f"{V}/auxwm_control_l0.3_h1__val", "atlas_goal_image", 126, "val_aux"),
    ("AUX3", "World model + anatomical supervision (lambda = 3)", "val", f"{V}/auxwm_m3_l3.0_h1__val", "atlas_goal_image", 126, "val_aux"),
    ("BC", "Behaviour cloning", "val", f"{V}/bc_policy__val", "bc_policy", 126, "val_bc"),
    ("C0_BANK", "Representative atlas, shuffled bank coordinates (single frame)", "val", f"{V}/valab_single_wrong_bank__val", "retrieval_single_wrong_cem", 126, "val_ablation_single"),
    ("C0_RAW", "Representative atlas, raw encoder retrieval (single frame)", "val", f"{V}/valab_single_raw__val", "retrieval_single_raw_cem", 126, "val_ablation_single"),
    ("C0_MOTION", "Representative atlas, scrambled action map (single frame)", "val", f"{V}/step2_no_odometry__val", "retrieval_belief_no_odometry_cem", 126, "val_ablation_single"),
]
for lvl, name in (("lo", "1 mm / 0.02 rad"), ("hi", "2 mm / 0.05 rad")):
    RUNS += [
        (f"O_{lvl}", f"Oracle geometry, noise {name}", "val", f"{V}/noise_floors_{lvl}__val", "oracle_geometry", 126, "val_noise"),
        (f"R_{lvl}", f"Random actions, noise {name}", "val", f"{V}/noise_floors_{lvl}__val", "random", 126, "val_noise"),
        (f"N_{lvl}", f"No motion, noise {name}", "val", f"{V}/noise_floors_{lvl}__val", "no_op", 126, "val_noise"),
        (f"WM_{lvl}", f"Selected world model, noise {name}", "val", f"{V}/noise_wm_h1_{lvl}__val", "atlas_goal_image", 126, "val_noise"),
        (f"C0_{lvl}", f"Representative atlas, noise {name}", "val", f"{V}/noise_c0_single_{lvl}__val", "retrieval_single_cem", 126, "val_noise"),
    ]
RUNS += [
    # ---------------- first 20 validation patients (sweeps) ----------------
    ("WM", "Selected world model (goal set r = 15 mm, k = 5)", "val20", f"{V20}/step1_vjepa2_dino_wm_h1__val", "atlas_goal_image", 60, "val20_goal"),
    ("G_R10", "Goal set r = 10 mm, k = 5", "val20", f"{V20}/wmgoal_r10_k5__val20", "atlas_goal_image", 60, "val20_goal"),
    ("G_R25", "Goal set r = 25 mm, k = 5", "val20", f"{V20}/wmgoal_r25_k5__val20", "atlas_goal_image", 60, "val20_goal"),
    ("G_K1", "Goal set r = 15 mm, k = 1", "val20", f"{V20}/wmgoal_r15_k1__val20", "atlas_goal_image", 60, "val20_goal"),
    ("G_K20", "Goal set r = 15 mm, k = 20", "val20", f"{V20}/wmgoal_r15_k20__val20", "atlas_goal_image", 60, "val20_goal"),
    ("C0", "Representative atlas (single frame)", "val20", f"{V20}/valc_c0_single__val", "retrieval_single_cem", 60, "val20_sweep"),
    ("C1", "Representative atlas, three-frame belief", "val20", f"{V20}/step2_g1_belief_cem__val", "retrieval_belief_cem", 60, "val20_sweep"),
    ("F05", "Fused, lambda = 0.5", "val20", f"{V20}/valc_fused_l0.5__val20", "atlas_goal_image_fused", 60, "val20_sweep"),
    ("F1", "Fused, lambda = 1", "val20", f"{V20}/valc_fused_l1__val20", "atlas_goal_image_fused", 60, "val20_sweep"),
    ("F2", "Fused, lambda = 2", "val20", f"{V20}/valc_fused_l2__val20", "atlas_goal_image_fused", 60, "val20_sweep"),
    ("S20", "Two-stage, switch 20 mm", "val20", f"{V20}/valc_twostage_s20__val20", "atlas_two_stage", 60, "val20_sweep"),
    ("S30", "Two-stage, switch 30 mm", "val20", f"{V20}/valc_twostage_s30__val20", "atlas_two_stage", 60, "val20_sweep"),
    ("S40", "Two-stage, switch 40 mm", "val20", f"{V20}/valc_twostage_s40__val20", "atlas_two_stage", 60, "val20_sweep"),
]
AXES = {  # test code -> (axes re-run ledger, policy)
    "O": ("axes_floors__test", "oracle_geometry"), "R": ("axes_floors__test", "random"),
    "N": ("axes_floors__test", "no_op"), "WM": ("axes_wm_h1__test", "atlas_goal_image"),
    "C0": ("axes_c0_single__test", "retrieval_single_cem"), "C1": ("axes_c1_belief__test", "retrieval_belief_cem"),
    "C3": ("axes_c3_twostage_s20__test", "atlas_two_stage"), "C2": ("axes_c2_fused_l1__test", "atlas_goal_image_fused"),
    "STOP": ("axes_stop_s20__test", "atlas_two_stage_stop"),
}
SECTIONS = {
    "test_main": "Test: reference policies and the two controllers",
    "test_wm_design": "Test: world-model design variants",
    "test_integration": "Test: combining atlas and world model",
    "val_main": "Validation: reference policies and the two controllers",
    "val_selection": "Validation: world-model configurations (selection)",
    "val_ablation_single": "Validation: single-frame representative atlas, correspondence checks (reference: C0)",
    "val_ablation": "Validation: atlas mechanism ablation (reference: three-frame belief C1)",
    "val_integration": "Validation: combining atlas and world model",
    "val_per_candidate": "Validation: atlas retrieval on imagined frames",
    "val_encoder": "Validation: atlas with a second encoder",
    "val_aux": "Validation: world model trained with anatomical supervision",
    "val_bc": "Validation: behaviour cloning",
    "val_noise": "Validation: execution noise",
    "val20_goal": "First 20 validation patients: world-model goal set",
    "val20_sweep": "First 20 validation patients: integration sweeps",
}
CONTRASTS = [  # (split, A, B)
    ("test", "C0", "WM"), ("test", "C1", "C0"), ("test", "C1", "WM"), ("test", "C3", "C0"), ("test", "C3", "C1"),
    ("test", "STOP", "C1"), ("test", "C3", "STOP"), ("test", "C2", "C1"), ("test", "C2", "C3"),
    ("test", "H3", "WM"), ("test", "IMG", "WM"), ("test", "WM", "R"), ("test", "C0", "R"),
    ("val", "C0", "WM"), ("val", "C1", "C0"), ("val", "C1", "WM"), ("val", "C3", "C1"), ("val", "STOP", "C1"),
    ("val", "C3", "STOP"), ("val", "C2", "C1"), ("val", "C2", "C3"),
    ("val", "N1", "C1"), ("val", "N2", "C1"), ("val", "O1", "C1"), ("val", "O2", "C1"), ("val", "O1", "C0"), ("val", "O2", "O1"),
    ("val", "WM", "R"), ("val", "WM_D_DWM", "R"), ("val", "WM_D_AC", "R"), ("val", "WM_V_AC", "R"), ("val", "C0", "R"),
    ("val", "B1", "WM"), ("val", "B3", "R"),
    ("val", "C0_DINO", "WM_D_DWM"), ("val", "C0_DINO", "C0"),
    ("val", "AUX1", "CTL1"), ("val", "AUX1", "WM"), ("val", "CTL1", "WM"), ("val", "AUX1", "C0"), ("val", "AUX1", "C1"),
    ("val", "AUX03", "CTL03"), ("val", "AUX03", "WM"), ("val", "CTL03", "WM"), ("val", "AUX3", "CTL03"), ("val", "AUX3", "WM"),
    ("val", "BC", "C0"), ("val", "BC", "WM"), ("val", "BC", "R"),
    ("val", "C0_lo", "WM_lo"), ("val", "C0_hi", "WM_hi"), ("val", "C0_lo", "C0"), ("val", "C0_hi", "C0"),
    ("val", "WM_lo", "WM"), ("val", "WM_hi", "WM"), ("val", "O_lo", "O"), ("val", "O_hi", "O"),
    ("val20", "G_R10", "WM"), ("val20", "G_R25", "WM"), ("val20", "G_K1", "WM"), ("val20", "G_K20", "WM"),
    ("val20", "C1", "C0"), ("val20", "F1", "C1"), ("val20", "S20", "C1"), ("val20", "S30", "S20"),
    ("val", "C0_BANK", "C0"), ("val", "C0_RAW", "C0"), ("val", "C0_MOTION", "C0"),
]


def read(path: str, policy: str, spine) -> list[dict] | None:
    f = Path(f"{path}.episodes.jsonl")
    if not f.exists():
        return None
    eps = []
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r["policy"] == policy:
            e = episode(r["metrics"], spine)
            e["patient"] = r["patient"]
            eps.append(e)
    return eps


def fmt(v: float, key: str, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return ""
    unit = ALL_METRICS[key][1]
    x = 100 * v if unit == "%" else v
    digits = 2 if unit == "s" else 0 if unit == "steps" else 1
    s = f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"
    return s.replace("-", "−")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/tables/full_results"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    spine = Spine("main")
    rng = lambda: np.random.default_rng(args.seed)  # noqa: E731

    tables: dict[str, dict] = {}
    blob: dict = {"methods": {}, "contrasts": {}}
    for code, label, split, path, policy, expected, section in RUNS:
        eps = read(path, policy, None)
        entry = {"label": label, "section": section, "ledger": path, "policy": policy,
                 "episodes": 0 if eps is None else len(eps), "expected": expected}
        if eps is None or len(eps) != expected:
            entry["status"] = "pending"
            print(f"  pending  {split:5s} {code:9s} {label} ({entry['episodes']}/{expected})")
        else:
            entry["status"] = "complete"
            t = summarise(eps)
            finals = np.array([e["final"] for e in eps])
            entry["patients"] = len(t)
            entry["sonogym_final"] = {"mean": float(finals.mean()), "sd": float(finals.std())}
            entry["values"] = {k: {"mean": cohort(t, k), "ci": boot_ci(t, k, rng(), args.n_boot)} for k in METRICS}
            if split == "test" and code in AXES:
                stem, pol = AXES[code]
                aeps = read(f"{AX}/{stem}", pol, spine)
                if aeps:
                    at = summarise(aeps)
                    for k in ("ax_x", "ax_y", "level_same", "level_adj", "level_far"):
                        entry["values"][k] = {"mean": cohort(at, k), "ci": boot_ci(at, k, rng(), args.n_boot)}
                    tables[f"{split}:{code}:axes"] = at
            tables[f"{split}:{code}"] = t
        blob["methods"][f"{split}:{code}"] = entry

    for split, a, b in CONTRASTS:
        ka, kb = f"{split}:{a}", f"{split}:{b}"
        name = f"{split}:{a}-{b}"
        if ka not in tables or kb not in tables:
            blob["contrasts"][name] = {"status": "pending"}
            continue
        row = {"status": "complete"}
        for k in METRICS:
            r = paired(tables[ka], tables[kb], k, rng(), args.n_boot)
            row[k] = {x: r[x] for x in ("n", "diff", "lo", "hi", "p")}
        if f"{ka}:axes" in tables and f"{kb}:axes" in tables:
            for k in ("ax_x", "ax_y", "level_same"):
                r = paired(tables[f"{ka}:axes"], tables[f"{kb}:axes"], k, rng(), args.n_boot)
                row[k] = {x: r[x] for x in ("n", "diff", "lo", "hi", "p")}
        blob["contrasts"][name] = row

    # ---------------- markdown ----------------
    ci_keys = {"final5", "l4_final", "reach30", "within10", "dwell30"}
    lines = ["# Full closed-loop results: every method × every metric", "",
             "<!-- Generated by scripts/report/full_results.py. Do not edit by hand. -->", "",
             "Definitions: `python scripts/report/metrics_def.py`. Within patient: errors and time median, indicators "
             "and progress mean; across patients: mean (time and steps-to-dwell: median). Brackets: patient-level "
             "95 % bootstrap interval. Empty rows: run not finished. `Final (SonoGym)` is mean ± s.d. over episodes.", ""]
    groups = [g for g in GROUPS if g != "axes"]
    for section, title in SECTIONS.items():
        codes = [(k, e) for k, e in blob["methods"].items() if e["section"] == section]
        if not codes:
            continue
        lines += [f"## {title}", ""]
        for g in groups + (["axes"] if section.startswith("test_") else []):
            keys = [k for k, m in ALL_METRICS.items() if m[3] == g]
            head = ["Method"] + (["Final (SonoGym, mm)"] if g == "endpoint" else []) + \
                   [f"{ALL_METRICS[k][0]} ({ALL_METRICS[k][1]})" for k in keys]
            lines += [f"**{GROUPS[g]}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            for key, e in codes:
                cells = [e["label"]]
                if g == "endpoint":
                    sf = e.get("sonogym_final")
                    cells.append(f"{sf['mean']:.1f} ± {sf['sd']:.1f}" if sf else "")
                for k in keys:
                    v = e.get("values", {}).get(k)
                    if not v:
                        cells.append("")
                        continue
                    s = fmt(v["mean"], k)
                    if k in ci_keys and s:
                        s += f" [{fmt(v['ci'][0], k)}, {fmt(v['ci'][1], k)}]"
                    cells.append(s)
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    for split in ("test", "val", "val20"):
        rows = [(n, r) for n, r in blob["contrasts"].items() if n.startswith(f"{split}:")]
        lines += [f"## Paired contrasts, {split}", "",
                  "A − B over patients present in both; percentage metrics in percentage points; two-sided bootstrap p; "
                  "post hoc and uncorrected unless stated otherwise. Empty: pending.", ""]
        for g in groups + (["axes"] if split == "test" else []):
            keys = [k for k, m in ALL_METRICS.items() if m[3] == g and (g != "axes" or k in ("ax_x", "ax_y", "level_same"))]
            head = ["Contrast"] + [ALL_METRICS[k][0] for k in keys]
            lines += [f"**{GROUPS[g]}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            for name, r in rows:
                cells = [name.split(":", 1)[1].replace("-", " − ")]
                for k in keys:
                    c = r.get(k)
                    if not c or not np.isfinite(c["diff"]):
                        cells.append("")
                        continue
                    p = "< 0.001" if c["p"] < 0.001 else f"{c['p']:.3f}"
                    cells.append(f"{fmt(c['diff'], k, True)} [{fmt(c['lo'], k, True)}, {fmt(c['hi'], k, True)}], p {p}")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(blob, indent=1, ensure_ascii=False) + "\n")
    print(f"-> {args.out}.md / .json")


if __name__ == "__main__":
    main()
