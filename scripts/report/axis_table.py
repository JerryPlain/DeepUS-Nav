"""Closed-loop error per axis, and how many vertebrae the probe ends from the goal.

    python scripts/report/axis_table.py \
        WM=results/test/axes_ledgers/axes_wm_h1__test.episodes.jsonl:atlas_goal_image \
        C0=results/test/axes_ledgers/axes_c0_single__test.episodes.jsonl:retrieval_single_cem \
        --original WM=results/test/ledgers/step1_vjepa2_dino_wm_h1__test.episodes.jsonl \
        --pairs C0:WM --out results/test/axis_table.md

Reads the keys `protocol.episode_metrics` writes since the per-axis re-run:
``ours_pos_error_{x,y}_trace_mm`` (signed current minus goal, x = CT axis 0 lateral,
y = CT axis 2 cranio-caudal). The planar distance the other result tables use is exactly
their hypotenuse.

**Level offset.** The probe's cranio-caudal error in units of this patient's own mean
L1..L5 spacing ``s`` along CT axis 2: ``|y| < s/2`` is the goal's vertebra, the next band
the adjacent one. Relative to the goal rather than "nearest centroid to the probe", because
the probe origin sits on the skin and the goal pose itself is not at the L4 centroid's
height: the nearest-centroid rule the offline table uses put the goal pose at L4 for only
half the patients in a smoke test.

**Aggregation** is `episodes.py`'s: errors are the median within patient, flags the
mean, then the mean over patients with a patient cluster bootstrap. ``--original`` checks
each re-run episode's distance trace against the ledger the reported tables were computed
from, because the re-run is not guaranteed to be bit-identical on GPU.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ERRORS = ("best_x", "best_y", "final5_x", "final5_y", "final5_signed_y")
FLAGS = ("final_same", "final_adjacent", "final_far", "best_same", "x_hit10", "y_hit10")


def load_rows(path: Path, policy: str) -> list[dict]:
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["policy"] == policy]
    if not rows:
        raise SystemExit(f"no {policy!r} episodes in {path}")
    return rows


class Spine:
    """Per patient: mean L1..L5 spacing along CT axis 2, and its cranial direction."""

    def __init__(self, mode: str):
        from deepusnav.modes import get_mode
        self.preset, self.cache = get_mode(mode), {}

    def __call__(self, pid: str) -> tuple[float, float]:
        if pid not in self.cache:
            from deepusnav.anatomy.atlas import LUMBAR_NAMES
            from deepusnav.anatomy.patient import load_population
            p = load_population(str(self.preset.patients), [pid])[0]
            z = np.array([p.target(n).centroid_mm[2] for n in LUMBAR_NAMES])
            span = z[0] - z[-1]
            self.cache[pid] = (abs(span) / (len(z) - 1), float(np.sign(span)))
        return self.cache[pid]


def episode(m: dict, spine: Spine) -> dict:
    pos = np.asarray(m["ours_pos_error_trace_mm"], dtype=float)
    spacing, cranial = spine(m["patient_id"])
    x = np.asarray(m["ours_pos_error_x_trace_mm"], dtype=float)
    y = np.asarray(m["ours_pos_error_y_trace_mm"], dtype=float) * cranial  # cranial positive
    offset = np.rint(np.abs(y) / spacing)  # vertebrae between probe and goal
    b = int(np.argmin(pos))
    final = float(np.median(offset[-5:]))
    return {
        "patient": m["patient_id"], "spacing": spacing,
        "best_x": abs(x[b]), "best_y": abs(y[b]),
        "final5_x": float(np.median(np.abs(x[-5:]))), "final5_y": float(np.median(np.abs(y[-5:]))),
        "final5_signed_y": float(np.median(y[-5:])),
        "final_same": float(final == 0), "final_adjacent": float(final == 1),
        "final_far": float(final >= 2), "best_same": float(offset[b] == 0),
        "x_hit10": float(np.abs(x).min() <= 10), "y_hit10": float(np.abs(y).min() <= 10),
        "trace": pos,
    }


def summary(traces) -> dict:
    """Episode-level aggregates of distance traces, for comparing a re-run with its original."""
    tr = [np.asarray(x, dtype=float) for x in traces]
    dwell = [float(any((x[i:i + 5] <= 30).all() for i in range(len(x) - 4))) for x in tr]
    return {"dwell30": 100 * float(np.mean(dwell)), "final": float(np.mean([x[-1] for x in tr])),
            "hit10": 100 * float(np.mean([x.min() <= 10 for x in tr]))}


def per_patient(rows: list[dict]) -> dict[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["patient"]].append(r)
    return {p: {**{k: float(np.median([r[k] for r in rs])) for k in ERRORS},
                **{k: float(np.mean([r[k] for r in rs])) for k in FLAGS}}
            for p, rs in by.items()}


def boot(d: np.ndarray, rng, n: int) -> tuple[float, float, float, float]:
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), min(1.0, p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", metavar="LABEL=LEDGER:POLICY")
    ap.add_argument("--original", nargs="*", default=[], metavar="LABEL=LEDGER",
                    help="the ledger the reported tables read for LABEL; same policy")
    ap.add_argument("--pairs", nargs="*", default=[], metavar="A:B")
    ap.add_argument("--mode", default="main")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="test")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    spine = Spine(args.mode)
    order, tables, raw, policy_of, repro = [], {}, {}, {}, {}
    for spec in args.runs:
        label, rest = spec.split("=", 1)
        path, policy = rest.rsplit(":", 1)
        recs = load_rows(Path(path), policy)
        eps = [episode(r["metrics"], spine) for r in recs]
        order.append(label)
        policy_of[label] = policy
        raw[label] = {(r["patient"], r["episode"]): e["trace"] for r, e in zip(recs, eps)}
        tables[label] = per_patient(eps)
    for spec in args.original:
        label, path = spec.split("=", 1)
        orig = {(r["patient"], r["episode"]): np.asarray(r["metrics"]["ours_pos_error_trace_mm"])
                for r in load_rows(Path(path), policy_of[label])}
        keys = [k for k in raw[label] if k in orig]
        same = [np.array_equal(raw[label][k], orig[k]) for k in keys]
        first = [int(np.flatnonzero(raw[label][k] != orig[k])[0]) for k in keys
                 if not np.array_equal(raw[label][k], orig[k])]
        agg = {name: (summary([orig[k] for k in keys]), summary([raw[label][k] for k in keys]))
               for name in ("run",)}["run"]
        repro[label] = (sum(same), len(same), len(orig), float(np.median(first)) if first else None, agg)

    spacings = np.array([v[0] for v in spine.cache.values()])
    rng = np.random.default_rng(args.seed)
    lines = [f"# Per-axis error and final vertebra ({args.title})", "",
             "<!-- Generated by scripts/report/axis_table.py. Do not edit by hand. -->", "",
             "x = lateral (CT axis 0), y = cranio-caudal (CT axis 2, i.e. SonoGym's y); errors are "
             "|current − goal|, in mm; signed y is positive cranially. best = the step with the "
             "smallest planar distance; final-5 = the median of the last 5 states. "
             "**Level offset** = |y| divided by the patient's mean L1–L5 spacing s along the "
             "cranio-caudal axis, rounded: 0 = the goal's vertebra, 1 = the adjacent one, "
             "≥ 2 = further; final takes the median of the last 5 states. "
             f"Median s over patients {np.median(spacings):.1f} mm "
             f"({spacings.min():.1f}–{spacings.max():.1f}). "
             "Aggregated within patient (median for errors, mean for rates), then averaged over "
             "patients; brackets are patient-level bootstrap 95 % intervals.", "",
             "| Method | best \\|x\\| | best \\|y\\| | final-5 \\|x\\| | final-5 \\|y\\| | final-5 signed y | "
             "x ever ≤10 (%) | y ever ≤10 (%) | ends at goal vertebra (%) | adjacent (%) | "
             "further (%) | best at goal vertebra (%) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label in order:
        t = tables[label]
        col = {k: np.array([t[p][k] for p in sorted(t)]) for k in ERRORS + FLAGS}

        def ci(k, pct=False):
            m, lo, hi, _ = boot(col[k], rng, args.n_boot)
            s = 100 if pct else 1
            return f"{s * m:.1f} [{s * lo:.1f}, {s * hi:.1f}]"
        lines.append(f"| {label} | {ci('best_x')} | {ci('best_y')} | {ci('final5_x')} | {ci('final5_y')} | "
                     f"{np.mean(col['final5_signed_y']):+.1f} | {100 * col['x_hit10'].mean():.0f} | "
                     f"{100 * col['y_hit10'].mean():.0f} | {ci('final_same', True)} | "
                     f"{100 * col['final_adjacent'].mean():.0f} | {100 * col['final_far'].mean():.0f} | "
                     f"{100 * col['best_same'].mean():.0f} |")
    if args.pairs:
        lines += ["", "## Paired differences (A − B, patient-level bootstrap, post hoc, uncorrected)", "",
                  "| Contrast | final-5 \\|x\\| (mm) | final-5 \\|y\\| (mm) | best \\|x\\| (mm) | best \\|y\\| (mm) | "
                  "ends at goal vertebra (pp) |",
                  "|---|---|---|---|---|---|"]
        for pair in args.pairs:
            a, b = pair.split(":")
            pids = sorted(set(tables[a]) & set(tables[b]))
            cells = []
            for k, s in (("final5_x", 1), ("final5_y", 1), ("best_x", 1), ("best_y", 1), ("final_same", 100)):
                d = np.array([tables[a][p][k] - tables[b][p][k] for p in pids])
                m, lo, hi, p = boot(d, rng, args.n_boot)
                ps = "< 0.001" if p < 0.001 else f"{p:.3f}"
                cells.append(f"{s * m:+.1f} [{s * lo:+.1f}, {s * hi:+.1f}], p {ps}")
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    if repro:
        lines += ["", "## Reproduction against the original ledger", "",
                  "Re-run from the same starts under the same protocol. Floating-point differences on "
                  "GPU are amplified by CEM's elite selection, so the bit-identical share does not say "
                  "whether the result reproduces; look at the step where the runs diverge and whether "
                  "the aggregate metrics agree. The other result tables keep the original ledger's "
                  "numbers; this table only adds the per-axis columns.", "",
                  "| Method | bit-identical | divergence step (median) | dwell@30 original → re-run (%) "
                  "| final error original → re-run (mm) | hit@10 original → re-run (%) |",
                  "|---|---|---|---|---|---|"]
        for k, (s, n, o, first, (a, b)) in repro.items():
            lines.append(f"| {k} | {s}/{n} ({100 * s / max(n, 1):.0f} %) | {'—' if first is None else f'{first:.0f}'} | "
                         f"{a['dwell30']:.1f} → {b['dwell30']:.1f} | {a['final']:.1f} → {b['final']:.1f} | "
                         f"{a['hit10']:.1f} → {b['hit10']:.1f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
