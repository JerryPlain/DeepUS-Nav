"""The results figure of the README: world model against atlas on the 83 test patients.

    python scripts/report/plot_results.py --out docs/assets/results

(a) distance to the L4 goal over the episode: median over patients of each patient's
    median trace, with the interquartile range across patients; random actions and
    standing still for reference.
(b) the acquisition and endpoint rates, patient means with 95 % patient-bootstrap
    intervals; random actions as a grey tick.
(c) where the remaining error lies: median |error| over the last five states, lateral and
    cranio-caudal, against the across-patient spread (s.d.) of the population L4 target.

Every number is recomputed from the per-episode ledgers with the definitions of
`comparison_table.py`, so the figure and the README table agree.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from axis_table import Spine
from axis_table import episode as axis_episode
from comparison_table import RUNS, load, load_axes, summarise

from style.style import TYPE, C, figure, save

FLOORS = "results/test/ledgers/test_final_floors__test.episodes.jsonl"
FLOORS_AXES = "results/test/axes_ledgers/axes_floors__test.episodes.jsonl"
TARGET = "checkpoints/atlas/atlas_target.json"
RATES = [("reach30", "30-mm reach"), ("dw30", "dwell@30"), ("level", "at target level"),
         ("l4", "L4 in final image")]


def traces(path: str, policy: str) -> np.ndarray:
    """(patients, 81) within-patient median distance trace."""
    by = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["policy"] == policy:
            by[r["patient"]].append(np.asarray(r["metrics"]["ours_pos_error_trace_mm"], float))
    n = min(len(t) for v in by.values() for t in v)
    return np.stack([np.median(np.stack([t[:n] for t in v]), axis=0) for v in by.values()])


def boot(values, rng, n_boot: int = 2000) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/results"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    arms = {code: summarise(load(*RUNS["test"][code])[0]) for code in ("WM", "Atlas")}
    spine = Spine("main")
    axes = load_axes(spine)
    for code, table in arms.items():
        for pid, d in axes[code].items():
            table.setdefault(pid, {}).update(d)
    rand = summarise(load(FLOORS, "random")[0])
    by = defaultdict(list)
    for line in Path(FLOORS_AXES).read_text().splitlines():
        r = json.loads(line)
        if r["policy"] == "random":
            by[r["patient"]].append(float(axis_episode(r["metrics"], spine)["final_same"]))
    for pid, v in by.items():
        rand.setdefault(pid, {})["level"] = float(np.mean(v))

    fig, (a, b, c) = figure(ncols=3, width="double", height=2.15,
                            gridspec_kw={"width_ratios": [1.25, 1.15, 0.8]})

    # (a) distance over the episode
    style = {"Atlas": (C["atlas"], "representative atlas", "-"), "WM": (C["wm"], "world model", "-")}
    for policy, label, colour, ls in (("no_op", "standing still", "#999999", ":"),
                                      ("random", "random actions", "#999999", "--")):
        t = traces(FLOORS, policy)
        a.plot(np.arange(t.shape[1]), np.median(t, 0), ls, color=colour, lw=0.9, label=label)
    for code in ("WM", "Atlas"):
        colour, label, ls = style[code]
        t = traces(*RUNS["test"][code])
        x = np.arange(t.shape[1])
        a.fill_between(x, *np.percentile(t, [25, 75], axis=0), color=colour, alpha=0.15, lw=0)
        a.plot(x, np.median(t, 0), ls, color=colour, label=label)
    a.axhline(30, color=C["dark"], lw=0.5, ls=(0, (1, 2)))
    a.text(1, 28.5, "30 mm", ha="left", va="top", fontsize=TYPE["tiny"], color=C["dark"])
    a.set(xlim=(0, 80), ylim=(0, 100), xlabel="step", ylabel="distance to the L4 goal (mm)")
    handles, labels = a.get_legend_handles_labels()
    order = [3, 2, 1, 0]
    a.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
             fontsize=TYPE["tiny"], ncol=2, columnspacing=1.0)
    a.set_title(r"(a) distance to the goal $\downarrow$, 83 unseen patients", loc="left")

    # (b) rates
    y = np.arange(len(RATES))[::-1]
    for k, (code, dy) in enumerate((("WM", 0.17), ("Atlas", -0.17))):
        for yi, (key, _) in zip(y, RATES):
            m, lo, hi = boot([d.get(key, np.nan) for d in arms[code].values()], rng)
            b.barh(yi + dy, 100 * m, height=0.32, color=style[code][0], alpha=0.9, lw=0)
            b.plot([100 * lo, 100 * hi], [yi + dy] * 2, color=C["dark"], lw=0.7)
            b.text(100 * hi + 1.5, yi + dy, f"{100 * m:.1f}", va="center", fontsize=TYPE["tiny"])
    for yi, (key, _) in zip(y, RATES):
        r = np.nanmean([d.get(key, np.nan) for d in rand.values()])
        b.plot([100 * r] * 2, [yi - 0.4, yi + 0.4], color="#777777", lw=1.0)
    b.set_yticks(y, [lab for _, lab in RATES])
    b.set(xlim=(0, 100), xlabel="% (mean over patients)")
    b.grid(axis="y", visible=False)
    b.grid(axis="x", visible=True)
    b.set_title(r"(b) rates $\uparrow$, 95 % CI", loc="left")
    from matplotlib.lines import Line2D
    b.legend([Line2D([], [], color="#777777", lw=0, marker="|", ms=7, mew=1.0)],
             ["random actions"], loc="lower right", fontsize=TYPE["tiny"], borderaxespad=0.1)
    b.set_ylim(-1.05, 3.55)

    # (c) per-axis error against the target's own spread
    target = json.loads((ROOT / TARGET).read_text())
    spread = np.asarray(target["std_per_axis"]) * np.asarray(target["scale_mm_per_unit"])
    cols = [("ax_x", "lateral", spread[0]), ("ax_y", "cranio-\ncaudal", spread[2])]
    for j, (key, label, sd) in enumerate(cols):
        for code, dx in (("WM", -0.13), ("Atlas", 0.13)):
            m, lo, hi = boot([d.get(key, np.nan) for d in arms[code].values()], rng)
            c.errorbar(j + dx, m, yerr=[[m - lo], [hi - m]], fmt="o", color=style[code][0],
                       ms=4, elinewidth=0.8, capsize=0)
            c.text(j + dx + 0.07, m, f"{m:.0f}", va="center", fontsize=TYPE["tiny"])
        c.plot([j - 0.32, j + 0.32], [sd, sd], color="#777777", lw=1.0, ls="--")
    c.text(0, spread[0] - 1.2, "L4 spread across\npatients (s.d.)", ha="center", va="top",
           fontsize=TYPE["tiny"], color="#555555")
    c.set_xticks([0, 1], [lab for _, lab, _ in cols])
    c.set(xlim=(-0.75, 1.5), ylim=(0, 45), ylabel=r"final $|$error$|$ (mm)")
    c.set_title(r"(c) error left $\downarrow$, by axis", loc="left")

    save(fig, args.out)


if __name__ == "__main__":
    main()
