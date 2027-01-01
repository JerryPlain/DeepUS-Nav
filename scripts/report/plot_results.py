"""Distance to L4 over the steps: world model against atlas on the 83 test patients.

    python scripts/report/plot_results.py --out results/figures/distance_over_steps

The distance to the L4 goal over the 80 steps: for each controller, the median over patients
of each patient's median trace, with the interquartile range across patients as a band;
oracle geometry, random actions and standing still as medians for reference. The world
model's closest approach and both controllers' last values are written on the plot.

Every trace is read from the per-episode ledgers of the main table (`comparison_table.py`),
so the figure and the README agree. Part (b) of the results figure in the README shows the
same curves. Style: `style/readme.py`.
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

from comparison_table import RUNS

from style.readme import C, W, apply, save

FLOORS = "results/test/ledgers/test_final_floors__test.episodes.jsonl"
REFERENCES = (("oracle_geometry", C["ink"], (0, (1, 1.6)), "oracle geometry"),
              ("random", C["grey"], (0, (5, 3)), "random moves"),
              ("no_op", C["grey"], (0, (1, 2.2)), "standing still"))


def traces(path: str, policy: str) -> np.ndarray:
    """(patients, 81) within-patient median distance trace."""
    by = defaultdict(list)
    for line in (ROOT / path).read_text().splitlines():
        r = json.loads(line)
        if r["policy"] == policy:
            by[r["patient"]].append(np.asarray(r["metrics"]["ours_pos_error_trace_mm"], float))
    n = min(len(t) for v in by.values() for t in v)
    return np.stack([np.median(np.stack([t[:n] for t in v]), axis=0) for v in by.values()])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/figures/distance_over_steps"))
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply()
    fig, ax = plt.subplots(figsize=(W, 3.9))
    for policy, colour, ls, _ in REFERENCES:
        t = traces(FLOORS, policy)
        ax.plot(np.arange(t.shape[1]), np.median(t, 0), color=colour, lw=1.2, ls=ls, zorder=2)
    medians = {}
    for code in ("Atlas", "WM"):
        colour = C["atlas"] if code == "Atlas" else C["wm"]
        t = traces(*RUNS["test"][code])
        x = np.arange(t.shape[1])
        lo, hi = np.percentile(t, [25, 75], axis=0)
        ax.fill_between(x, lo, hi, color=colour, alpha=0.13, lw=0, zorder=1)
        medians[code] = (np.median(t, 0), colour)
    for med, colour in medians.values():
        ax.plot(np.arange(len(med)), med, color=colour, lw=2.4, zorder=4)

    ax.axhline(30, color="#bdb4aa", lw=1.0, zorder=0)
    ax.text(79, 28.5, "30 mm", ha="right", va="top", fontsize=9, color=C["muted"])
    wm, wm_colour = medians["WM"]
    k = int(np.argmin(wm))
    ax.plot([k], [wm[k]], "o", ms=5.5, mfc="white", mec=wm_colour, mew=1.6, zorder=5)
    ax.plot([k, k], [wm[k] + 2.2, wm[k] + 7], color=wm_colour, lw=1.0, zorder=5)
    ax.text(k, wm[k] + 8, f"{wm[k]:.1f} mm, step {k}", ha="center", va="bottom", fontsize=9.5,
            color=wm_colour)
    for med, colour in medians.values():
        ax.text(81, med[-1], f"{med[-1]:.1f}", ha="left", va="center", fontsize=10, color=colour,
                clip_on=False)

    ax.grid(False)
    ax.set(xlim=(0, 80), ylim=(0, 80), xlabel="step", ylabel="distance to L4 (mm)")
    ax.set_yticks([0, 20, 40, 60, 80])
    handles = [Line2D([], [], color=C["atlas"], lw=2.4, label="representative atlas"),
               Line2D([], [], color=C["wm"], lw=2.4, label="world model")]
    handles += [Line2D([], [], color=colour, lw=1.2, ls=ls, label=label)
                for _, colour, ls, label in REFERENCES]
    ax.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.02),
              handlelength=2.0, columnspacing=1.2, fontsize=9.2)
    save(fig, args.out)
    print(f"wrote {args.out}.png/.pdf; world model closest {wm[k]:.1f} mm at step {k}, "
          + ", ".join(f"{c} ends {m[-1]:.1f} mm" for c, (m, _) in medians.items()))


if __name__ == "__main__":
    main()
