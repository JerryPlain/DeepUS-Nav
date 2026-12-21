"""The representative atlas: how it is built, and what it does at every step.

    python scripts/report/plot_atlas.py --out docs/assets/atlas

Top, built once from training patients: training frames, each with the canonical position of
the probe that took it, go through the frozen V-JEPA 2 encoder and the metric head into the
90,800-row bank. Bottom, the loop the controller runs at every step on an unseen patient:
encode the current frame, retrieve its 32 nearest atlas rows as weighted position hypotheses,
move every hypothesis by each candidate action's displacement, and take the action with the
least expected distance to the population L4 target. Drawn after the paper's overview figure;
style: ``style/readme.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style.readme import arrow, box, canvas, note, panel, save

PURPLE = "#6b3fa0"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/atlas"))
    args = ap.parse_args()

    from matplotlib.lines import Line2D

    fig, ax = canvas(3.5)
    height = 100 * 3.5 / 8.4
    ph1 = 14.6
    py1 = height - ph1 - 0.3
    panel(ax, 0, py1, 100, ph1, "Built once, from 227 training patients", "purple",
          "the same frozen encoder as the world model")
    bw, bh, by = 18.5, 7.0, py1 + 2.0
    xs = [2.0, 26.0, 50.0, 76.0]
    box(ax, xs[0], by, bw, bh, "Training images", "with probe positions", "grey")
    box(ax, xs[1], by, bw, bh, "Visual encoder", "frozen V-JEPA 2", "blue")
    box(ax, xs[2], by, bw, bh, "Metric head", "embedding distance = mm", "yellow")
    box(ax, xs[3], by, 22.0, bh, "Atlas bank", "90,800 × (embedding, position)", "grey")
    for a, b in ((0, 1), (1, 2), (2, 3)):
        arrow(ax, (xs[a] + bw, by + bh / 2), (xs[b], by + bh / 2))

    panel(ax, 0, 0, 100, py1 - 1.6, "At every step, on a patient it has never seen", "orange")
    cw, ch, cy = 17.0, 7.6, 6.6
    cx = [2.0, 21.8, 41.6, 61.4, 81.2]
    steps = [("Current image", "one B-mode frame", "grey"),
             ("Encode", "same encoder + head", "blue"),
             ("k-NN retrieval", "32 nearest atlas rows\n→ 32 weighted guesses", "green"),
             ("Move the guesses", "by each candidate\nmove of the robot", "green"),
             ("Pick a move", "least expected\ndistance to L4", "blue")]
    for i, (title, sub, kind) in enumerate(steps):
        box(ax, cx[i], cy, cw, ch, title, sub, kind, size=9.6)
        if i:
            arrow(ax, (cx[i - 1] + cw, cy + ch / 2), (cx[i], cy + ch / 2))
    # the bank feeds the retrieval: down out of the bank, across above the boxes, into k-NN
    yr = cy + ch + 3.2
    bank_x, knn_x = xs[3] + 11.0, cx[2] + cw / 2
    ax.add_line(Line2D([bank_x, bank_x, knn_x], [by, yr, yr], color=PURPLE, lw=1.4,
                       solid_joinstyle="round", solid_capstyle="round"))
    arrow(ax, (knn_x, yr), (knn_x, cy + ch), colour=PURPLE)
    note(ax, (bank_x + knn_x) / 2, yr + 0.6, "look up", colour=PURPLE)
    arrow(ax, (cx[4] + cw / 2, cy), (cx[0] + cw / 2, cy), conn="bar,fraction=-0.04",
          ls=(0, (3, 2)), colour="#9a9a9a", lw=1.2)
    note(ax, 50, 0.7, "the probe moves, a new image arrives, and the loop runs again")
    save(fig, args.out, pad=0.12)
    print(f"wrote {args.out}.png/.pdf")


if __name__ == "__main__":
    main()
