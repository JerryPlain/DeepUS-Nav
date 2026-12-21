#!/usr/bin/env python
"""The real-robot system: the two workstations, the Zenoh link between them, and how a move and
the arm's pose travel.

    python scripts/report/plot_system.py --out docs/assets/system

Drawn from ``real_robot/rus_wm`` (the nodes, the topics and their rates) and ``docs/deployment.md``
(the machines, domains and the bridge). The loop runs down the Jetson from the scanner's image to
one guarded step, across the link to the robot PC's velocity controller and the arm, and back to
the scanner through the phantom; the arm's pose returns across the same link. Style:
``style/readme.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style.readme import arrow, box, canvas, note, panel, save

BLUE, GREEN = "#2f5fa8", "#3d7f3d"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/system"))
    args = ap.parse_args()

    from matplotlib.patches import FancyBboxPatch

    fig, ax = canvas(4.3)
    top = 100 * 4.3 / 8.4 - 0.5
    ph = 30.5
    py = top - ph
    panel(ax, 0, py, 41, ph, "WS2 · Jetson", "blue", "ROS 2 domain 15")
    panel(ax, 59, py, 41, ph, "WS1 · robot PC", "green", "franka_ros2 · domain 10")
    ax.add_patch(FancyBboxPatch((43.2, py), 13.6, ph, boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor="white", edgecolor="#bdbdbd", lw=1.1, ls=(0, (3, 2))))
    ax.text(50, py + ph - 1.6, "Zenoh", ha="center", va="top", fontsize=10.5, fontweight="bold",
            color="#2b2b2b")
    ax.text(50, py + ph - 5.3, "one TCP link,\nonly the topics\nthat cross", ha="center",
            va="top", fontsize=8.6, color="#6f6a64", linespacing=1.25)

    bw, bh = 35, 6.4
    bx2, bx1 = 3.0, 62.0
    ys = [py + ph - 13.6, py + ph - 21.4, py + ph - 29.2]
    box(ax, bx2, ys[0], bw, bh, "Scanner capture", "the live B-mode, 15 Hz", "grey")
    box(ax, bx2, ys[1], bw, bh, "Inference", "encode · atlas · plan, once a second", "blue")
    box(ax, bx2, ys[2], bw, bh, "Jog adapter", "turns a move into one guarded step", "yellow")
    box(ax, bx1, ys[1], bw, bh, "Pose publisher", "the arm's pose, 100 Hz", "grey")
    box(ax, bx1, ys[2], bw, bh, "Velocity controller", "tracks the target at 1 kHz", "green")
    arrow(ax, (bx2 + bw / 2, ys[0]), (bx2 + bw / 2, ys[1] + bh))
    arrow(ax, (bx2 + bw / 2, ys[1]), (bx2 + bw / 2, ys[2] + bh))
    arrow(ax, (bx2 + bw, ys[2] + bh / 2), (bx1, ys[2] + bh / 2), colour=BLUE)
    note(ax, 50, ys[2] + bh / 2 + 0.9, "target pose", colour=BLUE)
    arrow(ax, (bx1, ys[1] + bh / 2), (bx2 + bw, ys[1] + bh / 2), colour=GREEN)
    note(ax, 50, ys[1] + bh / 2 + 0.9, "arm pose", colour=GREEN)

    sy, sh = 0.4, 7.0
    box(ax, bx2, sy, bw, sh, "Siemens scanner", "convex probe on the phantom", "white")
    box(ax, bx1, sy, bw, sh, "Franka FR3 + probe", "driven through FCI", "white")
    arrow(ax, (bx1 + bw / 2 - 5, ys[2]), (bx1 + bw / 2 - 5, sy + sh))
    note(ax, bx1 + bw / 2 - 4, (ys[2] + sy + sh) / 2 - 1.0, "joint velocities", ha="left")
    arrow(ax, (bx1 + bw, sy + sh / 2), (bx1 + bw, ys[1] + bh / 2), conn="bar,fraction=0.045")
    note(ax, bx1 + bw - 0.6, (ys[2] + sy + sh) / 2 - 1.0, "state", ha="right")
    arrow(ax, (bx1, sy + sh / 2), (bx2 + bw, sy + sh / 2))
    note(ax, 50, sy + sh / 2 + 0.9, "the probe images the new plane")
    arrow(ax, (bx2, sy + sh / 2), (bx2, ys[0] + bh / 2), conn="bar,fraction=-0.045")
    save(fig, args.out, pad=0.12)
    print(f"wrote {args.out}.png/.pdf")


if __name__ == "__main__":
    main()
