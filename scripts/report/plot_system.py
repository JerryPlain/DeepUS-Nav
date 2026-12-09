#!/usr/bin/env python
"""The real-robot system: the two workstations, the Zenoh link between them, and the topics of
one control step.

    python scripts/report/plot_system.py --out docs/assets/system

Drawn from ``real_robot/rus_wm`` (the nodes, the topics and their rates) and ``docs/deployment.md``
(the machines, domains and the bridge). The loop runs up the inference PC, across the link, down
the robot PC to the arm, and back to the scanner through the patient. Blue: from an image to a
robot step; grey: the arm's pose coming back.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from style.style import C, apply_style, save  # noqa: E402

W_IN, H_IN = 6.875, 3.80
INK, MUTED, EDGE, GROUP = "#222222", "#6A6A6A", "#3A3A3A", "#A0A0A0"
CMD, STATE = C["atlas"], "#8E8E8E"
TT = {"family": "cmtt10"}                       # node and topic names: LaTeX typewriter (has "_")
BF = {"family": "cmb10"}                        # titles: LaTeX bold
NH = 0.40                                       # node height


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/system"))
    args = ap.parse_args()

    apply_style()
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.set_axis_off()

    def group(x0, y0, x1, y1, title, sub, dashed=False):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="none" if dashed else "#FAFAFA", ec=GROUP, lw=0.6,
                                    ls=(0, (3, 2)) if dashed else "-"))
        if title:
            ax.text(x0 + 0.12, y1 - 0.1, title, fontsize=7.4, color=INK, va="top", **BF)
            ax.text(x0 + 0.12, y1 - 0.28, sub, fontsize=5.6, color=MUTED, va="top", **TT)

    def node(x, y, w, name, what, accent=False, mono=True):
        ax.add_patch(FancyBboxPatch((x, y), w, NH, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="white", ec=CMD if accent else EDGE, lw=1.0 if accent else 0.6))
        ax.text(x + w / 2, y + NH * 0.66, name, fontsize=6.4, color=INK, ha="center", va="center",
                **(TT if mono else {}))
        ax.text(x + w / 2, y + NH * 0.28, what, fontsize=5.5, color=MUTED, ha="center", va="center")
        return {"l": x, "r": x + w, "b": y, "t": y + NH, "cx": x + w / 2, "cy": y + NH / 2}

    def line(pts, colour, lw=0.9, head=True):
        for a, b in zip(pts[:-2 if head else -1], pts[1:-1 if head else None]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=lw, solid_capstyle="butt")
        if head:
            ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>,head_length=3.2,head_width=1.8",
                                         color=colour, lw=lw, shrinkA=0, shrinkB=0.4))

    def topic(x, y, name, rate="", ha="left", va="center"):
        t = ax.text(x, y, name, fontsize=5.4, color=INK, ha=ha, va=va, **TT)
        if rate:
            fig.canvas.draw()
            bb = t.get_window_extent().transformed(ax.transData.inverted())
            ax.text(bb.x1 + 0.06 if ha == "left" else x, y, rate, fontsize=5.3, color=MUTED, ha="left", va=va)

    # ---- the two computers and the link between them
    group(0.10, 0.86, 2.98, 3.74, r"WS2 $\cdot$ inference PC (Jetson)", "ROS 2 Jazzy, ROS_DOMAIN_ID=15")
    group(4.02, 0.86, 6.78, 3.74, r"WS1 $\cdot$ robot PC", "franka_ros2 in Docker, ROS_DOMAIN_ID=10")
    LX = (3.08, 3.92)                                   # the link
    group(LX[0], 0.86, LX[1], 3.74, "", "", dashed=True)
    mid = sum(LX) / 2
    ax.text(mid, 3.62, "Zenoh", fontsize=7.4, color=INK, ha="center", va="top", **BF)
    for i, t in enumerate(("one TCP link;", "WS1 listens", "on port 7447,", "WS2 connects")):
        ax.text(mid, 1.42 - 0.13 * i, t, fontsize=5.4, color=MUTED, ha="center", va="center")

    # ---- WS2, bottom to top: image -> plan -> step -> guards
    x, w = 0.24, 1.58
    grab = node(x, 1.02, w, "us_screen_pub", "grabs the scanner's display")
    infer = node(x, 1.62, w, "deepusnav_inference", "rectify, encode, atlas + CEM", accent=True)
    step = node(x, 2.22, w, "auto_jog", "an action to one step, at most 4.5 mm")
    guard = node(x, 2.82, w, "jog_adapter", "guards; pose + step as the target")
    thr = node(1.98, 1.62, 0.86, "pose_throttle", "to 10 Hz")
    ax_ = x + 0.30
    for a, b, name, rate in ((grab, infer, "/frame_grabber/us_img", "15 Hz"),
                             (infer, step, "/deepusnav/atlas/localisation", "1 Hz"),
                             (step, guard, "/deepusnav/operator/jog_command", "")):
        line([(ax_, a["t"]), (ax_, b["b"])], CMD)
        topic(ax_ + 0.08, (a["t"] + b["b"]) / 2, name, rate)

    # ---- WS1
    ctrl = node(4.30, 2.82, 2.22, "topic_joint_velocity_controller", "tracks the target at 1 kHz")
    state = node(4.30, 1.62, 1.30, "fr3_state", "publishes the arm's pose")

    # ---- the patient side: the scanner and the arm
    scan = node(x, 0.16, w, "Siemens ACUSON Juniper", "live B-mode, convex probe", mono=False)
    arm = node(4.30, 0.16, 2.22, "Franka FR3 + probe", "Franka controller over FCI", mono=False)

    # the command path (blue)
    line([(ax_, scan["t"]), (ax_, grab["b"])], CMD)
    ax.text(ax_ + 0.08, (scan["t"] + grab["b"]) / 2, "USB grabber", fontsize=5.3, color=MUTED, va="center")
    ty = guard["t"] - 0.11
    line([(guard["r"], ty), (ctrl["l"], ty)], CMD)
    topic((guard["r"] + ctrl["l"]) / 2, ty + 0.05, "/topic_joint_velocity_controller/target_pose",
          ha="center", va="bottom")
    cx = ctrl["r"] - 0.22
    line([(cx, ctrl["b"]), (cx, arm["t"])], CMD)
    ax.text(cx - 0.06, 1.25, "joint velocities, 1 kHz", fontsize=5.3, color=MUTED, ha="right", va="center")
    line([(arm["l"], arm["cy"]), (scan["r"], arm["cy"])], CMD)
    ax.text((scan["r"] + arm["l"]) / 2, arm["cy"] + 0.05, "the arm moves the probe on the patient;",
            fontsize=5.4, color=MUTED, ha="center", va="bottom")
    ax.text((scan["r"] + arm["l"]) / 2, arm["cy"] - 0.05, "the scanner images the new plane",
            fontsize=5.4, color=MUTED, ha="center", va="top")

    # the state path (grey)
    sx = state["l"] + 0.35
    line([(sx, arm["t"]), (sx, state["b"])], STATE, lw=0.7)
    ax.text(sx + 0.06, 1.25, "state", fontsize=5.3, color=MUTED, va="center")
    py = state["cy"]
    line([(state["l"], py), (thr["r"], py)], STATE, lw=0.7)
    topic(mid, py + 0.06, "/fr3/current_pose", ha="center", va="bottom")
    ax.text(mid, py - 0.06, "100 Hz", fontsize=5.3, color=MUTED, ha="center", va="top")
    line([(thr["l"], thr["cy"]), (infer["r"], thr["cy"])], STATE, lw=0.7)
    bx = thr["r"] + 0.07
    gy = guard["b"] + 0.11
    line([(bx, py), (bx, gy), (guard["r"], gy)], STATE, lw=0.7)
    ax.plot([bx], [py], "o", ms=1.8, color=STATE)

    save(fig, args.out)
    print(f"wrote {args.out}.pdf and .png")


if __name__ == "__main__":
    main()
