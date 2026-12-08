"""The overview figure of the README: two representations behind one controller.

    python scripts/report/plot_overview.py --frame results/episodes/retrieval_single_cem__s0940__ep1.npz \\
        --out docs/assets/overview

(a) what the controller is given: a simulated B-mode frame of a test patient and its own
    motion;
(b) the two representations, on the same frozen encoder and the same planner;
(c) the representative atlas itself: where its 90,800 retrieval frames lie in the canonical
    spine frame around the population L4 target (from `checkpoints/atlas/metric_index.pt`).

The layout is set in inches on one canvas, so no label can run into a box or a panel.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from style.style import TYPE, C, apply_style, save

INK, MUTED, LINE = "#222222", "#666666", "#3A3A3A"
FILL = {"wm": "#FBE9EC", "atlas": "#E8EFF7", "shared": "#F2F2F2"}
EDGE = {"wm": C["wm"], "atlas": C["atlas"], "shared": "#9A9A9A"}
W_IN, H_IN = 6.875, 2.3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=Path, required=True, help="a recorded episode (record_episode.py)")
    ap.add_argument("--step", type=int, default=None, help="which recorded frame; default: the closest")
    ap.add_argument("--index", type=Path, default=Path("checkpoints/atlas/metric_index.pt"))
    ap.add_argument("--target", type=Path, default=Path("checkpoints/atlas/atlas_target.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/overview"))
    args = ap.parse_args()

    ep = np.load(args.frame)
    k = int(np.argmin(ep["err"])) if args.step is None else args.step
    frame = np.asarray(ep["frame"][k], float)
    frame = np.clip(frame / max(np.percentile(frame, 99.5), 1.0), 0, 1) ** 0.8

    import torch
    blob = torch.load(args.index, map_location="cpu", weights_only=False)
    u = np.asarray(blob["bank_u"], float)
    target = json.loads(args.target.read_text())
    mu, s = np.asarray(target["mu"]), np.asarray(target["scale_mm_per_unit"])

    apply_style()
    fig = plt.figure(figsize=(W_IN, H_IN))

    def axes_in(x, y, w, h):
        return fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])

    # one canvas in inches for the schematic, the arrows and every label
    ink = axes_in(0, 0, W_IN, H_IN)
    ink.set_xlim(0, W_IN)
    ink.set_ylim(0, H_IN)
    ink.set_axis_off()
    TITLE_Y = 2.17

    def title(x, text):
        ink.text(x, TITLE_Y, text, fontsize=TYPE["body"], ha="left", va="baseline", color=INK)

    def box(x, y, w, h, lines, kind):
        ink.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                     fc=FILL[kind], ec=EDGE[kind], lw=0.7))
        ink.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center",
                 fontsize=TYPE["small"], color=INK, linespacing=1.35)

    def path(points, colour=LINE):
        """A polyline ending in a small filled arrowhead (horizontal last segment)."""
        pts = np.asarray(points, float)
        d = float(np.sign(pts[-1, 0] - pts[-2, 0])) or 1.0
        xs = pts[:, 0].copy()
        xs[-1] -= 0.05 * d
        ink.plot(xs, pts[:, 1], color=colour, lw=0.75, solid_capstyle="butt", solid_joinstyle="miter")
        x, y = pts[-1]
        ink.add_patch(Polygon([[x, y], [x - 0.065 * d, y + 0.03], [x - 0.065 * d, y - 0.03]],
                              closed=True, fc=colour, ec="none"))

    # (a) the input
    title(0.04, "(a) Input")
    img = axes_in(0.06, 0.62, 0.66, 0.88)
    img.imshow(frame, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="lanczos")
    img.set_xticks([])
    img.set_yticks([])
    for sp in img.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color("#555555")
    ink.text(0.39, 0.50, r"B-mode $I_t$", ha="center", va="top", fontsize=TYPE["small"], color=INK)
    ink.text(0.39, 0.33, r"+ odometry $\Delta x$", ha="center", va="top", fontsize=TYPE["small"],
             color=MUTED)

    # (b) the schematic
    title(0.92, "(b) Two representations, one encoder, one planner")
    yc, yw, ya, h = 1.04, 1.40, 0.36, 0.52
    ex, ew = 0.92, 0.66
    box(ex, yc - 0.36, ew, 0.72, ["Frozen", "V-JEPA 2", "encoder"], "shared")
    x1, w1, x2, w2 = 1.84, 1.16, 3.17, 1.24
    box(x1, yw, w1, h, ["Predictor", r"$\hat z_{t+1} = f_\theta(z_t, a)$"], "wm")
    box(x2, yw, w2, h, ["Appearance cost", r"$\|\hat z_{t+1} - z_\mathrm{L4}\|$"], "wm")
    box(x1, ya, w1, h, ["Metric head", r"retrieve $k{=}32$ of 90,800"], "atlas")
    box(x2, ya, w2, h, ["Anatomical cost", r"$\mathbb{E}_w \|u_j + A\,\Delta x(a) - \mu\|_s$"], "atlas")
    cx, cw = 4.62, 0.86
    box(cx, yc - 0.36, cw, 0.72, ["CEM planner", r"$a = (\Delta x, \Delta z, \Delta\alpha)$"], "shared")
    ink.text(x1, yw + h + 0.07, "World model: predict the next view", fontsize=TYPE["small"],
             color=C["wm"], va="bottom")
    ink.text(x1, ya - 0.07, "Representative atlas: place the view in anatomy", fontsize=TYPE["small"],
             color=C["atlas"], va="top")
    path([(0.72, yc), (ex, yc)])                                               # image -> encoder
    jx = ex + ew + 0.13
    path([(ex + ew, yc + 0.12), (jx, yc + 0.12), (jx, yw + h / 2), (x1, yw + h / 2)])
    path([(ex + ew, yc - 0.12), (jx, yc - 0.12), (jx, ya + h / 2), (x1, ya + h / 2)])
    path([(x1 + w1, yw + h / 2), (x2, yw + h / 2)], C["wm"])
    path([(x1 + w1, ya + h / 2), (x2, ya + h / 2)], C["atlas"])
    kx = x2 + w2 + 0.11
    path([(x2 + w2, yw + h / 2), (kx, yw + h / 2), (kx, yc + 0.14), (cx, yc + 0.14)], C["wm"])
    path([(x2 + w2, ya + h / 2), (kx, ya + h / 2), (kx, yc - 0.14), (cx, yc - 0.14)], C["atlas"])

    # (c) the atlas
    title(5.62, "(c) Representative atlas")
    ax = axes_in(5.96, 0.42, 0.80, 1.52)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(u), 7000, replace=False)
    lat, cc = (u[pick, 0] - mu[0]) * s[0], (u[pick, 2] - mu[2]) * s[2]
    ax.scatter(lat, cc, s=0.5, color=C["atlas"], alpha=0.35, lw=0, rasterized=True)
    for lv, uz in (("L1", 0.9), ("L5", 0.1)):                 # the frame's two landmarks
        y = (uz - mu[2]) * s[2]
        ax.axhline(y, color="#888888", lw=0.5, ls=(0, (2, 2)))
        ax.text(1.03, y, lv, transform=ax.get_yaxis_transform(), fontsize=TYPE["tiny"], va="center",
                color=MUTED)
    ax.plot(0, 0, marker="*", ms=8, color="#E0B048", mec=INK, mew=0.4, zorder=5, ls="none")
    ax.set(xlim=(-105, 105), ylim=(-95, 120), xticks=[-100, 0, 100], yticks=[-50, 0, 50, 100])
    ax.set_xlabel("lateral (mm)", fontsize=TYPE["small"])
    ax.set_ylabel("cranio-caudal (mm)", fontsize=TYPE["small"])
    ax.tick_params(labelsize=TYPE["tiny"])
    ax.grid(False)
    ink.text(5.96 + 0.40, 0.04, r"$\star$ population L4 target $\mu$", ha="center", va="bottom",
             fontsize=TYPE["tiny"], color=INK)
    save(fig, args.out)


if __name__ == "__main__":
    main()
