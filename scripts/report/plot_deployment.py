"""The deployment figure: from the scanner's live image to one robot step.

    python scripts/report/plot_deployment.py --console <atlas run console recording .mp4> \\
        --out docs/assets/deployment

(a) the rig before a run; (b) the live B-mode of the Siemens scanner during the atlas run,
cropped from the operator console's screen recording (only the image), with the window that
the rig cut out of it; (c) that window, resampled by the deployment package's own
`FanRectifier` with the numbers in effect during the run (the .json next to the recording).
Those numbers were wrong (docs/deployment.md, section 6), so the window is written on the
figure in its true size and not as the 75 x 100 mm it was meant to be; (d) the two computers
and what passes between them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_robot" / "rus_wm"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from style.style import C, TYPE, apply_style, save  # noqa: E402

INK, MUTED, LINE = "#222222", "#666666", "#3A3A3A"
W_IN, H_IN = 6.875, 2.45
#: the live-image panel of the console recording (2494 x 1400); the picture stands in its middle
PANEL = (13, 87, 1500, 1002)
#: the picture at the size the inference node received it, in pixels
FRAME = (880, 660)
#: its true scale, from the scanner's own depth ticks: 10 cm from the face arc to the far arc
MM_PER_PX = 100 / 608.8


def frame_at(video: Path, t: float) -> np.ndarray:
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(video))
    meta = next(reader)
    w, h = meta["size"]
    want = int(t * meta["fps"])
    for n, raw in enumerate(reader):
        if n == want:
            return np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    raise SystemExit(f"{video} is shorter than {t} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--console", type=Path, required=True)
    ap.add_argument("--t", type=float, default=50.0, help="time in the recording, s")
    ap.add_argument("--photo", type=Path, default=Path("real_robot/runs/camera/initial_position_setup.jpg"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/deployment"))
    args = ap.parse_args()

    from PIL import Image
    import cv2
    from rus_wm.fan_rectify import FanGeometry, FanRectifier

    rgb = frame_at(args.console, args.t)
    x0, y0, x1, y1 = PANEL
    panel = np.ascontiguousarray(rgb[y0:y1, x0:x1].mean(axis=2).astype(np.uint8))
    wide = (y1 - y0) * FRAME[0] / FRAME[1]
    left = (x1 - x0 - wide) / 2
    frame = cv2.resize(panel[:, round(left):round(left + wide)], FRAME, interpolation=cv2.INTER_AREA)
    fan = json.loads(args.console.with_suffix(".json").read_text())["rectification"]
    g, scale = FanGeometry.from_params(fan), fan["fan_mm_per_px"]
    rect = FanRectifier(g, scale).apply(frame)
    # the window in pixels of the frame, and its true size
    win = (g.apex_x - 37.5 / scale, g.apex_y + g.face_radius_px, 75 / scale, 100 / scale)
    true_mm = (win[2] * MM_PER_PX, win[3] * MM_PER_PX)
    # the middle of the picture for display, as wide as it is high
    cut = (FRAME[0] - FRAME[1]) // 2
    sector = frame[:, cut:cut + FRAME[1]]
    photo = Image.open(ROOT / args.photo)
    pw, ph = photo.size
    photo = photo.crop((int(0.05 * pw), int(0.04 * ph), int(0.80 * pw), int(0.97 * ph)))
    photo.thumbnail((900, 900))

    apply_style()
    fig = plt.figure(figsize=(W_IN, H_IN))

    def axes_in(x, y, w, h):
        a = fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.5)
            sp.set_color("#555555")
        return a

    ink = fig.add_axes([0, 0, 1, 1])
    ink.set_xlim(0, W_IN)
    ink.set_ylim(0, H_IN)
    ink.set_axis_off()
    TY = 2.32

    def title(x, s):
        ink.text(x, TY, s, fontsize=TYPE["body"], va="baseline", color=INK)

    def note(x, y, s, ha="center"):
        ink.text(x, y, s, fontsize=TYPE["tiny"], ha=ha, va="top", color=MUTED, linespacing=1.3)

    def arrow(p0, p1, label=None, dy=0.06):
        ink.annotate("", xy=p1, xytext=p0, arrowprops={"arrowstyle": "-|>", "lw": 0.75, "color": LINE,
                                                     "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
        if label:
            ink.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, label, fontsize=TYPE["tiny"],
                     ha="center", va="bottom", color=MUTED, linespacing=1.25)

    def box(x, y, w, h, head, body, edge):
        ink.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                     fc="#F4F6F9", ec=edge, lw=0.7))
        ink.text(x + 0.08, y + h - 0.07, head, fontsize=TYPE["small"], va="top", color=INK)
        ink.text(x + 0.08, y + h - 0.25, body, fontsize=TYPE["tiny"], va="top", color=MUTED, linespacing=1.35)

    # (a) the rig
    title(0.04, "(a) Rig")
    a = axes_in(0.06, 0.30, 1.30, 1.92)
    a.imshow(np.asarray(photo), aspect="auto")
    note(0.71, 0.24, "FR3, convex probe,\nlumbar phantom")

    # (b) live B-mode
    title(1.55, "(b) Live B-mode")
    sh, sw = sector.shape
    bw = 1.30
    bh = bw * sh / sw
    b = axes_in(1.57, 1.30 - bh / 2 + 0.10, bw, bh)
    b.imshow(sector, cmap="gray", vmin=0, vmax=255, aspect="auto")
    b.add_patch(Rectangle((win[0] - cut, win[1]), win[2], win[3], fill=False, ec="white", lw=0.7))
    note(1.57 + bw / 2, 1.30 - bh / 2 + 0.04, "Siemens ACUSON Juniper,\nconvex sector, real time")

    # (c) rectified window
    title(3.14, "(c) Model input")
    cw = 0.78
    chh = cw * 200 / 150
    c = axes_in(3.30, 1.30 - chh / 2 + 0.10, cw, chh)
    c.imshow(rect, cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="nearest")
    note(3.30 + cw / 2, 1.30 - chh / 2 + 0.04,
         rf"{true_mm[0]:.0f} $\times$ {true_mm[1]:.0f} mm, as on the rig" "\n"
         r"(meant: 75 $\times$ 100 mm)")
    arrow((2.90, 1.40), (3.27, 1.40), "fan fit,\nremap")

    # (d) the two computers: commands go down the left, the robot's pose comes back up the right
    title(4.40, "(d) Two computers, one step at a time")
    bx, bw2 = 4.46, 1.98
    box(bx, 1.60, bw2, 0.54, r"WS2 $\cdot$ inference (Jetson)",
        "V-JEPA 2 encoder, then the representative\natlas or the world model; CEM: action $a$", C["atlas"])
    box(bx, 0.86, bw2, 0.40, "jog guards",
        r"fresh pose $\cdot$ step $\leq$ 4.5 mm $\cdot$ workspace", "#9A9A9A")
    box(bx, 0.10, bw2, 0.46, r"WS1 $\cdot$ robot PC",
        r"ros2$\_$control at 1 kHz $\cdot$ FCI $\cdot$ FR3", "#9A9A9A")
    arrow((4.12, 1.82), (bx, 1.82))
    arrow((bx + 0.45, 1.60), (bx + 0.45, 1.26))
    arrow((bx + 0.45, 0.86), (bx + 0.45, 0.56))
    ink.text(bx + 0.55, 0.71, r"target pose $\cdot$ Zenoh", fontsize=TYPE["tiny"], va="center", color=MUTED)
    rx = bx + bw2 + 0.13
    ink.plot([bx + bw2, rx], [0.33, 0.33], lw=0.75, color=LINE, solid_capstyle="butt")
    ink.plot([rx, rx], [0.33, 1.74], lw=0.75, color=LINE)
    arrow((rx, 1.74), (bx + bw2, 1.74))
    ink.text(rx + 0.05, 1.02, "pose", fontsize=TYPE["tiny"], va="center", ha="left", color=MUTED,
             rotation=90, rotation_mode="anchor")
    save(fig, args.out)


if __name__ == "__main__":
    main()
