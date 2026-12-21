"""The real-robot figure of the README: the two closed-loop runs on the lumbar phantom.

    python scripts/report/plot_real_robot.py --out docs/assets/real_robot

Left, the rig before a run: FR3, convex probe, lumbar phantom in a water tank. Right, the
distance to the hand-marked L4 target along the spine, per control tick, for both runs, with
where each started, its closest approach and where it ended written on the plot.

Both runs are read from their own logs (`real_robot/runs/*/*.csv` and `.json`) and scored
by the deployment package's `run_metrics`, the same code that wrote `results.md` on the
rig. One run per controller: a demonstration, not a statistic. Style: `style/readme.py`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_robot" / "rus_wm"))

from rus_wm.run_metrics import _column, in_plane_axes, load_run, position_errors

from style.readme import C, W, apply, save

RUNS = {
    "atlas": ("real_robot/runs/atlas/20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.csv",
              C["atlas"], "atlas"),
    "wm": (("real_robot/runs/world_model/"
            "20260921_1856__vjepa__wm-greedy-atlas_appearance__step4.5mm_int1.0s__run01.csv"),
           C["wm"], "world model"),
}
PHOTO = "real_robot/runs/camera/initial_position_setup.jpg"


def errors(csv: Path) -> dict[str, np.ndarray]:
    rows, meta = load_run(csv)
    x, y, z = (_column(rows, f"robot_{a}_mm") for a in "xyz")
    keep = np.isfinite(x) & np.isfinite(y)
    poses = np.stack([x[keep], y[keep], z[keep]], 1)
    err = position_errors(poses, np.asarray(meta["target_pose"]["xyz_mm"], float),
                          in_plane_axes(meta.get("surface_calibration")))
    err["t"] = _column(rows, "t")[keep]
    return err


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/real_robot"))
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image

    apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.5),
                               gridspec_kw={"width_ratios": [0.78, 1.4], "wspace": 0.32})
    b.set(xlabel="time (s)", ylabel="distance to L4 along the spine (mm)")
    fig.canvas.draw()
    box = a.get_window_extent()
    ratio = box.width / box.height
    img = Image.open(ROOT / PHOTO).convert("RGB")     # cropped to the panel, robot and tank kept
    w, h = img.size
    cw = min(w, int(h * ratio))
    ch = int(cw / ratio)
    x0, y0 = int((w - cw) * 0.62), int((h - ch) * 0.5)
    shown = a.imshow(np.asarray(img.crop((x0, y0, x0 + cw, y0 + ch))), aspect="auto")
    clip = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.05",
                          transform=a.transAxes, facecolor="none", edgecolor="none")
    a.add_patch(clip)
    shown.set_clip_path(clip)
    a.set_axis_off()

    for key, (csv, colour, label) in RUNS.items():
        e = errors(ROOT / csv)
        along = np.abs(e["cranio_mm"])
        i = int(np.argmin(along))
        b.plot(e["t"], along, color=colour, lw=2.4)
        b.plot(e["t"][-1], along[-1], "o", color=colour, ms=5.5, mec="white", mew=1.2, zorder=4)
        text = f"{label}: from {along[0]:.0f} mm, ends {along[-1]:.1f} mm away"
        if key == "atlas":
            b.plot(e["t"][i], along[i], "o", color=colour, ms=6.5, mec="white", mew=1.4, zorder=4)
            b.annotate(f"closest {along[i]:.1f} mm", (e["t"][i], along[i]), xytext=(30, 12),
                       ha="right", va="center", fontsize=9.5, color=colour,
                       arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.8, "shrinkA": 2,
                                   "shrinkB": 5})
            b.text(104, 40, text, ha="right", va="bottom", fontsize=9.5, color=colour)
        else:
            b.text(2, 194, text, ha="left", va="top", fontsize=9.5, color=colour)
        print(f"{key}: start {along[0]:.1f}, closest {along[i]:.1f}, end {along[-1]:.1f} mm")
    b.axhline(30, color=C["muted"], lw=0.9, ls=(0, (1, 2.5)))
    b.text(1, 31.5, "30 mm", ha="left", va="bottom", fontsize=9, color=C["muted"])
    b.set(xlim=(0, 105), ylim=(0, 200))
    b.set_yticks([0, 50, 100, 150, 200])
    save(fig, args.out)


if __name__ == "__main__":
    main()
