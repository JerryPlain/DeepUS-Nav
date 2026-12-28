"""The real-robot figure of the README: the two closed-loop runs on the lumbar phantom.

    python scripts/report/plot_real_robot.py --out docs/assets/real_robot

Left, the rig before a run: FR3, convex probe, lumbar phantom in a water tank. Right, the
place of the probe along the spine, per control tick, for both runs, in millimetres from the
hand-marked L4: positive on the side where both runs started, negative beyond L4. The sign is
drawn because the atlas run passes L4; its closest approach alone would read as an arrival.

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
    b.set(xlabel="time (s)", ylabel="place along the spine (mm from L4)")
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
        along = e["cranio_mm"]
        b.plot(e["t"], along, color=colour, lw=2.4, zorder=3)
        b.plot(e["t"][-1], along[-1], "o", color=colour, ms=5.5, mec="white", mew=1.2, zorder=4)
        if key == "atlas":
            b.text(104, -35, f"{label}: passes L4, ends {-along[-1]:.1f} mm beyond", ha="right",
                   va="top", fontsize=9.5, color=colour)
        else:
            b.text(2, 217, f"{label}: from {along[0]:.0f} mm, ends {along[-1]:.1f} mm away",
                   ha="left", va="top", fontsize=9.5, color=colour)
        print(f"{key}: start {along[0]:.1f}, closest {np.abs(along).min():.1f}, "
              f"end {along[-1]:.1f} mm")
    b.axhline(0, color=C["gold"], lw=1.6, zorder=2)
    b.text(1, 4, "L4", ha="left", va="bottom", fontsize=9.5, color=C["gold"])
    b.set(xlim=(0, 105), ylim=(-60, 220))
    b.set_yticks([-50, 0, 50, 100, 150, 200])
    save(fig, args.out)


if __name__ == "__main__":
    main()
