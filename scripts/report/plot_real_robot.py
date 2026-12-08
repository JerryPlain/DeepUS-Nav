"""The real-robot figure of the README: the two closed-loop runs on the lumbar phantom.

    python scripts/report/plot_real_robot.py --out docs/assets/real_robot

(a) the rig before a run: FR3, convex probe, lumbar phantom in a water tank;
(b) distance to the hand-marked L4 target along the spine, per control tick;
(c) the probe's path in the phantom plane, lateral against cranio-caudal, target at 0.

Both runs are read from their own logs (`real_robot/runs/*/*.csv` and `.json`) and scored
by the deployment package's `run_metrics`, the same code that wrote `results.md` on the
rig. One run per controller: a demonstration, not a statistic.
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

from style.style import TYPE, C, figure, save

RUNS = {
    "atlas": ("real_robot/runs/atlas/20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.csv",
              C["atlas"], "representative atlas"),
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/real_robot"))
    args = ap.parse_args()

    fig, (a, b, c) = figure(ncols=3, width="double", height=2.2,
                            gridspec_kw={"width_ratios": [0.78, 1.25, 0.95]})
    from PIL import Image
    img = Image.open(ROOT / PHOTO)
    w, h = img.size
    img = img.crop((0, int(0.04 * h), w, int(0.96 * h)))      # trim to the robot and phantom
    img.thumbnail((900, 900))
    a.imshow(np.asarray(img))
    a.set_axis_off()
    a.set_title("(a) FR3 over a lumbar phantom", loc="left")

    for csv, colour, label in RUNS.values():
        e = errors(ROOT / csv)
        along = np.abs(e["cranio_mm"])
        i = int(np.argmin(along))
        b.plot(e["t"], along, color=colour,
               label=f"{label}: start {along[0]:.1f}, closest {along[i]:.1f}, end {along[-1]:.1f} mm")
        b.plot(e["t"][i], along[i], "o", color=colour, ms=3.5)
        b.plot(e["t"][-1], along[-1], "s", color=colour, ms=3.0)
        c.plot(e["lateral_mm"], e["cranio_mm"], color=colour, lw=1.0)
        c.plot(e["lateral_mm"][0], e["cranio_mm"][0], "o", mfc="white", mec=colour, ms=3.5, mew=0.9)
        c.plot(e["lateral_mm"][-1], e["cranio_mm"][-1], "s", color=colour, ms=3.2)
    for r in (10, 30):
        b.axhline(r, color=C["dark"], lw=0.5, ls=(0, (1, 2)))
        b.text(1, r + 1.5, f"{r} mm", fontsize=TYPE["tiny"], color=C["dark"], va="bottom",
               ha="left")
    b.set_yticks([0, 50, 100, 150, 200])
    b.set(xlabel="time (s)", ylabel="distance along the spine (mm)", ylim=(0, 232), xlim=(0, 105))
    b.legend(loc="upper left", fontsize=TYPE["tiny"], handlelength=1.2)
    b.set_title(r"(b) distance to L4 along the spine $\downarrow$", loc="left")

    c.axhline(0, color="#999999", lw=0.5)
    c.axvline(0, color="#999999", lw=0.5)
    c.plot(0, 0, "*", color=C["dark"], ms=7)
    c.text(3, -4, "L4 target", fontsize=TYPE["tiny"], va="top")
    c.set(xlabel="lateral (mm)", ylabel="cranio-caudal (mm)")
    c.set(xlim=(-20, 110))
    c.set_aspect("equal", adjustable="box")
    c.grid(axis="both", visible=True)
    c.set_title("(c) probe path, start $\\circ$ end $\\blacksquare$", loc="left")
    save(fig, args.out)


if __name__ == "__main__":
    main()
