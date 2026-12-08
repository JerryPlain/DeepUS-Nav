"""Draw one closed-loop run: the probe's path in the skin plane, and its error per step.

    python plot_run.py <run.csv> [--out DIR] [--title "..."]

Two panels, because this rig's two axes are not equally measurable and one picture of
the plane says only what the worse of them did:

* **left** -- the path the probe took, in millimetres from the marked L4, with the
  lateral axis across and the cranio-caudal axis along.  Equal aspect, because it is a
  physical trajectory and a stretched one would misread.  The line darkens with the step
  number, so direction is in the ink rather than in an arrow the reader has to find.
* **middle** -- distance to L4 per step, in the plane and along the spine alone, against
  the 10 mm and 30 mm success tiers.
* **right, only for a world-model run** -- the goal cost the loop was actually minimising.
  It has no unit and is not a measurement, so it gets a panel of its own in neutral ink
  rather than a second axis on the truth: on the world-model route the two move in
  opposite directions, and one axis carrying both would hide exactly that.

Colours are a blue and an orange chosen to stay distinguishable under colour-vision
deficiency (normal-vision Delta E 33.6, worst CVD pair 24.7), each above 3:1 contrast on
the light background.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.collections import LineCollection     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402

SURFACE = "#fcfcfb"
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#8a8984"
BLUE, ORANGE = "#2a78d6", "#eb6834"
#: The reference palette's blue ramp, steps 150 to 700: sequential, one hue, light to
#: dark. The step number is a magnitude, so it gets a ramp and not a set of hues.
BLUE_RAMP = ["#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
GRID = "#e7e6e2"


def load(csv_path: Path) -> dict:
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        raise SystemExit(f"{csv_path.name} has no rows")
    meta_path = csv_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    target = meta.get("target_pose")
    if not target:
        raise SystemExit(f"{csv_path.name} has no planted target; nothing to plot against")

    def col(name):
        return np.array([float(r[name]) if r.get(name) else np.nan for r in rows])

    x, y = col("robot_x_mm"), col("robot_y_mm")
    keep = np.isfinite(x) & np.isfinite(y)
    t = np.asarray(target["xyz_mm"], dtype=float)
    calib = meta.get("surface_calibration") or {}
    lat = np.asarray(calib.get("surface_lateral_mm", [1, 0, 0]), float)[:2]
    cra = np.asarray(calib.get("surface_cranio_caudal_mm", [0, 1, 0]), float)[:2]
    lat, cra = lat / np.linalg.norm(lat), cra / np.linalg.norm(cra)
    e = np.stack([x[keep] - t[0], y[keep] - t[1]], axis=1)
    latent = col("cost_latent") if "cost_latent" in rows[0] else None
    return {
        "latent": None if latent is None or not np.isfinite(latent).any() else latent[keep],
        "lateral": e @ lat, "cranio": e @ cra,
        "step": np.array([int(r["steps_sent"]) for r in rows])[keep],
        "held": np.array(["lateral held" in r["auto_reason"] for r in rows])[keep],
        "meta": meta, "name": csv_path.stem,
    }


def draw(run: dict, out: Path, title: str | None) -> Path:
    lat, cra, step = run["lateral"], run["cranio"], run["step"]
    planar = np.hypot(lat, cra)
    along = np.abs(cra)
    cmap = LinearSegmentedColormap.from_list("steps", BLUE_RAMP)

    latent = run.get("latent")
    if latent is None:
        fig = plt.figure(figsize=(11.2, 5.6), facecolor=SURFACE)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.28,
                              left=0.065, right=0.955, top=0.845, bottom=0.145)
        ax, bx, cx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), None
    else:
        fig = plt.figure(figsize=(14.6, 5.6), facecolor=SURFACE)
        gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 0.82], wspace=0.30,
                              left=0.050, right=0.965, top=0.845, bottom=0.145)
        ax, bx, cx = (fig.add_subplot(gs[0]), fig.add_subplot(gs[1]),
                      fig.add_subplot(gs[2]))
    for a in (ax, bx) if cx is None else (ax, bx, cx):
        a.set_facecolor(SURFACE)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK_MUTED, labelsize=9, length=3)
        a.grid(True, color=GRID, linewidth=0.8)
        a.set_axisbelow(True)

    # ---- left: the path in the skin plane ------------------------------------------
    # (the middle panel is the truth, the right one the loop's own opinion of it)
    pts = np.stack([lat, cra], axis=1).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap, linewidth=2.0, capstyle="round",
                        norm=plt.Normalize(step.min(), step.max()))
    lc.set_array(step[:-1])
    ax.add_collection(lc)

    ax.axvline(0, color=INK_MUTED, linewidth=1.0, linestyle=(0, (5, 4)), zorder=1)
    ax.annotate("spine line", xy=(0, cra.min()), xytext=(3, 2),
                textcoords="offset points", color=INK_MUTED, fontsize=9,
                rotation=90, va="bottom", ha="left")
    # The long straight stretch is not the planner steering: it is the lateral bound
    # holding that component at zero, so the bound is drawn rather than left to infer.
    bound = (run["meta"].get("auto_jog") or {}).get("max_lateral_excursion_mm")
    if bound and run["held"].any():
        edge = lat[0] + float(bound) * (1 if lat[np.argmax(run["held"])] > lat[0] else -1)
        ax.axvline(edge, color=GRID, linewidth=1.4, zorder=1)
        ax.annotate(f"lateral bound, {float(bound):g} mm from the start",
                    xy=(edge, cra.min()), xytext=(-4, 2), textcoords="offset points",
                    color=INK_MUTED, fontsize=9, rotation=90, va="bottom", ha="right")

    ax.plot(0, 0, marker="P", markersize=15, color=ORANGE, markeredgecolor=SURFACE,
            markeredgewidth=2.0, zorder=5, linestyle="none")
    ax.annotate("L4, marked by hand", xy=(0, 0), xytext=(14, -17),
                textcoords="offset points", color=INK_2, fontsize=10)

    ax.plot(lat[0], cra[0], marker="o", markersize=10, markerfacecolor=SURFACE,
            markeredgecolor=BLUE_RAMP[2], markeredgewidth=2.2, zorder=5, linestyle="none")
    ax.annotate("start", xy=(lat[0], cra[0]), xytext=(-11, 1), textcoords="offset points",
                color=INK_2, fontsize=10, ha="right")
    ax.plot(lat[-1], cra[-1], marker="o", markersize=10, color=BLUE_RAMP[-2],
            markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=5, linestyle="none")
    # Left of the point: the colour bar sits immediately right of this axes, and the
    # spine line's own label has moved to the bottom, so this side is clear.
    ax.annotate(f"end  ·  step {step[-1]}", xy=(lat[-1], cra[-1]), xytext=(-11, 0),
                textcoords="offset points", color=INK_2, fontsize=10, ha="right",
                va="center")

    # Only when the closest approach is somewhere the run actually went: on a run that
    # walked away, the closest point *is* the start, and marking it twice reads as two
    # separate events and drags a leader line across the path to say nothing.
    closest = int(np.argmin(along))
    if closest > 2 and closest < len(along) - 1:
        ax.plot(lat[closest], cra[closest], marker="o", markersize=7,
                markerfacecolor=SURFACE, markeredgecolor=ORANGE, markeredgewidth=2.0,
                zorder=5, linestyle="none")
        # Whichever side of the point has room inside the axes. A fixed side put this
        # label under the colour bar on a run that hugged the right-hand edge, and off
        # the left edge on one that hugged the other.
        lo, hi = ax.get_xlim()
        to_left = lat[closest] > (lo + hi) / 2
        ax.annotate(f"closest along the spine: {along[closest]:.1f} mm",
                    xy=(lat[closest], cra[closest]),
                    xytext=(-14 if to_left else 14, 24), textcoords="offset points",
                    color=INK_2, fontsize=9, ha="right" if to_left else "left",
                    arrowprops=dict(arrowstyle="-", color=ORANGE, linewidth=1.2,
                                    shrinkA=0, shrinkB=4))

    pad = 16
    ax.set_xlim(min(lat.min(), 0) - pad, max(lat.max(), 0) + pad)
    ax.set_ylim(min(cra.min(), 0) - pad, max(cra.max(), 0) + pad)
    ax.set_aspect("equal")                        # a physical path; never stretched
    ax.set_xlabel("lateral, across the spine  (mm from L4)", color=INK_2, fontsize=10)
    ax.set_ylabel("cranio-caudal, along the spine  (mm from L4)", color=INK_2, fontsize=10)

    cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02, aspect=28)
    cb.set_label("step", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_MUTED, labelsize=8, length=2)
    cb.outline.set_visible(False)

    # ---- middle: how far from L4, per step -----------------------------------------
    for tier, label in ((30.0, "hit@30"), (10.0, "succ@10")):
        bx.axhline(tier, color=GRID, linewidth=1.2, zorder=1)
        bx.annotate(label, xy=(0.995, tier), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points",
                    color=INK_MUTED, fontsize=9, ha="right")
    bx.plot(step, planar, color=BLUE, linewidth=2.0, solid_capstyle="round")
    bx.plot(step, along, color=ORANGE, linewidth=2.0, solid_capstyle="round")
    for value, colour, label in ((planar[-1], BLUE, "in the plane"),
                                 (along[-1], ORANGE, "along the spine")):
        bx.plot(step[-1], value, marker="o", markersize=7, color=colour,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4, linestyle="none")
        bx.annotate(label, xy=(step[-1], value), xytext=(11, 0),
                    textcoords="offset points", color=INK_2, fontsize=10, va="center")
    bx.set_xlim(step.min(), step.max() + (step.max() - step.min()) * 0.30)
    bx.set_ylim(0, max(planar.max(), along.max()) * 1.10)
    bx.set_xlabel("step", color=INK_2, fontsize=10)
    bx.set_ylabel("distance to L4  (mm)", color=INK_2, fontsize=10)

    # ---- right: what the loop was minimising, when that is not a distance -----------
    if cx is not None:
        cx.plot(step, latent, color=INK_2, linewidth=2.0, solid_capstyle="round")
        best = int(np.argmin(latent))
        cx.plot(step[best], latent[best], marker="o", markersize=7, markerfacecolor=SURFACE,
                markeredgecolor=INK_2, markeredgewidth=2.0, zorder=4, linestyle="none")
        cx.annotate(f"best {latent[best]:.0f}", xy=(step[best], latent[best]),
                    xytext=(0, -16), textcoords="offset points", color=INK_2, fontsize=9,
                    ha="center")
        cx.set_xlim(step.min(), step.max())
        pad = (latent.max() - latent.min()) * 0.18
        cx.set_ylim(latent.min() - pad, latent.max() + pad)
        cx.set_xlabel("step", color=INK_2, fontsize=10)
        cx.set_ylabel("appearance goal cost  (no unit)", color=INK_2, fontsize=10)
        # The reason this panel is here at all, said where it is read.
        cx.set_title("what the loop minimised: it fell while the distance grew"
                     if latent[-1] < latent[0] and planar[-1] > planar[0]
                     else "what the loop minimised",
                     color=INK_MUTED, fontsize=9.5, loc="left", pad=8)

    # ---- the heading carries the result, so the figure reads without a caption -----
    meta = run["meta"]
    held = int(run["held"].sum())
    left = 0.050 if cx is not None else 0.065
    right = 0.965 if cx is not None else 0.955
    fig.text(left, 0.945, title or "Closed-loop run to L4 — population atlas",
             color=INK, fontsize=15, fontweight="bold", ha="left")
    fig.text(left, 0.895,
             f"along the spine {along[0]:.0f} → {along[-1]:.0f} mm "
             f"(best {along.min():.1f})"
             f"   ·   in the plane {planar[0]:.0f} → {planar[-1]:.0f} mm"
             f"   ·   {step[-1]} steps"
             + (f"   ·   lateral held {held} of {len(step)} ticks" if held else "")
             + (f"   ·   goal cost {latent[0]:.0f} → {latent[-1]:.0f}"
                if cx is not None else ""),
             color=INK_2, fontsize=10.5, ha="left")
    # The top-right corner belongs to the last panel's own heading; a long stop reason
    # put there ran under it and was cut mid-word.
    reason = str(meta.get("stop_reason") or "—").split(":")[0].strip()
    fig.text(right, 0.022, f"stopped: {reason}", color=INK_MUTED, fontsize=8,
             ha="right")
    fig.text(left, 0.022, run["name"], color=INK_MUTED, fontsize=8, ha="left")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    fig.savefig(out.with_suffix(".pdf"), facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_csv", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="directory for the figure")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    run = load(args.run_csv)
    out_dir = args.out or args.run_csv.parent
    path = draw(run, out_dir / f"{run['name']}__trajectory.png", args.title)
    print(f"  ✓ {path}")
    print(f"  ✓ {path.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
