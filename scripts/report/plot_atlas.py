"""The representative atlas: how it is built, and what it does at every step.

    python scripts/report/plot_atlas.py --episode results/episodes/retrieval_single_cem__s0940__ep1.npz \\
        --out docs/assets/atlas

(a) Built once, from training patients: real training frames, each with the canonical position
of the probe that took it, go through the frozen encoder, a 4 x 4 pooling and the metric head
into the 90,800-frame bank. (b) The loop the controller runs at every step. (c) Real data from
one recorded atlas episode on a test patient (``record_episode.py`` stores the 32 retrieved
hypotheses and their weights at every step): the belief at the start and at a later step, the
probe's true path, and the population L4 target. Nothing in (c) is drawn by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from style.style import TYPE, C, apply_style, save  # noqa: E402

INK, MUTED, LINE = "#222222", "#666666", "#3A3A3A"
FILL = {"atlas": "#E8EFF7", "shared": "#F2F2F2", "bank": "#DCE6F2"}
EDGE = {"atlas": C["atlas"], "shared": "#9A9A9A", "bank": C["atlas"]}
GOLD = "#E0B048"
W_IN, H_IN = 6.875, 3.80


def norm(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, float)
    return np.clip(img / max(np.percentile(img, 99.5), 1.0), 0, 1) ** 0.8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=Path, required=True,
                    help="an atlas episode recorded with its hypotheses (record_episode.py)")
    ap.add_argument("--late", type=int, default=30, help="the later step whose belief is shown")
    ap.add_argument("--index", type=Path, default=Path("checkpoints/atlas/metric_index.pt"))
    ap.add_argument("--target", type=Path, default=Path("checkpoints/atlas/atlas_target.json"))
    ap.add_argument("--patients", type=Path, default=Path("data/patients"))
    ap.add_argument("--train-shard", type=Path, default=None,
                    help="a training transition shard to take example frames from "
                         "(default: the first in data/out/main/transitions/train)")
    ap.add_argument("--out", type=Path, default=Path("docs/assets/atlas"))
    args = ap.parse_args()

    import torch
    from deepusnav.anatomy.patient import PatientAsset
    from deepusnav.models.atlas_probe import patient_frame

    ep = np.load(args.episode)
    if "hyp_u" not in ep.files:
        raise SystemExit(f"{args.episode} has no hypotheses: record it with this repository's record_episode.py")
    blob = torch.load(args.index, map_location="cpu", weights_only=False)
    bank_u = np.asarray(blob["bank_u"], float)
    target = json.loads(args.target.read_text())
    mu, s = np.asarray(target["mu"]), np.asarray(target["scale_mm_per_unit"])
    pid = str(ep["patient"])
    frame = patient_frame(PatientAsset.load(args.patients / pid), "spine_cpr")
    true_u = np.asarray(frame.to_canonical(ep["pose"][:, :3, 3]), float)

    def mm(u):                                   # canonical -> (lateral, cranio-caudal) mm from mu
        d = (np.asarray(u, float) - mu) * s
        return d[..., 0], d[..., 2]

    shard = args.train_shard or sorted((ROOT / "data/out/main/transitions/train").glob("s*.npz"))[0]
    with np.load(shard) as z:
        imgs = z["images"]
        examples = [norm(imgs[i]) for i in np.linspace(len(imgs) // 5, len(imgs) - 1, 3).astype(int)]
    live = norm(ep["frame"][0])

    apply_style()
    fig = plt.figure(figsize=(W_IN, H_IN))

    def axes_in(x, y, w, h):
        return fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])

    ink = axes_in(0, 0, W_IN, H_IN)
    ink.set_xlim(0, W_IN)
    ink.set_ylim(0, H_IN)
    ink.set_axis_off()

    def title(x, y, text):
        ink.text(x, y, text, fontsize=TYPE["body"], ha="left", va="baseline", color=INK)

    def box(x, y, w, h, lines, kind="shared", size=TYPE["small"]):
        ink.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                     fc=FILL[kind], ec=EDGE[kind], lw=0.7))
        ink.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center", fontsize=size,
                 color=INK, linespacing=1.4)

    def arrow(points, colour=LINE):
        """A polyline ending in a small filled arrowhead, on its last segment."""
        pts = np.asarray(points, float)
        d = pts[-1] - pts[-2]
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        tip = pts[-1]
        body = pts.copy()
        body[-1] = tip - 0.05 * d
        ink.plot(body[:, 0], body[:, 1], color=colour, lw=0.75, solid_capstyle="butt",
                 solid_joinstyle="miter")
        base = tip - 0.065 * d
        ink.add_patch(Polygon([tip, base + 0.03 * n, base - 0.03 * n], closed=True, fc=colour, ec="none"))

    def picture(x, y, w, h, img):
        a = axes_in(x, y, w, h)
        a.imshow(img, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="lanczos")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.5)
            sp.set_color("#555555")

    # ---------------------------------------------------------------- (a) built once
    TA = H_IN - 0.17
    title(0.04, TA, "(a) Built once, from 227 training patients")
    ya, ha = TA - 0.95, 0.66                     # the row's boxes
    yc = ya + ha / 2
    for j, img in enumerate(examples):           # a small stack of real training frames
        picture(0.10 + 0.08 * j, ya - 0.06 + 0.08 * (2 - j), 0.40, 0.56, img)
    ink.text(0.40, ya - 0.13, "frames, each with its\nprobe's position $u_j$", ha="center", va="top",
             fontsize=TYPE["tiny"], color=MUTED, linespacing=1.3)
    arrow([(0.78, yc), (0.98, yc)])
    box(0.98, ya, 0.86, ha, ["Frozen", "V-JEPA 2 ViT-L", r"$16{\times}16$ tokens"])
    arrow([(1.84, yc), (2.04, yc)])
    box(2.04, ya, 0.70, ha, ["Pool to", r"$4{\times}4$ grid", "16,384-d"])
    arrow([(2.74, yc), (2.94, yc)])
    # the metric head, drawn as its layers
    hx, hw = 2.94, 1.24
    ink.add_patch(FancyBboxPatch((hx, ya), hw, ha, boxstyle="round,pad=0,rounding_size=0.05",
                                 fc=FILL["atlas"], ec=EDGE["atlas"], lw=0.7))
    ink.text(hx + hw / 2, ya + ha - 0.07, r"Metric head $g_\phi$", ha="center", va="top",
             fontsize=TYPE["small"], color=INK)
    for j, (frac, lab) in enumerate(((1.0, "16,384"), (0.62, "512"), (0.62, "512"), (0.30, "32"))):
        bx = hx + 0.15 + j * 0.27
        bh = 0.28 * frac
        ink.add_patch(Rectangle((bx, ya + 0.15 + (0.28 - bh) / 2), 0.13, bh, fc=C["atlas"], ec="none",
                                alpha=0.55 + 0.1 * j))
        ink.text(bx + 0.065, ya + 0.04, lab, ha="center", va="bottom", fontsize=5, color=MUTED)
    arrow([(hx + hw, yc), (hx + hw + 0.2, yc)])
    box(4.38, ya, 1.04, ha, ["Atlas: 90,800 rows", r"embedding $z_j \in \mathbb{R}^{32}$", r"position $u_j$"],
        "bank")
    ink.text(5.58, yc + 0.20, "trained so that", ha="left", va="center", fontsize=TYPE["tiny"], color=MUTED)
    ink.text(5.58, yc + 0.03, r"$\|g_\phi(x_i) - g_\phi(x_j)\|$", ha="left", va="center",
             fontsize=TYPE["small"], color=INK)
    ink.text(5.58, yc - 0.15, r"$=\ \|(u_i - u_j) \odot s\|$", ha="left", va="center",
             fontsize=TYPE["small"], color=INK)
    ink.text(5.58, yc - 0.33, "distance = anatomical mm", ha="left", va="center", fontsize=TYPE["tiny"],
             color=MUTED)

    sep = ya - 0.50
    ink.plot([0.04, W_IN - 0.04], [sep, sep], color="#DDDDDD", lw=0.5)

    # ---------------------------------------------------------------- (b) every step
    TB = sep - 0.22
    title(0.04, TB, "(b) Every step, on a patient it has never seen")
    bh = 0.56
    r1 = TB - 0.80                               # the loop's two rows
    r2 = r1 - 0.98
    picture(0.08, r1 - 0.04, 0.40, 0.64, live)
    arrow([(0.52, r1 + bh / 2), (0.74, r1 + bh / 2)])
    ink.text(0.63, r1 + bh / 2 + 0.04, "$x_t$", ha="center", va="bottom", fontsize=TYPE["small"], color=INK)
    box(0.74, r1, 0.98, bh, ["Same encoder", r"and $g_\phi$"])
    arrow([(1.72, r1 + bh / 2), (1.90, r1 + bh / 2)])
    box(1.90, r1, 1.36, bh, [r"Retrieve the $k{=}32$ nearest", r"atlas rows, $w_j \propto 1/d_j$"], "atlas")
    arrow([(2.58, r1), (2.58, r2 + bh)])
    box(1.90, r2, 1.36, bh, ["Move every hypothesis", r"by the action: $u_j + A\,\Delta x(a)$"], "atlas")
    arrow([(1.90, r2 + bh / 2), (1.70, r2 + bh / 2)])
    box(0.80, r2, 0.90, bh, ["Expected distance", r"to $\mu$: $\Sigma_j\, w_j \|\cdot\|_s$"], "atlas")
    arrow([(0.80, r2 + bh / 2), (0.62, r2 + bh / 2)])
    box(0.04, r2, 0.58, bh, ["CEM:", "best of", "300 actions"])
    arrow([(0.28, r2 + bh), (0.28, r1 - 0.04)])
    ink.text(0.33, (r2 + bh + r1 - 0.04) / 2, "the probe\nmoves", ha="left", va="center", fontsize=5.5,
             color=MUTED, linespacing=1.2)
    arrow([(3.26, r1 + bh / 2), (3.66, r1 + bh / 2)], C["atlas"])
    ink.text(3.46, r1 + bh / 2 + 0.05, "32\nhypotheses", ha="center", va="bottom", fontsize=5.5,
             color=C["atlas"], linespacing=1.2)

    # ---------------------------------------------------------------- (c) the belief, real data
    title(3.74, TB, f"(c) The belief, test patient {pid}")
    m = axes_in(4.28, r2 + 0.46, 2.44, TB - 0.20 - (r2 + 0.46))
    rng = np.random.default_rng(0)
    cloud = bank_u[rng.choice(len(bank_u), 9000, replace=False)]
    m.scatter(*mm(cloud), s=0.25, color="#C9D3DE", lw=0, rasterized=True, zorder=1)
    k1 = min(args.late, len(ep["hyp_w"]) - 1)
    tx, tz = mm(true_u[: k1 + 1])
    m.plot(tx, tz, color=INK, lw=0.8, zorder=3)
    shades = {0: "#93B6DB", k1: C["atlas"]}
    for k, colour in shades.items():
        hx_, hz_ = mm(ep["hyp_u"][k])
        w = np.nan_to_num(ep["hyp_w"][k])
        m.scatter(hx_, hz_, s=6 + 260 * w, color=colour, alpha=0.95, lw=0.3, edgecolor="white", zorder=4)
    m.scatter([tx[0]], [tz[0]], s=22, facecolor="white", edgecolor=INK, lw=0.8, zorder=5)
    m.scatter([tx[-1]], [tz[-1]], s=22, facecolor=INK, edgecolor=INK, lw=0.8, zorder=5)
    m.scatter([0], [0], marker="*", s=90, color=GOLD, edgecolor="#6B5420", lw=0.5, zorder=6)
    m.set_xlim(-75, 75)
    m.set_ylim(-45, 95)
    m.set_xlabel("lateral (mm)", fontsize=TYPE["tiny"], labelpad=1)
    m.set_ylabel("cranio-caudal (mm)", fontsize=TYPE["tiny"], labelpad=1)
    m.tick_params(labelsize=TYPE["tiny"], length=2, pad=1)
    for side in ("top", "right"):
        m.spines[side].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=shades[0], mec="white", mew=0.3),
               Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=INK, mew=0.8),
               Line2D([], [], ls="", marker="o", ms=4, color=shades[k1], mec="white", mew=0.3),
               Line2D([], [], ls="", marker="o", ms=4.5, color=INK),
               Line2D([], [], ls="", marker="*", ms=7, color=GOLD, mec="#6B5420", mew=0.5),
               Line2D([], [], color=INK, lw=0.8)]
    labels = ["belief, step 0", "probe, step 0", f"belief, step {k1}", f"probe, step {k1}",
              r"L4 target $\mu$", "probe's path"]
    m.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.45, -0.30), ncol=3, frameon=False,
             fontsize=5.5, handlelength=1.0, handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
    save(fig, args.out)


if __name__ == "__main__":
    main()
