"""The dataset figure of docs/dataset.md: from a CT to the transitions the models train on.

    python scripts/report/plot_dataset.py --patient s0004 --out docs/assets/dataset

(a) a prepared patient: the mid-sagittal CT slice through L4 with the L1-L5 labels, L4 in
    gold, and the back surface the probe moves on;
(b) a rollout: consecutive B-mode frames of one random walk on the skin;
(c) a counterfactual fan: one anchor state (centre) and the eight frames its eight actions
    lead to, each placed in the direction of its surface step.

Everything is read from `data/patients/<pid>` and the patient's transition shard; no frame
is re-rendered.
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
from matplotlib.colors import ListedColormap

from style.style import TYPE, apply_style, save

GOLD, BONE, INK = "#E0B048", "#9FB8D6", "#222222"
LUMBAR = {"L1": 31, "L2": 30, "L3": 29, "L4": 28, "L5": 27}
W_IN, H_IN = 6.875, 2.2


def bmode(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(float)
    return np.clip(f / max(np.percentile(f, 99.5), 1.0), 0, 1) ** 0.8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="s0004")
    ap.add_argument("--split", default="train")
    ap.add_argument("--patients", type=Path, default=Path("data/patients"))
    ap.add_argument("--transitions", type=Path, default=Path("data/out/main/transitions"))
    ap.add_argument("--episode", type=int, default=-1, help="rollout to show; -1: the one with the most image structure")
    ap.add_argument("--out", type=Path, default=Path("docs/assets/dataset"))
    args = ap.parse_args()

    pdir = args.patients / args.patient
    ct = np.load(pdir / "ct.npy", mmap_mode="r")
    labels = np.load(pdir / "labels.npy", mmap_mode="r")
    affine = np.load(pdir / "affine.npy")
    manifest = json.loads((pdir / "manifest.json").read_text())
    c = np.asarray(manifest["targets"]["vertebrae_L4"]["centroid_mm"], float)
    i = int(np.rint((np.linalg.inv(affine) @ np.r_[c, 1])[0]))
    sl = np.asarray(ct[i], float).T[::-1]                    # rows: cranial up; cols: anterior-posterior
    lab = np.asarray(labels[i]).T[::-1]
    z = np.load(args.transitions / args.split / f"{args.patient}.npz", mmap_mode="r")
    images = z["images"]

    apply_style()
    fig = plt.figure(figsize=(W_IN, H_IN))

    def axes_in(x, y, w, h):
        a = fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
            sp.set_color("#555555")
        return a

    ink = fig.add_axes([0, 0, 1, 1])
    ink.set_xlim(0, W_IN)
    ink.set_ylim(0, H_IN)
    ink.set_axis_off()
    TITLE_Y = 2.08

    # (a) the patient
    ink.text(0.04, TITLE_Y, "(a) Patient from CT", fontsize=TYPE["body"], va="baseline")
    lum = np.isin(lab, list(LUMBAR.values()))
    rr = np.flatnonzero(lum.any(axis=1))
    cols = np.flatnonzero((sl > -500).any(axis=0))
    r0, r1 = max(0, rr.min() - 28), min(sl.shape[0], rr.max() + 28)
    sl, lab = sl[r0:r1, cols.min():cols.max() + 1], lab[r0:r1, cols.min():cols.max() + 1]
    hgt, wid = sl.shape
    h_in = 1.62
    w_in = min(1.25, h_in * wid / hgt)
    a = axes_in(0.34, 0.20, w_in, h_in)
    a.imshow(np.clip((sl + 160) / 600, 0, 1), cmap="gray", aspect="auto", interpolation="lanczos")
    over = np.zeros(lab.shape, int)
    for name, lid in LUMBAR.items():
        over[lab == lid] = 2 if name == "L4" else 1
    a.imshow(np.ma.masked_equal(over, 0), cmap=ListedColormap([BONE, GOLD]), vmin=1, vmax=2,
             alpha=0.75, aspect="auto", interpolation="nearest")
    for name, lid in LUMBAR.items():                  # labels outside the image, on the left
        rows_l = np.nonzero(lab == lid)[0]
        if len(rows_l):
            y = 0.20 + h_in * (1 - (rows_l.mean() + 0.5) / hgt)
            ink.text(0.30, y, name, ha="right", va="center", fontsize=TYPE["tiny"],
                     color="#B8860B" if name == "L4" else "#555555")
    ink.text(0.34 + w_in / 2, 0.14, "back surface on the left", ha="center", va="top",
             fontsize=TYPE["tiny"], color="#555555")

    # (b) a rollout
    ink.text(1.78, TITLE_Y, "(b) A rollout: one random walk on the skin", fontsize=TYPE["body"], va="baseline")
    kind_all, ep_all = np.asarray(z["edge_kind"]), np.asarray(z["edge_episode"])
    anchors = np.asarray(z["anchor_index"])
    if args.episode < 0:                         # the walk whose frames show the most structure
        eps = np.unique(ep_all[kind_all == 0])
        contrast = {e: np.mean([images[f].std() for f in anchors[(kind_all == 0) & (ep_all == e)][::5]])
                    for e in eps}
        args.episode = int(max(contrast, key=contrast.get))
    roll = np.flatnonzero((kind_all == 0) & (ep_all == args.episode))
    roll = roll[np.argsort(np.asarray(z["edge_timestep"])[roll])]
    picks = roll[np.linspace(0, len(roll) - 1, 5).round().astype(int)]
    tw, th, gap = 0.52, 0.69, 0.05
    for j, e in enumerate(picks):
        ax = axes_in(1.80 + j * (tw + gap), 0.98, tw, th)
        ax.imshow(bmode(images[int(z["anchor_index"][e])]), cmap="gray", vmin=0, vmax=1, aspect="auto",
                  interpolation="lanczos")
        ink.text(1.80 + j * (tw + gap) + tw / 2, 0.92, f"$t={int(z['edge_timestep'][e])}$",
                 ha="center", va="top", fontsize=TYPE["tiny"], color=INK)
    ink.annotate("", xy=(1.80 + 5 * (tw + gap) - gap, 0.62), xytext=(1.80, 0.62),
                 arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": "#555555"})
    ink.text(1.80 + (5 * (tw + gap) - gap) / 2, 0.55, "50 steps per walk, 100 walks per patient",
             ha="center", va="top", fontsize=TYPE["tiny"], color="#555555")
    ink.text(1.80 + (5 * (tw + gap) - gap) / 2, 0.32,
             r"each edge $(I_t,\ a_t,\ I_{t+1})$ with the probe state and the true distance to L4",
             ha="center", va="top", fontsize=TYPE["tiny"], color="#555555")

    # (c) a counterfactual fan
    ink.text(4.80, TITLE_Y, "(c) A counterfactual fan", fontsize=TYPE["body"], va="baseline")
    kind, group = np.asarray(z["edge_kind"]), np.asarray(z["edge_group"])
    tf = np.asarray(z["frame_target_fraction"])
    groups = np.unique(group[kind == 1])
    anchor_frac = {g: tf[int(z["anchor_index"][np.flatnonzero(group == g)[0]])] for g in groups[:400]}
    g = max(anchor_frac, key=lambda k: np.nan_to_num(anchor_frac[k]))
    fan = np.flatnonzero(group == g)
    acts = np.asarray(z["actions"])[fan]
    ang = np.arctan2(acts[:, 2], acts[:, 0])                  # surface step direction (x, z)
    cells = [(1, 2), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]   # E, NE, N, ... clockwise
    order = np.argsort(-ang)
    fw, fh, fg = 0.40, 0.53, 0.04
    x0, y0 = 4.86, 0.16
    for slot, e in zip(range(8), fan[order]):
        r, cidx = cells[(slot + 2) % 8]
        ax = axes_in(x0 + cidx * (fw + fg), y0 + (2 - r) * (fh + fg), fw, fh)
        ax.imshow(bmode(images[int(z["next_index"][e])]), cmap="gray", vmin=0, vmax=1, aspect="auto",
                  interpolation="lanczos")
    ax = axes_in(x0 + (fw + fg), y0 + (fh + fg), fw, fh)
    ax.imshow(bmode(images[int(z["anchor_index"][fan[0]])]), cmap="gray", vmin=0, vmax=1, aspect="auto",
              interpolation="lanczos")
    for sp in ax.spines.values():
        sp.set_color(GOLD)
        sp.set_linewidth(1.4)
    ink.text(x0 + 3 * (fw + fg) + 0.02, y0 + 1.5 * (fh + fg), "anchor\n(centre)\n\n8 actions,\neach\noutcome\nrendered",
             ha="left", va="center", fontsize=TYPE["tiny"], color="#555555", linespacing=1.2)
    save(fig, args.out)


if __name__ == "__main__":
    main()
