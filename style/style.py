"""Figure style: LaTeX typography, colour-blind-safe colours, PDF + PNG.

Typography is Computer Modern -- the LaTeX font -- through matplotlib's bundled fonts, so
figures match a LaTeX document without a TeX installation. Set ``DEEPUSNAV_USETEX=1`` to
render all text with a real LaTeX toolchain instead (needs ``latex``, ``cm-super``,
``dvipng``). Colours are the colour-blind-safe "bright" qualitative scheme.

    from style.style import apply_style, figure, save, C
    fig, ax = figure(width="single")
    ax.plot(x, y, color=C["atlas"])
    save(fig, "results/figures/result")        # -> result.pdf + result.png
"""
from __future__ import annotations

import logging
import os
import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

C = {
    "atlas": "#4477AA",        # blue   -- the atlas controller
    "wm": "#EE6677",           # red    -- the world-model controller
    "green": "#228833",
    "yellow": "#CCBB44",
    "cyan": "#66CCEE",
    "purple": "#AA3377",
    "neutral": "#BBBBBB",      # grey   -- reference policies, guides
    "dark": "#222222",         # near-black -- annotations, error bars
}
# Older names, kept so existing scripts keep their colours.
C.update(ours=C["atlas"], baseline_a=C["wm"], baseline_b=C["green"], baseline_c=C["yellow"],
         baseline_d=C["cyan"], baseline_e=C["purple"], highlight=C["wm"])
PALETTE = [C[k] for k in ("atlas", "wm", "green", "yellow", "cyan", "purple", "neutral")]

TYPE = {"body": 8, "small": 7, "tiny": 6, "title": 8, "annotation": 7}
#: page widths in inches: one column, the full text width, and 1.5 columns
FIG = {"w1": 3.25, "w2": 6.875, "w15": 5.0, "h1": 2.25, "h2": 2.0}
ERRBAR = {"fmt": "none", "capsize": 2.0, "capthick": 0.6, "elinewidth": 0.6, "alpha": 0.8}


def apply_style(usetex: bool | None = None) -> None:
    logging.getLogger("fontTools").setLevel(logging.ERROR)     # cmr10 metadata warnings
    if usetex is None:
        usetex = os.environ.get("DEEPUSNAV_USETEX", "0") == "1"
    mpl.rcParams.update({
        "text.usetex": usetex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "cmr10"] if usetex else ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": TYPE["body"], "axes.titlesize": TYPE["title"], "axes.labelsize": TYPE["body"],
        "xtick.labelsize": TYPE["small"], "ytick.labelsize": TYPE["small"],
        "legend.fontsize": TYPE["small"], "legend.frameon": False,
        "legend.handlelength": 1.5, "legend.handletextpad": 0.4, "legend.labelspacing": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=PALETTE), "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.3, "grid.linewidth": 0.4,
        "grid.linestyle": "--", "grid.color": "#AAAAAA",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.2, "lines.markersize": 4.0,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def figure(ncols: int = 1, nrows: int = 1, width="single", height: float | None = None, **kw):
    """``plt.subplots`` sized for a page: ``single`` / ``double`` / ``1.5`` or inches."""
    apply_style()
    widths = {"single": FIG["w1"], "column": FIG["w1"], "double": FIG["w2"], "text": FIG["w2"],
              "1.5": FIG["w15"]}
    w = widths[width] if width in widths else float(width)
    h = height if height is not None else (FIG["h2"] if w >= FIG["w2"] else FIG["h1"]) * nrows
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


def despine(ax, left: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
        ax.yaxis.set_ticks([])


def label_subplot(ax, letter: str, x: float = -0.18, y: float = 1.05) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=TYPE["small"],
            va="top", ha="left")


def save(fig, path, formats=("pdf", "png")) -> None:
    """Save as PDF + PNG; ``path`` without extension."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out = p.with_suffix(f".{fmt}")
        fig.savefig(out)
        print(f"saved {out}")
