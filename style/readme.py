"""README figure style: the project homepage's type, sized for GitHub's text column.

Text is Source Serif 4, vendored in ``style/fonts`` under the SIL Open Font License
(``style/fonts/OFL.txt``), so no font has to be installed. Figures are 8.4 in wide and saved
at 220 dpi, about 2.2x the ~830 px README column, as PNG (shown) and PDF. The figures of the
documentation use ``style.style`` and its Computer Modern, and the pipeline and the results figure
are typeset with LaTeX (``scripts/paper_figures``).

    from style.readme import C, W, apply, save
    apply()
    fig, ax = plt.subplots(figsize=(W, 3.9))
    save(fig, "docs/assets/real_robot")       # -> real_robot.png + real_robot.pdf

The diagram helpers (``canvas``, ``panel``, ``box``, ``arrow``, ``note``) draw on a 100-wide
canvas: a pastel panel per part with a coloured title, white boxes with coloured borders.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FONTS = Path(__file__).resolve().parent / "fonts"
W = 8.4
C = {
    "atlas": "#2f6db0",
    "wm": "#d4566a",
    "grey": "#a39b93",
    "ink": "#2a211a",
    "text": "#5a4e45",
    "muted": "#8a7d70",
    "rule": "#e6dfd8",
    "grid": "#f1ece6",
    "gold": "#c9961a",
}
# diagram boxes (fill, border) and panels (background, title colour)
BOX = {
    "blue": ("#e3edfb", "#4f7fcf"),
    "yellow": ("#fdf3d8", "#e0ac3c"),
    "green": ("#e6f4e6", "#5fa65f"),
    "grey": ("#f1f1f1", "#a5a5a5"),
    "white": ("#ffffff", "#a5a5a5"),
}
PANEL = {
    "purple": ("#f3ecf8", "#6b3fa0"),
    "orange": ("#fdf1e4", "#d1601b"),
    "blue": ("#eef3fb", "#2f5fa8"),
    "green": ("#eef6ec", "#3d7f3d"),
}
DIAGRAM_INK, DIAGRAM_MUTED, ARROW = "#2b2b2b", "#6f6a64", "#555555"


def apply() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for f in sorted(FONTS.glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "font.family": "Source Serif 4",
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "axes.labelcolor": C["text"],
        "axes.labelpad": 6,
        "axes.edgecolor": C["rule"],
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.9,
        "xtick.color": C["muted"],
        "ytick.color": C["muted"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "text.color": C["ink"],
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 220,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })


def save(fig, out, pad: float = 0.18) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def canvas(height: float):
    """A blank 100-wide drawing area, ``100 * height / W`` tall."""
    apply()
    fig, ax = plt.subplots(figsize=(W, height))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * height / W)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def panel(ax, x, y, w, h, title, kind, sub=None) -> None:
    bg, ink = PANEL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor=bg, edgecolor="none"))
    ax.text(x + 1.8, y + h - 1.6, title, ha="left", va="top", fontsize=10.5, fontweight="bold",
            color=ink)
    if sub:
        ax.text(x + w - 1.8, y + h - 1.75, sub, ha="right", va="top", fontsize=8.8,
                color=DIAGRAM_MUTED)


def box(ax, x, y, w, h, title, sub=None, kind="white", size=9.8) -> None:
    fill, edge = BOX[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1",
                                facecolor=fill, edgecolor=edge, lw=1.3))
    if sub:
        ax.text(x + w / 2, y + h / 2 + 1.05, title, ha="center", va="center", fontsize=size,
                fontweight="semibold", color=DIAGRAM_INK)
        ax.text(x + w / 2, y + h / 2 - 1.55, sub, ha="center", va="center", fontsize=size - 1.4,
                color=DIAGRAM_MUTED, linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size,
                fontweight="semibold", color=DIAGRAM_INK, linespacing=1.25)


def arrow(ax, p, q, conn="arc3,rad=0", colour=ARROW, ls="-", lw=1.4) -> None:
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=5,head_width=3",
                                 connectionstyle=conn, color=colour, lw=lw, ls=ls,
                                 shrinkA=1, shrinkB=1, mutation_scale=1))


def note(ax, x, y, text, ha="center", va="bottom", colour=DIAGRAM_MUTED) -> None:
    ax.text(x, y, text, ha=ha, va=va, fontsize=8.6, color=colour, style="italic")
