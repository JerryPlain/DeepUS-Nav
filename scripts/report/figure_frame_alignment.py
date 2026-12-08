"""Is the canonical frame actually aligned? Look at the vertebrae, not at a summary.

An atlas is a table indexed by anatomical position, shared across patients. For the index
to mean anything, the same anatomy must land at the same coordinate on everyone. This
figure puts every training patient's L1-L5 centroids into each candidate frame and plots
them: if the frame aligns, the five levels separate into five tight clusters; if it does
not, they smear into one another and no table indexed by that coordinate can tell L3 from
L5.

The comparison is only honest on a landmark the frame was **not** fitted to. `spine_cpr`
uses all five lumbar centroids, so its own five clusters are tight by construction;
`spine_cpr_holdout` fits L1/L3/L5 only, leaving L2 and L4 blind, and is the panel to
read. Both are shown so the difference between the two is visible rather than asserted.

The lordosis correction is a curved planar reformation -- straightening the spine about a
polynomial through the vertebral body centres -- which is standard in spine imaging:
"Automated curved planar reformation of 3D spine images", Physics in Medicine & Biology
50(19):4527-4540, 2005, doi:10.1088/0031-9155/50/19/007. That reformation moves voxels for
viewing; this one moves coordinates so that an atlas indexed by them names the same anatomy
on every patient.

    python scripts/report/figure_frame_alignment.py --patients 120
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# `style/` sits at the repository root and `deepusnav` under `src/`, and neither is on the
# path when this is run as a file rather than through a job wrapper, so add both here;
# otherwise the script only runs for someone who has already exported PYTHONPATH.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np

from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.splits import load as load_split
from style.style import C, apply_style, figure, save

LUMBAR = [f"vertebrae_L{i}" for i in range(1, 6)]
LEVEL_COLOUR = [C["baseline_e"], C["baseline_d"], C["baseline_b"],
                C["ours"], C["baseline_a"]]
# Labels are English because the cluster's matplotlib has no CJK face and would render
# every Chinese glyph as a tofu box; the figures are in English regardless.
FRAMES = [
    ("body_box", "body_box\nbody bounding box", True),
    ("spine_affine", "spine_affine\n+ L5$\\to$L1 anchoring", True),
    ("spine_cpr_holdout", "spine_cpr, L4 held out\n+ lordosis straightening", True),
    ("spine_cpr", "spine_cpr, all anchors\nL4 used in the fit", False),
]


def collect(patients, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Canonical coordinates of L1..L5, and each patient's millimetres per unit.

    The scale is needed because a canonical unit means a different distance in each
    frame -- `spine_affine` compresses the long axis onto L1..L5 while `body_box` spreads it
    over the whole torso -- so canonical spreads are not comparable between panels and
    millimetres are.
    """
    coords, scale = [], []
    for patient in patients:
        frame = patient_frame(patient, kind)
        coords.append(frame.to_canonical(
            np.stack([patient.target(n).centroid_mm for n in LUMBAR])))
        base = frame.to_canonical(patient.target("vertebrae_L4").centroid_mm[None])[0]
        per_axis = []
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = 0.01
            per_axis.append(np.linalg.norm(
                frame.from_canonical((base + step)[None])[0]
                - frame.from_canonical(base[None])[0]) / 0.01)
        scale.append(per_axis)
    return np.stack(coords), np.mean(scale, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patients", type=int, default=120)
    ap.add_argument("--out", default="results/figures/frame_alignment")
    args = ap.parse_args()

    ids = sorted(load_split("data/splits/full.json").subjects("train"))[:args.patients]
    patients = load_population("data/patients", ids)
    print(f"{len(patients)} patients")

    apply_style()
    fig, axes = figure(ncols=len(FRAMES), width="double", height=2.9)
    # One shared vertical scale. Letting each panel autoscale makes the corrected frames
    # look as scattered as the uncorrected one on a ten-times finer axis -- the single
    # most misleading thing this figure could do, since the whole claim is about size.
    for ax in axes[1:]:
        ax.sharey(axes[0])

    gap_mm = float(np.mean([
        np.linalg.norm(np.diff(np.stack(
            [p.target(n).centroid_mm for n in LUMBAR]), axis=0), axis=1).mean()
        for p in patients]))

    for ax, (kind, title, blind) in zip(axes, FRAMES):
        u, mm_per_u = collect(patients, kind)
        for level in range(5):
            ax.scatter(u[:, level, 2], u[:, level, 1], s=5, alpha=0.45,
                       color=LEVEL_COLOUR[level], linewidths=0,
                       label=f"L{level + 1}" if kind == FRAMES[0][0] else None)
        # Both axes are quoted, in millimetres, because the two corrections fix
        # different ones: L5-to-L1 anchoring collapses the spine axis and lordosis
        # straightening collapses the anterior-posterior one. Quoting only the spine
        # figure would leave the third panel's visible improvement unexplained.
        sd_mm = u[:, 3].std(axis=0) * mm_per_u
        ax.set_title(title, fontsize=7.5, pad=6,
                     color=C["dark"] if blind else C["neutral"])
        # Bottom of the axes: the corrected panels are empty there, and in the
        # uncorrected ones the smear is uniform enough that covering a few points costs
        # nothing. Above the axes collides with the two-line titles; inside the top
        # collides with the legend on the left panel and with the data on the right two.
        for row, (name, value) in enumerate(((" A-P", sd_mm[1]), ("spine", sd_mm[2]))):
            ax.annotate(f"L4 $\\sigma$ {name} {value:5.1f} mm",
                        xy=(0.035, 0.03 + 0.085 * row), xycoords="axes fraction",
                        ha="left", va="bottom", fontsize=6.6, weight="bold",
                        family="monospace",
                        color=C["bad"] if value > gap_mm / 2 else C["good"],
                        bbox={"boxstyle": "square,pad=0.2", "facecolor": "white",
                              "edgecolor": "none", "alpha": 0.92})
        ax.set_xlabel("along the spine (canonical)", fontsize=7)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("anterior-posterior (canonical)", fontsize=7)
    # One legend for the row, above the panels: inside the first one it lands on top of
    # that panel's own annotation, and repeating it four times says nothing new.
    fig.legend(*axes[0].get_legend_handles_labels(),
               fontsize=7, ncol=5, frameon=False, markerscale=1.8,
               loc="upper center", bbox_to_anchor=(0.5, 1.10), handletextpad=0.15,
               columnspacing=1.2)
    fig.suptitle("One point per patient per vertebra, 120 training patients. Adjacent "
                 f"vertebrae sit {gap_mm:.0f} mm apart, so an alignment error above "
                 f"{gap_mm / 2:.0f} mm (red) means the index is\nnoisier than the levels "
                 "it has to separate, and no atlas built on that coordinate can tell L3 "
                 "from L5.", fontsize=7.5, y=1.28)
    save(fig, args.out)
    print(f"-> {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
