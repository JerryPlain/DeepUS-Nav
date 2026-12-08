"""What does a frame look like, and does bone behave like bone?

    python scripts/renderer/renderer_report.py --patients data/patients_spine --pid s0004

Renders the same poses through SonoGym's model-based renderer (with and without their CT
refinement) and through ours, prints the fidelity numbers the README quotes, and writes a
figure. Run it after any change to the observation model: the numbers are cheap, and
"the images still look like ultrasound" is not something a unit test can assert.

The two fidelity numbers, measured over every scan line that crosses bone:

``bone entry echo``   mean brightness in the first few pixels at the bone interface,
                      against the soft tissue above it. A vertebra should be the
                      brightest thing in the frame.
``shadow behind``     mean brightness well below the interface, same units. Should be
                      near zero: bone reflects and attenuates almost everything, and the
                      dark band under it is what makes a vertebra recognisable.

These say whether a vertebra is legible, not whether we match SonoGym -- for that see
`scripts/renderer/mb_parity.py`, which compares against their released frames. The two disagree
about `use_ct`, and parity wins: see `ImagingConfig.use_ct`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deepusnav.anatomy.patient import load_population
from deepusnav.probe.acoustics import BONE_CLASS
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import SONOGYM_INIT_RANGE, sample_command
from deepusnav.us.reslice import LinearArrayGeometry
from deepusnav.us.sonogym_mb import MBRenderer

ENTRY_PX = 6      # how deep the "entry echo" window reaches past the interface
GAP_PX = 20       # skip this far past the interface before calling it shadow
SHADOW_PX = 40    # depth of the shadow window


def bone_line_stats(image: np.ndarray, tissue_cls: np.ndarray) -> list[tuple[float, float, float]]:
    """Per scan line that crosses bone: (soft tissue above, entry echo, shadow below)."""
    out = []
    n_ax = image.shape[0]
    for col in range(image.shape[1]):
        bone = np.flatnonzero(tissue_cls[:, col] == BONE_CLASS)
        if bone.size == 0:
            continue
        top = int(bone[0])
        if top < 20 or top + GAP_PX + 5 >= n_ax:
            continue                       # no tissue above, or no room to see a shadow
        above = float(image[max(0, top - 25):top - 2, col].mean())
        entry = float(image[top:top + ENTRY_PX, col].max())
        lo = top + GAP_PX
        shadow = float(image[lo:min(n_ax, lo + SHADOW_PX), col].mean())
        out.append((above, entry, shadow))
    return out


def report(name: str, rows: list[tuple[float, float, float]]) -> None:
    if not rows:
        print(f"{name:28s}  no scan line crossed bone")
        return
    a = np.asarray(rows)
    above, entry, shadow = a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()
    print(f"{name:28s}  n={len(a):5d}   soft {above:.3f}   "
          f"bone entry {entry:.3f} ({entry / max(above, 1e-6):.2f}x)   "
          f"shadow {shadow:.3f} ({shadow / max(above, 1e-6):.2f}x soft)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patients", type=Path, default=Path("data/patients"))
    ap.add_argument("--pid", default=None, help="default: the first patient found")
    ap.add_argument("--n-poses", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("figures/renderer_report.png"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    pop = load_population(args.patients, [args.pid] if args.pid else None)
    if not pop:
        raise SystemExit(f"no prepared patients under {args.patients}")
    patient = pop[0]
    hm = patient.heightmap
    geom = LinearArrayGeometry()

    configs = {
        "SonoGym MB + CT (default)": ImagingConfig(geometry=geom, randomize=False,
                                                   use_ct=True, device=args.device),
        "SonoGym MB, labels only": ImagingConfig(geometry=geom, randomize=False,
                                                 use_ct=False, device=args.device),
        "ours (legacy)": ImagingConfig(renderer="legacy", geometry=geom, randomize=False),
    }
    classes = MBRenderer(geom, device=args.device).tissue_classes

    rng = np.random.default_rng(args.seed)
    cmds = [sample_command(hm, rng, SONOGYM_INIT_RANGE) for _ in range(args.n_poses)]
    print(f"{patient.pid}: {len(cmds)} poses, geometry {geom.n_ax}x{geom.n_lat} at "
          f"{geom.pitch_mm} mm = {geom.depth_mm:.0f}x{geom.width_mm:.0f} mm\n")

    gallery, stats = {}, {name: [] for name in configs}
    for name, cfg in configs.items():
        for i, c in enumerate(cmds):
            img, labels = render_view(patient, c.pose(hm), cfg,
                                      rng=np.random.default_rng(args.seed + i))
            stats[name] += bone_line_stats(img, classes(labels))
            if i < 4:
                gallery.setdefault(name, []).append(img)
        report(name, stats[name])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed — numbers only)")
        return

    def show(x):
        """Display like a scanner would: robust per-image contrast, not raw 0-1.

        The model-based renderer emits linear intensity scaled by 0.02, so its values live
        in roughly 0-0.2. Plotting that on a 0-1 axis turns a perfectly good frame into a
        black rectangle — which is how "the renderer looks broken" gets believed. Contrast
        normalised, the same frames match real B-mode on entropy, local texture energy and
        dynamic range to within 8 % -- `scripts/renderer/renderer_benchmark.py` carries that number.
        """
        lo, hi = np.percentile(x, [1, 99])
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    n_col = len(next(iter(gallery.values())))
    fig, ax = plt.subplots(len(gallery), n_col, figsize=(3.0 * n_col, 3.6 * len(gallery)))
    for r, (name, imgs) in enumerate(gallery.items()):
        for c, img in enumerate(imgs):
            ax[r, c].imshow(show(img), cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if c == 0:
                ax[r, c].set_ylabel(name, fontsize=8)
    fig.suptitle(f"{patient.pid} — same poses, three renderers "
                 "(each contrast-normalised, 1st-99th percentile)", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
