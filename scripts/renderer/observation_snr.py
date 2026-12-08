"""Is the observation good enough to train an action-conditioned world model on?

    python scripts/renderer/observation_snr.py --patients data/patients_spine

Three preconditions, none of which needs a trained model, all of which have to hold before
a latent predictor `(z, a) -> z'` is worth building:

**1. Is the action visible above the noise?**  Re-rendering the *same* pose with a fresh
speckle draw already changes the image; that is the noise floor.  If a step at the action
limit changes it by no more than that, the predictor is being asked to predict noise, and
latent prediction will either collapse or memorise speckle.  Reported as a ratio.

**2. Over what distance does the image change?**  The correlation-vs-displacement curve is
the world model's effective horizon.  Falling to zero within a millimetre means one step
lands somewhere unrelated and multi-step rollout is hopeless; staying near one over the
whole action box means actions barely matter and a reactive policy loses nothing.

**3. Can the image tell L3 from L4?**  The atlas localises across the body but cannot say
*which* vertebra (README §2), so this is the ambiguity the image is supposed to resolve.
Compared against the within-vertebra spread, which is the only fair yardstick.

All comparisons use 1 - Pearson correlation on contrast-normalised frames, so a gain
change does not read as a difference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deepusnav.anatomy.patient import load_population
from deepusnav.evaluation import record
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import (
    SONOGYM_INIT_RANGE,
    SONOGYM_MAX_ACTION,
    SurfaceCommand,
    sample_command,
)
from deepusnav.us.reslice import LinearArrayGeometry


def norm(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((np.asarray(x, float) - lo) / (hi - lo + 1e-9), 0, 1)


def dist(a, b):
    """1 - Pearson correlation. 0 = identical, 1 = unrelated, 2 = anti-correlated."""
    x, y = norm(a).ravel(), norm(b).ravel()
    x, y = x - x.mean(), y - y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return 1.0 - float(x @ y / d) if d > 0 else 1.0


def resolve_subjects(split_path, spec, explicit=None):
    """Subject list for an eval, from the frozen split rather than a hard-coded guess.

    `explicit` wins if given, so a one-off run is still possible -- but it has to be typed
    out, which is the point: the earlier version defaulted to every subject in the
    population, held-out ones included, and only stayed honest because the caller happened
    to pass a list.
    """
    if explicit:
        return list(explicit)
    from deepusnav.splits import load
    split = load(split_path)
    if spec.startswith("fold:"):
        return split.fold(int(spec.split(":", 1)[1])).train
    return split.subjects(spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patients", type=Path, default=Path("data/patients"))
    ap.add_argument("--split", type=Path, default=Path("data/splits/full.json"))
    ap.add_argument("--subjects", default="dev",
                    help="'dev' (default), 'all', or 'fold:<i>' for that fold's TRAINING "
                         "subjects. A held-out subject is never reachable by default: "
                         "design decisions must not see one.")
    ap.add_argument("--pids", nargs="*", default=None,
                    help="override the split entirely (discouraged)")
    ap.add_argument("--n-states", type=int, default=40, help="base poses per patient")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    pids = resolve_subjects(args.split, args.subjects, args.pids)
    pop = load_population(args.patients, pids)
    if not pop:
        raise SystemExit(f"no prepared patients under {args.patients}")
    geom = LinearArrayGeometry()
    cfg = ImagingConfig(geometry=geom, randomize=False, device=args.device)

    # Displacements in index units; the action limit is 4 (== 6 mm at 1.5 mm/voxel).
    steps = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    lim = float(SONOGYM_MAX_ACTION[0])

    floor, curve = [], {s: [] for s in steps}
    rot = {r: [] for r in (0.05, 0.1, 0.2)}
    rng = np.random.default_rng(args.seed)

    for p in pop:
        hm = p.heightmap
        mm_per_index = float(hm.spacing_mm[0])
        for k in range(args.n_states):
            c = sample_command(hm, rng, SONOGYM_INIT_RANGE)
            base = render_view(p, c.pose(hm), cfg, rng=np.random.default_rng(2 * k))[0]
            # noise floor: same pose, different speckle draw
            same = render_view(p, c.pose(hm), cfg, rng=np.random.default_rng(2 * k + 1))[0]
            floor.append(dist(base, same))
            for s in steps:
                c2 = SurfaceCommand(c.x + s, c.z, c.alpha)
                if not hm.is_valid(c2.x, c2.z):
                    continue
                img = render_view(p, c2.pose(hm), cfg, rng=np.random.default_rng(2 * k + 1))[0]
                curve[s].append(dist(base, img))
            for r, acc in rot.items():
                c2 = SurfaceCommand(c.x, c.z, c.alpha + r)
                img = render_view(p, c2.pose(hm), cfg, rng=np.random.default_rng(2 * k + 1))[0]
                acc.append(dist(base, img))

    nf = float(np.mean(floor))
    print(f"{len(pop)} patient(s), {args.n_states} poses each, "
          f"{geom.n_ax}x{geom.n_lat} @ {geom.pitch_mm} mm\n")
    print(f"noise floor (same pose, fresh speckle)      {nf:.4f}")
    print("\ntranslation:")
    for s in steps:
        if not curve[s]:
            continue
        d = float(np.mean(curve[s]))
        mark = "   <- action limit" if abs(s - lim) < 1e-6 else ""
        print(f"  {s * mm_per_index:5.1f} mm   1-corr {d:.4f}   "
              f"SNR vs noise floor {d / max(nf, 1e-9):5.1f}x{mark}")
    print("\nrotation about the surface normal:")
    for r, v in rot.items():
        d = float(np.mean(v))
        mark = "   <- action limit" if abs(r - 0.2) < 1e-6 else ""
        print(f"  {r:5.2f} rad   1-corr {d:.4f}   SNR {d / max(nf, 1e-9):5.1f}x{mark}")

    # --- 3. L3 vs L4 -----------------------------------------------------------
    #
    # This is the ambiguity README §2 says the atlas cannot resolve and the image must.
    # It only means anything if the two view sets are actually centred on their vertebra,
    # so the command is found by grid search over the height map rather than by sampling,
    # and "within" means the same vertebra seen with a few millimetres of pose jitter --
    # the uncertainty a real controller would have -- not two arbitrary views.
    print("\nvertebra identity — probe centred over each vertebra, +/-2 mm jitter:")
    vertebra = {}
    for alpha, plane in ((0.0, "transverse"), (np.pi / 2, "longitudinal")):
        within, between = [], []
        for p in pop:
            hm = p.heightmap
            names = [n for n in ("vertebrae_L3", "vertebrae_L4") if n in p.targets]
            if len(names) < 2:
                continue
            views = {}
            for name in names:
                c0 = command_over(hm, p.target(name).centroid_mm, alpha)
                jitter = 2.0 / float(hm.spacing_mm[0])          # 2 mm in index units
                imgs = []
                for j in range(6):
                    jr = np.random.default_rng(1000 + j)
                    c = SurfaceCommand(c0.x + jr.normal(0, jitter),
                                       c0.z + jr.normal(0, jitter), alpha)
                    if not hm.is_valid(c.x, c.z):
                        c = c0
                    imgs.append(render_view(p, c.pose(hm), cfg,
                                            rng=np.random.default_rng(100 + j))[0])
                views[name] = imgs
            for imgs in list(views.values()):
                within += [dist(a, b) for i, a in enumerate(imgs) for b in imgs[i + 1:]]
            between += [dist(a, b) for a in views[names[0]] for b in views[names[1]]]
        if not within:
            print(f"  {plane}: L3/L4 not both present in these patients")
            continue
        w, b = float(np.mean(within)), float(np.mean(between))
        vertebra[plane] = {"within_vertebra": round(w, 4), "l3_vs_l4": round(b, 4),
                           "separation": round(b / max(w, 1e-9), 3)}
        print(f"  {plane:13s} same vertebra {w:.4f}   L3 vs L4 {b:.4f}   "
              f"separation {b / max(w, 1e-9):.2f}x")

    path = record("observation_snr", {
        "noise_floor": round(nf, 5),
        "translation_1_minus_corr": {f"{s * mm_per_index:.1f}mm": round(float(np.mean(v)), 4)
                                     for s, v in curve.items() if v},
        "rotation_1_minus_corr": {f"{r:.2f}rad": round(float(np.mean(v)), 4)
                                  for r, v in rot.items() if v},
        "action_limit_snr": round(float(np.mean(curve[lim])) / max(nf, 1e-9), 2)
                            if curve.get(lim) else None,
        "vertebra_identity": vertebra,
        "patients": [p.pid for p in pop], "n_states": args.n_states,
    }, args=args,
       notes="preconditions for a latent predictor: action above the speckle floor, "
             "response not saturated at the action limit, L3 separable from L4")
    print(f"\nrecorded -> {path}")


def command_over(hm, centroid_mm, alpha: float) -> SurfaceCommand:
    """The reachable command whose skin point sits closest to a world point in (x, z).

    Grid search, not rejection sampling: the point is to be *on* the vertebra, and a
    handful of random draws inside the reachable box lands tens of millimetres away.
    """
    lo, hi = SONOGYM_INIT_RANGE[0], SONOGYM_INIT_RANGE[1]
    xs = np.arange(lo[0], hi[0] + 1e-9, 2.0)
    zs = np.arange(lo[1], hi[1] + 1e-9, 2.0)
    target = np.asarray(centroid_mm)[[0, 2]]
    best, best_d = None, np.inf
    for x in xs:
        for z in zs:
            if not hm.is_valid(x, z):
                continue
            pos = hm.pose(float(x), float(z), 0.0)[:3, 3]   # the skin point under (x, z)
            d = float(np.linalg.norm(pos[[0, 2]] - target))
            if d < best_d:
                best, best_d = SurfaceCommand(float(x), float(z), alpha), d
    if best is None:
        raise RuntimeError("no valid command in the reachable box")
    return best


if __name__ == "__main__":
    main()


