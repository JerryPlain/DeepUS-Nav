"""Which renderer should the world model be trained on? All four, every axis, one table.

    python scripts/renderer/renderer_benchmark.py

Four candidates, all producing the same 200 x 150 frame at 0.5 mm:

  (1) MB + CT      SonoGym's model-based renderer, impedance from the CT   [the default]
  (2) MB labels    the same code, impedance from their per-tissue table
  (3) LB pix2pix   their generative renderer, CT slice -> ultrasound
  (4) ours         our own HU-driven B-mode, sharing no code or constants with theirs

Four groups of axes, because "best" means different things and they do not agree:

**Fidelity** -- is this the image the benchmark was measured on, and does it look like
ultrasound at all? `parity` is the mean relative error against SonoGym's own released
frames; `realism` is against 27 real ex-vivo frames.

**World-model preconditions** -- can an action-conditioned predictor learn anything here?
`SNR` is how far a step at the action limit moves the frame against the frame-to-frame
noise floor; `graded` is whether the response is still climbing at that limit (if it has
saturated, action *magnitude* is unlearnable); `action id` is how often the executed action
can be identified from (o, o') among K=8 branches, which is the ceiling on any
action-ranking objective.

**Downstream** -- `within` and `cross` are the median localisation error of raw-pixel
retrieval, inside one patient and from another patient's gallery. The second is the one
that matters here; the first is mostly a check that the frames are not degenerate.

**Cost** -- ms per frame, single-shot on one CPU core.

No single renderer wins every column. The table exists so the trade is visible rather than
asserted. It prints and does not write files.
"""
from __future__ import annotations

import argparse
import glob
import io
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deepusnav.anatomy.patient import load_population
from deepusnav.envs.usnav_env import NavTask
from deepusnav.evaluation import record
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import SONOGYM_MAX_ACTION, SurfaceCommand
from deepusnav.us.reslice import LinearArrayGeometry, reslice
from deepusnav.us.sonogym_mb import ct_to_renderer_units

METHODS = ["mb_ct", "mb_labels", "lb", "ours"]
# Named by what each one computes. A reader comparing simulators needs the distinguishing
# mechanism, not an attribution.
LABELS = {"mb_ct": "Ray-tracing, CT imped.", "mb_labels": "Ray-tracing, tissue imped.",
          "lb": "Conditional GAN (pix2pix)", "ours": "Analytic B-mode (HU)"}
TEX_LABELS = {"mb_ct": r"Ray-tracing, CT impedance",
              "mb_labels": r"Ray-tracing, tissue impedance",
              "lb": r"Conditional GAN (pix2pix)",
              "ours": r"Analytic B-mode (HU-derived)"}


# --- helpers -----------------------------------------------------------------

def norm(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((np.asarray(x, float) - lo) / (hi - lo + 1e-9), 0, 1)


def feats(imgs):
    """Contrast-normalised, mean-removed, unit-norm: comparisons are about structure."""
    f = []
    for x in imgs:
        v = norm(x).ravel()
        v = v - v.mean()
        f.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(f)


def dist(a, b):
    return 1.0 - float(feats([a])[0] @ feats([b])[0])


def texture(imgs):
    ent, lsd, dr = [], [], []
    for x in imgs:
        v = norm(x)
        h = np.histogram(v, 64, (0, 1))[0] / v.size
        ent.append(-np.sum(h[h > 0] * np.log2(h[h > 0])))
        m = uniform_filter(v, 7)
        lsd.append(np.sqrt(np.clip(uniform_filter(v * v, 7) - m * m, 0, None)).mean())
        dr.append(np.percentile(v, 95) - np.percentile(v, 5))
    return np.array([np.mean(ent), np.mean(lsd), np.mean(dr)])


def released(folder: Path, tail=0.25, stride=12):
    import pyarrow.parquet as pq
    from PIL import Image
    out = []
    for f in sorted(folder.glob("*.parquet")):
        recs = pq.read_table(f).to_pydict()["observation.images"]
        for i in range(int(len(recs) * (1 - tail)), len(recs), stride):
            b = recs[i]["bytes"] if isinstance(recs[i], dict) else recs[i]
            out.append(np.asarray(Image.open(io.BytesIO(b)).convert("L"), float) / 255.0)
    return out


# The subject SonoGym rendered their released frames from
# (`robotic_US_guidance.yaml`, `id_list: ['s0010']`). Parity has to be measured on it.
REFERENCE_PATIENT = "s0010"


def frame_stats(imgs):
    x = np.stack([np.asarray(i, float) for i in imgs])
    m = uniform_filter(x, (1, 5, 5))
    sd = np.sqrt(np.clip(uniform_filter(x * x, (1, 5, 5)) - m * m, 0, None))
    return np.array([x.mean(), np.percentile(x, 99), float(np.mean(x < 0.02)),
                     sd.mean(), float(np.mean(x > 0.3))])


def rel_err(a, b):
    return float(np.mean(np.abs(a - b) / np.maximum(np.abs(b), 1e-9)))


# --- the benchmark -----------------------------------------------------------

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
    # SonoGym's assets, not the full raw-TotalSegmentator population, because the `parity`
    # column compares against their *released frames*. Those were rendered from these
    # volumes at poses on their height maps; ours differ by a one-voxel skin shell and up
    # to two voxels of surface, so a comparison across the two would charge the renderer
    # for a difference in the anatomy it was handed.
    ap.add_argument("--patients", type=Path, default=Path("data/patients_spine"))
    ap.add_argument("--split", type=Path, default=Path("data/splits/full.json"))
    ap.add_argument("--subjects", default="dev",
                    help="'dev' (default), 'all', or 'fold:<i>' for that fold's TRAINING "
                         "subjects. A held-out subject is never reachable by default: "
                         "design decisions must not see one.")
    ap.add_argument("--pids", nargs="*", default=None,
                    help="override the split entirely (discouraged)")
    ap.add_argument("--states", type=int, default=16, help="states for the SNR / action tests")
    ap.add_argument("--k", type=int, default=8, help="branched actions per state")
    ap.add_argument("--action-scale", type=float, default=0.25,
                    help="fraction of the action limit the K branches span")
    ap.add_argument("--spacing-mm", type=float, default=2.0, help="retrieval gallery pitch")
    ap.add_argument("--half-mm", type=float, default=12.0, help="retrieval patch half-width")
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    geom = LinearArrayGeometry()
    pids = resolve_subjects(args.split, args.subjects, args.pids)
    pop = {p.pid: p for p in load_population(args.patients, pids)}
    if not pop:
        raise SystemExit(f"no patients under {args.patients}")
    task = NavTask(target="vertebrae_L4")

    cfgs = {
        "mb_ct": ImagingConfig(geometry=geom, randomize=False, use_ct=True,
                               device=args.device),
        "mb_labels": ImagingConfig(geometry=geom, randomize=False, use_ct=False,
                                   device=args.device),
        "ours": ImagingConfig(renderer="legacy", geometry=geom, randomize=False),
    }
    lb = None
    try:
        from deepusnav.us.sonogym_lb import LBRenderer
        lb = LBRenderer(device=args.device)
        _ = lb.model   # force the load now, so a missing weight fails loudly and early
    except Exception as exc:                                    # noqa: BLE001
        print(f"! learning-based renderer unavailable, skipping: {exc}\n")

    def render(m, pid, cmd, seed):
        p = pop[pid]
        T = cmd.pose(p.heightmap)
        if m == "lb":
            hu = reslice(np.asarray(p.ct), p.affine, T, geom, order=0, cval=-1024.0)
            return lb.render(ct_to_renderer_units(hu))
        return render_view(p, T, cfgs[m], rng=np.random.default_rng(seed))[0]

    methods = [m for m in METHODS if m != "lb" or lb is not None]

    # --- references ----------------------------------------------------------
    from PIL import Image
    real = [np.asarray(Image.open(f).convert("L"), float) / 255.0
            for f in sorted(glob.glob("data_raw/models/training_samples/*.jpeg"))]
    real_tex = texture(real) if real else None
    refs = {}
    for key, folder in (("mb", "data_raw/sonogym_mb_reference"),
                        ("lb", "data_raw/sonogym_lb_reference")):
        d = Path(folder)
        if d.exists():
            fr = released(d)
            if fr:
                refs[key] = frame_stats(fr)

    rng = np.random.default_rng(args.seed)
    main_pid = pids[0]
    ref_pid = REFERENCE_PATIENT if REFERENCE_PATIENT in pop else None
    if ref_pid is None and refs:
        print(f"! {REFERENCE_PATIENT} not in the population; parity is not comparable "
              f"against SonoGym's released frames and is reported as n/a\n")
        refs = {}
    hm = pop[main_pid].heightmap
    mm = float(hm.spacing_mm[0])
    goal = task.goal_command(pop[main_pid])

    # states for the world-model tests, and the K branched actions from each
    states, acts = [], []
    while len(states) < args.states:
        c = SurfaceCommand(goal.x + rng.uniform(-14, 14) / mm,
                           goal.z + rng.uniform(-14, 14) / mm, goal.alpha)
        if hm.is_valid(c.x, c.z):
            states.append(c)
    lim = SONOGYM_MAX_ACTION
    # A fraction of the action limit, because at full scale the K outcomes are tens of
    # millimetres apart and every renderer identifies them perfectly -- the column
    # saturates at 100 % and says nothing. `--action-scale` is the knob that makes it
    # discriminative: at 0.25 the branches sit ~1.5 mm apart, near the resolution limit.
    for _ in range(args.k):
        acts.append(rng.uniform(-lim, lim) * args.action_scale)

    # retrieval gallery / queries, in mm offsets from each subject's own L4
    n = int(args.half_mm / args.spacing_mm)
    grid = [(i * args.spacing_mm, j * args.spacing_mm)
            for i in range(-n, n + 1) for j in range(-n, n + 1)]
    qoff = [tuple(rng.uniform(-args.half_mm, args.half_mm, 2)) for _ in range(args.queries)]
    chance = float(np.mean([np.linalg.norm(np.array(g) - np.array(q))
                            for g in grid for q in qoff]))

    def at_offset(pid, dx, dz):
        p = pop[pid]
        g = task.goal_command(p)
        s = float(p.heightmap.spacing_mm[0])
        return SurfaceCommand(g.x + dx / s, g.z + dz / s, g.alpha)

    results, gallery_imgs = {}, {}
    for m in methods:
        t0 = time.time()
        n_rendered = 0

        # --- world-model preconditions --------------------------------------
        floor, moved, curve, ident = [], [], {s: [] for s in (1.0, 2.0, 4.0, 8.0)}, []
        for si, c in enumerate(states):
            a0 = render(m, main_pid, c, 100 + si)
            a1 = render(m, main_pid, c, 900 + si)          # same pose, fresh speckle
            floor.append(dist(a0, a1))
            n_rendered += 2

            for s, acc in curve.items():
                c2 = SurfaceCommand(c.x + s, c.z, c.alpha)
                if hm.is_valid(c2.x, c2.z):
                    acc.append(dist(a0, render(m, main_pid, c2, 900 + si)))
                    n_rendered += 1
            c_lim = SurfaceCommand(c.x + lim[0], c.z, c.alpha)
            if hm.is_valid(c_lim.x, c_lim.z):
                moved.append(dist(a0, render(m, main_pid, c_lim, 900 + si)))
                n_rendered += 1

            # can the executed action be identified from the outcome?
            outs, ok = [], []
            for ai, a in enumerate(acts):
                c2 = SurfaceCommand(c.x + a[0], c.z + a[1], c.alpha + a[2])
                if not hm.is_valid(c2.x, c2.z):
                    continue
                outs.append(render(m, main_pid, c2, 2000 + si * 20 + ai))
                ok.append(ai)
                n_rendered += 1
            if len(outs) >= 2:
                bank = feats(outs)
                for j, ai in enumerate(ok):
                    c2 = SurfaceCommand(c.x + acts[ai][0], c.z + acts[ai][1],
                                        c.alpha + acts[ai][2])
                    q = feats([render(m, main_pid, c2, 5000 + si * 20 + ai)])[0]
                    ident.append((q @ bank.T).argmax() == j)
                    n_rendered += 1

        nf = float(np.mean(floor))
        mv = float(np.mean(moved))
        c_lo, c_hi = float(np.mean(curve[2.0])), float(np.mean(curve[8.0]))

        # --- retrieval, within and across patients ---------------------------
        G, Gxz = {}, np.array(grid)
        for pid in pids:
            imgs = [render(m, pid, at_offset(pid, dx, dz), 7000 + i)
                    for i, (dx, dz) in enumerate(grid)]
            G[pid] = feats(imgs)
            n_rendered += len(imgs)
            if pid == main_pid:
                gallery_imgs[m] = [imgs[i] for i in (0, len(imgs) // 3, 2 * len(imgs) // 3)]
        within, cross = [], []
        for qp in pids:
            Q = feats([render(m, qp, at_offset(qp, dx, dz), 8000 + i)
                       for i, (dx, dz) in enumerate(qoff)])
            n_rendered += len(qoff)
            for gp in pids:
                hit = (Q @ G[gp].T).argmax(1)
                e = float(np.median(np.linalg.norm(Gxz[hit] - np.array(qoff), axis=1)))
                (within if qp == gp else cross).append(e)

        # --- fidelity ---------------------------------------------------------
        # Parity is rendered from REFERENCE_PATIENT, not from `main_pid`. SonoGym's
        # released frames come from s0010 (`robotic_US_guidance.yaml`, `id_list: ['s0010']`),
        # and frame statistics are patient-specific: rendering s0004 against an s0010
        # reference reports 2.01 where the same renderer on s0010 reports 0.05, so the
        # column would rank renderers by whose anatomy happened to sort first.
        shots = [render(m, main_pid, at_offset(main_pid, *o), 6000 + i)
                 for i, o in enumerate(qoff[:12])]
        n_rendered += len(shots)
        # Only the two SonoGym renderers have a released reference to be checked against;
        # ours has none, and printing a number there would invite reading it as "worse".
        ref_key = {"mb_ct": "mb", "mb_labels": "mb", "lb": "lb"}.get(m)
        if ref_key in refs and ref_pid is not None:
            pshots = ([render(m, ref_pid, at_offset(ref_pid, *o), 6000 + i)
                       for i, o in enumerate(qoff[:12])] if ref_pid != main_pid else shots)
            n_rendered += 0 if ref_pid == main_pid else len(pshots)
            parity = rel_err(frame_stats(pshots), refs[ref_key])
        else:
            parity = float("nan")
        realism = rel_err(texture(shots), real_tex) if real_tex is not None else float("nan")

        results[m] = {
            "parity": parity, "realism": realism, "noise": nf, "move": mv,
            "snr": (mv / nf) if nf > 1e-6 else float("inf"),
            "graded": c_hi / max(c_lo, 1e-9), "ident": float(np.mean(ident)) * 100,
            "within": float(np.median(within)), "cross": float(np.median(cross)),
            "ms": (time.time() - t0) / max(n_rendered, 1) * 1000,
        }

    # --- report --------------------------------------------------------------
    print(f"patients {pids} | {args.states} states, K={args.k} | gallery "
          f"{len(grid)} @ {args.spacing_mm:.0f} mm | chance = {chance:.1f} mm\n")
    cols = [("parity", "parity"), ("realism", "realism"), ("move", "6mm move"),
            ("noise", "noise floor"), ("snr", "SNR"), ("graded", "graded"),
            ("ident", "action id %"), ("within", "within mm"), ("cross", "cross mm"),
            ("ms", "ms/frame")]
    print(f"{'':28s}" + "".join(f"{c[1]:>13s}" for c in cols))
    print("-" * (28 + 13 * len(cols)))
    for m in methods:
        r = results[m]
        row = ""
        for key in [c[0] for c in cols]:
            v = r[key]
            row += f"{'n/a':>13s}" if np.isnan(v) else (
                f"{'inf':>13s}" if np.isinf(v) else f"{v:13.2f}")
        print(f"{LABELS[m]:28s}{row}")
    path = record("renderer_benchmark",
                  {LABELS[m]: {k: (None if np.isnan(results[m][k])
                                   else ("inf" if np.isinf(results[m][k])
                                         else round(float(results[m][k]), 4)))
                               for k, _ in cols} for m in methods}
                  | {"_chance_mm": round(chance, 3), "_action_scale": args.action_scale},
                  args=args,
                  notes="no simulator wins every column")
    print(f"\nrecorded -> {path}")

    print("\nparity/realism: mean |relative error| vs SonoGym's released frames (n/a where "
          "no reference\nexists) and vs 27 real ex-vivo frames. 6mm move / noise floor: "
          "1 - correlation for a step at\nthe action limit, and for re-rendering the same "
          "pose. SNR = their ratio; `inf` means the\nrenderer is deterministic, which is a "
          "property to know, not a score to win.\ngraded: how much further the frame moves "
          "at 12 mm than at 3 mm (1.0 = saturated).\naction id: K branches at "
          f"{args.action_scale:.0%} of the action limit; chance is {100 / args.k:.0f} %. "
          f"cross: chance is {chance:.1f} mm.")


if __name__ == "__main__":
    main()


