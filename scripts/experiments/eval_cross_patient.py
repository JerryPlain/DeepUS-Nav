"""Does raw ultrasound appearance transfer between patients? The question JEPA has to beat.

Within one patient, template matching localises a frame to ~1 mm, so
nothing learned is needed there. The interesting question is the one this project actually
asks: take the gallery from *other* patients and localise a frame from an unseen one.

Poses are expressed as an offset from each subject's own L4 goal, which is the only
coordinate that means the same thing across bodies. So:

  gallery : poses on a grid around patient A's L4, labelled by their (dx, dz) offset
  query   : a frame from patient B at a known offset from B's L4
  error   : |retrieved offset - true offset|

Same-patient is printed alongside as the ceiling, and `chance` as the floor. If
cross-patient error sits at chance, raw appearance carries no transferable position
signal, and a representation that does — atlas-grounded, action-conditioned, whatever —
has something to earn. If it sits near the ceiling, it does not.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import argparse

from deepusnav.anatomy.patient import load_population
from deepusnav.envs.usnav_env import NavTask
from deepusnav.evaluation import record
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import SurfaceCommand
from deepusnav.us.reslice import LinearArrayGeometry

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--patients", type=Path, default=ROOT / "data/patients")
ap.add_argument("--split", type=Path, default=Path("data/splits/full.json"))
ap.add_argument("--subjects", default="dev",
                help="'dev' (default), 'all', or 'fold:<i>' for that fold's TRAINING "
                         "subjects. A held-out subject is never reachable by default: "
                         "design decisions must not see one.")
ap.add_argument("--pids", nargs="*", default=None,
                    help="override the split entirely (discouraged)")
ap.add_argument("--sample", type=int, default=None,
                help="use a random N of the resolved subjects. Cost is quadratic in "
                     "subjects, and the estimate stops improving long before the "
                     "population is exhausted -- 60 subjects already put the interval "
                     "on the cross-patient median below a tenth of the effect.")
ap.add_argument("--spacing-mm", type=float, default=2.0)
ap.add_argument("--half-mm", type=float, default=12.0)
ap.add_argument("--queries", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cpu")
args = ap.parse_args()

geom = LinearArrayGeometry()
cfg = ImagingConfig(geometry=geom, randomize=False, device=args.device)
task = NavTask(target="vertebrae_L4")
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


PIDS = resolve_subjects(args.split, args.subjects, args.pids)
if args.sample and args.sample < len(PIDS):
    _idx = np.random.default_rng(args.seed).choice(len(PIDS), args.sample, replace=False)
    PIDS = sorted(PIDS[i] for i in _idx)
pop = {p.pid: p for p in load_population(args.patients, PIDS)}
if not pop:
    raise SystemExit(f"no patients under {args.patients}")

SPACING_MM, HALF_MM = args.spacing_mm, args.half_mm


def feats(imgs):
    f = []
    for x in imgs:
        lo, hi = np.percentile(x, [1, 99])
        v = np.clip((np.asarray(x, float) - lo) / (hi - lo + 1e-9), 0, 1).ravel()
        v -= v.mean()
        f.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(f)


def build(pid, offsets, seed0):
    """Render `pid` at each (dx, dz) mm offset from its own L4 goal."""
    p = pop[pid]
    hm = p.heightmap
    mm = float(hm.spacing_mm[0])
    g = task.goal_command(p)
    imgs, keep = [], []
    for i, (dx, dz) in enumerate(offsets):
        c = SurfaceCommand(g.x + dx / mm, g.z + dz / mm, g.alpha)
        if not hm.is_valid(c.x, c.z):
            continue
        imgs.append(render_view(p, c.pose(hm), cfg, rng=np.random.default_rng(seed0 + i))[0])
        keep.append((dx, dz))
    return feats(imgs), np.array(keep)


n = int(HALF_MM / SPACING_MM)
grid = [(i * SPACING_MM, j * SPACING_MM) for i in range(-n, n + 1) for j in range(-n, n + 1)]
rng = np.random.default_rng(args.seed)
queries = [tuple(rng.uniform(-HALF_MM, HALF_MM, 2)) for _ in range(args.queries)]
chance = np.mean([np.linalg.norm(np.array(g_) - np.array(q)) for g_ in grid for q in queries])

print(f"gallery {len(grid)} poses on a {SPACING_MM:.0f} mm grid, +/-{HALF_MM:.0f} mm around "
      f"each subject's own L4 | {len(queries)} queries\nchance = {chance:.1f} mm, "
      f"perfect = {SPACING_MM/2:.1f} mm\n")

print(f"rendering {len(PIDS)} subjects x {len(grid) + len(queries)} poses", flush=True)
G = {pid: build(pid, grid, 1000) for pid in PIDS}
Q = {pid: build(pid, queries, 9000) for pid in PIDS}

# The full table is the evidence at four subjects and noise at four hundred. Above a
# screenful it is replaced by the two distributions it exists to summarise.
TABLE = len(PIDS) <= 12
if TABLE:
    print(f"\n{'query patient':16s}" + "".join(f"{('gallery ' + p):>16s}" for p in PIDS))
    print("-" * (16 + 16 * len(PIDS)))

same, cross, pairs, all_err = [], [], [], []
for qp in PIDS:
    qf, qxz = Q[qp]
    row = ""
    for gp in PIDS:
        gf, gxz = G[gp]
        hit = (qf @ gf.T).argmax(1)
        err = float(np.median(np.linalg.norm(gxz[hit] - qxz, axis=1)))
        (same if qp == gp else cross).append(err)
        pairs.append((qp, gp))
        all_err.append(err)
        row += f"{err:14.1f}mm" if qp != gp else f"{('[' + f'{err:.1f}' + ']'):>16s}"
    if TABLE:
        print(f"{qp:16s}{row}")

same, cross = np.array(same), np.array(cross)
# Cross-patient pairs are not independent -- every subject appears in 2(N-1) of them -- so
# the interval is taken over subjects (the mean error of each subject's queries against all
# other galleries), not over pairs, which would understate it by roughly sqrt(N).
by_query: dict[str, list[float]] = {p: [] for p in PIDS}
for (qp_, gp_), e in zip(pairs, all_err):
    if qp_ != gp_:
        by_query[qp_].append(e)
per_subject = np.array([np.mean(by_query[p]) for p in PIDS])
ci = 1.96 * per_subject.std(ddof=1) / np.sqrt(len(per_subject)) if len(per_subject) > 1 else 0.0

print(f"\nsubjects: {len(PIDS)}   ({args.subjects}"
      + (f", sampled {args.sample}" if args.sample else "") + ")")
print(f"same patient : median {np.median(same):5.1f} mm   "
      f"IQR {np.percentile(same, 25):.1f}-{np.percentile(same, 75):.1f}")
print(f"cross patient: median {np.median(cross):5.1f} mm   "
      f"IQR {np.percentile(cross, 25):.1f}-{np.percentile(cross, 75):.1f}   "
      f"({np.median(cross) / max(chance, 1e-9) * 100:.0f} % of chance)")
print(f"               mean over subjects {per_subject.mean():.1f} +/- {ci:.1f} mm (95 %)")

payload = {
    "within_patient_median_mm": float(np.median(same)),
    "cross_patient_median_mm": float(np.median(cross)),
    "cross_patient_mean_mm": float(per_subject.mean()),
    "cross_patient_ci95_mm": float(ci),
    "cross_patient_between_subject_sd_mm": float(per_subject.std(ddof=1))
                                           if len(per_subject) > 1 else 0.0,
    "chance_mm": float(chance),
    "perfect_mm": SPACING_MM / 2,
    "cross_as_frac_of_chance": float(np.median(cross) / max(chance, 1e-9)),
    "n_gallery": len(grid), "n_queries": len(queries),
    "n_patients": len(PIDS), "patients": PIDS,
}
# N^2 pair entries stop being readable evidence and start being a megabyte of CSV.
if TABLE:
    payload["per_pair_median_mm"] = {f"query_{qp}_gallery_{gp}": float(v)
                                     for (qp, gp), v in zip(pairs, all_err)}
path = record("cross_patient_retrieval", payload,
              args=args, notes="raw-pixel retrieval, no model; the gap a learned "
                               "representation has to close")
print(f"\nrecorded -> {path}")
