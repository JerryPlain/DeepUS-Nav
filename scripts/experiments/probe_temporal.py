"""R7: does the localiser's error average down along a trajectory?

R3 decomposed the head's 32.5 mm into a per-patient constant and a per-frame residual and
found the constant is only 13.5 % of the squared error. Inside a fan that was the bad news
-- the 86.5 % does not cancel when eight candidates from one anchor are compared, which is
why R5 and R6 could not rank them. Along a *trajectory* it is the opposite: independent
noise averaged over n frames falls as one over root n, and 29.4 mm over ten frames is
9.3 mm, which is the 8.96 mm scale a fan asks about.

The alignment costs nothing to learn. Consecutive frames on a rollout are related by a
known motion, so an estimate made at frame t can be carried to frame T and averaged with
the estimate made there:

    p_bar(T) = mean over the window of [ p_hat(t) + (p(T) - p(t)) ]

**Which protocol this belongs to.** The displacement is the robot's own relative motion,
which any robot has and no ultrasound image provides. So this is the `US + odometry`
protocol, not `US-only`, and it must be reported as such -- it is a weaker assumption than
the patient CT that image-goal needs, but it is not nothing. The `US-only` floor is the
n = 1 column of the same table.

What the curve should look like if the R3 decomposition is right: error falling as
1/sqrt(n) from 32.5 mm and flattening onto the per-patient bias, around 12 mm. A curve that
does not fall means the residual is not independent between frames -- that the head makes
the *same* mistake on neighbouring views, which is what a patient-specific appearance
confound would do, and would rule the whole route out.

Usage::

    python scripts/experiments/probe_temporal.py --head results/atlas/heads/..._n250.pt \\
        --latents data/out/main/latents_wm/vjepa2_vitl --dev-holdout
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.envs import TransitionBatch
from deepusnav.envs.generate import ROLLOUT
from deepusnav.models.atlas_probe import (
    frame_coordinates,
    load_head,
    representation,
)
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.modes import get_mode


def episodes(batch: TransitionBatch, limit: int = 0) -> list[np.ndarray]:
    """Each contiguous rollout as the ordered list of frames it visits.

    Built from the stored graph rather than assumed: an episode is its edges sorted by
    timestep, and the frame list is every anchor plus the last successor. The assertion
    that `anchor[t+1] == next[t]` is what makes "the frames are consecutive" a fact about
    the file instead of a belief about the generator.
    """
    out = []
    roll = batch.edge_kind == ROLLOUT
    for ep in np.unique(batch.edge_episode[roll]):
        if ep < 0:
            continue
        edges = np.flatnonzero(roll & (batch.edge_episode == ep))
        edges = edges[np.argsort(batch.edge_timestep[edges])]
        anchors, nexts = batch.anchor_index[edges], batch.next_index[edges]
        if len(edges) < 2 or not (anchors[1:] == nexts[:-1]).all():
            continue
        out.append(np.concatenate([anchors, nexts[-1:]]))
        if limit and len(out) >= limit:
            break
    return out


def averaged_error(predicted: np.ndarray, true: np.ndarray, window: int) -> np.ndarray:
    """Error at each step after averaging the last ``window`` aligned estimates.

    ``predicted[t] - true[t]`` is that frame's error vector; carrying an estimate forward
    by the known displacement leaves exactly that vector, so the aligned average is the
    running mean of the errors. Written this way the alignment is manifestly exact and the
    only thing being measured is whether the errors cancel.
    """
    error = predicted - true
    cumulative = np.cumsum(np.vstack([np.zeros(3), error]), axis=0)
    out = np.empty(len(error))
    for t in range(len(error)):
        start = max(0, t + 1 - window)
        mean = (cumulative[t + 1] - cumulative[start]) / (t + 1 - start)
        out[t] = np.linalg.norm(mean)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--latents", type=Path, required=True)
    ap.add_argument("--mode", default="main")
    ap.add_argument("--split", default="train")
    ap.add_argument("--dev-holdout", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--episodes", type=int, default=10,
                    help="rollouts per patient; 0 uses all")
    ap.add_argument("--windows", nargs="*", type=int,
                    default=[1, 2, 3, 5, 10, 20, 51])
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    preset = get_mode(args.mode)
    head, meta = load_head(args.head, args.device)
    if meta.get("output", "coord") != "coord":
        raise SystemExit("this probe needs a head that predicts a coordinate")
    frame_kind, kind = meta["frame"], meta["representation"]
    subjects = (split_lib.dev_holdout(split_lib.load(preset.split))
                if args.dev_holdout else args.only)
    if subjects is None:
        raise SystemExit("choose subjects with --dev-holdout or --only")
    leaked = sorted(set(subjects) & set(meta["fitted_on"]))
    if leaked:
        raise SystemExit(f"head was fitted on {len(leaked)} of these subjects")

    cache = CachedLatents(Path(args.latents) / args.split)
    per_window: dict[int, list] = {w: [] for w in args.windows}
    by_patient: dict[str, dict] = {}
    for pid in subjects:
        if pid not in cache:
            continue
        batch = TransitionBatch.load(preset.root / "transitions" / args.split /
                                     f"{pid}.npz", with_images=False)
        eps = episodes(batch, args.episodes)
        if not eps:
            continue
        patient = load_population(str(preset.patients), [pid])[0]
        frame = patient_frame(patient, frame_kind)
        wanted = np.unique(np.concatenate(eps))
        row_of = {int(f): i for i, f in enumerate(wanted)}
        feats = np.concatenate([
            representation(cache.gather(pid, wanted[i:i + args.chunk]).numpy(), kind)
            for i in range(0, len(wanted), args.chunk)])
        predicted_mm = np.asarray(frame.from_canonical(head.predict(feats)))
        true_mm, _ = frame_coordinates(batch, patient, frame_kind, keep=wanted)

        mine = {w: [] for w in args.windows}
        for ep in eps:
            rows = np.array([row_of[int(f)] for f in ep])
            for w in args.windows:
                mine[w].append(averaged_error(predicted_mm[rows], true_mm[rows], w))
        by_patient[pid] = {w: float(np.median(np.concatenate(v))) for w, v in mine.items()}
        for w, v in mine.items():
            per_window[w].append(np.concatenate(v))
        print(f"  {pid}: {len(eps)} episodes, "
              + "  ".join(f"n={w}:{by_patient[pid][w]:.1f}" for w in args.windows),
              flush=True)

    if not by_patient:
        raise SystemExit("no subject had both a shard and cached latents")
    summary = {}
    for w in args.windows:
        e = np.concatenate(per_window[w])
        summary[w] = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
                      "mean": float(e.mean()), "n": int(len(e))}

    one = summary[args.windows[0]]["median"]
    print(f"\n{len(by_patient)} held-out patients, {summary[args.windows[0]]['n']} "
          f"aligned estimates\n")
    print(f"{'window n':>9} {'median mm':>10} {'p90':>8} {'1/sqrt(n) from n=1':>20}")
    for w in args.windows:
        print(f"{w:9d} {summary[w]['median']:10.1f} {summary[w]['p90']:8.1f} "
              f"{one / np.sqrt(w / args.windows[0]):20.1f}")
    print("\nThe third column is what independent per-frame noise alone would give. Falling "
          "with it\nmeans the residual is independent between neighbouring views; "
          "flattening above it is\nthe per-patient bias, which no amount of averaging "
          "removes.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"summary": {str(k): v for k, v in summary.items()},
             "by_patient": {p: {str(k): v for k, v in d.items()}
                            for p, d in by_patient.items()},
             "head": str(args.head), "episodes_per_patient": args.episodes},
            indent=2) + "\n")


if __name__ == "__main__":
    main()
