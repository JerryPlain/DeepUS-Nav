"""Task 2b-R1: does a motion-aligned belief over K frames localise better than one frame?

R0 (`localise.py`) put single-frame retrieval at ~29 mm on unseen patients, one vertebra,
with neighbours that agree to 15 mm -- narrow and often wrong. This asks the only question
left on a frozen representation: whether the frames *before* the current one, carried
forward by the motion the probe actually executed, remove that ambiguity. The filter is
`deepusnav.atlas.belief` (Markov / Monte Carlo localisation with retrieval as the sensor);
this script is the ablation around it.

**Queries.** Rollout episodes of the held-out split (100 per patient, 50 steps of ~5 mm),
which is the only place consecutive frames with executed actions exist -- counterfactual
fans are seeded apart from rollouts and have no history. Every row is scored on the
**same target frames**, ``t >= max(K) - 1`` of every episode, so K = 1 and K = 5 are
compared on identical frames rather than on the frames each happens to be defined for.

**Rows.** For each window length K (`h` is the sensor kernel width; the `motion/h<w>` rows sweep it):

``single``                 K = 1: the frame alone (R0's read-out on these frames).
``motion``                 the filter, displacement from the probe's own surface odometry
                           through the *population-mean* canonical map. Deployable.
``motion/oracle_frame``    the same through the patient's own canonical map: the ceiling
                           of the transition model, not a method.
``shuffled_action``        the filter fed the displacement of a random other step of the
                           same patient. If this gains what `motion` gains, the gain is
                           not kinematic.
``zero_motion``            the filter with Δu = 0: temporal smoothing with no kinematics,
                           the "average the posteriors" baseline.
``reversed``               the window's frames in reverse order under the forward motions:
                           the same frames, the wrong story.
``repeat_frame``           the current frame K times under zero motion: any gain here is
                           sharpening, not evidence.
``embedding_mean``         the K embeddings averaged, then one retrieval: the cheap
                           motion-free alternative.
``motion/full``            the filter run from the episode's first frame (K = t + 1).

**Provenance** is in `belief.py` (Markov and Monte Carlo localisation, both 1999) and
`localisation.py` (the statistics). The ablation design -- shuffled odometry, reversed
order, repeated observation -- is ours; each row removes one ingredient of the update.

Usage::

    python scripts/atlas/localise_sequence.py --split val --device cuda \\
        --json results/runs/val/task2b_atlas_integration/localisation/vjepa2_vitl__sequence.json \\
        --md   results/runs/val/task2b_atlas_integration/localisation/vjepa2_vitl__sequence.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.atlas.belief import population_linear_map, window_posterior
from deepusnav.atlas.localisation import (
    RECALL_MM,
    lumbar_centroids_u,
    lumbar_level,
    paired_difference,
    posterior_entropy,
    summarise,
)
from deepusnav.envs import TransitionBatch
from deepusnav.models.atlas_probe import (
    canonical_error_mm,
    load_metric_index,
    neighbour_weights,
    representation,
    retrieve_neighbours,
    weighted_coordinates,
)
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.modes import MODES, get_mode
from deepusnav.probe.surface_cmd import SurfaceCommand


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", type=Path,
                    default=Path("data/out/main/latents_full/vjepa2_vitl"),
                    help="a cache holding every frame of the rollouts (`--frames all`)")
    ap.add_argument("--index", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"))
    ap.add_argument("--atlas-target", type=Path,
                    default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--population-frame", type=Path,
                    default=Path("results/atlas/population_frame_spine_cpr.json"),
                    help="cache of the population-mean canonical linear map")
    ap.add_argument("--mode", choices=tuple(MODES), default="main")
    ap.add_argument("--split", default="val")
    ap.add_argument("--only", nargs="*", default=None, metavar="PID",
                    help="default: every split subject the cache holds in full")
    ap.add_argument("--episodes", type=int, default=100, help="per patient")
    ap.add_argument("--K", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--k", type=int, default=32, help="neighbours per frame (particles)")
    ap.add_argument("--h-mm", type=float, default=10.0,
                    help="sensor-model kernel width: the bank's sampling gap, roughly the "
                         "neighbour spread R0 measured (15 mm) over two")
    ap.add_argument("--h-sweep", type=float, nargs="*", default=[5.0, 20.0],
                    help="extra widths for the `motion` row only")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    ap.add_argument("--render", type=Path, default=None, metavar="JSON",
                    help="re-render the markdown (and the gate) from an archived JSON")
    return ap.parse_args()


def gate(blob: dict) -> dict:
    """Which ingredient of the update the gain came from, and whether the real one is in it.

    A multi-frame gain has two sources: seeing more frames (any K frames, any story) and
    the kinematics (the right story). `shuffled_action` keeps the first and removes the
    second, so `motion - shuffled_action` is the kinematic share and `shuffled_action -
    single` the averaging share. The first version of this gate asked the shuffled row to
    gain *nothing*, which asks averaging to be worthless -- it is not, and no row's result
    could have told us otherwise -- so that clause was replaced (2026-09-10, on val, before
    any test run) by the two controls that do isolate the kinematics: the wrong story
    (`reversed`) must do worse than the right one, and the same frame repeated
    (`repeat_frame`) must gain nothing.
    """
    p, Ks = blob["paired"], blob["K"]
    K = 3 if 3 in Ks else max(k for k in Ks if k > 1)
    total = p[f"motion/K{K} - single/K1"]["mean_of_patient_median_diff_mm"]
    kin = p[f"motion/K{K} - shuffled_action/K{K}"]["mean_of_patient_median_diff_mm"]
    rev = p.get(f"reversed/K{K} - single/K1", {}).get("mean_of_patient_median_diff_mm", 0.0)
    return {
        "K": K,
        "gain_total_mm": total, "gain_kinematic_mm": kin, "gain_averaging_mm": total - kin,
        "kinematic_share": (kin / total) if total < 0 else float("nan"),
        "motion_beats_single": bool(p[f"motion/K{K} - single/K1"]["ci"][1] < 0),
        "motion_beats_shuffled_action": bool(p[f"motion/K{K} - shuffled_action/K{K}"]["ci"][1] < 0),
        "motion_beats_zero_motion": bool(p[f"motion/K{K} - zero_motion/K{K}"]["ci"][1] < 0),
        "reversed_worse_than_motion": bool(rev > total and
                                           p[f"reversed/K{K} - single/K1"]["ci"][0] > p[f"motion/K{K} - single/K1"]["ci"][1]),
        "repeat_frame_gains_nothing": bool(p[f"repeat_frame/K{K} - single/K1"]["ci"][1] >= 0),
    }


def episodes_of(batch: TransitionBatch, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(frames, commands)`` per rollout episode, in time order, frames ``T+1`` long."""
    r = np.flatnonzero(batch.is_rollout)
    out = []
    for ep in np.unique(batch.edge_episode[r])[:n]:
        e = r[batch.edge_episode[r] == ep]
        e = e[np.argsort(batch.edge_timestep[e])]
        frames = np.concatenate([[batch.anchor_index[e[0]]], batch.next_index[e]])
        cmds = np.concatenate([batch.command[e[:1]], batch.next_command[e]])
        out.append((frames.astype(np.int64), cmds))
    return out


@torch.no_grad()
def main() -> None:
    args = parse()
    if args.render is not None:
        blob = json.loads(args.render.read_text())
        blob["gate"] = gate(blob)
        blob["gate"]["passed"] = all(v for k, v in blob["gate"].items() if isinstance(v, bool))
        args.render.write_text(json.dumps(blob, indent=2, default=float) + "\n")
        out = args.md or args.render.with_suffix(".md")
        out.write_text(markdown(blob))
        print(markdown(blob))
        print(f"-> {out}")
        return
    Ks = sorted(set(args.K) | {1})
    kmax = max(Ks)
    preset = get_mode(args.mode)
    target = json.loads(args.atlas_target.read_text())
    frame_kind = target["frame"]
    metric, bank_z, bank_u, meta = load_metric_index(args.index, args.device)
    if meta["frame"] != frame_kind:
        raise SystemExit(f"target in {frame_kind!r}, index in {meta['frame']!r}")
    rep = meta["representation"]
    scale = np.asarray(meta["scale_mm_per_unit"], dtype=float)

    split = split_lib.load(preset.split)
    cache = CachedLatents(Path(args.latents) / args.split)
    full = [p for p in cache.patients if p not in cache.index_of]
    subjects = list(args.only) if args.only else [p for p in split.subjects(args.split)
                                                  if p in full]
    partial = [p for p in subjects if p in cache.index_of]
    if partial:
        raise SystemExit(f"{partial} are not cached in full; rollouts need every frame")
    leak = sorted(set(subjects) & set(meta["fitted_on"]))
    if leak:
        raise SystemExit(f"the index was fitted on {len(leak)} of these subjects")
    A_pop = population_linear_map(preset.patients, meta["fitted_on"], frame_kind,
                                  cache=args.population_frame)
    print(f"bank {len(bank_z)} rows; {len(subjects)} subjects with full caches; "
          f"K={Ks}, k={args.k}, h={args.h_mm} mm\npopulation A diag "
          f"{np.round(np.diag(A_pop), 5).tolist()} (1/{np.round(1 / np.diag(A_pop), 1).tolist()} mm)")

    rng = np.random.default_rng(args.seed)
    variants = (["single", "motion", "motion/oracle_frame", "shuffled_action", "zero_motion",
                 "reversed", "repeat_frame", "embedding_mean", "motion/full"]
                + [f"motion/h{s:g}" for s in args.h_sweep])
    err: dict[str, list] = {}
    lvl: dict[str, list] = {}
    ent: dict[str, list] = {}
    lost: dict[str, int] = {}
    lvl_true, owner = [], []

    def record(name, u_hat, true_mm, patient, cents, entropy_bits):
        err.setdefault(name, []).append(canonical_error_mm(u_hat, true_mm, patient, frame_kind))
        lvl.setdefault(name, []).append(lumbar_level(u_hat, cents))
        ent.setdefault(name, []).append(np.asarray(entropy_bits, dtype=float))

    for pid in subjects:
        patient = load_population(str(preset.patients), [pid])[0]
        frame = patient_frame(patient, frame_kind)
        A_pat = np.asarray(getattr(frame, "base", frame).A, dtype=float)[:3, :3]
        cents = lumbar_centroids_u(patient, frame_kind)
        batch = TransitionBatch.load(preset.root / "transitions" / args.split / f"{pid}.npz",
                                     with_images=False)
        eps = episodes_of(batch, args.episodes)
        frames = np.unique(np.concatenate([f for f, _ in eps]))
        row_of = {int(f): i for i, f in enumerate(frames)}
        feats = np.concatenate([
            representation(cache.gather(pid, frames[i:i + args.chunk]).numpy(), rep)
            for i in range(0, len(frames), args.chunk)]).reshape(len(frames), -1)
        qz = metric.embed(feats)
        d, idx = retrieve_neighbours(bank_z, qz, k=args.k, device=args.device, chunk=512)
        w_all = neighbour_weights(d)
        u_all = bank_u[idx]                                    # (F, k, 3)

        # Odometry in world millimetres from the probe's own commands, then the two
        # canonical maps. The shuffle draws from the patient's pool of executed steps.
        world = {}
        for _, cmds in eps:
            for c in cmds:
                key = tuple(np.round(c, 6))
                if key not in world:
                    world[key] = SurfaceCommand.from_array(c).pose(patient.heightmap)[:3, 3]
        all_steps = []
        per_ep = []
        for fr, cmds in eps:
            wpos = np.stack([world[tuple(np.round(c, 6))] for c in cmds])
            dw = np.diff(wpos, axis=0)
            per_ep.append((fr, wpos, (A_pop @ dw.T).T, (A_pat @ dw.T).T))
            all_steps.append((A_pop @ dw.T).T)
        pool = np.concatenate(all_steps)

        n_targets = 0
        for fr, wpos, du_pop, du_pat in per_ep:
            rows = [row_of[int(f)] for f in fr]
            T = len(rows)
            u_true = np.asarray(frame.to_canonical(wpos))
            du_shuf = pool[rng.integers(0, len(pool), len(du_pop))]
            zero = np.zeros_like(du_pop)
            targets = list(range(kmax - 1, T))
            n_targets += len(targets)
            lvl_true.append(lumbar_level(u_true[targets], cents))
            owner.append(np.full(len(targets), pid))

            def window(name, order, du, h=args.h_mm, born=None):
                ru = [u_all[rows[s]] for s in order]
                lk = [w_all[rows[s]] for s in order]
                w, hyp, bad = window_posterior(ru, lk, list(du), scale, h, born=born)
                lost[name] = lost.get(name, 0) + bad
                return w, (w[:, None] * hyp).sum(0)

            for K in Ks:
                tag = f"K{K}"
                for name in variants:
                    if K == 1 and name != "single":
                        continue
                    if K > 1 and name == "single":
                        continue
                    u_hat, H = [], []
                    for t in targets:
                        s0 = t - K + 1
                        fwd = list(range(s0, t + 1))
                        if name == "single":
                            w, u = w_all[rows[t]], (w_all[rows[t]][:, None] * u_all[rows[t]]).sum(0)
                        elif name == "motion":
                            w, u = window(name, fwd, du_pop[s0:t])
                        elif name.startswith("motion/h"):
                            w, u = window(name, fwd, du_pop[s0:t], h=float(name.split("/h")[1]))
                        elif name == "motion/oracle_frame":
                            w, u = window(name, fwd, du_pat[s0:t])
                        elif name == "shuffled_action":
                            w, u = window(name, fwd, du_shuf[s0:t])
                        elif name == "zero_motion":
                            w, u = window(name, fwd, zero[s0:t])
                        elif name == "reversed":
                            # The same frames, the motion told backwards.
                            w, u = window(name, fwd, -du_pop[s0:t][::-1])
                        elif name == "repeat_frame":
                            w, u = window(name, [t] * K, zero[:K - 1])
                        elif name == "motion/full":
                            w, u = window(name, list(range(0, t + 1)), du_pop[:t], born=kmax)
                        elif name == "embedding_mean":
                            continue
                        else:
                            raise SystemExit(name)
                        H.append(posterior_entropy(w[None])[0])
                        u_hat.append(u)
                    if name == "embedding_mean":
                        z = np.stack([qz[[rows[s] for s in range(t - K + 1, t + 1)]].mean(0)
                                      for t in targets])
                        dd, ii = retrieve_neighbours(bank_z, z, k=args.k, device=args.device)
                        u_hat = weighted_coordinates(bank_u, dd, ii)
                        H = posterior_entropy(neighbour_weights(dd))
                    else:
                        u_hat, H = np.stack(u_hat), np.asarray(H)
                    record(f"{name}/{tag}", u_hat, wpos[targets], patient, cents, H)
        print(f"  {pid}: {len(eps)} episodes, {n_targets} targets; single "
              f"{np.median(np.concatenate(err['single/K1'][-len(eps):])):5.1f} mm, motion/K{kmax} "
              f"{np.median(np.concatenate(err[f'motion/K{kmax}'][-len(eps):])):5.1f} mm", flush=True)

    owner = np.concatenate(owner)
    lvl_true = np.concatenate(lvl_true)
    e = {n: np.concatenate(v) for n, v in err.items()}
    blob = {"task": "2b-R1 motion-aligned multi-frame localisation", "split": args.split,
            "frame": frame_kind, "subjects": sorted(set(owner.tolist())),
            "frames": int(len(owner)), "K": Ks, "k": args.k, "h_mm": args.h_mm,
            "bank": {"frames": int(len(bank_z)), "index": str(args.index)},
            "population_A_diag_mm_per_unit": (1 / np.diag(A_pop)).tolist(),
            "methods": {}, "paired": {}, "lost_track": lost}
    for n in e:
        s = summarise(e[n], owner, level_true=lvl_true, level_hat=np.concatenate(lvl[n]),
                      n_boot=args.n_boot, seed=args.seed)
        if n in ent:
            s["entropy_bits_mean"] = float(np.concatenate(ent[n]).mean())
        blob["methods"][n] = s
    single = e["single/K1"]
    for n in e:
        if n == "single/K1":
            continue
        blob["paired"][f"{n} - single/K1"] = paired_difference(
            e[n], single, owner, n_boot=args.n_boot, seed=args.seed)
    for K in Ks:
        if K == 1:
            continue
        for other in ("shuffled_action", "zero_motion", "embedding_mean"):
            blob["paired"][f"motion/K{K} - {other}/K{K}"] = paired_difference(
                e[f"motion/K{K}"], e[f"{other}/K{K}"], owner, n_boot=args.n_boot,
                seed=args.seed)
    blob["gate"] = gate(blob)
    blob["gate"]["passed"] = all(v for k, v in blob["gate"].items() if isinstance(v, bool))
    print(markdown(blob))
    for path, text in ((args.json, json.dumps(blob, indent=2, default=float) + "\n"),
                       (args.md, markdown(blob))):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"-> {path}")


def _ci(s, key, pct=False, digits=1):
    lo, hi = s[f"{key}_ci"]
    f = (lambda v: f"{100 * v:.{digits}f}") if pct else (lambda v: f"{v:.{digits}f}")
    return f"{f(s[key])} [{f(lo)}, {f(hi)}]"


def markdown(blob: dict) -> str:
    m, g = blob["methods"], blob["gate"]
    order = ["single", "motion", "motion/oracle_frame", "motion/full", "shuffled_action",
             "zero_motion", "reversed", "repeat_frame", "embedding_mean"]
    order += sorted({n.rsplit("/K", 1)[0] for n in m if "/h" in n})
    seen, rows = set(), []
    for base in order:
        if base in seen:
            continue
        seen.add(base)
        for K in blob["K"]:
            n = f"{base}/K{K}"
            if n not in m:
                continue
            s = m[n]
            bold = base == "motion"
            lab = f"**`{n}`**" if bold else f"`{n}`"
            rows.append(f"| {lab} | {_ci(s, 'median_mm')} | {s['mean_mm']:.1f} | {s['p90_mm']:.1f} | "
                        + " | ".join(_ci(s, f"recall@{int(r)}mm", pct=True) for r in RECALL_MM)
                        + f" | {_ci(s, 'level_acc', pct=True)} | {s.get('entropy_bits_mean', float('nan')):.2f} |")
    paired = "\n".join(
        f"| `{k}` | {v['mean_of_patient_median_diff_mm']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] | "
        f"{v['patients_improved']}/{v['patients']} | {'yes' if v['significant'] else 'no'} |"
        for k, v in blob["paired"].items())
    checks = "\n".join(f"- {'✅' if v else '❌'} {k.replace('_', ' ')}"
                       for k, v in g.items() if isinstance(v, bool) and k != "passed")
    lost = ", ".join(f"`{k}` {v}" for k, v in sorted(blob["lost_track"].items())) or "none"
    rc = " | ".join(f"R@{int(r)} (%)" for r in RECALL_MM)
    return f"""# Task 2b-R1 — motion-aligned multi-frame localisation, unseen `{blob['split']}` patients

<!-- Generated by scripts/atlas/localise_sequence.py --split {blob['split']}. Do not edit by hand. -->

{blob['frames']:,} target frames from {len(blob['subjects'])} patients' rollout episodes,
every row on the **same** targets (t ≥ {max(blob['K']) - 1} of each episode). Bank of
{blob['bank']['frames']:,} training frames; k = {blob['k']} rows per frame; sensor kernel
h = {blob['h_mm']:g} mm; population map {', '.join(f'{v:.0f}' for v in blob['population_A_diag_mm_per_unit'])} mm per canonical
unit. Error is the posterior mean against the truth, in the query patient's millimetres;
intervals are patient-level bootstrap 95 % over {len(blob['subjects'])} patients.

| row | median (mm) | mean | P90 | {rc} | level acc (%) | entropy bits |
|---|---|---|---|{'---|' * len(RECALL_MM)}---|---|
{chr(10).join(rows)}

## Paired differences on identical frames (negative favours the first row)

| contrast | Δ median (mm) | patients improved | CI excludes 0 |
|---|---|---|---|
{paired}

Uninformative frames (every hypothesis at the sensor floor): {lost}.

## Gate (K = {g['K']})

Gain over a single frame {g['gain_total_mm']:+.1f} mm, of which kinematics {g['gain_kinematic_mm']:+.1f} mm
(`motion - shuffled_action`) and seeing more frames {g['gain_averaging_mm']:+.1f} mm
(`shuffled_action - single`); kinematic share {100 * g['kinematic_share']:.0f} %.

{checks}

**{'PASSED' if g['passed'] else 'FAILED'}.**
"""


if __name__ == "__main__":
    main()
