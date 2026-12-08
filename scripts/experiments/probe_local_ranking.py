"""Inside the neighbourhood, can the appearance cost rank actions? -- the gate on the fine stage.

    PYTHONPATH=src python scripts/experiments/probe_local_ranking.py \
        --split val --n-patients 42 --lo 10 --hi 30 \
        --json results/runs/val/local_ranking.json

**Not a policy.** States are chosen by their true distance to the patient's own L4, which
only the evaluator knows, and every candidate's successor is rendered by the simulator
rather than imagined. That is deliberate: scoring the *true* successor bounds what any
predictor could achieve through this cost, so a failure here is the cost's and not the
world model's.

For each state whose true error lies in ``[lo, hi]`` mm, the same fixed candidate actions
are applied, the simulator renders each successor, and the frozen appearance cost ranks
them. The label is the successor's true error. Reported per patient, then across:

``auc``
    Probability that the cost puts the closer of a random pair of candidates first.
    Chance is 0.5. This is the headline: it asks only for an ordering, which is all a
    planner needs.
``spearman``
    Rank correlation between cost and the successor's true error, over all candidates of a
    state, averaged within the patient.
``regret_mm``
    True error of the cost's top choice minus that of the best candidate. Zero is perfect;
    the random baseline is what an arbitrary pick loses.
``chosen_delta_mm``
    Mean change in true error produced by the cost's choice. Negative means it closes.

The oracle-image arm repeats all of it against a goal image rendered from this patient's
own segmentation. If the population set is at chance and the oracle arm is not, the fine
stage needs patient-specific appearance, which deployment does not have; if both are at
chance, appearance cannot drive a fine stage at this scale at all.

**The imaging parameters must be fixed.** `env.reset()` redraws the appearance parameters on
every call, whereas a real episode draws them once and keeps them throughout; a probe that draws
once per state folds appearance variance into the cost, and that variance has nothing to do with
position. Worse, the oracle goal image is rendered with fixed parameters, so that arm would
measure "the distance to an image rendered under different imaging settings", while the
population set would gain from spanning all the parameters. Here the environment and the goal
image share one `randomize=False` configuration: every frame has the same appearance and only
the speckle changes from frame to frame. This setting *favours* the appearance cost, so a
conclusion that the cost is still weak under it is conservative.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from deepusnav import splits as split_lib
from deepusnav.anatomy.patient import load_population
from deepusnav.envs.usnav_env import NavTask, USNavEnv
from deepusnav.models.atlas_probe import load_metric_index, representation
from deepusnav.modes import get_mode
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import SurfaceDelta, sample_command
from deepusnav.us.reslice import LinearArrayGeometry


def pairwise_auc(cost: np.ndarray, truth: np.ndarray) -> float:
    """P(cost orders a random pair the way truth does), ties counted as half."""
    n, good, total = len(cost), 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            if truth[i] == truth[j]:
                continue
            total += 1
            if cost[i] == cost[j]:
                good += 0.5
            elif (cost[i] < cost[j]) == (truth[i] < truth[j]):
                good += 1
    return good / total if total else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-patients", type=int, default=42)
    ap.add_argument("--states", type=int, default=15, help="qualifying states per patient")
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--chain", type=int, default=1,
                    help="consecutive steps per candidate: one action held for `chain` steps. "
                         "The cost landscape has a gradient at ~15-20 mm and none at the 3-6 mm "
                         "a single step moves, so this is the knob that asks whether the "
                         "appearance cost can rank *coarser* moves -- the only route left for a "
                         "world model here, as a look-ahead planner rather than a fine controller.")
    ap.add_argument("--lo", type=float, default=10.0)
    ap.add_argument("--hi", type=float, default=30.0)
    ap.add_argument("--index", type=Path, default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"))
    ap.add_argument("--atlas-target", type=Path, default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--goal-radius-mm", type=float, default=15.0)
    ap.add_argument("--goal-k", type=int, default=5)
    ap.add_argument("--tries", type=int, default=400, help="command draws per patient when hunting states")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    preset = get_mode("main")
    subjects = split_lib.load(preset.split).subjects(args.split)[:args.n_patients]
    target = json.loads(args.atlas_target.read_text())
    if sorted(set(subjects) & set(target["subjects"])):
        raise SystemExit("the atlas target was built with some of these patients")
    mu = np.asarray(target["mu"], float); scale = np.asarray(target["scale_mm_per_unit"], float)
    _, bank_z, bank_u, meta = load_metric_index(args.index, args.device)
    if sorted(set(subjects) & set(meta["fitted_on"])):
        raise SystemExit("the metric index was fitted on some of these patients")
    rep = meta["representation"]
    x = np.load(str(meta["features"]) + ".x.npy", mmap_mode="r")
    near = np.linalg.norm((np.asarray(bank_u) - mu) * scale, axis=1) <= args.goal_radius_mm
    rows = np.asarray(meta["bank_rows"])[near]
    goals = torch.as_tensor(np.asarray(x[np.sort(rows)], dtype=np.float32), device=args.device)
    print(f"goal set {len(rows)} frames, k={args.goal_k}; states with true error in "
          f"[{args.lo:g}, {args.hi:g}] mm", flush=True)

    spec = importlib.util.spec_from_file_location("cache_latents", "scripts/data/cache_latents.py")
    cl = importlib.util.module_from_spec(spec); spec.loader.exec_module(cl)
    enc, size, patch, key = cl.load_encoder(meta["encoder"], args.device)
    from deepusnav.models.world_model_data import as_unit_interval, letterbox

    @torch.no_grad()
    def feat(obs: np.ndarray) -> np.ndarray:
        z = enc.forward_features(letterbox(torch.from_numpy(as_unit_interval(obs)[None]), size, patch)
                                 .to(args.device))[key][0]
        return representation(z.float().cpu().numpy()[None], rep).reshape(1, -1)

    def cost_to(f: np.ndarray, goal_set: torch.Tensor, k: int) -> float:
        t = torch.as_tensor(f, dtype=torch.float32, device=args.device)
        return float(torch.cdist(t, goal_set).topk(min(k, goal_set.shape[0]), dim=1,
                                                   largest=False).values.mean())

    geometry = LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)
    cfg = ImagingConfig(geometry=geometry, randomize=False, device="cpu")
    task = NavTask()
    rng = np.random.default_rng(args.seed)
    actions = rng.uniform(-1.0, 1.0, (args.candidates, 3)); actions[0] = 0.0
    rows_out = []

    for n, pid in enumerate(subjects):
        patients = load_population(str(preset.patients), [pid])
        env = USNavEnv(patients, task, imaging=ImagingConfig(geometry=geometry, randomize=False,
                                                            device=args.device), seed=args.seed)
        env.rng = np.random.default_rng(args.seed)
        env.reset(patient_id=pid)
        patient = env.patient
        goal_cmd = task.goal_command(patient, geometry)
        gimg, _ = render_view(patient, goal_cmd.pose(patient.heightmap), cfg, with_labels=False,
                              rng=np.random.default_rng(args.seed))
        gfeat = torch.as_tensor(feat(gimg), dtype=torch.float32, device=args.device)
        bounds = task.init_bounds_for(patient)
        per = {"auc": [], "auc_oracle": [], "spearman": [], "regret_mm": [], "regret_random_mm": [],
               "chosen_delta_mm": [], "best_delta_mm": []}
        found = 0
        for _ in range(args.tries):
            if found >= args.states:
                break
            # `sample_command` retries until the draw lands on a place the surface model
            # can build a probe frame at; a raw uniform draw inside the command rectangle
            # can fall off the torso, where `pose` raises on a degenerate normal.
            cmd = sample_command(patient.heightmap, rng, bounds)
            _, info = env.reset(patient_id=pid, command=cmd)
            if not (args.lo <= info.pos_error_mm <= args.hi):
                continue
            e0 = float(info.pos_error_mm)
            if args.chain == 1:
                outs = env.look_ahead(actions)
            else:
                # One action held for `chain` steps, applied in sequence from the same
                # start and then rolled back -- what a planner that commits to a direction
                # for several steps would actually produce.
                outs = []
                saved = env._cmd
                for a in actions:
                    env._cmd = saved
                    for _ in range(args.chain):
                        env._cmd = env._move(env._cmd, SurfaceDelta.from_policy(
                            a, env.task.action_scale, env.task.max_action))
                    outs.append(env._observe())
                env._cmd = saved
            truth = np.array([float(i2.pos_error_mm) for _, i2 in outs])
            feats = [feat(o) for o, _ in outs]
            c_pop = np.array([cost_to(f, goals, args.goal_k) for f in feats])
            c_or = np.array([cost_to(f, gfeat, 1) for f in feats])
            per["auc"].append(pairwise_auc(c_pop, truth))
            per["auc_oracle"].append(pairwise_auc(c_or, truth))
            r = np.argsort(np.argsort(c_pop)); t = np.argsort(np.argsort(truth))
            per["spearman"].append(float(np.corrcoef(r, t)[0, 1]))
            pick = int(np.argmin(c_pop))
            per["regret_mm"].append(float(truth[pick] - truth.min()))
            per["regret_random_mm"].append(float(truth.mean() - truth.min()))
            per["chosen_delta_mm"].append(float(truth[pick] - e0))
            per["best_delta_mm"].append(float(truth.min() - e0))
            found += 1
        if found:
            rows_out.append({"patient": pid, "states": found,
                             **{k: float(np.nanmean(v)) for k, v in per.items()}})
        if n % 5 == 0:
            print(f"  {n + 1}/{len(subjects)} {pid}: {found} states", flush=True)

    def boot(vals, n_boot=2000, seed=0):
        v = np.asarray(vals, float); r = np.random.default_rng(seed)
        m = v[r.integers(0, len(v), (n_boot, len(v)))].mean(1)
        return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    L = [f"Local action ranking on **true rendered successors**, {len(rows_out)} {args.split} patients, "
         f"states with true error in [{args.lo:g}, {args.hi:g}] mm, {args.candidates} candidates each, "
         f"each held for {args.chain} step(s).", "",
         "| quantity | mean | 95% CI | reads against |", "|---|---:|---:|---|"]
    summary = {}
    for k, ref in (("auc", "chance 0.500"), ("auc_oracle", "chance 0.500"), ("spearman", "0"),
                   ("regret_mm", "regret_random_mm below"), ("regret_random_mm", "an arbitrary pick"),
                   ("chosen_delta_mm", "best_delta_mm below"), ("best_delta_mm", "the best candidate")):
        m, lo, hi = boot([r[k] for r in rows_out])
        summary[k] = {"mean": m, "lo": lo, "hi": hi}
        L.append(f"| {k} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {ref} |")
    gate = summary["auc"]["lo"] > 0.5
    L += ["", f"**Gate: {'PASS' if gate else 'FAIL'}** -- the population-set AUC's 95 % CI "
          f"{'excludes' if gate else 'includes'} 0.5.",
          "", "If the population arm is at chance and the oracle-image arm is not, the fine stage "
          "needs patient-specific appearance, which deployment does not have. If both are at chance, "
          "appearance cannot rank actions at this scale however the goal is chosen."]
    text = "\n".join(L) + "\n"
    print("\n" + text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"summary": summary, "gate_pass": bool(gate),
                                         "per_patient": rows_out, "lo": args.lo, "hi": args.hi,
                                         "candidates": args.candidates, "chain": args.chain}, indent=2) + "\n")
        args.json.with_suffix(".md").write_text(text)


if __name__ == "__main__":
    main()
