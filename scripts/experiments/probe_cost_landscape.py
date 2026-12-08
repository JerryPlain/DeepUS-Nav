"""Does the appearance cost fall as the probe nears the target? -- the shape of the
landscape a fine stage would have to descend.

    PYTHONPATH=src python scripts/experiments/probe_cost_landscape.py \
        --split val --n-patients 42 --states 60 \
        --json results/runs/val/cost_landscape.json

**Not a policy and not a closed loop.** States are drawn from the navigable surface, each
frame is rendered by the simulator, and the costs are read off it. The true distance to the
patient's own L4 comes from the evaluator, so this is analysis; the curves it produces
decide whether a fine stage is worth building at all before anything about the cost is
changed.

Three curves, all as a function of the true distance to that patient's L4 target:

``appearance``
    The deployable cost the fine stage would use: mean distance from the frame's
    ``grid4x4`` features to its ``k`` nearest of the population L4 exemplars. Two things
    make it suspect and this is what checks them. Appearance is a *cross-patient* signal
    here -- within a patient the same features retrieve to about 4 mm, across patients to
    about 80 -- and the exemplars are spread through a ball of roughly the radius the fine
    stage would have to resolve inside, so the cost may be flat exactly where a gradient is
    needed.
``oracle_image``
    The same arithmetic against a goal image rendered from *this* patient's own
    segmentation. Not deployable; it is the ceiling. If even this is flat, appearance
    cannot drive a fine stage however the goal is chosen, and the answer does not depend on
    the population set.
``retrieval``
    The position cost the coarse stage already uses, on the same states -- the contrast
    that says position has a gradient where appearance does not.

Reported per distance bin, aggregated patient-first: within a patient the states in a bin
are averaged, then the median across patients, with the patient count beside it. Each cost
is standardised within a patient before aggregation, because their units differ and a
patient whose latents happen to be large would otherwise dominate the mean.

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
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.envs.usnav_env import NavTask, USNavEnv
from deepusnav.models.atlas_probe import (load_metric_index, neighbour_weights,
                                          representation, retrieve_neighbours)
from deepusnav.modes import get_mode
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import sample_command
from deepusnav.us.reslice import LinearArrayGeometry

BINS = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 55), (55, 200))


def _encoder(name: str, device: str):
    spec = importlib.util.spec_from_file_location("cache_latents", "scripts/data/cache_latents.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.load_encoder(name, device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-patients", type=int, default=42)
    ap.add_argument("--states", type=int, default=60, help="sampled commands per patient")
    ap.add_argument("--index", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"))
    ap.add_argument("--atlas-target", type=Path, default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--goal-radius-mm", type=float, default=15.0)
    ap.add_argument("--goal-k", type=int, default=5)
    ap.add_argument("--neighbours", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    preset = get_mode("main")
    subjects = split_lib.load(preset.split).subjects(args.split)[:args.n_patients]
    target = json.loads(args.atlas_target.read_text())
    leaked = sorted(set(subjects) & set(target["subjects"]))
    if leaked:
        raise SystemExit(f"the atlas target was built with {len(leaked)} of these patients")
    mu = np.asarray(target["mu"], dtype=float)
    scale = np.asarray(target["scale_mm_per_unit"], dtype=float)

    metric, bank_z, bank_u, meta = load_metric_index(args.index, args.device)
    if sorted(set(subjects) & set(meta["fitted_on"])):
        raise SystemExit("the metric index was fitted on some of these patients")
    bank_z, bank_u = np.asarray(bank_z), np.asarray(bank_u)
    rep = meta["representation"]
    x = np.load(str(meta["features"]) + ".x.npy", mmap_mode="r")
    near = np.linalg.norm((bank_u - mu) * scale, axis=1) <= args.goal_radius_mm
    rows = np.asarray(meta["bank_rows"])[near]
    goals = torch.as_tensor(np.asarray(x[np.sort(rows)], dtype=np.float32), device=args.device)
    print(f"appearance goal set: {len(rows)} frames within {args.goal_radius_mm:g} mm, "
          f"k={args.goal_k}", flush=True)

    enc, size, patch, key = _encoder(meta["encoder"], args.device)
    from deepusnav.models.world_model_data import as_unit_interval, letterbox

    @torch.no_grad()
    def embed(obs: np.ndarray) -> np.ndarray:
        unit = as_unit_interval(obs)
        z = enc.forward_features(letterbox(torch.from_numpy(unit[None]), size, patch).to(args.device))[key][0]
        return representation(z.float().cpu().numpy()[None], rep).reshape(1, -1)

    def appearance(feat: np.ndarray, goal_set: torch.Tensor, k: int) -> float:
        f = torch.as_tensor(feat, dtype=torch.float32, device=args.device)
        d = torch.cdist(f, goal_set)
        return float(d.topk(min(k, goal_set.shape[0]), dim=1, largest=False).values.mean())

    def retrieval(feat: np.ndarray) -> float:
        d, i = retrieve_neighbours(bank_z, metric.embed(feat), k=args.neighbours, device=args.device)
        dist = np.linalg.norm((bank_u[i] - mu) * scale, axis=2)
        return float((neighbour_weights(d) * dist).sum(axis=1)[0])

    geometry = LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)
    cfg = ImagingConfig(geometry=geometry, randomize=False, device="cpu")
    task = NavTask()
    rng = np.random.default_rng(args.seed)
    per_patient: dict[str, dict[str, list]] = {}

    for n, pid in enumerate(subjects):
        patients = load_population(str(preset.patients), [pid])
        env = USNavEnv(patients, task, imaging=ImagingConfig(geometry=geometry, randomize=False,
                                                            device=args.device), seed=args.seed)
        env.rng = np.random.default_rng(args.seed)
        env.reset(patient_id=pid)
        patient = env.patient
        # The patient's own goal image: oracle, and the ceiling for any appearance cost.
        goal_cmd = task.goal_command(patient, geometry)
        goal_img, _ = render_view(patient, goal_cmd.pose(patient.heightmap), cfg,
                                  with_labels=False, rng=np.random.default_rng(args.seed))
        goal_feat = torch.as_tensor(embed(goal_img), dtype=torch.float32, device=args.device)

        bounds = task.init_bounds_for(patient)
        rec = {"d": [], "appearance": [], "oracle_image": [], "retrieval": []}
        for _ in range(args.states):
            cmd = sample_command(patient.heightmap, rng, bounds)
            obs, info = env.reset(patient_id=pid, command=cmd)
            f = embed(obs)
            rec["d"].append(float(info.pos_error_mm))
            rec["appearance"].append(appearance(f, goals, args.goal_k))
            rec["oracle_image"].append(appearance(f, goal_feat, 1))
            rec["retrieval"].append(retrieval(f))
        per_patient[pid] = rec
        if n % 5 == 0:
            print(f"  {n + 1}/{len(subjects)} {pid}", flush=True)

    out = {"bins": [list(b) for b in BINS], "curves": {}, "n_patients": len(per_patient),
           "goal_radius_mm": args.goal_radius_mm, "goal_k": args.goal_k, "states": args.states}
    lines = [f"Cost against true distance to the patient's own L4 ({len(per_patient)} {args.split} patients, "
             f"{args.states} states each). Each cost standardised within a patient, so a value is "
             "in units of that patient's own spread; lower should mean closer.", "",
             "| cost | " + " | ".join(f"{lo}-{hi}" for lo, hi in BINS) + " |",
             "|---|" + "---:|" * len(BINS)]
    for name in ("appearance", "oracle_image", "retrieval"):
        cells, series = [], {}
        for b in BINS:
            per = {}
            for pid, rec in per_patient.items():
                d = np.asarray(rec["d"]); c = np.asarray(rec[name], dtype=float)
                s = (d >= b[0]) & (d < b[1])
                if s.sum():
                    z = (c - c.mean()) / (c.std() + 1e-9)
                    per[pid] = float(z[s].mean())
            series[f"{b[0]}-{b[1]}"] = {"median": (float(np.median(list(per.values()))) if per else None),
                                        "patients": len(per)}
            cells.append(f"{np.median(list(per.values())):+.2f}({len(per)})" if len(per) >= 8 else "     -")
        out["curves"][name] = series
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    # Spearman between cost and true distance, within patient then across
    lines += ["", "Within-patient Spearman between cost and true distance (median across patients):", ""]
    for name in ("appearance", "oracle_image", "retrieval"):
        rs = []
        for rec in per_patient.values():
            d = np.asarray(rec["d"]); c = np.asarray(rec[name], dtype=float)
            if len(d) > 5:
                rs.append(np.corrcoef(np.argsort(np.argsort(d)), np.argsort(np.argsort(c)))[0, 1])
        if not rs:
            out["curves"][name]["spearman_median"] = None
            lines.append(f"  {name:14s} -   (no patient had enough states)")
            continue
        out["curves"][name]["spearman_median"] = float(np.median(rs))
        lines.append(f"  {name:14s} {np.median(rs):+.2f}   "
                     f"(p10 {np.percentile(rs, 10):+.2f}, p90 {np.percentile(rs, 90):+.2f}, n={len(rs)})")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        args.json.with_suffix(".md").write_text(text)


if __name__ == "__main__":
    main()
