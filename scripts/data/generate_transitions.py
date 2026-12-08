"""Generate world-model transitions with safe debug/full CLI presets.

Each shard holds both edge kinds: contiguous rollouts, which the temporal baselines
slide a window along, and branched counterfactuals, which the one-step ranker reads
as sets. Neither substitutes for the other -- see `deepusnav.envs.generate`.

Examples::

    python scripts/data/generate_transitions.py --mode debug --subjects train
    python scripts/data/generate_transitions.py --mode main --subjects train --shard 0/16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepusnav.anatomy.patient import load_population
from deepusnav.envs import (
    NavTask,
    USNavEnv,
    generate_patient,
    generation_manifest,
)
from deepusnav.modes import MODES, get_mode
from deepusnav.probe.imaging import ImagingConfig
from deepusnav.splits import digest
from deepusnav.splits import load as load_split
from deepusnav.us.reslice import LinearArrayGeometry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug",
                    help="safe preset; default: debug")
    ap.add_argument("--subjects", choices=("train", "val", "test", "dev", "all"),
                    default="train")
    ap.add_argument("--patients", type=Path, default=None, help="override mode preset")
    ap.add_argument("--split", type=Path, default=None, help="override mode preset")
    ap.add_argument("--out", type=Path, default=None,
                    help="override <mode root>/transitions/<subjects>")
    ap.add_argument("--states", type=int, default=None,
                    help="states/patient (debug: 20; full: 20000)")
    ap.add_argument("--k", type=int, default=None,
                    help="actions/state (debug: 4; full: 8; minimum: 2)")
    ap.add_argument("--episodes", type=int, default=None,
                    help="rollout episodes/patient (debug: 4; full: 100); 0 disables")
    ap.add_argument("--episode-len", type=int, default=None,
                    help="steps per rollout episode (debug: 16; full: 50)")
    ap.add_argument("--target", default="vertebrae_L4")
    ap.add_argument("--pitch-mm", type=float, default=0.5)
    ap.add_argument("--width-px", type=int, default=150)
    ap.add_argument("--depth-px", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--shard", default="0/1", help="k/n for array jobs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    preset = get_mode(args.mode)
    patients_path = args.patients or preset.patients
    split_path = args.split or preset.split
    out = args.out or preset.root / "transitions" / args.subjects
    states = args.states if args.states is not None else preset.states_per_patient
    actions = args.k if args.k is not None else preset.actions_per_state
    episodes = (args.episodes if args.episodes is not None
                else preset.episodes_per_patient)
    episode_len = (args.episode_len if args.episode_len is not None
                   else preset.episode_length)
    if states < 1:
        ap.error("--states must be >= 1")
    if actions < 2:
        ap.error("--k must be >= 2 for counterfactual branches")
    if episodes < 0 or episode_len < 0:
        ap.error("--episodes and --episode-len must be >= 0")
    if bool(episodes) != bool(episode_len):
        ap.error("--episodes and --episode-len must be set or cleared together")

    population = load_population(patients_path)
    if not population:
        raise SystemExit(f"no prepared patients under {patients_path}")
    split = load_split(split_path)
    wanted = set(split.subjects(args.subjects))
    population = [patient for patient in population if patient.pid in wanted]
    missing = wanted - {patient.pid for patient in population}
    if missing:
        raise SystemExit(f"split references missing patients: {sorted(missing)}")

    shard_index, shard_count = (int(value) for value in args.shard.split("/"))
    if not 0 <= shard_index < shard_count:
        ap.error("--shard must satisfy 0 <= k < n")
    mine = sorted(patient.pid for patient in population)[shard_index::shard_count]
    print(f"mode={args.mode} subjects={args.subjects} patients={len(population)} "
          f"states/patient={states} K={actions} "
          f"episodes/patient={episodes}x{episode_len}")

    cfg = ImagingConfig(
        geometry=LinearArrayGeometry(pitch_mm=args.pitch_mm, n_lat=args.width_px,
                                     n_ax=args.depth_px),
        randomize=not args.no_randomize,
        device=args.device,
    )
    # An episode may not be longer than the environment would let it run.
    task = NavTask(target=args.target, max_steps=max(NavTask.max_steps, episode_len))
    env = USNavEnv(population, task, imaging=cfg, seed=args.seed)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for index, pid in enumerate(mine):
        batch = generate_patient(env, pid, n_states=states, k_actions=actions,
                                 n_episodes=episodes, episode_len=episode_len,
                                 seed=args.seed + 1000 * index, progress=True)
        batch.save(out / f"{pid}.npz")
        counts[pid] = len(batch)
        print(f"{pid}: {len(batch)} transitions "
              f"({int(batch.is_rollout.sum())} rollout, {int(batch.is_branch.sum())} "
              f"branch), {len(batch.images)} frames")

    # The manifest is what makes two shards comparable: without the renderer settings
    # and the commit that produced them, a train set and a test set generated a month
    # apart cannot be shown to share a distribution, and the cross-patient claim rests
    # on their doing so.
    meta = generation_manifest(
        env,
        run={
            "mode": args.mode, "subjects": args.subjects,
            "shard": f"{shard_index}of{shard_count}", "seed": args.seed,
        },
        sampling={
            "states": states, "k_actions": actions,
            "episodes": episodes, "episode_len": episode_len,
        },
        split={"path": str(split_path), "digest": digest(split), "counts": counts},
    )
    (out / f"meta_{shard_index}of{shard_count}.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(f"{sum(counts.values())} transitions -> {out}")


if __name__ == "__main__":
    main()
