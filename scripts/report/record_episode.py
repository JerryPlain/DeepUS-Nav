"""Record closed-loop episodes frame by frame, for the trailer and the demo page.

Runs `scripts/experiments/run_closed_loop.py` unchanged -- the same arguments, policies,
seeds and environment -- with its episode loop replaced by one that also keeps what the
controller saw and decided at every step:

- the simulated B-mode frame the policy was given, and the label slice under it;
- the probe pose (4 x 4, world mm), the command state (x, z, alpha) and the true error;
- the controller's own readout: for the atlas, the belief's estimated position in the
  canonical spine frame, its expected distance to the population L4 target, and the
  hypotheses behind both (the retrieved atlas frames' canonical positions and weights,
  ``hyp_u`` and ``hyp_w``); for the world model, the lowest goal cost the planner found.

Nothing here changes what the policy does; the recorded trace is checked against the
episode's metrics. One npz per (policy, patient, episode) goes to ``--record-dir``.

    python scripts/report/record_episode.py --record-dir results/episodes --only s0940:1 -- \\
        --protocol step1-test --atlas-dir checkpoints/atlas \\
        --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \\
        --window 3 --neighbours 32 --h-mm 10 --goal-radius-mm 15 --goal-k 5 \\
        --policies retrieval_single_cem atlas_goal_image --patients s0940 --episodes 2

``--only patient:episode`` (repeatable) keeps those episodes and skips the others: the
start pose depends only on the episode index, so episode 1 is reproduced without
running episode 0 first.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import run_closed_loop as rcl

from deepusnav.envs.protocol import EpisodeTrace

#: What a paused episode has to carry to the next process: the environment's state
#: (besides its random generator) and the CEM planner's. Everything else -- the patient,
#: the models, the goal set -- is rebuilt identically from the arguments.
ENV_STATE = ("_goal", "_cmd", "_nominal", "_params", "_step", "_distance")
POLICY_STATE = ("_queue", "_warm", "last")
#: the atlas's single-step posterior is stored with this many hypotheses (``--neighbours``)
HYPOTHESES = 32


def _inner(policy):
    """The belief policy inside a CEM wrapper, or the policy itself."""
    return getattr(policy, "inner", policy)


def _atlas_readout(policy, mu, scale):
    """(u_hat, expected distance in mm) of the single-step posterior, or NaNs.

    The same quantities the robot console shows: the posterior-weighted mean of the
    retrieved bank coordinates, and the expected distance of the *whole* posterior to
    the target (not the distance of its mean, which can fall on L4 when the neighbours
    split between L3 and L5).
    """
    inner = _inner(policy)
    hist = getattr(inner, "history", None)
    if not hist:
        return np.full(3, np.nan), np.nan
    rows_u, w, _ = hist[-1]
    w = np.asarray(w, dtype=float)
    w = w / max(w.sum(), 1e-12)
    rows_u = np.asarray(rows_u, dtype=float)
    u_hat = (w[:, None] * rows_u).sum(0)
    expected = float((w * np.linalg.norm((rows_u - mu) * scale, axis=1)).sum())
    return u_hat, expected


def _atlas_hypotheses(policy, k: int = HYPOTHESES):
    """The single-step posterior itself: ``k`` canonical positions and their normalised
    weights, padded with NaN (and cut to ``k``) so every step stores the same shape."""
    u, w = np.full((k, 3), np.nan), np.full(k, np.nan)
    hist = getattr(_inner(policy), "history", None)
    if hist:
        rows_u, weights, _ = hist[-1]
        rows_u, weights = np.asarray(rows_u, float)[:k], np.asarray(weights, float)[:k]
        u[:len(rows_u)], w[:len(weights)] = rows_u, weights / max(weights.sum(), 1e-12)
    return u, w


def recording_run_episode(record_dir: Path, only: set, shared_ref: dict, chunk: int = 0):
    def run_episode(env, policy, patient_id, *, max_steps=100, seed=None):
        ep = (seed - shared_ref["seed"]) // 1000 if seed is not None else 0
        if only and (patient_id, ep) not in only:
            # Not asked for: a one-step trace keeps the caller's bookkeeping intact.
            env.rng = np.random.default_rng(seed)
            obs, info = env.reset(patient_id=patient_id)
            trace = EpisodeTrace()
            trace.record(info, 0.0, env.patient.target(env.task.target).label_id)
            return trace, np.asarray(info.command, dtype=float)[None]

        if seed is not None:
            env.rng = np.random.default_rng(seed)
        obs, info = env.reset(patient_id=patient_id)
        policy.reset(env)
        target_label = env.patient.target(env.task.target).label_id
        trace = EpisodeTrace()
        trace.record(info, 0.0, target_label)
        mu, scale = shared_ref.get("mu"), shared_ref.get("scale")
        rec = {k: [] for k in ("frame", "labels", "pose", "command", "goal", "err", "err_xy",
                               "u_hat", "expected_mm", "hyp_u", "hyp_w", "wm_cost")}

        def keep(obs, info, policy, acted):
            o = np.asarray(obs)
            if o.dtype != np.uint8:
                o = np.clip(np.round(255 * o), 0, 255).astype(np.uint8)
            rec["frame"].append(o.squeeze())
            lab = info.labels if info.labels is not None else np.zeros(o.squeeze().shape, np.uint8)
            rec["labels"].append(np.asarray(lab, dtype=np.uint8))
            rec["pose"].append(np.asarray(info.pose, dtype=float))
            rec["command"].append(np.asarray(info.command, dtype=float))
            rec["goal"].append(np.asarray(info.goal, dtype=float))
            rec["err"].append(float(info.pos_error_mm))
            rec["err_xy"].append(np.asarray(info.pos_error_xy_mm if info.pos_error_xy_mm is not None
                                            else [np.nan, np.nan], dtype=float))
            if acted and mu is not None:
                u, e = _atlas_readout(policy, mu, scale)
            else:
                u, e = np.full(3, np.nan), np.nan
            rec["u_hat"].append(u)
            rec["expected_mm"].append(e)
            hu, hw = _atlas_hypotheses(policy) if acted and mu is not None else (
                np.full((HYPOTHESES, 3), np.nan), np.full(HYPOTHESES, np.nan))
            rec["hyp_u"].append(hu)
            rec["hyp_w"].append(hw)
            last = getattr(policy, "last", None)
            rec["wm_cost"].append(float(last) if acted and np.ndim(last) == 0 and last is not None
                                  else np.nan)

        commands = [np.asarray(info.command, dtype=float)]
        name = shared_ref["policy_name"]
        state_file = record_dir / ".state" / f"{name}__{patient_id}__ep{ep}.pkl"
        done = 0
        if chunk and state_file.exists():
            # Resume exactly where the previous process stopped: the environment's and the
            # planner's state are small, everything heavy is rebuilt identically.
            st = pickle.loads(state_file.read_bytes())
            for k, v in st["env"].items():
                setattr(env, k, v)
            env.rng.bit_generator.state = st["env_rng"]
            for k, v in st["policy"].items():
                setattr(policy, k, v)
            policy._rng.bit_generator.state = st["policy_rng"]
            rec, trace, commands, done = st["rec"], st["trace"], st["commands"], st["done"]
            obs, info = env._observe()
            print(f"resumed {state_file.name} at step {done}", flush=True)
        pending_obs, pending_info = obs, info
        ran, finished = 0, False
        while done < max_steps and not (chunk and ran >= chunk):
            action = policy.act(obs, info)
            # The readout belongs to the frame the policy just acted on.
            keep(pending_obs, pending_info, policy, acted=True)
            obs, reward, terminated, truncated, info = env.step(action)
            trace.record(info, reward, target_label)
            commands.append(np.asarray(info.command, dtype=float))
            pending_obs, pending_info = obs, info
            done, ran = done + 1, ran + 1
            if terminated or truncated:
                finished = True
                break
        finished = finished or done >= max_steps
        if not finished:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_bytes(pickle.dumps({
                "env": {k: getattr(env, k) for k in ENV_STATE},
                "env_rng": env.rng.bit_generator.state,
                "policy": {k: getattr(policy, k) for k in POLICY_STATE},
                "policy_rng": policy._rng.bit_generator.state,
                "rec": rec, "trace": trace, "commands": commands, "done": done}))
            print(f"paused at step {done}; state in {state_file}", flush=True)
            return trace, np.stack(commands)
        keep(pending_obs, pending_info, policy, acted=False)

        out = record_dir / f"{name}__{patient_id}__ep{ep}.npz"
        record_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out, **{k: np.stack(v) for k, v in rec.items()},
            target_label=target_label, patient=patient_id, episode=ep, policy=name,
            mu=np.asarray(mu if mu is not None else np.full(3, np.nan), dtype=float),
            scale=np.asarray(scale if scale is not None else np.full(3, np.nan), dtype=float))
        state_file.unlink(missing_ok=True)
        print(f"recorded {out} ({len(rec['frame'])} frames, final error {rec['err'][-1]:.1f} mm)",
              flush=True)
        return trace, np.stack(commands)

    return run_episode


def main() -> None:
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        mine, theirs = argv[:cut], argv[cut + 1:]
    else:
        mine, theirs = argv, []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record-dir", type=Path, required=True)
    ap.add_argument("--only", action="append", default=[], metavar="PATIENT:EPISODE")
    ap.add_argument("--chunk-steps", type=int, default=0,
                    help="stop after this many steps and save the state; the next run with the "
                         "same arguments resumes (world-model CEM policies only)")
    args = ap.parse_args(mine)
    only = {(s.split(":")[0], int(s.split(":")[1])) for s in args.only}

    # Carry what the readout needs out of `main` without changing it: the policy name is
    # read from the build call, and the target from the shared dict it is given.
    shared_ref: dict = {"seed": 0}
    build = rcl.build_policy

    def build_policy(name, a, shared):
        shared_ref.update(policy_name=name, seed=a.seed, mu=shared.get("mu"),
                          scale=shared.get("scale"))
        return build(name, a, shared)

    rcl.build_policy = build_policy
    rcl.run_episode = recording_run_episode(args.record_dir, only, shared_ref, args.chunk_steps)
    sys.argv = [sys.argv[0], *theirs]
    rcl.main()


if __name__ == "__main__":
    main()
