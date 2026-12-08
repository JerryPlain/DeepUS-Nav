"""Closed-loop navigation on unseen patients: the ladder, one policy at a time.

Offline ranking scores one step from states drawn uniformly. A loop compounds its own
errors and only ever visits the states its own decisions produce, so the two can disagree
and that disagreement is itself a finding. This runs the ladder from `deepusnav.planner`
under one shared budget:

    no_op / random           floors
    oracle_geometry          the environment's own ceiling, told the goal
    image_goal               the published baseline -- ORACLE protocol, needs a goal image
                             rendered from this patient's segmentation
    atlas                    deployable: a coordinate read from the frame, a target that
                             is a training-set statistic, nothing else from this patient
    atlas_oracle_coord       the same cost given true coordinates -- the ceiling of the
                             cost inside a loop, with predictor and read-out removed

**Every model-based policy gets the same candidates.** They are drawn once per episode from
the episode's seed, before any cost sees them, so a difference between two costs is a
difference between the costs.

Usage::

    python scripts/experiments/run_closed_loop.py --policies no_op random oracle_geometry \\
        --patients s0011 s0034 --episodes 5 --device cuda
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.anatomy.atlas import patient_frame
from deepusnav.anatomy.patient import load_population
from deepusnav.envs import NavTask, USNavEnv
from deepusnav.envs.protocol import aggregate, episode_metrics
from deepusnav.models.atlas_probe import load_head, representation
from deepusnav.models.world_model import LatentWorldModel, load_weights
from deepusnav.models.world_model_data import ActionStats, as_unit_interval, letterbox
from deepusnav.modes import get_mode
from deepusnav.atlas.belief import population_linear_map
from deepusnav.models.atlas_probe import load_metric_index
from deepusnav.planner import (
    AtlasCost,
    ActionCEMPolicy,
    BCPolicy,
    AppearanceGoalCost,
    OracleImageRetrievalPolicy,
    RetrievalBeliefPolicy,
    RetrievalCost,
    StagedPolicy,
    WMOdometryBeliefPolicy,
    CEMPlanner,
    FusedCEMPlanner,
    ImageGoalCost,
    LookAheadPolicy,
    NoOdometryBeliefPolicy,
    RawEncoderBeliefPolicy,
    WrongMotionBeliefPolicy,
    NoOpPolicy,
    OracleCoordPolicy,
    OracleGeometryPolicy,
    RandomPolicy,
    run_episode,
)
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.us.reslice import LinearArrayGeometry

MODEL_BASED = ("image_goal", "atlas", "atlas_aux_coord", "atlas_retrieval",
               "image_goal_greedy", "atlas_greedy", "atlas_aux_coord_greedy",
               "atlas_retrieval_greedy",
               # the atlas as the world model's *goal*: a set of L4 views from the bank
               "atlas_goal_image", "atlas_goal_image_greedy",
               # the same appearance cost with the current frame's belief voting on every
               # candidate too, z(C_app) + lambda z(C_geo); lambda=0 is `atlas_goal_image`
               "atlas_goal_image_fused",
               # the retrieval cost aimed at *this patient's* L4 instead of the population
               # target: the cell that makes `image_goal` vs `atlas_retrieval` single-variable
               "atlas_retrieval_patient_target", "atlas_retrieval_patient_target_greedy",
               # coarse by the belief, fine by the appearance goal. `_greedy_coarse` is the
               # archived 2026-09-10 form, whose coarse stage picked among eight fixed
               # candidates; M2 searches its coarse stage with the same CEM the
               # comparator G1 uses, so the pair differs only in the hand-over.
               "atlas_two_stage", "atlas_two_stage_greedy_coarse",
               # the belief with the world model as the candidates' odometry
               "retrieval_belief_wm_odometry", "retrieval_belief_wm_odometry_cem")
#: Task 3A: the retrieval belief (R0 + R1) as a policy, no world model. `_single` is the
#: K=1 control, `_wrong` the shuffled-bank control, `_oracle_frame` the ceiling of the
#: odometry map (the patient's own canonical frame instead of the population mean).
RETRIEVAL = ("retrieval_belief", "retrieval_single", "retrieval_belief_wrong",
             # behaviour cloning: no bank, but the same encoder the index records
             "bc_policy",
             "retrieval_belief_oracle_frame", "atlas_retrieval_oracle_image",
             "atlas_goal_image_oracle_image",
             # the same belief policies searched by CEM instead of eight fixed candidates,
             # so the main table can be read at one planner
             "retrieval_belief_cem", "retrieval_single_cem",
             # the two matched negative controls for `retrieval_belief_cem`, each at the
             # same planner and window so exactly one thing differs: `_wrong_cem` permutes
             # the bank's coordinates (is the gain the anatomical correspondence?) and
             # `_wrong_motion_cem` rotates the canonical motion map (is it correct motion?)
             "retrieval_belief_wrong_cem", "retrieval_belief_wrong_motion_cem",
             # the shuffled-bank control matched to `retrieval_single_cem` instead: one
             # frame, so its ablation shares the selected single-frame controller's baseline.
             # The single-frame motion control is `retrieval_belief_no_odometry_cem`, which
             # at one frame only rotates the candidates' displacements.
             "retrieval_single_wrong_cem", "retrieval_single_raw_cem",
             # the atlas route with proprioception removed: the control the two
             # odometry arms are read against. Not matched to the three-frame belief --
             # it drops to one frame too, because folding needs the motion.
             "retrieval_belief_no_odometry", "retrieval_belief_no_odometry_cem",
             # the two-stage controller with its fine stage replaced by standing still:
             # the control that separates "the world model guides the last 20 mm" from
             # "any hand-over that stops the belief from wandering off the target"
             "atlas_two_stage_stop")
POLICIES = ("no_op", "random", "oracle_geometry", *MODEL_BASED, "atlas_oracle_coord",
            *RETRIEVAL)


def _load_encoder(name: str, device: str):
    """`cache_latents.load_encoder`, which knows how to build V-JEPA's architecture.

    `scripts/` is not a package, and the encoder loader deliberately lives next to the
    caching code that is its only other user; importing it by path keeps one definition
    rather than a second that can drift from the weights it has to fit.
    """
    # `cache_latents.py` sits in `scripts/data/`, not beside this file: the encoder
    # loader deliberately lives next to the caching code that is its only other user, and
    # importing it by path keeps one definition rather than a second that can drift from
    # the weights it has to fit. Resolved from the repository root so moving either script
    # between groups does not silently break the other.
    spec = importlib.util.spec_from_file_location(
        "_cache_latents",
        Path(__file__).resolve().parents[2] / "scripts" / "data" / "cache_latents.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_cache_latents"] = module
    spec.loader.exec_module(module)
    return module.load_encoder(name, device)


def make_encode(model, size, patch, key, device):
    """The environment's frame -> the latent the bank and the world model were built on.

    The frame arrives as the renderer's float [0, 1]; the cached training frames were
    uint8. `as_unit_interval` scales by dtype. The previous version divided the float
    frame by 255 a second time and every model-based policy scored in Task 3 before
    2026-09-10 planned on a black image -- see its docstring.
    """
    seen = {"n": 0}

    @torch.no_grad()
    def encode(obs: np.ndarray) -> torch.Tensor:
        unit = as_unit_interval(obs)
        if seen["n"] == 0:
            # The protocol's smoke check: what the
            # encoder actually receives, printed once, so a near-black frame is seen in
            # the log rather than found in the numbers.
            print(f"encoder input: shape {tuple(unit.shape)} min {float(unit.min()):.3f} "
                  f"mean {float(unit.mean()):.3f} max {float(unit.max()):.3f}", flush=True)
            if float(unit.max()) < 0.05:
                raise SystemExit("encoder input is near-black: the /255 bug is back")
        seen["n"] += 1
        x = letterbox(torch.from_numpy(unit[None]), size, patch)
        return model.forward_features(x.to(device))[key][0].float()
    return encode


def make_predict(wm: LatentWorldModel, stats: ActionStats, device: str):
    @torch.no_grad()
    def predict(z: torch.Tensor, actions: np.ndarray) -> torch.Tensor:
        # Raw policy outputs are what the planner emits; the world model was trained on
        # the *command-unit* actions the environment applies, normalised. Converting here
        # rather than in the planner keeps the planner's action space the env's.
        from deepusnav.probe.surface_cmd import SurfaceDelta
        cmd = np.stack([SurfaceDelta.from_policy(a).as_array() for a in actions])
        a = torch.from_numpy(stats.normalize(cmd)).to(device)
        a = a[:, None].expand(-1, 2, -1)
        window = z[None, None].expand(len(actions), 2, -1, -1)
        return wm(window, a).predicted[:, -1]
    return predict


def make_rollout(wm: LatentWorldModel, stats: ActionStats, device: str):
    """Imagine a whole action sequence and hand back only its final latent.

    What CEM scores is the last imagined frame -- DINO-WM's `objective_fn_last` -- so the
    intermediate ones are dropped here rather than carried out of the model: 300 sequences
    of five 256x1024 frames is 1.6 GB in float32 and none of it is read.
    """
    from deepusnav.probe.surface_cmd import SurfaceDelta

    @torch.no_grad()
    def rollout(z: torch.Tensor, actions: np.ndarray) -> torch.Tensor:
        b, h, _ = actions.shape
        cmd = np.stack([[SurfaceDelta.from_policy(a).as_array() for a in seq]
                        for seq in actions])
        a = torch.from_numpy(stats.normalize(cmd.reshape(-1, 3)).reshape(b, h, 3)
                             ).float().to(device)
        history = z[None, None].expand(b, 1, -1, -1)
        return wm.rollout(history, a)[:, -1]
    return rollout


#: Policies whose name says which planner they use. `image_goal` is the published method --
#: MPC around CEM, as both baselines ship it -- and `image_goal_greedy` is the one-step
#: version, kept as the ablation that says how much of a failure is the planner's.
def build_policy(name: str, args, shared: dict):
    seed = args.seed
    if name == "no_op":
        return NoOpPolicy()
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "oracle_geometry":
        return OracleGeometryPolicy()
    if name == "atlas_oracle_coord":
        def to_canonical(env, poses):
            frame = patient_frame(env.patient, shared["frame_kind"])
            return np.asarray(frame.to_canonical(poses))
        return OracleCoordPolicy(to_canonical=to_canonical, mu=shared["mu"],
                                 scale=shared["scale"], n_candidates=args.candidates,
                                 seed=seed)

    def goal_cost():
        return AppearanceGoalCost(goals=shared["goal_feats"], representation=shared["bank_rep"],
                                  k=args.goal_k, device=args.device)

    def belief(**kw):
        kw.setdefault("window", args.window)
        return RetrievalBeliefPolicy(
            encode=shared["encode"], metric=shared["metric"], bank_z=shared["bank_z"],
            bank_u=shared["bank_u"], representation=shared["bank_rep"], A=shared["A_pop"],
            mu=shared["mu"], scale=shared["scale"], k=args.neighbours,
            h_mm=args.h_mm, n_candidates=args.candidates, seed=seed, device=args.device, **kw)

    if name == "bc_policy":
        return BCPolicy(encode=shared["encode"], head=shared["bc_head"],
                        representation=shared["bank_rep"], device=args.device)
    if name == "atlas_goal_image_oracle_image":
        return OracleImageRetrievalPolicy(encode=shared["encode"], cost=goal_cost(),
                                          n_candidates=args.candidates, seed=seed)
    if name in ("retrieval_belief_cem", "retrieval_single_cem", "retrieval_belief_wrong_cem",
                "retrieval_single_wrong_cem"):
        return ActionCEMPolicy(
            inner=belief(window=1 if name.startswith("retrieval_single") else args.window,
                         shuffle_bank=name.endswith("wrong_cem")),
            num_samples=args.samples, opt_steps=args.opt_steps, topk=args.topk, seed=seed)
    if name == "retrieval_single_raw_cem":
        class IdentityMetric:
            def embed(self, x):
                return np.asarray(x)

        return ActionCEMPolicy(
            inner=RawEncoderBeliefPolicy(
                encode=shared["encode"], metric=IdentityMetric(), bank_z=shared["raw_bank"],
                bank_u=shared["bank_u"], representation=shared["bank_rep"],
                A=shared["A_pop"], mu=shared["mu"], scale=shared["scale"],
                window=1, k=args.neighbours, h_mm=args.h_mm,
                n_candidates=args.candidates, seed=seed, device=args.device,
                raw_bank_cosine=shared["raw_bank"]),
            num_samples=args.samples, opt_steps=args.opt_steps, topk=args.topk, seed=seed)
    if name == "retrieval_belief_wrong_motion_cem":
        return ActionCEMPolicy(
            inner=WrongMotionBeliefPolicy(
                encode=shared["encode"], metric=shared["metric"], bank_z=shared["bank_z"],
                bank_u=shared["bank_u"], representation=shared["bank_rep"],
                A=shared["A_pop"], mu=shared["mu"], scale=shared["scale"],
                window=args.window, k=args.neighbours, h_mm=args.h_mm,
                n_candidates=args.candidates, seed=seed, device=args.device),
            num_samples=args.samples, opt_steps=args.opt_steps, topk=args.topk, seed=seed)
    if name in ("retrieval_belief_no_odometry", "retrieval_belief_no_odometry_cem"):
        inner = NoOdometryBeliefPolicy(
            encode=shared["encode"], metric=shared["metric"], bank_z=shared["bank_z"],
            bank_u=shared["bank_u"], representation=shared["bank_rep"], A=shared["A_pop"],
            mu=shared["mu"], scale=shared["scale"], window=1, k=args.neighbours,
            h_mm=args.h_mm, n_candidates=args.candidates, seed=seed, device=args.device)
        if name.endswith("_cem"):
            return ActionCEMPolicy(inner=inner, num_samples=args.samples,
                                   opt_steps=args.opt_steps, topk=args.topk, seed=seed)
        return inner
    if name in ("retrieval_belief_wm_odometry", "retrieval_belief_wm_odometry_cem"):
        inner = WMOdometryBeliefPolicy(
            encode=shared["encode"], metric=shared["metric"], bank_z=shared["bank_z"],
            bank_u=shared["bank_u"], representation=shared["bank_rep"], A=shared["A_pop"],
            mu=shared["mu"], scale=shared["scale"], window=args.window, k=args.neighbours,
            h_mm=args.h_mm, n_candidates=args.candidates, seed=seed, device=args.device,
            predict=shared["predict"], chunk=args.chunk)
        if name.endswith("_cem"):
            return ActionCEMPolicy(inner=inner, num_samples=args.samples,
                                   opt_steps=args.opt_steps, topk=args.topk, seed=seed)
        return inner
    if name == "atlas_goal_image_fused":
        # Same CEM, same appearance cost and same belief as `atlas_goal_image` and
        # `retrieval_belief_cem` respectively; the only new thing is that both score
        # every candidate. Built like the generic `CEMPlanner` below so lambda=0 is it.
        return FusedCEMPlanner(encode=shared["encode"], rollout=shared["rollout"],
                               make_cost=lambda env: goal_cost(), horizon=args.horizon,
                               num_samples=args.samples, opt_steps=args.opt_steps,
                               topk=args.topk, n_taken_actions=args.taken,
                               momentum=args.momentum, chunk=args.chunk, seed=seed,
                               belief=belief(), lam=args.fuse_lambda)
    if name == "atlas_two_stage_stop":
        # `atlas_two_stage` exactly -- the same CEM-searched three-frame belief, the same
        # hand-over on its own expected distance -- except that past `switch_mm` the probe
        # stands still instead of handing control to the world model. The belief keeps
        # updating every frame, so a drift back out re-engages the coarse stage, as it does
        # in the two-stage row. No world model is loaded.
        coarse = ActionCEMPolicy(inner=belief(), num_samples=args.samples,
                                 opt_steps=args.opt_steps, topk=args.topk, seed=seed)
        return StagedPolicy(coarse=coarse, fine=NoOpPolicy(), switch_mm=args.switch_mm)
    if name in ("atlas_two_stage", "atlas_two_stage_greedy_coarse"):
        fine = CEMPlanner(encode=shared["encode"], rollout=shared["rollout"],
                          make_cost=lambda env: goal_cost(), horizon=args.horizon,
                          num_samples=args.samples, opt_steps=args.opt_steps,
                          topk=args.topk, n_taken_actions=args.taken,
                          momentum=args.momentum, chunk=args.chunk, seed=seed)
        coarse = belief()
        if name == "atlas_two_stage":
            # The comparator this row is read against (`retrieval_belief_cem`) searches its
            # actions with CEM. With eight fixed candidates in the coarse stage the pair
            # would differ in the planner as well as in the hand-over, and the M2 - G1
            # contrast would not be single-variable.
            coarse = ActionCEMPolicy(inner=coarse, num_samples=args.samples,
                                     opt_steps=args.opt_steps, topk=args.topk, seed=seed)
        return StagedPolicy(coarse=coarse, fine=fine, switch_mm=args.switch_mm)
    if name == "atlas_retrieval_oracle_image":
        return OracleImageRetrievalPolicy(
            encode=shared["encode"],
            cost=RetrievalCost(metric=shared["metric"], bank_z=shared["bank_z"],
                               bank_u=shared["bank_u"], representation=shared["bank_rep"],
                               mu=shared["mu"], scale=shared["scale"], k=args.neighbours,
                               device=args.device),
            n_candidates=args.candidates, seed=seed)
    if name in RETRIEVAL:
        A = shared["A_pop"]
        if name == "retrieval_belief_oracle_frame":
            # Read at reset time from the episode's patient: a ceiling, not a method.
            class _OracleFrame(RetrievalBeliefPolicy):
                def reset(self, env):
                    frame = patient_frame(env.patient, shared["frame_kind"])
                    self.A = np.asarray(getattr(frame, "base", frame).A, dtype=float)[:3, :3]
                    super().reset(env)
            cls = _OracleFrame
        else:
            cls = RetrievalBeliefPolicy
        return cls(encode=shared["encode"], metric=shared["metric"],
                   bank_z=shared["bank_z"], bank_u=shared["bank_u"],
                   representation=shared["bank_rep"], A=A, mu=shared["mu"],
                   scale=shared["scale"],
                   window=1 if name == "retrieval_single" else args.window,
                   k=args.neighbours, h_mm=args.h_mm, n_candidates=args.candidates,
                   seed=seed, shuffle_bank=(name == "retrieval_belief_wrong"),
                   device=args.device)

    if name in ("image_goal", "image_goal_greedy"):
        def make_cost(env):
            # Rendered from this patient's own segmentation: ORACLE protocol.
            #
            # **With the episode's own imaging parameters.** The environment draws an
            # appearance once per episode; a goal rendered under the renderer's base
            # settings instead would differ from every frame the policy sees in gain,
            # dynamic range and PSF as well as in position, and the cost cannot separate
            # those. Until 2026-09-12 this arm rendered with `randomize=False` while the
            # episodes randomised, so its latent distance carried an appearance offset
            # that had nothing to do with where the probe was, and the row understated
            # what a patient-specific goal can do. This arm exists to be an upper bound,
            # so it is given the most favourable version: the same appearance, leaving
            # position as the only difference.
            cfg = ImagingConfig(geometry=shared["geometry"], randomize=False,
                                device="cpu")
            goal = env.task.goal_command(env.patient, shared["geometry"])
            image, _ = render_view(env.patient, goal.pose(env.patient.heightmap), cfg,
                                   params=env._params, with_labels=False,
                                   rng=np.random.default_rng(args.seed))
            z = shared["encode"](image).cpu().numpy()
            return ImageGoalCost(z_goal=shared["norm"](z))
        cost_of = make_cost
    elif name in ("atlas", "atlas_greedy"):
        def make_cost(env):
            head = shared["head"]
            kind = shared["rep"]

            def cost(z_hat: np.ndarray) -> np.ndarray:
                # `LookAheadPolicy` already converted; a second `.cpu()` here would be a
                # second place that has to know where the model lives.
                feats = representation(z_hat, kind)
                return AtlasCost(head=head, mu=shared["mu"],
                                 scale=shared["scale"])(feats)
            return cost
        cost_of = make_cost
    elif name in ("atlas_goal_image", "atlas_goal_image_greedy"):
        cost_of = lambda env: goal_cost()
    elif name in ("atlas_retrieval_patient_target", "atlas_retrieval_patient_target_greedy"):
        # **Not deployable, and that is the point.** `image_goal` is given a goal rendered
        # from this patient's own segmentation while `atlas_retrieval` is given the
        # population target, which sits 26 mm from the patient's own L4 -- so the pair
        # differs in the goal *and* in the cost. This row hands the retrieval cost the
        # same patient-specific goal, in its own coordinates, leaving the cost as the only
        # difference. It bounds what the retrieval read-out could do with a perfect target.
        def make_cost(env):
            frame = patient_frame(env.patient, shared["frame_kind"])
            goal = env.task.goal_command(env.patient, shared["geometry"])
            mu = np.asarray(frame.to_canonical(goal.pose(env.patient.heightmap)[:3, 3]))
            return RetrievalCost(metric=shared["metric"], bank_z=shared["bank_z"],
                                 bank_u=shared["bank_u"], representation=shared["bank_rep"],
                                 mu=mu, scale=shared["scale"], k=args.neighbours,
                                 device=args.device)
        cost_of = make_cost
    elif name in ("atlas_retrieval", "atlas_retrieval_greedy"):
        # **The atlas as an index, queried with the imagined frame.** Same checkpoint and
        # planner as `image_goal`; only the cost differs -- so the pair says what the
        # atlas adds to the world model, and against `retrieval_belief` what the world
        # model adds to the atlas.
        def make_cost(env):
            return RetrievalCost(metric=shared["metric"], bank_z=shared["bank_z"],
                                 bank_u=shared["bank_u"], representation=shared["bank_rep"],
                                 mu=shared["mu"], scale=shared["scale"],
                                 k=args.neighbours, device=args.device)
        cost_of = make_cost
    elif name in ("atlas_aux_coord", "atlas_aux_coord_greedy"):
        # **The atlas inside the world model.** Same cost as `atlas` -- millimetres from
        # the read-out coordinate to the population target -- but the coordinate comes
        # from the predictor's *own* head, trained jointly with it (`--aux-coord`), rather
        # than from a separate head fitted afterwards on a frozen representation. Both the
        # predictor and the read-out therefore come from one checkpoint, which is what
        # makes this an integration rather than a post-processing step.
        def make_cost(env):
            head, device = shared["m3_head"], args.device

            def cost(z_hat) -> np.ndarray:
                # CEM hands a device tensor and the greedy ablation hands numpy; the head
                # wants ``(B, T, P, D)`` either way, so the frame axis is added here.
                z = torch.as_tensor(np.asarray(z_hat) if isinstance(z_hat, np.ndarray)
                                    else z_hat).to(device)
                u = head.predict(z[:, None])[:, 0].cpu().numpy()
                return np.linalg.norm((u - shared["mu"]) * shared["scale"], axis=1)
            return cost
        cost_of = make_cost
    else:
        raise SystemExit(f"unknown policy {name!r}")

    if name.endswith("_greedy"):
        return LookAheadPolicy(encode=shared["encode"], predict=shared["predict"],
                               make_cost=cost_of, n_candidates=args.candidates, seed=seed)
    return CEMPlanner(encode=shared["encode"], rollout=shared["rollout"],
                      make_cost=cost_of, horizon=args.horizon,
                      num_samples=args.samples, opt_steps=args.opt_steps,
                      topk=args.topk, n_taken_actions=args.taken,
                      momentum=args.momentum, chunk=args.chunk, seed=seed)


#: The Step 1 protocol as one token. The CEM
#: constants are DINO-WM's own `conf/plan_*.yaml`, frozen across models and deliberately
#: not tuned on test; `taken=1` re-plans on every real frame; 80 steps covers the region's
#: longest axis (~195 mm at 3 mm per axis per step, ~65 steps) with margin; `seed 0` plus
#: `episodes 3` *is* the start set, because `run_episode` reseeds from `seed + 1000 * ep`.
#:
#: This is a preset, not a change of defaults. The bare defaults stay at DINO-WM's
#: published H=5 planning config, so an archived command line keeps meaning what it meant
#: when it was run -- a default that silently re-interprets old commands is worse than a
#: long one. `--protocol` is applied through `set_defaults`, so any flag given explicitly
#: after it still wins.
_STEP1 = dict(horizon=1, samples=300, opt_steps=10, topk=30, taken=1,
              episodes=3, steps=80, seed=0)
PROTOCOLS = {
    "step1-val": dict(_STEP1, split="val", n_patients=42),
    "step1-test": dict(_STEP1, split="test", n_patients=83),
}


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--protocol", choices=sorted(PROTOCOLS), default=None)
    preset = pre.parse_known_args()[0].protocol

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=sorted(PROTOCOLS), default=None,
                    help="fix the frozen Step 1 protocol in one token: horizon 1, "
                         "samples 300, opt-steps 10, topk 30, taken 1, episodes 3, "
                         "steps 80, seed 0, and the split's patient count. Explicit "
                         "flags still override it.")
    ap.add_argument("--policies", nargs="*", default=list(POLICIES), choices=POLICIES)
    ap.add_argument("--mode", default="main")
    ap.add_argument("--split", default="val")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--n-patients", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--candidates", type=int, default=8,
                    help="only the `_greedy` ablations use this")
    # CEM, defaulted to DINO-WM's published configuration (`conf/plan_*.yaml`); both of our
    # checkpoints were trained with its recipe. V-JEPA 2-AC's own values, for reference,
    # are horizon 2, 400 samples, topk 10, momentum 0.15.
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--opt-steps", type=int, default=10)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--taken", type=int, default=5, help="DINO-WM `n_taken_actions`")
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("results/grid/fast__vjepa2_vitl__dino_wm.pt"))
    ap.add_argument("--head", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__n250.pt"))
    ap.add_argument("--atlas-target", type=Path,
                    default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--index", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"),
                    help="the metric head and its bank, for the retrieval policies")
    ap.add_argument("--window", type=int, default=3, help="frames in the belief (R1's K)")
    ap.add_argument("--neighbours", type=int, default=32, help="bank rows per frame")
    ap.add_argument("--h-mm", type=float, default=10.0, help="sensor kernel width")
    ap.add_argument("--goal-radius-mm", type=float, default=15.0,
                    help="bank frames within this distance of mu_L4 form the appearance goal set")
    ap.add_argument("--goal-k", type=int, default=5, help="nearest goal exemplars averaged")
    ap.add_argument("--goal-feats", type=Path, default=None,
                    help="the appearance goal set as an .npy (rows x 16384), e.g. the released "
                         "checkpoints/atlas/goal_feats_15mm.npy; default: rebuilt from the "
                         "index's feature cache with --goal-radius-mm")
    ap.add_argument("--fuse-lambda", type=float, default=1.0,
                    help="atlas_goal_image_fused: weight of the standardised belief term "
                         "against the standardised appearance term; 0 is atlas_goal_image")
    ap.add_argument("--switch-mm", type=float, default=30.0,
                    help="two-stage: hand over to the appearance goal under this expected distance")
    ap.add_argument("--population-frame", type=Path,
                    default=Path("results/atlas/population_frame_spine_cpr.json"))
    ap.add_argument("--atlas-dir", type=Path, default=None,
                    help="a folder holding metric_index.pt, atlas_target.json and "
                         "population_frame.json -- sets --index, --atlas-target and "
                         "--population-frame together, so a deployment passes one path "
                         "instead of three that have to agree")
    ap.add_argument("--bc-head", type=Path, default=Path("results/bc/vjepa2_vitl__grid4x4__bc.pt"),
                    help="bc_policy: the head written by scripts/train/train_bc_policy.py")
    ap.add_argument("--motion-noise-mm", type=float, default=0.0,
                    help="sd (mm, per translation axis) of the executed motion's deviation "
                         "from the command; the policy is shown the commanded pose")
    ap.add_argument("--motion-noise-rad", type=float, default=0.0,
                    help="sd (rad) of the executed rotation's deviation from the command")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--dump-commands", type=Path, default=None,
                    help="directory to save each episode's (steps+1, 3) command trace")
    if preset is not None:
        ap.set_defaults(**PROTOCOLS[preset])
    args = ap.parse_args()
    if preset is not None:
        fixed = PROTOCOLS[preset]
        shown = " ".join(f"{k}={getattr(args, k)}" for k in sorted(fixed))
        changed = [k for k in fixed if getattr(args, k) != fixed[k]]
        print(f"protocol {preset}: {shown}"
              + (f"  (overridden: {', '.join(sorted(changed))})" if changed else ""),
              flush=True)
    if args.atlas_dir is not None:
        # The three files a retrieval policy needs. The metric index alone is not enough:
        # `mu`/`scale` come from the atlas target, and `A` is averaged over the training
        # patients' own manifests, so a machine without the training set cannot rebuild
        # it at all -- it has to be shipped.
        names = ("metric_index.pt", "atlas_target.json", "population_frame.json")
        missing = [n for n in names if not (args.atlas_dir / n).exists()]
        if missing:
            raise SystemExit(f"{args.atlas_dir} is missing {', '.join(missing)}")
        args.index, args.atlas_target, args.population_frame = (
            args.atlas_dir / n for n in names)

    preset = get_mode(args.mode)
    split = split_lib.load(preset.split)
    subjects = args.patients or split.subjects(args.split)[:args.n_patients]
    print(f"{len(subjects)} patients from {args.split}: {' '.join(subjects)}", flush=True)

    target = json.loads(args.atlas_target.read_text())
    if "scale_mm_per_unit" not in target:
        # This defaulted to ones, which is not a mild approximation: the canonical frame
        # runs about 348 mm per unit laterally against 166 along the spine, so an
        # isotropic distance in canonical units ranks by a different metric than the task
        # measures. A default that silently changes what is being optimised is worse than
        # a missing file.
        raise SystemExit(
            f"{args.atlas_target} has no `scale_mm_per_unit` -- it was written before the "
            "field existed. Re-run scripts/experiments/atlas_target.py.")
    shared = {
        "mu": np.asarray(target["mu"], dtype=float),
        "scale": np.asarray(target["scale_mm_per_unit"], dtype=float),
        "frame_kind": target["frame"],
        "geometry": LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200),
    }
    leaked = sorted(set(subjects) & set(target["subjects"]))
    if leaked:
        raise SystemExit(f"the atlas target was built with {len(leaked)} of these patients")

    needs_model = any(p in MODEL_BASED for p in args.policies)
    if needs_model:
        blob = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        wm = LatentWorldModel(**blob["config"]).to(args.device)
        load_weights(wm, blob["state_dict"])
        wm.eval()
        enc, size, patch, key = _load_encoder(blob["encoder"], args.device)
        shared["encode"] = make_encode(enc, size, patch, key, args.device)
        stats = ActionStats.from_dict(blob["action_stats"])
        shared["predict"] = make_predict(wm, stats, args.device)
        shared["rollout"] = make_rollout(wm, stats, args.device)
        # V-JEPA 2-AC layer-norms both sides before comparing; DINO-WM's is the identity.
        shared["norm"] = lambda z: wm._norm(torch.as_tensor(np.asarray(z))).numpy()
    if any(p.startswith("atlas_aux_coord") for p in args.policies):
        if wm.coord_head is None:
            raise SystemExit(
                f"{args.checkpoint} has no coordinate head, so `atlas_aux_coord` has nothing to "
                "plan with. Pass an M3 checkpoint (train_world_model.py --aux-coord).")
        if blob.get("coord_frame") != shared["frame_kind"]:
            raise SystemExit(
                f"the M3 head speaks {blob.get('coord_frame')!r} but the atlas target is "
                f"in {shared['frame_kind']!r}; the same three floats name a different "
                "place in each.")
        leaked = sorted(set(subjects) & set(blob.get("fitted_on") or []))
        if leaked:
            raise SystemExit(
                f"the M3 predictor was trained on {len(leaked)} of these {len(subjects)} "
                "patients")
        shared["m3_head"] = wm.coord_head
    if any(p in RETRIEVAL or p.startswith(("atlas_retrieval", "atlas_goal_image",
                                          "atlas_two_stage", "retrieval_belief_wm"))
           for p in args.policies):
        metric, bank_z, bank_u, meta = load_metric_index(args.index, args.device)
        if meta["frame"] != shared["frame_kind"]:
            raise SystemExit(f"index is in {meta['frame']}, target in {shared['frame_kind']}")
        leaked = sorted(set(subjects) & set(meta["fitted_on"]))
        if leaked:
            raise SystemExit(f"the metric index was fitted on {len(leaked)} of these patients")
        shared.update(metric=metric, bank_z=bank_z, bank_u=bank_u,
                      bank_rep=meta["representation"])
        if "retrieval_single_raw_cem" in args.policies:
            for key in ("features", "bank_rows"):
                if key not in meta:
                    raise SystemExit(f"{args.index} does not record {key} for raw retrieval")
            raw_features = np.load(str(meta["features"]) + ".x.npy", mmap_mode="r")
            raw_rows = np.asarray(meta["bank_rows"], dtype=np.int64)
            if len(raw_rows) != len(bank_u):
                raise SystemExit("raw feature rows and Atlas bank coordinates do not match")
            raw = np.asarray(raw_features[raw_rows], dtype=np.float32)
            raw_bank = torch.as_tensor(raw, dtype=torch.float32, device=args.device)
            raw_bank.div_(torch.linalg.vector_norm(raw_bank, dim=1, keepdim=True)
                          .clamp_min_(1e-12))
            shared["raw_bank"] = raw_bank
            print(f"raw encoder bank: {tuple(raw_bank.shape)} on {args.device}", flush=True)
        shared["A_pop"] = population_linear_map(preset.patients, meta["fitted_on"],
                                                shared["frame_kind"],
                                                cache=args.population_frame)
        if any(p.startswith(("atlas_goal_image", "atlas_two_stage")) for p in args.policies):
            # The appearance goal set: the bank's own pooled features for the rows that
            # lie within `--goal-radius-mm` of the population target, from the cache the
            # index was built from. Many patients' L4 views, none of them this patient's.
            near = np.linalg.norm((bank_u - shared["mu"]) * shared["scale"], axis=1) <= args.goal_radius_mm
            owners = np.asarray(meta["bank_owner"])[near]
            if args.goal_feats is not None:
                # The same rows, saved once (scripts/atlas/export_goal_set.py), so a run does
                # not need the 3.3 GB feature cache the index was built from.
                shared["goal_feats"] = np.asarray(np.load(args.goal_feats), dtype=np.float32)
                if len(shared["goal_feats"]) != int(near.sum()):
                    raise SystemExit(f"{args.goal_feats} has {len(shared['goal_feats'])} rows, the "
                                     f"{args.goal_radius_mm:g}-mm rule selects {int(near.sum())}")
            else:
                x = np.load(str(meta["features"]) + ".x.npy", mmap_mode="r")
                rows = np.asarray(meta["bank_rows"])[near]
                shared["goal_feats"] = np.asarray(x[np.sort(rows)], dtype=np.float32)
            print(f"appearance goal set: {int(near.sum())} bank frames within {args.goal_radius_mm:g} mm "
                  f"of mu_L4 from {len(np.unique(owners))} training patients", flush=True)
        if "encode" not in shared:
            # No world model in the loop: the encoder comes from the index's record of
            # which one built its bank, so a query can never be embedded by another.
            enc, size, patch, key = _load_encoder(meta["encoder"], args.device)
            shared["encode"] = make_encode(enc, size, patch, key, args.device)
        elif blob["encoder"] != meta["encoder"]:
            raise SystemExit(f"the checkpoint encodes with {blob['encoder']} and the index "
                             f"was built with {meta['encoder']}")
    if "atlas" in args.policies:
        head, meta = load_head(args.head, args.device)
        if meta["frame"] != shared["frame_kind"]:
            raise SystemExit(f"head is in {meta['frame']}, target in {shared['frame_kind']}")
        shared["head"], shared["rep"] = head, meta["representation"]

    if "bc_policy" in args.policies:
        from deepusnav.models.bc_policy import load_bc_head
        head, bc_meta = load_bc_head(args.bc_head, args.device)
        if bc_meta["representation"] != shared["bank_rep"] or bc_meta["encoder"] != meta["encoder"]:
            raise SystemExit(f"the BC head reads {bc_meta['encoder']}/{bc_meta['representation']}, "
                             f"the encoder here is {meta['encoder']}/{shared['bank_rep']}")
        leaked = sorted(set(subjects) & (set(bc_meta["fitted_on"]) | set(bc_meta["early_stop_on"])))
        if leaked:
            raise SystemExit(f"the BC head was fitted on {len(leaked)} of these patients")
        shared["bc_head"] = head

    patients = load_population(str(preset.patients), subjects)
    task = NavTask(max_steps=args.steps, motion_noise_mm=args.motion_noise_mm,
                   motion_noise_rad=args.motion_noise_rad)
    cfg = ImagingConfig(geometry=shared["geometry"], device="cpu")
    env = USNavEnv(patients, task, imaging=cfg, seed=args.seed)

    # **Every finished episode is written before the next one starts.** A closed-loop run
    # is hours long and an episode is minutes; a job that dies at hour nine with nothing on
    # disk has thrown away fifty episodes that were complete. So each one goes to a ledger
    # beside `--json` as soon as it ends, keyed by (policy, patient, episode), and a rerun
    # with the same arguments skips what the ledger already holds. The final JSON is then
    # an aggregate *of the ledger*, so a resumed run and an uninterrupted one produce the
    # same file from the same episodes.
    ledger = args.json.with_suffix(".episodes.jsonl") if args.json else None
    done: dict[tuple, dict] = {}
    if ledger and ledger.exists():
        for line in ledger.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[(rec["policy"], rec["patient"], rec["episode"])] = rec["metrics"]
        print(f"resuming: {len(done)} episodes already in {ledger}", flush=True)

    out: dict = {}
    for name in args.policies:
        rows = []
        for pid in subjects:
            for ep in range(args.episodes):
                key = (name, pid, ep)
                if key in done:
                    rows.append(done[key])
                    continue
                policy = build_policy(name, args, shared)
                t0 = time.perf_counter()
                trace, commands = run_episode(env, policy, pid, max_steps=args.steps,
                                              seed=args.seed + 1000 * ep)
                wall = time.perf_counter() - t0
                metrics = episode_metrics(trace)
                # Wall time per environment step, planning and rendering included: the
                # runtime column of the results tables. Rendering is common to every
                # policy, so a difference between rows is the planner's.
                metrics["ours_wall_s_per_step"] = wall / max(1, len(trace.reward) - 1)
                # Which stage acted, for `atlas_two_stage`. Without it a null contrast
                # against the world-model-free ablation cannot be read: a fine stage that
                # almost never fires explains the null by itself, and that is a different
                # finding from one that fires often and adds nothing.
                stages = getattr(policy, "stage", None)
                if stages:
                    metrics["ours_fine_stage_frac"] = float(np.mean(stages))
                    first = int(np.argmax(stages)) if any(stages) else -1
                    metrics["ours_first_fine_step"] = first
                if args.dump_commands:
                    # The probe command per step, which the metrics summarise away. It is
                    # what says whether a bad final error is a planner that steered wrong
                    # or one that drove into a bound and stayed: `alpha` is clamped to
                    # `NAV_RANGE`, and the goal sits on its upper edge, so a run pinned
                    # there scores a rotation error of exactly zero for free.
                    args.dump_commands.mkdir(parents=True, exist_ok=True)
                    np.save(args.dump_commands / f"{name}__{pid}__ep{ep}.npy", commands)
                rows.append(metrics)
                if ledger:
                    ledger.parent.mkdir(parents=True, exist_ok=True)
                    with ledger.open("a") as f:
                        f.write(json.dumps({"policy": name, "patient": pid, "episode": ep,
                                            "metrics": metrics}, default=float) + "\n")
                        f.flush()
        out[name] = aggregate(rows)
        s = out[name]
        best = float(np.mean([r["ours_best_pos_error_mm"] for r in rows]))
        gain = float(np.mean([r["ours_improvement_mm"] for r in rows]))
        # Ordered by what the number can be held to. `best` and the two success tiers say
        # whether the policy ever navigated; `level` whether L4 was in the last frame at
        # all. `final` is SonoGym's own metric and comes after, because on its own it
        # rewards standing still: `no_op` scores the mean initial error there and reaches
        # nothing. `improvement` is initial minus final, positive is progress, and is
        # exactly zero for `no_op` by construction.
        ret = s.get("ours_retention@30mm")
        print(f"{name:>20}  best {best:6.1f} mm  "
              f"succ@10 {100 * s['ours_success@10mm']:5.1f}%  "
              f"succ@20 {100 * s['ours_success@20mm']:5.1f}%  "
              f"hit@30 {100 * s['ours_success@30mm']:5.1f}%  "
              f"retain {100 * ret if ret is not None else float('nan'):5.1f}%  "
              f"level {100 * s['ours_level_success']:5.1f}%  |  "
              f"sonogym final {s['sonogym_final_pos_error_mm']['mean']:6.1f} mm  "
              f"rot {s['sonogym_final_rot_error_deg']['mean']:5.1f} deg  "
              f"gain {gain:+6.1f} mm  ({len(rows)} ep)", flush=True)

    if args.json:
        # **What produced this file, in the file.** A closed-loop number means nothing
        # without the checkpoint and the planner constants behind it, and the horizon
        # sweep at H=1 and H=2 was written before this existed -- so which weights those
        # two rows used is now unrecoverable from anything but a matching re-run. One key,
        # underscored so a policy name can never collide with it.
        out["__run__"] = {k: (str(v) if isinstance(v, Path) else v)
                          for k, v in sorted(vars(args).items()) if k != "json"}
        out["__run__"]["subjects"] = list(subjects)
        # Frames reached the encoder in [0, 1]. Runs without this key were scored before
        # the double /255 was found and their model-based rows are void.
        out["__run__"]["encode_fixed"] = True
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
