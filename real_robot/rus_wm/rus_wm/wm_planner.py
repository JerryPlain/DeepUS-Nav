"""The world-model route's goal costs and planners, as the reference implementation runs them.

Ported from ``deepusnav/planner.py`` and ``scripts/experiments/run_closed_loop.py`` so
the rig plans with the same arithmetic the simulated world-model runs were scored with:

* :class:`AppearanceGoalCost` -- the deployable goal (``atlas_goal_image``): distance in
  the bank's pooled ``grid4x4`` feature space from an imagined frame to the ``k`` nearest
  of the bank frames that lie within 15 mm of the population L4.  Many patients' L4 views,
  none of them this one's.
* :class:`ImageGoalCost` -- the published baselines' goal (``image_goal``): latent
  distance to one picture of the target.  In simulation that picture is rendered from the
  patient's own segmentation, which makes every number from it an **oracle** figure; on
  the rig the picture can only be one the operator took at L4, which is the same protocol.
* :class:`GreedyPlanner` -- ``LookAheadPolicy``: eight random candidates plus no-op, drawn
  once from the seed, imagine each one step, take the best (the ``_greedy`` rows).
* :class:`CEMPlanner` -- MPC around the cross-entropy method with DINO-WM's constants
  (horizon 5, 300 samples, 10 optimisation steps, top-30, ``n_taken_actions`` 5), scoring
  the *final* imagined frame, warm-starting from the tail of the previous plan.  The main
  world-model rows.

Nothing here knows about ROS.  The world model is reached through two callables --
``predict`` for one step and ``rollout`` for a sequence -- so the planners can be tested
against a fake model and the node supplies the real one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .surface_motion import ACTION_SCALE, MAX_ACTION


# ------------------------------------------------------------------ actions ----
def command_from_raw(raw: np.ndarray) -> np.ndarray:
    """Raw policy output in ``[-1, 1]^3`` -> the command the environment applies.

    ``SurfaceDelta.from_policy``: scale, then clamp.  The world model was trained on these
    command-unit actions, normalised; the planner searches in raw units.  Same arithmetic
    as :meth:`rus_wm.surface_motion.SurfaceMotionModel.command_delta`, kept next to the
    planners that need it so a caller without a motion model can still convert.
    """
    a = np.asarray(raw, dtype=np.float32)
    return np.clip(a * np.asarray(ACTION_SCALE, np.float32),
                   -np.asarray(MAX_ACTION, np.float32), np.asarray(MAX_ACTION, np.float32))


# --------------------------------------------------------------------- costs ----
def grid4x4(tokens):
    """``(N, P, D)`` patch tokens -> ``(N, 16 * D)``: the bank's pooled representation.

    The same reshape as ``deepusnav.models.atlas_probe.representation(kind="grid4x4")``
    and :meth:`AtlasRuntime._grid4x4`, on a torch tensor.
    """
    n, p, d = tokens.shape
    side = int(round(p ** 0.5))
    if side * side != p or side % 4:
        raise ValueError(f"cannot pool {p} patch tokens into a 4x4 grid")
    return (tokens.reshape(n, side, side, d)
                  .reshape(n, 4, side // 4, 4, side // 4, d)
                  .mean(dim=(2, 4))
                  .reshape(n, -1))


def check_goal_set(goal_dim: int, feature_dim: int, encoder: str, goal_source: str) -> None:
    """Refuse a goal set built from another encoder before a run, not during one.

    ``goal_feats_15mm.npy`` is 16 x 1024 = 16384 wide because it was pooled from
    ``vjepa2_vitl`` features -- the same encoder the atlas index was built over.  The
    DINO-WM checkpoint that sits on ``dinov2_vits14`` pools to 16 x 384 = 6144.  The two
    checkpoints are the same recipe over different frozen encoders, so it is easy to
    reach for the wrong pair; a ``cdist`` between them would raise on the first tick with
    a shape error that says nothing about why.
    """
    if goal_dim != 16 * feature_dim:
        raise ValueError(
            f"the appearance goal set ({goal_source}) is {goal_dim}-d, but this world "
            f"model's grid4x4 feature is 16 x {feature_dim} = {16 * feature_dim}-d "
            f"(encoder {encoder}). The set was pooled from another encoder's features. "
            "The goal set belongs to the vjepa2_vitl checkpoint "
            "(vjepa2_dino_wm_main.pt, model:=vjepa); run that one, or run this one with "
            "wm_goal=image and a goal picture taken at L4 -- which is the oracle protocol.")


@dataclass
class AppearanceGoalCost:
    """Distance to the nearest ``k`` of many L4 views, in the pooled feature space.

    ``goals`` is ``(G, F)`` on the device the imagined latents live on; ``__call__`` takes
    ``(N, P, D)`` imagined tokens and returns ``(N,)`` costs, as the reference does.
    """

    goals: object                  # torch (G, F)
    k: int = 5

    def __call__(self, z_hat) -> np.ndarray:
        import torch
        f = grid4x4(z_hat).to(self.goals.dtype)
        d = torch.cdist(f, self.goals)
        return d.topk(min(self.k, self.goals.shape[0]), dim=1, largest=False).values.mean(1) \
                .detach().cpu().numpy()

    def describe(self) -> dict:
        return {"kind": "appearance goal set", "exemplars": int(self.goals.shape[0]),
                "feature_dim": int(self.goals.shape[1]), "k": int(self.k)}


@dataclass
class ImageGoalCost:
    """Latent distance to one goal picture -- the oracle protocol's cost."""

    z_goal: object                 # torch (P, D)

    def __call__(self, z_hat) -> np.ndarray:
        import torch
        n = z_hat.shape[0]
        diff = z_hat.reshape(n, -1) - self.z_goal.reshape(1, -1)
        return torch.linalg.vector_norm(diff, dim=1).detach().cpu().numpy()

    def describe(self) -> dict:
        return {"kind": "single goal picture (oracle protocol)",
                "latent": list(int(v) for v in self.z_goal.shape)}


# ------------------------------------------------------------------ planners ----
@dataclass
class GreedyPlanner:
    """``LookAheadPolicy``: candidates drawn once per reset, one imagined step each."""

    predict: Callable            # (z, raw_actions (N,3)) -> imagined (N, P, D)
    n_candidates: int = 8
    seed: int = 0
    include_no_op: bool = True
    actions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    last_scores: np.ndarray | None = None

    def reset(self) -> None:
        rng = np.random.default_rng(self.seed)
        actions = rng.uniform(-1.0, 1.0, (self.n_candidates, 3))
        if self.include_no_op:
            # A planner with no "stay" available is forced to move even when it is right.
            actions[0] = 0.0
        self.actions = actions
        self.last_scores = None

    def act(self, z, cost: Callable) -> np.ndarray:
        if not len(self.actions):
            self.reset()
        scores = np.asarray(cost(self.predict(z, self.actions)), dtype=float)
        self.last_scores = scores
        return self.actions[int(np.argmin(scores))]

    @property
    def planned_this_tick(self) -> bool:
        return True

    def describe(self) -> dict:
        return {"planner": "greedy", "n_candidates": int(self.n_candidates),
                "include_no_op": bool(self.include_no_op), "seed": int(self.seed)}


@dataclass
class CEMPlanner:
    """MPC around CEM, DINO-WM's constants, scoring the final imagined frame.

    ``act`` pops from a queue of ``n_taken_actions`` and replans only when it is empty,
    warm-starting from the unexecuted tail of the previous plan -- so at 1 step a second
    the model is asked for a plan once every five seconds, and the operator sees the
    latency of one plan, not of every step.
    """

    rollout: Callable            # (z, raw_sequences (B,H,3)) -> final imagined (B, P, D)
    horizon: int = 5
    num_samples: int = 300
    opt_steps: int = 10
    topk: int = 30
    var_scale: float = 1.0
    n_taken_actions: int = 5
    momentum: float = 0.0
    chunk: int = 100
    seed: int = 0
    last_loss: float | None = None
    last_plan_ms: float | None = None
    planned_this_tick: bool = False
    _queue: list = field(default_factory=list)
    _warm: np.ndarray | None = None
    _rng: object = None

    def __post_init__(self) -> None:
        if not (self.horizon >= 1 and self.num_samples >= 2 and self.opt_steps >= 1
                and 1 <= self.topk <= self.num_samples and self.n_taken_actions >= 1):
            raise ValueError("CEM needs horizon >= 1, samples >= 2, opt_steps >= 1, "
                             "1 <= topk <= samples, n_taken_actions >= 1")
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._queue = []
        self._warm = None
        self.last_loss = None
        self.planned_this_tick = False

    def _loss(self, z, a: np.ndarray, cost: Callable) -> np.ndarray:
        return np.concatenate([
            np.asarray(cost(self.rollout(z, a[i:i + self.chunk])), dtype=float)
            for i in range(0, len(a), self.chunk)])

    def plan(self, z, cost: Callable) -> np.ndarray:
        """``(horizon, 3)`` -- the CEM mean after ``opt_steps``."""
        import time
        started = time.perf_counter()
        h, a_dim = self.horizon, 3
        mu = np.zeros((h, a_dim))
        if self._warm is not None and len(self._warm):
            take = min(len(self._warm), h)
            mu[:take] = self._warm[:take]
        sigma = np.full((h, a_dim), self.var_scale)
        for _ in range(self.opt_steps):
            a = self._rng.standard_normal((self.num_samples, h, a_dim)) * sigma + mu
            a[0] = mu                                  # DINO-WM keeps the mean as a sample
            a = np.clip(a, -1.0, 1.0)
            loss = self._loss(z, a, cost)
            elite = a[np.argsort(loss)[:self.topk]]
            mu_new, sigma_new = elite.mean(0), elite.std(0)
            mu = (1 - self.momentum) * mu_new + self.momentum * mu
            sigma = (1 - self.momentum) * sigma_new + self.momentum * sigma
            self.last_loss = float(loss.min())
        self.last_plan_ms = (time.perf_counter() - started) * 1000.0
        return mu

    def act(self, z, cost: Callable) -> np.ndarray:
        self.planned_this_tick = False
        if not self._queue:
            plan = self.plan(z, cost)
            take = max(1, min(self.n_taken_actions, self.horizon))
            self._queue = list(plan[:take])
            self._warm = plan[take:]
            self.planned_this_tick = True
        return np.asarray(self._queue.pop(0), dtype=np.float32)

    @property
    def queued(self) -> int:
        return len(self._queue)

    def describe(self) -> dict:
        return {"planner": "cem", "horizon": int(self.horizon),
                "num_samples": int(self.num_samples), "opt_steps": int(self.opt_steps),
                "topk": int(self.topk), "var_scale": float(self.var_scale),
                "n_taken_actions": int(self.n_taken_actions),
                "momentum": float(self.momentum), "seed": int(self.seed)}


#: What the closed-loop experiment ran the world-model rows with (run_closed_loop.py's
#: defaults, which are DINO-WM's planning constants). record_ui compares a run against
#: these the way it compares an atlas run against the belief's.
REFERENCE = {
    "wm_horizon": 5, "wm_num_samples": 300, "wm_opt_steps": 10, "wm_topk": 30,
    "wm_var_scale": 1.0, "wm_n_taken_actions": 5, "wm_momentum": 0.0,
    "wm_goal_k": 5, "wm_candidates": 8,
}
