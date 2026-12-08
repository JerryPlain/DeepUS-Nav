"""Closing the loop: the half of the system the environment does not provide.

`USNavEnv` supplies `reset`/`step`/`look_ahead` and `protocol.py` the metrics. What was
missing is the decision -- given this frame, which action -- and the point of putting every
policy behind one interface is that the closed-loop table then differs in exactly one
component at a time.

**The ladder the loop is meant to measure.**

``no_op`` / ``random``
    Floors. A policy that never moves is not trivially bad here: episodes start inside the
    reachable box and the metric is a distance, so "stay put" beats anything that wanders.
``oracle_geometry``
    Upper bound on the *environment*: it is told the goal command and walks to it under the
    same action limits and the same clamping. Whatever it cannot reach in the step budget,
    nothing can.
``look_ahead`` with an image-goal cost
    The published baseline, in the loop. Needs a picture of the goal rendered from this
    patient's own segmentation, so it runs under the **oracle** protocol and its number is
    an upper bound for that family rather than a deployable score.
``look_ahead`` with an atlas cost
    The deployable one: a coordinate read from the frame, a target that is a training-set
    statistic, and nothing from this patient but ultrasound.
``atlas_oracle_coord``
    The same atlas cost given each candidate's *true* coordinate. It removes the predictor
    and the localiser at once, so it bounds what the cost itself could do in the loop --
    the closed-loop counterpart of the offline oracle arm.

**Everything model-based shares one budget.** Same candidate count, same horizon, same
stopping rule, set here rather than per policy, because a planner that is allowed more
candidates is not the same experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .envs.usnav_env import USNavEnv
from .probe.surface_cmd import SONOGYM_ACTION_SCALE, SONOGYM_MAX_ACTION, SurfaceDelta


class Policy(Protocol):
    """Raw policy output in [-1, 1]^3, scaled by the task exactly as SonoGym does."""

    def reset(self, env: USNavEnv) -> None: ...
    def act(self, obs: np.ndarray, info) -> np.ndarray: ...


@dataclass
class NoOpPolicy:
    """Never move. The floor a policy has to beat to have earned its actions."""

    def reset(self, env: USNavEnv) -> None:
        pass

    def act(self, obs, info) -> np.ndarray:
        return np.zeros(3)


@dataclass
class RandomPolicy:
    seed: int = 0
    _rng: np.random.Generator = field(init=False)

    def reset(self, env: USNavEnv) -> None:
        self._rng = np.random.default_rng(self.seed)

    def act(self, obs, info) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, 3)


@dataclass
class OracleGeometryPolicy:
    """Walk straight at the goal command, under the task's own action limits.

    Not a skyline for perception -- it is told the answer -- but for the *environment*: it
    says how much of the remaining error is reachable at all within the step budget, given
    clamping to the command rectangle and to the body surface. A gap between this and the
    theoretical zero is the task's, not the model's.
    """

    scale: np.ndarray = field(default_factory=lambda: SONOGYM_ACTION_SCALE.copy())
    max_action: np.ndarray = field(default_factory=lambda: SONOGYM_MAX_ACTION.copy())

    def reset(self, env: USNavEnv) -> None:
        self._env = env

    def act(self, obs, info) -> np.ndarray:
        want = np.asarray(info.goal, dtype=float) - np.asarray(info.command, dtype=float)
        want[2] = _wrap_pi(want[2])
        # `from_policy` multiplies by the scale and clamps, so invert the scale here and
        # let the task do the clamping. Anything larger than one step saturates.
        return np.clip(want / self.scale, -1.0, 1.0)


@dataclass
class BCPolicy:
    """Behaviour cloning: one frame through the frozen encoder, ``grid4x4``, a trained head.

    SonoGym's imitation baseline rebuilt on our split (`models.bc_policy`): the head was
    fitted to `OracleGeometryPolicy`'s actions on training patients, so at test time it is
    a reflex from appearance to motion -- no planner, no belief, no goal image, no memory.
    It sees exactly what the atlas and the world model see.
    """

    encode: Callable[[np.ndarray], np.ndarray]
    head: object                                    # models.bc_policy.BCHead
    representation: str
    device: str = "cpu"

    def reset(self, env: USNavEnv) -> None:
        from .models.atlas_probe import representation
        self._rep = representation

    def act(self, obs, info) -> np.ndarray:
        import torch
        z = _as_numpy(self.encode(obs))
        feat = self._rep(z[None], self.representation).reshape(1, -1)
        with torch.no_grad():
            a = self.head(torch.as_tensor(feat, dtype=torch.float32, device=self.device))
        return np.clip(_as_numpy(a)[0].astype(float), -1.0, 1.0)


# --------------------------------------------------------------------- costs ----

#: A cost maps predicted next states to one number per candidate. Lower is better.
#:
#: **The input is always a NumPy array.** The predictor returns a tensor on whatever device
#: it runs on, and a cost that mixes that with a NumPy goal fails only on GPU -- the smoke
#: test caught exactly this, after every CPU test had passed. `LookAheadPolicy` converts
#: once so no cost has to know where the model lives.
Cost = Callable[[np.ndarray], np.ndarray]


def _as_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


@dataclass
class AtlasCost:
    """Distance from a read-out canonical coordinate to the population L4 target.

    **Deployable, and the scale is why this needs saying.** The canonical frame is
    anisotropic and patient-specific, so a Euclidean distance in canonical units is not a
    distance in anatomy -- but building this patient's frame needs their CT, which
    deployment does not have. The weighting is therefore the *population mean* number of
    millimetres per canonical unit, a training-set statistic exactly like the target. It is
    an approximation to each subject's own frame and `atlas_target.py` records the spread.
    """

    head: object                       # PositionHead, predicts a canonical coordinate
    mu: np.ndarray                     # population L4 target, canonical
    scale: np.ndarray                  # population mean mm per canonical unit
    #: Inverse of the target's own across-subject covariance, in canonical units. When
    #: given, the distance is Mahalanobis rather than weighted Euclidean: an offset along
    #: a direction the population target is itself spread out in counts for less, because
    #: the target is not pinned down there either. That is the principled reading of a
    #: probabilistic atlas -- and it is *not* the task's metric, which is millimetres, so
    #: the two are reported as separate arms rather than one replacing the other.
    precision: np.ndarray | None = None

    def __call__(self, features: np.ndarray) -> np.ndarray:
        u = self.head.predict(features)
        d = u - self.mu
        if self.precision is None:
            return np.linalg.norm(d * self.scale, axis=1)
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, self.precision, d), 0.0))


@dataclass
class RetrievalCost:
    """R3: the atlas as a retrieval index, queried with the world model's *imagined* frame.

    `AtlasCost` regresses a coordinate from the predicted latent; this retrieves the
    predicted latent's k nearest indexed training frames and scores the **expectation**
    of their distance to the population L4 target under inverse-distance weights -- the
    same arithmetic `scoring.method_costs('retrieval')` uses on true successor frames, so
    the closed-loop row and the offline row differ only in where the latent came from.

    That difference is the point. The bank holds latents of *real* frames; the predictor's
    output is a smoothed estimate that need not lie on that manifold (`atlas_note.md`
    §8.4: a head fitted on predicted latents did not transfer to real ones). Whether a
    real-frame index can be queried with an imagined frame at all is what the gap between
    this cost and `RetrievalBeliefPolicy` -- which never imagines -- measures.
    """

    metric: object                      # MetricHead
    bank_z: np.ndarray
    bank_u: np.ndarray
    representation: str
    mu: np.ndarray
    scale: np.ndarray
    k: int = 8
    device: str = "cpu"

    def __call__(self, z_hat) -> np.ndarray:
        from .models.atlas_probe import neighbour_weights, retrieve_neighbours, representation
        z = _as_numpy(z_hat)
        feats = representation(z, self.representation).reshape(len(z), -1)
        d, i = retrieve_neighbours(self.bank_z, self.metric.embed(feats), k=self.k,
                                   device=self.device)
        dist = np.linalg.norm((self.bank_u[i] - self.mu) * self.scale, axis=2)   # (N, k)
        return (neighbour_weights(d) * dist).sum(axis=1)


@dataclass
class ImageGoalCost:
    """Latent distance to a picture of the goal -- what both published baselines plan with.

    The goal frame is rendered from this patient's own segmentation, so every number this
    produces belongs to the **oracle** protocol. Reported as an upper bound for that
    family, never as a deployable score.
    """

    z_goal: np.ndarray                 # flat

    def __call__(self, z: np.ndarray) -> np.ndarray:
        z = _as_numpy(z).reshape(len(z), -1)
        return np.linalg.norm(z - _as_numpy(self.z_goal).reshape(-1), axis=1)


# ------------------------------------------------------------------ planners ----

@dataclass
class LookAheadPolicy:
    """One step of model-predictive control: imagine each candidate, take the best.

    ``encode`` turns an observation into the latent the world model was trained on, and
    ``cost`` scores the *predicted* next latents. Candidates are drawn once per reset and
    reused at every step, so two policies given the same seed face the same choices --
    without that, a difference between costs is partly a difference in what they were
    offered.
    """

    encode: Callable[[np.ndarray], np.ndarray]
    predict: Callable[[np.ndarray, np.ndarray], np.ndarray]   # (z, actions) -> z_hat
    make_cost: Callable[[USNavEnv], Cost]
    n_candidates: int = 8
    seed: int = 0
    include_no_op: bool = True

    def reset(self, env: USNavEnv) -> None:
        rng = np.random.default_rng(self.seed)
        actions = rng.uniform(-1.0, 1.0, (self.n_candidates, 3))
        if self.include_no_op:
            # A planner with no "stay" available is forced to move even when it is right,
            # which shows up as oscillation around the goal rather than as a failure.
            actions[0] = 0.0
        self.actions = actions
        self.cost = self.make_cost(env)
        self.last = None

    def act(self, obs, info) -> np.ndarray:
        z = self.encode(obs)
        z_hat = _as_numpy(self.predict(z, self.actions))
        scores = np.asarray(self.cost(z_hat), dtype=float)
        self.last = scores
        return self.actions[int(np.argmin(scores))]


@dataclass
class CEMPlanner:
    """Model-predictive control with the cross-entropy method -- what both baselines plan with.

    Not a design of ours. Both published world models ship an MPC loop around a CEM inner
    planner, and this follows their code rather than a description of it:

    * DINO-WM (ICML 2025) -- `planning/mpc.py` wrapping `planning/cem.py`,
      configured in `conf/plan_*.yaml` as `horizon: 5, num_samples: 300, opt_steps: 10,
      topk: 30, var_scale: 1, n_taken_actions: 5`, with `objectives.py`'s
      `objective_fn_last`: MSE against the goal on the **final** imagined frame only.
    * V-JEPA 2-AC (2025) -- `notebooks/utils/mpc_utils.py::cem`, defaulted in
      `world_model_wrapper.py` to `rollout: 2, samples: 400, cem_steps: 10, topk: 10` with
      momentum 0.15 on both moments.

    The two agree on the skeleton, so that is what is implemented, with DINO-WM's constants
    as defaults because its recipe is the one both of our checkpoints were trained with:

        mu <- 0, sigma <- var_scale
        repeat opt_steps:
            A ~ N(mu, sigma), num_samples of them, and A[0] = mu itself
            imagine each sequence with the world model's own rollout
            score the FINAL imagined latent against the goal
            mu, sigma <- mean and std of the topk lowest-scoring sequences
        execute the first n_taken_actions of mu, carry the rest as the next warm start

    **Two things worth naming, because they are where a planner quietly becomes weak.**

    Imagination is autoregressive: step two is fed step one's own output. Neither checkpoint
    was trained for that -- both carry `auto_steps: 0`, and the rollout term is V-JEPA 2-AC's
    recipe, not DINO-WM's -- and Task 1 measured their predictions spanning only 12-18 % of
    the true successors' spread. Errors compound over the horizon, so a longer one can be
    *worse*. That is a result to measure, which is why `horizon` is swept rather than fixed.

    And `n_taken_actions` is a cost as well as a choice: at 5 a sixty-step episode replans
    twelve times rather than sixty, five times cheaper. DINO-WM's own value, kept.
    """

    encode: Callable[[np.ndarray], "object"]           # obs -> latent (P, D)
    rollout: Callable[["object", np.ndarray], "object"]  # (z, (B,H,A)) -> (B, H, P, D)
    make_cost: Callable[[USNavEnv], Cost]
    #: DINO-WM `conf/plan_*.yaml`. V-JEPA 2-AC uses 2.
    horizon: int = 5
    #: DINO-WM `num_samples`. V-JEPA 2-AC uses 400.
    num_samples: int = 300
    #: DINO-WM `opt_steps` (10 on point_maze and wall, 30 on pusht). V-JEPA 2-AC: 10.
    opt_steps: int = 10
    #: DINO-WM `topk`. V-JEPA 2-AC uses 10.
    topk: int = 30
    #: DINO-WM `var_scale`.
    var_scale: float = 1.0
    #: DINO-WM `n_taken_actions`.
    n_taken_actions: int = 5
    #: V-JEPA 2-AC's `momentum_mean` / `momentum_std`; DINO-WM has none, so 0 by default.
    momentum: float = 0.0
    #: Sampling chunk, purely a memory concern -- 300 sequences of 5 frames of 256x1024
    #: is 1.6 GB in float32 and nothing in the algorithm depends on it.
    chunk: int = 100
    seed: int = 0

    def reset(self, env: USNavEnv) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.cost = self.make_cost(env)
        self._queue: list[np.ndarray] = []
        self._warm: np.ndarray | None = None
        self.last = None

    def _plan(self, z) -> np.ndarray:
        h, a_dim = self.horizon, 3
        # Warm start from the tail of the previous plan, as `MPCPlanner` does with
        # `memo_actions`; zero-padded back to the horizon.
        mu = np.zeros((h, a_dim))
        if self._warm is not None and len(self._warm):
            take = min(len(self._warm), h)
            mu[:take] = self._warm[:take]
        sigma = np.full((h, a_dim), self.var_scale)

        for _ in range(self.opt_steps):
            a = self._rng.standard_normal((self.num_samples, h, a_dim)) * sigma + mu
            a[0] = mu                    # DINO-WM keeps the current mean as a sample
            # The environment scales and clips a raw policy output to [-1, 1] anyway;
            # clipping here keeps the sampling distribution and the executed action the
            # same object, so the elite statistics describe what was actually imagined.
            a = np.clip(a, -1.0, 1.0)
            loss = self._loss(z, a)
            elite = a[np.argsort(loss)[:self.topk]]
            mu_new, sigma_new = elite.mean(0), elite.std(0)
            mu = (1 - self.momentum) * mu_new + self.momentum * mu
            sigma = (1 - self.momentum) * sigma_new + self.momentum * sigma
            self.last = float(loss.min())
        return mu

    def _loss(self, z, a: np.ndarray) -> np.ndarray:
        """``(N,)`` cost of each sampled sequence: imagine it, score the imagined latent.

        The one place a subclass can change *what* is minimised without touching how
        the search runs -- `FusedCEMPlanner` adds a second term here.
        """
        return np.concatenate([
            np.asarray(self.cost(self.rollout(z, a[i:i + self.chunk])), dtype=float)
            for i in range(0, len(a), self.chunk)])

    def act(self, obs, info) -> np.ndarray:
        if not self._queue:
            plan = self._plan(self.encode(obs))
            take = max(1, min(self.n_taken_actions, self.horizon))
            self._queue = list(plan[:take])
            self._warm = plan[take:]
        return self._queue.pop(0)


@dataclass
class OracleCoordPolicy:
    """The atlas cost, given each candidate's *true* coordinate.

    Removes the predictor and the read-out at once by asking the environment what each
    action would actually produce. It is not a method -- it is the ceiling of the cost
    itself inside a loop, which is what says whether a closed-loop failure is the cost's
    fault or localisation's.
    """

    to_canonical: Callable[[USNavEnv, np.ndarray], np.ndarray]
    mu: np.ndarray
    scale: np.ndarray
    n_candidates: int = 8
    seed: int = 0
    include_no_op: bool = True

    def reset(self, env: USNavEnv) -> None:
        rng = np.random.default_rng(self.seed)
        actions = rng.uniform(-1.0, 1.0, (self.n_candidates, 3))
        if self.include_no_op:
            actions[0] = 0.0
        self.actions, self._env = actions, env
        self.last = None

    def act(self, obs, info) -> np.ndarray:
        deltas = [SurfaceDelta.from_policy(a) for a in self.actions]
        outcomes = self._env.look_ahead(deltas)
        poses = np.stack([o[1].pose[:3, 3] for o in outcomes])
        u = self.to_canonical(self._env, poses)
        scores = np.linalg.norm((u - self.mu) * self.scale, axis=1)
        self.last = scores
        return self.actions[int(np.argmin(scores))]


@dataclass
class RetrievalBeliefPolicy:
    """Task 3A: plan on a belief over anatomical position, not on an imagined image.

    Each step: encode the frame, retrieve its k nearest bank rows (the single-frame
    posterior, R0), fold it into a belief over the last ``window`` frames carried by the
    probe's own odometry (`atlas.belief`, R1), then score every candidate action by the
    **expected** distance of the belief, moved by that action, to the population L4
    target -- an expectation over hypotheses, never the distance of their mean, because a
    belief split across two levels has its mean on the level between them. Take the
    argmin. No world model: position under a known command is odometry, and imagining the
    image would add nothing the belief does not already carry (`atlas_note.md` §10).

    What the policy is given, and why each is deployable: the frame; its own commands
    (`info.command`, `info.pose` -- the robot's state, not the patient's); the candidate
    poses from the environment's surface model (`candidate_poses`, no render); a
    population-mean canonical map ``A`` (``Δu = A @ Δworld``); the index and target
    built from training patients. Nothing from the held-out patient's geometry.

    ``shuffle_bank`` permutes the bank's coordinates -- the closed-loop `wrong` arm: a
    policy that gains what this one gains has been steered by having a direction, not by
    anatomy. ``window = 1`` is the single-frame control (R0 as a policy).

    The candidates are drawn once per reset from the seed, as every other policy draws
    them, so a difference between two policies on the same seed is a difference in cost.
    """

    encode: Callable[[np.ndarray], np.ndarray]     # obs -> (P, D) latent
    metric: object                                  # MetricHead
    bank_z: np.ndarray
    bank_u: np.ndarray
    representation: str
    A: np.ndarray                                   # (3, 3) canonical linear map
    mu: np.ndarray
    scale: np.ndarray
    window: int = 3
    k: int = 32
    h_mm: float = 10.0
    n_candidates: int = 8
    seed: int = 0
    include_no_op: bool = True
    shuffle_bank: bool = False
    device: str = "cpu"

    def reset(self, env: USNavEnv) -> None:
        from .models.atlas_probe import neighbour_weights, retrieve_neighbours, representation
        self._retrieve, self._weights, self._rep = retrieve_neighbours, neighbour_weights, representation
        rng = np.random.default_rng(self.seed)
        actions = rng.uniform(-1.0, 1.0, (self.n_candidates, 3))
        if self.include_no_op:
            actions[0] = 0.0
        self.actions, self._env = actions, env
        u = np.asarray(self.bank_u, dtype=float)
        # The shuffle is fixed per episode from the same seed, so the wrong arm's bank is
        # wrong in the same way at every step -- a fresh permutation per step would be a
        # different, weaker control (a random walk on the cost).
        self._bank_u = u[np.random.default_rng(self.seed + 7).permutation(len(u))] if self.shuffle_bank else u
        self.history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []   # (rows_u, weights, world)
        self.last = None
        self.entropy_bits: list[float] = []

    def _belief(self, obs, info):
        from .atlas.belief import window_posterior
        from .atlas.localisation import posterior_entropy
        # The encoder's own output is kept as it comes: `WMOdometryBeliefPolicy` feeds it
        # to the predictor, which wants the tensor, while retrieval wants the array.
        self._z = self.encode(obs)
        z = _as_numpy(self._z)
        feat = self._rep(z[None], self.representation).reshape(1, -1)
        d, i = self._retrieve(self.bank_z, self.metric.embed(feat), k=self.k, device=self.device)
        self.history.append((self._bank_u[i[0]], self._weights(d)[0],
                             np.asarray(info.pose[:3, 3], dtype=float)))
        self.history = self.history[-self.window:]
        rows = [h[0] for h in self.history]
        like = [h[1] for h in self.history]
        motions = [self.A @ (self.history[s + 1][2] - self.history[s][2])
                   for s in range(len(self.history) - 1)]
        w, hyp, _ = window_posterior(rows, like, motions, self.scale, self.h_mm)
        self.entropy_bits.append(float(posterior_entropy(w[None])[0]))
        return w, hyp

    def displacements(self, actions: np.ndarray, info) -> np.ndarray:
        """``(N, 3)`` canonical displacement each action would produce, from odometry.

        The probe's own surface model gives the pose each command lands at; the
        population-mean canonical map turns the world displacement into canonical units.
        Nothing here consults the image, which is what makes the estimate exact and its
        error common to every candidate.
        """
        here = np.asarray(info.pose[:3, 3], dtype=float)
        poses = self._env.candidate_poses(actions)
        return (self.A @ (poses[:, :3, 3] - here).T).T

    def score(self, actions: np.ndarray, w: np.ndarray, hyp: np.ndarray, info) -> np.ndarray:
        """Expected distance to the target after each action, under the current belief.

        Separated from `act` so a planner that searches the action space
        (`ActionCEMPolicy`) can call it on samples of its own; `act` is then the greedy
        case of the same function on a fixed candidate set.
        """
        du = self.displacements(actions, info)                          # (N, 3)
        moved = hyp[None, :, :] + du[:, None, :]                        # (N, H, 3)
        dist = np.linalg.norm((moved - self.mu) * self.scale, axis=2)   # (N, H)
        return (dist * w[None, :]).sum(axis=1)

    def act(self, obs, info) -> np.ndarray:
        w, hyp = self._belief(obs, info)
        scores = self.score(self.actions, w, hyp, info)
        self.last = scores
        return self.actions[int(np.argmin(scores))]


@dataclass
class OracleImageRetrievalPolicy:
    """`RetrievalCost` on the *true* successor frame of each candidate: the R3 control.

    The environment renders what each candidate action would actually produce
    (`look_ahead`, which `OracleCoordPolicy` also uses), the frozen encoder embeds it, and
    the same retrieval cost ranks the candidates. Not a method -- it needs the simulator
    to render the future. It differs from `atlas_retrieval_greedy` in exactly one thing,
    the latent being real rather than imagined, so the pair separates "the world model's
    imagination is too poor" from "retrieving once per candidate is too noisy to rank
    5 mm steps" -- the second of which no better world model would fix.
    """

    encode: Callable[[np.ndarray], np.ndarray]
    cost: RetrievalCost
    n_candidates: int = 8
    seed: int = 0
    include_no_op: bool = True

    def reset(self, env: USNavEnv) -> None:
        rng = np.random.default_rng(self.seed)
        actions = rng.uniform(-1.0, 1.0, (self.n_candidates, 3))
        if self.include_no_op:
            actions[0] = 0.0
        self.actions, self._env, self.last = actions, env, None

    def act(self, obs, info) -> np.ndarray:
        frames = [o[0] for o in self._env.look_ahead(self.actions)]
        z = np.stack([_as_numpy(self.encode(f)) for f in frames])
        scores = np.asarray(self.cost(z), dtype=float)
        self.last = scores
        return self.actions[int(np.argmin(scores))]


@dataclass
class AppearanceGoalCost:
    """Distance from an (imagined or real) frame to a *set* of L4 views from the bank.

    `ImageGoalCost` needs one goal picture rendered from the new patient's own
    segmentation, which deployment does not have. The population index has thousands of
    frames taken within a few millimetres of the L4 target on *training* patients; this
    cost is the distance, in the pooled feature space the index was built from, to the
    ``k`` nearest of them -- "does this look like an L4 view", judged against many
    people's L4 views rather than one rendering of this person's. It is the atlas as the
    world model's **goal** rather than as its cost, and it is the fine-stage counterpart
    of the retrieval belief: position no longer enters, appearance does.

    An exemplar-set goal is the standard remedy when a single goal image over-specifies
    the target (nearest-exemplar costs in goal-conditioned control); the specific set --
    frames within a radius of the population target -- is ours.
    """

    goals: np.ndarray                  # (G, F) pooled features of bank frames near mu
    representation: str
    k: int = 5
    device: str = "cpu"

    def __call__(self, z) -> np.ndarray:
        import torch
        from .models.atlas_probe import representation
        z = _as_numpy(z)
        f = torch.as_tensor(representation(z, self.representation).reshape(len(z), -1),
                            dtype=torch.float32, device=self.device)
        g = torch.as_tensor(self.goals, dtype=torch.float32, device=self.device)
        d = torch.cdist(f, g)
        return d.topk(min(self.k, len(g)), dim=1, largest=False).values.mean(1).cpu().numpy()


@dataclass
class NoOdometryBeliefPolicy(RetrievalBeliefPolicy):
    """The belief with proprioception removed: what the atlas route can do from images alone.

    The retrieval belief needs two things, and only one of them comes from the image. It
    localises the current frame against the bank, and it maps a candidate action to the
    displacement that action produces -- the second from the probe's own surface model,
    which a robot has and a hand does not. This arm asks what is left when the second is
    gone, because that is the regime the world model exists for: `WMOdometryBeliefPolicy`
    recovers the displacement by imagining the successor and retrieving it, and the three
    rows are only readable against a fourth that has neither.

    Two things go, both consequences of the same missing information. The window drops to
    one frame, since folding earlier frames forward needs the motion between them. And the
    displacement of each candidate is passed through a rotation drawn once per episode:
    magnitudes are preserved exactly and the action space is unchanged, only the
    correspondence between an action and the direction it moves is destroyed. Zeroing the
    displacements instead would score every candidate alike and leave `argmin` picking the
    first one every step -- a broken policy rather than an untracked one.

    Fixed per episode rather than redrawn per step, for the reason `shuffle_bank` is: a
    fresh scramble every step is a random walk on the cost, which is a weaker control.

    **The regime is idealised, and any result from it must say so.** The environment still executes
    the commanded motion exactly; only the policy's knowledge of it is removed. Freehand
    scanning is harder than this, because there the motion is imprecise as well as unknown.
    """

    def reset(self, env: USNavEnv) -> None:
        self.window = 1
        super().reset(env)
        rng = np.random.default_rng(self.seed + 11)
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        self._scramble = q * np.sign(np.linalg.det(q))

    def displacements(self, actions: np.ndarray, info) -> np.ndarray:
        return super().displacements(actions, info) @ self._scramble.T


@dataclass
class RawEncoderBeliefPolicy(RetrievalBeliefPolicy):
    """Single-frame Atlas with cosine retrieval on frozen encoder features.

    Bank coordinates, candidate-action displacements, belief scoring, and CEM
    remain the same as in RetrievalBeliefPolicy. The pre-normalised raw bank
    is shared across episodes instead of being loaded at each policy reset.
    """

    raw_bank_cosine: object = None

    def reset(self, env: USNavEnv) -> None:
        super().reset(env)
        if self.raw_bank_cosine is None:
            raise ValueError("RawEncoderBeliefPolicy needs a pre-normalised raw bank")
        self._retrieve = self._retrieve_raw

    def _retrieve_raw(self, _bank, query: np.ndarray, *, k: int, device: str):
        import torch

        q = torch.as_tensor(np.asarray(query), dtype=torch.float32, device=device)
        q = torch.nn.functional.normalize(q, dim=1)
        dist = 1.0 - q @ self.raw_bank_cosine.T
        values, indices = dist.topk(min(int(k), self.raw_bank_cosine.shape[0]),
                                    dim=1, largest=False)
        return values.cpu().numpy(), indices.cpu().numpy()


@dataclass
class WrongMotionBeliefPolicy(RetrievalBeliefPolicy):
    """The belief with the motion *correspondence* destroyed and nothing else.

    `NoOdometryBeliefPolicy` asks what the atlas route can do from images alone, and to
    answer that it must also drop to one frame, because folding an earlier frame forward
    needs the motion between them. That makes it a two-variable contrast against the
    three-frame belief: it differs in the motion *and* in the window. This arm is the
    matched one. It keeps the window, so `belief - wrong_motion` isolates **correct
    motion** while `belief - single` isolates **history**, and neither reads the other's
    variable.

    The scramble is applied to ``A`` itself, once per episode. ``A`` is the only place a
    world displacement becomes a canonical one, and it is consulted twice -- folding the
    history forward in `_belief`, and moving each hypothesis by a candidate in
    `displacements` -- so rotating it is what makes the two consistent. Overriding only
    `displacements` would leave the belief folded by the true motion and the candidates
    scored by a false one, which is neither arm.

    A rotation rather than a zero: magnitudes are preserved exactly and the action space
    is unchanged, only which direction an action moves you. Zeroing would score every
    candidate alike and leave argmin taking the first one every step -- a broken policy
    rather than an untracked one.
    """

    def reset(self, env: USNavEnv) -> None:
        super().reset(env)
        # From the *original* A every time: `reset` runs once per episode and the policy
        # object outlives the episode, so rotating `self.A` in place would compound the
        # scramble across a run instead of applying one fixed rotation to each.
        if not hasattr(self, "_A_true"):
            self._A_true = np.asarray(self.A, dtype=float)
        rng = np.random.default_rng(self.seed + 13)
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        self.A = (q * np.sign(np.linalg.det(q))) @ self._A_true


@dataclass
class WMOdometryBeliefPolicy(RetrievalBeliefPolicy):
    """The retrieval belief with the *world model* as the odometry for the candidates.

    Everything as `RetrievalBeliefPolicy` except where a candidate's displacement comes
    from: instead of the probe's own surface command through the population map, the
    world model imagines the candidate's successor, both it and the current frame are
    retrieved, and the displacement is the **difference** of the two retrieved
    positions. Taking a difference is the point -- the current frame's retrieval error is
    common to every candidate and cancels, which retrieving each imagined frame on its
    own (`RetrievalCost`) does not do. This is what the world model would have to be when
    there is no position feedback at all (freehand scanning without tracking); with a
    robot's odometry available it can only tie the real thing.
    """

    predict: Callable[[np.ndarray, np.ndarray], np.ndarray] = None   # (z, actions) -> z_hat
    chunk: int = 300

    def _retrieved(self, feats: np.ndarray) -> np.ndarray:
        """``(N, 3)`` retrieved coordinate of each row of pooled features."""
        d, i = self._retrieve(self.bank_z, self.metric.embed(feats), k=self.k,
                              device=self.device)
        return (self._weights(d)[:, :, None] * self._bank_u[i]).sum(1)

    def displacements(self, actions: np.ndarray, info) -> np.ndarray:
        """The candidates' displacement as the world model sees it, as a *difference*.

        Both the imagined successor and the current frame are retrieved and subtracted, so
        the current frame's retrieval error is common to every candidate and cancels --
        which retrieving each imagined frame against the target on its own does not do
        (`RetrievalCost`, measured at chance even on true successor frames).
        """
        z = self._z
        nexts = []
        for i in range(0, len(actions), self.chunk):
            z_hat = _as_numpy(self.predict(z, actions[i:i + self.chunk]))       # (n, P, D)
            nexts.append(self._retrieved(
                self._rep(z_hat, self.representation).reshape(len(z_hat), -1)))
        f_now = self._rep(_as_numpy(z)[None], self.representation).reshape(1, -1)
        return np.concatenate(nexts) - self._retrieved(f_now)[0]


@dataclass
class ActionCEMPolicy:
    """CEM over actions, for a policy whose cost is analytic in the action.

    `CEMPlanner` searches by rolling the world model out and scoring the imagined latent,
    so it can only serve costs that read a latent. The belief policies' cost is a function
    of the *action* -- the belief is updated once from the frame, then displaced -- so this
    runs the same search on that function instead. Same constants as `CEMPlanner`
    (DINO-WM's: 300 samples, 10 iterations, top 30), so the two differ in what is being
    searched and not in how hard.

    Horizon is one by construction: the belief cost is defined on a single displacement,
    and chaining several would need the surface model applied to a command the environment
    has not moved to. The comparison it serves is against `CEMPlanner` at H=1.
    """

    inner: RetrievalBeliefPolicy
    num_samples: int = 300
    opt_steps: int = 10
    topk: int = 30
    var_scale: float = 1.0
    seed: int = 0

    def reset(self, env: USNavEnv) -> None:
        self.inner.reset(env)
        self._rng = np.random.default_rng(self.seed)
        self.last = None

    def act(self, obs, info) -> np.ndarray:
        w, hyp = self.inner._belief(obs, info)
        mu, sigma = np.zeros(3), np.full(3, self.var_scale)
        for _ in range(self.opt_steps):
            a = np.clip(self._rng.standard_normal((self.num_samples, 3)) * sigma + mu,
                        -1.0, 1.0)
            a[0] = mu
            loss = self.inner.score(a, w, hyp, info)
            elite = a[np.argsort(loss)[:self.topk]]
            mu, sigma = elite.mean(0), elite.std(0)
            self.last = float(loss.min())
        return mu


def _standardise(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


@dataclass
class FusedCEMPlanner(CEMPlanner):
    """One CEM over ``z(C_app) + λ · z(C_geo)``: the world model's imagined appearance and
    the current frame's atlas belief, fused rather than handed over.

    `StagedPolicy` lets one cost act at a time. This lets both vote on every candidate:
    the appearance term is what `CEMPlanner` already minimises for `atlas_goal_image`
    (imagine the candidate, distance to the population goal set in latent units), and the
    geometric term is what `ActionCEMPolicy` minimises for the belief (displace every
    hypothesis by the candidate, expected millimetres to the target). The belief is
    updated from every real frame by its own odometry exactly as in
    `RetrievalBeliefPolicy`; only the scoring is shared.

    **Units.** ``C_app`` is a latent distance and ``C_geo`` is millimetres, so a raw sum
    would give λ a meaning that depends on the two scales. Each term is standardised
    across the candidate set at every iteration first; λ is then a ratio of relative
    spreads. CEM reads only the *ranks* of the loss (the top-k elite), and
    standardisation is affine with positive slope, so on its own it changes nothing --
    at λ=0 the elite, the distribution update and so the trajectory are the primary
    world model's. λ=0 takes the raw path outright, so that identity holds to the bit
    and the sweep's λ=0 row *is* `atlas_goal_image` rather than a rerun of it.

    Horizon is one: the belief cost is defined on a single displacement, and the
    protocol's horizon is one.
    """

    belief: RetrievalBeliefPolicy = None
    lam: float = 0.0

    def reset(self, env: USNavEnv) -> None:
        if self.horizon != 1:
            raise ValueError(f"the fused cost is defined at horizon 1, got {self.horizon}")
        super().reset(env)
        self.belief.reset(env)

    def act(self, obs, info) -> np.ndarray:
        # `_belief` encodes the frame itself and keeps the tensor; the planner reuses it
        # rather than encoding twice, so the appearance term sees the very same latent
        # `CEMPlanner.act` would have.
        self._w, self._hyp = self.belief._belief(obs, info)
        self._info = info
        if not self._queue:
            plan = self._plan(self.belief._z)
            take = max(1, min(self.n_taken_actions, self.horizon))
            self._queue = list(plan[:take])
            self._warm = plan[take:]
        return self._queue.pop(0)

    def _loss(self, z, a: np.ndarray) -> np.ndarray:
        app = super()._loss(z, a)
        if self.lam == 0.0:
            return app
        geo = self.belief.score(a[:, 0, :], self._w, self._hyp, self._info)
        return _standardise(app) + self.lam * _standardise(geo)


@dataclass
class StagedPolicy:
    """Coarse acquisition by one policy, fine alignment by another: Task 3A then 3C.

    The retrieval belief brings the probe into the L4 neighbourhood and stalls there
    (`atlas_note.md` §12: ~40 mm, the sum of the population target's offset and the
    single-frame error). Inside that neighbourhood position is exhausted as a signal and
    appearance is what is left, so the hand-over is on the coarse policy's own belief:
    when its best expected distance to the target drops under ``switch_mm`` the fine
    policy takes the step, and the coarse policy resumes if the belief drifts out again.
    The coarse policy's belief keeps being updated on every frame either way.
    """

    #: The belief policy, or an `ActionCEMPolicy` wrapping one -- both expose `last` as
    #: the expected distances (or their minimum) the hand-over reads.
    coarse: object
    fine: object
    switch_mm: float = 30.0

    def reset(self, env: USNavEnv) -> None:
        self.coarse.reset(env)
        self.fine.reset(env)
        self.stage: list[int] = []
        self.last = None

    def act(self, obs, info) -> np.ndarray:
        a_coarse = self.coarse.act(obs, info)
        if float(np.min(self.coarse.last)) < self.switch_mm:
            self.stage.append(1)
            return self.fine.act(obs, info)
        self.stage.append(0)
        return a_coarse


def _wrap_pi(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def run_episode(env: USNavEnv, policy: Policy, patient_id: str, *,
                max_steps: int = 100, seed: int | None = None):
    """One episode, returning the trace `protocol.episode_metrics` reads.

    The policy is reset *after* the environment, so a policy that needs the episode's goal
    or patient sees the one it is about to act in rather than the previous one.
    """
    from .envs.protocol import EpisodeTrace

    if seed is not None:
        env.rng = np.random.default_rng(seed)
    obs, info = env.reset(patient_id=patient_id)
    policy.reset(env)
    # The target's label id, so the trace can say whether L4 was in the picture at all --
    # the coarse tier of success a population target is answerable for.
    target_label = env.patient.target(env.task.target).label_id
    trace = EpisodeTrace()
    trace.record(info, 0.0, target_label)
    commands = [np.asarray(info.command, dtype=float)]
    for _ in range(max_steps):
        action = policy.act(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        trace.record(info, reward, target_label)
        commands.append(np.asarray(info.command, dtype=float))
        if terminated or truncated:
            break
    return trace, np.stack(commands)
