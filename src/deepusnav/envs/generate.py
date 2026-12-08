"""Transition generation: contiguous rollouts and branched counterfactuals.

Two kinds of edge live in one shard, because the two things we need from the data are
different and neither substitutes for the other.

**Branches** — the same state seen under K different actions. A world model is trained
on ``(o, a, o')`` but *used* by asking it about K candidate actions from one state,
K-1 of which were never taken. If the training data holds only one action per state,
the predictor cannot separate "the image changed because of action a" from "the image
changes anyway", and it settles for predicting that the next frame resembles the last.

SonoGym's released demonstrations are exactly that degenerate case, measured: 75 % of
frames sit at the goal with the action decayed to ~0, per-frame motion averages 0.15 mm
against a 6 mm action limit, and every action points at the goal. Fine for imitation,
useless for counterfactuals.

**Rollouts** — contiguous random walks. A branch is a *star*: an anchor and its K
successors, with nothing after them, so the longest chain it contains is two frames.
Both published temporal baselines need longer chains — DINO-WM trains on ``H+1`` frames
(usually 4) and V-JEPA 2-AC on 8 to 16, whose rollout term is defined over consecutive
steps. A branch-only dataset therefore cannot produce a single training sample for
either of them, which is why rollouts are generated alongside rather than instead.

Here the state is ours to choose, so branch anchors are drawn uniformly over the
reachable rectangle and actions uniformly over the action box — including actions that
move *away* from the target, which a planner will certainly ask about and a
demonstration will never contain.

Appearance is drawn once per episode and once per branch anchor (``USNavEnv.reset``),
so a chain is photometrically consistent and the predictor is never asked to predict a
nuisance it cannot know.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from ..probe.surface_cmd import SurfaceDelta
from ..sonogym.totalseg_labels import label_id as totalseg_label_id
from .usnav_env import USNavEnv

#: The lumbar column, in TotalSegmentator names. Visibility is measured against all five
#: rather than the target alone: knowing a neighbouring vertebra was in frame is what
#: separates "the model looked at the wrong level" from "there was nothing to look at".
LUMBAR = tuple(f"vertebrae_L{i}" for i in range(1, 6))

#: ``edge_kind`` values. Rollout edges carry an episode and a timestep; branch edges
#: carry a group id instead. The two are mutually exclusive by construction.
ROLLOUT = 0
BRANCH = 1

#: Per-frame columns, length ``M`` and aligned with ``images`` — not per edge.
_FRAME_COLUMNS = ("frame_lumbar_fraction", "frame_target_fraction")

_EDGE_COLUMNS = (
    "anchor_index", "next_index", "actions", "command", "next_command",
    "target_in_probe_mm", "next_target_in_probe_mm", "pos_error_mm",
    "next_pos_error_mm", "angle_error_rad", "next_angle_error_rad", "patient_index",
    "edge_kind", "edge_episode", "edge_timestep", "edge_group",
)


class _FramesOnDisk:
    """Stands in for a shard's ``images`` when the pixels were deliberately not read.

    It answers ``len`` and ``shape`` -- which is all the batch's own index validation
    needs -- and refuses to be indexed, so a consumer that asked for no pixels and then
    reaches for one gets a named mistake instead of a silent 200 GB read.
    """

    __slots__ = ("shape", "dtype", "path")

    def __init__(self, path: Path, shape: tuple[int, ...], dtype) -> None:
        self.path, self.shape, self.dtype = Path(path), tuple(shape), dtype

    @classmethod
    def peek(cls, archive, path) -> _FramesOnDisk:
        """Read the member's `.npy` header, not the array behind it."""
        with archive.zip.open("images.npy") as handle:
            major, minor = np.lib.format.read_magic(handle)
            reader = getattr(np.lib.format, f"read_array_header_{major}_{minor}")
            shape, _, dtype = reader(handle)
        return cls(path, shape, dtype)

    def __len__(self) -> int:
        return int(self.shape[0])

    def __getitem__(self, index):
        raise RuntimeError(
            f"{self.path.name} was loaded with with_images=False, so its pixels are not "
            "in memory. Load it again with with_images=True, or read the frame from the "
            "latent cache instead.")


@dataclass
class TransitionBatch:
    """A transition graph: distinct frames, plus one row per edge between them.

    ``images`` holds the *distinct* frames; ``anchor_index`` / ``next_index`` point into
    it, so a branch anchor is stored once rather than K times — for K = 8 that is a 1.8x
    saving on the dominant cost — and a rollout stores each frame once however many
    windows overlap it.

    The four trajectory columns are what make the same file readable by a temporal
    model and by a one-step ranker:

    ``edge_kind``
        :data:`ROLLOUT` or :data:`BRANCH`.
    ``edge_episode`` / ``edge_timestep``
        Which contiguous walk this edge belongs to and where in it. ``-1`` on branches.
    ``edge_group``
        Which anchor's fan this edge belongs to, so the K counterfactuals from one state
        can be recovered as a set. ``-1`` on rollouts.

    Files written before these columns existed load as pure branch data, with the group
    recovered from the anchor index; nothing has to be regenerated to be readable.
    """

    images: np.ndarray  # (M, H, W) uint8
    anchor_index: np.ndarray  # (E,) int32 -> images
    next_index: np.ndarray  # (E,) int32 -> images
    actions: np.ndarray  # (E, 3) float32, requested, in command units
    command: np.ndarray  # (E, 3) float32, state before the action
    next_command: np.ndarray  # (E, 3) float32
    target_in_probe_mm: np.ndarray  # (E, 3) float32, label at the anchor
    next_target_in_probe_mm: np.ndarray  # (E, 3) float32, label after the action
    # Position and angle are stored *separately*, never pre-combined into one distance.
    # Any weighting between them is a modelling choice we will want to change, and a
    # stored scalar would force a full regeneration to change it.
    pos_error_mm: np.ndarray  # (E,) float32, before
    next_pos_error_mm: np.ndarray  # (E,) float32, after
    angle_error_rad: np.ndarray  # (E,) float32, before
    next_angle_error_rad: np.ndarray  # (E,) float32, after
    patient_index: np.ndarray  # (E,) int32
    patients: list[str]
    edge_kind: np.ndarray | None = None  # (E,) uint8
    edge_episode: np.ndarray | None = None  # (E,) int32, -1 on branches
    edge_timestep: np.ndarray | None = None  # (E,) int32, -1 on branches
    edge_group: np.ndarray | None = None  # (E,) int32, -1 on rollouts
    # Measured from the label slice the renderer already resliced, so these cost nothing
    # at generation time and a full re-reslice pass to recover afterwards. NaN means "not
    # measured", which is deliberately not the same value as "measured, and none in view".
    frame_lumbar_fraction: np.ndarray | None = None  # (M,) float32, any of L1-L5
    frame_target_fraction: np.ndarray | None = None  # (M,) float32, the task's target

    _FIELDS = ("images",) + _FRAME_COLUMNS + _EDGE_COLUMNS
    #: Columns that predate the trajectory annotation. Their absence is unrecoverable
    #: and is an error; the annotation's absence is not, and is filled in below.
    _REQUIRED = ("images", "anchor_index", "next_index", "actions", "command",
                 "next_command", "target_in_probe_mm", "next_target_in_probe_mm",
                 "pos_error_mm", "next_pos_error_mm", "angle_error_rad",
                 "next_angle_error_rad", "patient_index")

    def __post_init__(self) -> None:
        n = len(self.actions)
        if self.edge_kind is None:
            self.edge_kind = np.full(n, BRANCH, dtype=np.uint8)
        self.edge_kind = np.asarray(self.edge_kind, dtype=np.uint8)
        if self.edge_episode is None:
            self.edge_episode = np.full(n, -1, dtype=np.int32)
        if self.edge_timestep is None:
            self.edge_timestep = np.full(n, -1, dtype=np.int32)
        if self.edge_group is None:
            # A legacy file stored one fan per anchor and nothing else, so the anchor
            # index *is* the group; dense-rank it so ids stay contiguous from zero.
            _, group = np.unique(self.anchor_index, return_inverse=True)
            self.edge_group = np.where(self.edge_kind == BRANCH,
                                       group.astype(np.int32), -1).astype(np.int32)
        self.edge_episode = np.asarray(self.edge_episode, dtype=np.int32)
        self.edge_timestep = np.asarray(self.edge_timestep, dtype=np.int32)
        self.edge_group = np.asarray(self.edge_group, dtype=np.int32)

        for name in _FRAME_COLUMNS:
            value = getattr(self, name)
            if value is None:
                value = np.full(len(self.images), np.nan, dtype=np.float32)
            value = np.asarray(value, dtype=np.float32)
            if len(value) != len(self.images):
                raise ValueError(
                    f"{name} has {len(value)} rows against {len(self.images)} frames"
                )
            setattr(self, name, value)

        for name in _EDGE_COLUMNS:
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} rows against {n} edges"
                )
        if n and int(max(self.anchor_index.max(), self.next_index.max())) >= len(self.images):
            raise ValueError("an edge points past the end of `images`")

    def __len__(self) -> int:
        return len(self.actions)

    # ---------------------------------------------------------------- views ----
    @property
    def executed_actions(self) -> np.ndarray:
        """What the probe actually did, which is not always what was asked.

        ``apply`` clamps to the command rectangle and the pose is then snapped onto the
        body, so an action into a wall slides along it. Derived rather than stored: it
        is exactly ``next_command - command``, and a second copy could only ever drift
        away from the states it is supposed to describe.
        """
        return (self.next_command - self.command).astype(np.float32)

    @property
    def is_rollout(self) -> np.ndarray:
        return self.edge_kind == ROLLOUT

    @property
    def is_branch(self) -> np.ndarray:
        return self.edge_kind == BRANCH

    def target_visible(self, min_fraction: float = 0.001) -> np.ndarray:
        """Per-frame mask: was the task's target in the imaging plane?

        The threshold is an argument rather than a stored boolean for the same reason
        the distance weighting is: it is a reporting choice, and baking one into 9.6 M
        rows would mean regenerating to change it. NaN (not measured) is never visible.
        """
        return np.nan_to_num(self.frame_target_fraction, nan=0.0) >= min_fraction

    def lumbar_visible(self, min_fraction: float = 0.001) -> np.ndarray:
        """Per-frame mask: was any of L1-L5 in the imaging plane?"""
        return np.nan_to_num(self.frame_lumbar_fraction, nan=0.0) >= min_fraction

    @property
    def improved(self) -> np.ndarray:
        """Did this action move the probe closer? The one-step decision label."""
        return self.next_pos_error_mm < self.pos_error_mm

    def distance(self, w_pos: float = 0.03) -> np.ndarray:
        """The combined potential, recomputed on demand rather than baked into the file."""
        return w_pos * self.pos_error_mm + self.angle_error_rad

    def next_distance(self, w_pos: float = 0.03) -> np.ndarray:
        return w_pos * self.next_pos_error_mm + self.next_angle_error_rad

    # ------------------------------------------------------------- sampling ----
    def episodes(self) -> list[np.ndarray]:
        """Edge indices of each contiguous walk, ordered by timestep.

        A gap or a repeated timestep is an error rather than something to gloss over:
        a silently broken chain trains a temporal model on a jump cut.
        """
        rollout = np.flatnonzero(self.is_rollout)
        out = []
        for episode in np.unique(self.edge_episode[rollout]):
            edges = rollout[self.edge_episode[rollout] == episode]
            edges = edges[np.argsort(self.edge_timestep[edges], kind="stable")]
            steps = self.edge_timestep[edges]
            if not np.array_equal(steps, np.arange(len(steps))):
                raise ValueError(f"episode {int(episode)} has timesteps {steps.tolist()}")
            if not np.array_equal(self.next_index[edges[:-1]], self.anchor_index[edges[1:]]):
                raise ValueError(f"episode {int(episode)} is not frame-contiguous")
            out.append(edges)
        return out

    def windows(self, n_frames: int, frameskip: int = 1,
                exit_action: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Contiguous windows for the temporal baselines.

        Returns ``(frame_index, action)``. ``frame_index`` is ``(W, n_frames)`` into
        :attr:`images`; ``action`` is ``(W, n_frames - 1, frameskip, 3)``, or
        ``(W, n_frames, frameskip, 3)`` with ``exit_action``. Action ``w, i`` is the
        sequence of steps along the edge from frame ``i`` to frame ``i + 1`` — the
        alignment both upstream methods use: the action at ``t`` is the one that produced ``t + 1``.
        With ``frameskip > 1`` a loader concatenates or sums that inner axis; keeping the
        steps separate means the file does not choose for it.

        ``exit_action`` adds the step *leaving* the last frame, because DINO-WM's model
        packs one action with every frame and its slicer therefore reads ``num_frames``
        actions for ``num_frames`` frames. Upstream would have a loader pad that last row;
        a rollout already contains the real step, so windows are dropped at the end of an
        episode instead of inventing one. The loss excludes the action dimensions anyway,
        but a real value keeps rollout-time behaviour identical to training.

        Only rollout edges are eligible, so this returns an empty array on a shard that
        holds branches alone.
        """
        if n_frames < 2:
            raise ValueError(f"a window needs at least two frames, got {n_frames}")
        if frameskip < 1:
            raise ValueError(f"frameskip must be >= 1, got {frameskip}")

        span = (n_frames - 1) * frameskip
        n_steps = n_frames if exit_action else n_frames - 1
        needed = n_steps * frameskip
        frames, steps = [], []
        for edges in self.episodes():
            chain = np.concatenate([self.anchor_index[edges[:1]], self.next_index[edges]])
            for start in range(len(chain) - needed):
                frames.append(chain[start:start + span + 1:frameskip])
                steps.append(self.actions[edges[start:start + needed]])
        if not frames:
            return (np.zeros((0, n_frames), dtype=np.int32),
                    np.zeros((0, n_steps, frameskip, 3), dtype=np.float32))
        return (np.asarray(frames, dtype=np.int32),
                np.asarray(steps, dtype=np.float32).reshape(
                    len(steps), n_steps, frameskip, 3))

    def groups(self) -> list[np.ndarray]:
        """Edge indices of each branch fan — the K candidates from one anchor."""
        branch = np.flatnonzero(self.is_branch)
        return [branch[self.edge_group[branch] == g]
                for g in np.unique(self.edge_group[branch])]

    # ------------------------------------------------------------------ io ----
    def save(self, path) -> None:
        np.savez_compressed(path, patients=np.array(self.patients),
                            **{f: getattr(self, f) for f in self._FIELDS})

    @classmethod
    def load(cls, path, *, with_images: bool = True) -> TransitionBatch:
        """Read a shard. ``with_images=False`` leaves the pixels on disk.

        A shard's frames decompress to ~0.7 GB, so holding a 292-patient split open costs
        ~200 GB of RAM — more than any node here has. Every consumer that reads *cached
        latents* rather than pixels (predictor training, the branch gate, the ranker)
        needs only the edge columns, which are three orders of magnitude smaller. They
        pass ``with_images=False`` and get a batch whose ``images`` knows its own length,
        so index validation still runs, but refuses to be indexed.
        """
        z = np.load(path)
        missing = [f for f in cls._REQUIRED if f not in z]
        if missing:
            raise ValueError(
                f"{path}: missing {missing} — this file predates the split of the "
                "distance label into position and angle, and must be regenerated"
            )
        # `images` is read last and only if wanted: naming it in this comprehension
        # would decompress 0.7 GB before the placeholder could replace it.
        columns = {f: z[f] for f in cls._REQUIRED if f != "images"}
        columns["images"] = (z["images"] if with_images
                             else _FramesOnDisk.peek(z, path))
        # Absent trajectory and visibility columns are recoverable, not fatal: the first
        # from the anchor index, the second by re-reslicing. See `__post_init__`.
        optional = _EDGE_COLUMNS + _FRAME_COLUMNS
        columns.update({f: z[f] for f in optional if f in z and f not in columns})
        return cls(**columns, patients=[str(p) for p in z["patients"]])

    @classmethod
    def concat(cls, batches: list[TransitionBatch]) -> TransitionBatch:
        """Join shards — in practice one patient's rollouts and its branches.

        Frame indices, episode ids and group ids are all local to a batch, so each is
        offset past the previous batch rather than colliding with it.
        """
        batches = [b for b in batches if len(b)]
        if not batches:
            raise ValueError("cannot concatenate an empty list of batches")
        if len({b.images.shape[1:] for b in batches}) != 1:
            raise ValueError("batches disagree about the image shape")

        patients: list[str] = []
        for b in batches:
            for pid in b.patients:
                if pid not in patients:
                    patients.append(pid)

        frame_offset = episode_offset = group_offset = 0
        columns: dict[str, list[np.ndarray]] = {
            name: [] for name in _EDGE_COLUMNS + _FRAME_COLUMNS}
        images = []
        for b in batches:
            images.append(b.images)
            for name in _EDGE_COLUMNS + _FRAME_COLUMNS:
                columns[name].append(np.asarray(getattr(b, name)).copy())
            columns["anchor_index"][-1] += frame_offset
            columns["next_index"][-1] += frame_offset
            rollout, branch = b.is_rollout, b.is_branch
            columns["edge_episode"][-1][rollout] += episode_offset
            columns["edge_group"][-1][branch] += group_offset
            columns["patient_index"][-1] = np.array(
                [patients.index(b.patients[i]) for i in b.patient_index], dtype=np.int32
            )
            frame_offset += len(b.images)
            episode_offset += int(b.edge_episode[rollout].max()) + 1 if rollout.any() else 0
            group_offset += int(b.edge_group[branch].max()) + 1 if branch.any() else 0

        return cls(images=np.concatenate(images), patients=patients,
                   **{name: np.concatenate(values) for name, values in columns.items()})


@dataclass
class _Edges:
    """Accumulator shared by both generators, so the column bookkeeping exists once."""

    target_id: int
    lumbar_ids: tuple[int, ...]
    images: list[np.ndarray] = field(default_factory=list)
    pids: list[str] = field(default_factory=list)
    columns: dict[str, list] = field(
        default_factory=lambda: {name: [] for name in _EDGE_COLUMNS})
    frame_columns: dict[str, list] = field(
        default_factory=lambda: {name: [] for name in _FRAME_COLUMNS})

    def frame(self, obs: np.ndarray, info) -> int:
        """Store one frame and how much of the target anatomy it actually shows.

        ``info.labels`` is the slice the renderer already took at this pose — image and
        labels come out of the same reslice, so this is the anatomy in *this* frame, not
        a re-registered estimate of it. Measuring here costs 0.07 ms against the
        renderer's 18.6; recovering it later costs a full reslice pass over every frame.
        """
        self.images.append(_u8(obs))
        labels = getattr(info, "labels", None)
        if labels is None:
            lumbar = target = np.nan
        else:
            lumbar = float(np.isin(labels, self.lumbar_ids).mean())
            target = float((labels == self.target_id).mean())
        self.frame_columns["frame_lumbar_fraction"].append(lumbar)
        self.frame_columns["frame_target_fraction"].append(target)
        return len(self.images) - 1

    def patient(self, pid: str) -> int:
        if pid not in self.pids:
            self.pids.append(pid)
        return self.pids.index(pid)

    def add(self, src: int, dst: int, action: SurfaceDelta, info, next_info, *,
            kind: int, episode: int = -1, timestep: int = -1, group: int = -1) -> None:
        add = self.columns
        add["anchor_index"].append(src)
        add["next_index"].append(dst)
        add["actions"].append(action.as_array())
        add["command"].append(info.command)
        add["next_command"].append(next_info.command)
        add["target_in_probe_mm"].append(info.target_in_probe_mm)
        add["next_target_in_probe_mm"].append(next_info.target_in_probe_mm)
        add["pos_error_mm"].append(info.pos_error_mm)
        add["next_pos_error_mm"].append(next_info.pos_error_mm)
        add["angle_error_rad"].append(info.angle_error_rad)
        add["next_angle_error_rad"].append(next_info.angle_error_rad)
        add["patient_index"].append(self.patient(next_info.patient_id))
        add["edge_kind"].append(kind)
        add["edge_episode"].append(episode)
        add["edge_timestep"].append(timestep)
        add["edge_group"].append(group)

    def batch(self) -> TransitionBatch:
        dtype = {"anchor_index": np.int32, "next_index": np.int32,
                 "patient_index": np.int32, "edge_kind": np.uint8,
                 "edge_episode": np.int32, "edge_timestep": np.int32,
                 "edge_group": np.int32}
        return TransitionBatch(
            images=np.stack(self.images) if self.images else np.zeros((0, 0, 0), np.uint8),
            patients=self.pids,
            **{name: np.array(values, dtype=dtype.get(name, np.float32))
               for name, values in self.columns.items()},
            **{name: np.array(values, dtype=np.float32)
               for name, values in self.frame_columns.items()},
        )


def sample_actions(rng: np.random.Generator, k: int, max_action: np.ndarray,
                   include_zero: bool = True) -> list[SurfaceDelta]:
    """K actions spanning the whole box, not a demonstration's narrow cone.

    One is the null action when ``include_zero``: without it the model never sees what
    "nothing happens" looks like, and cannot represent an action having no effect.
    """
    out = []
    if include_zero:
        out.append(SurfaceDelta(0.0, 0.0, 0.0))
    while len(out) < k:
        a = rng.uniform(-max_action, max_action)
        out.append(SurfaceDelta(float(a[0]), float(a[1]), float(a[2])))
    return out[:k]


def branch_transitions(env: USNavEnv, n_states: int, k_actions: int = 8, *,
                       patient_id: str | None = None, seed: int = 0,
                       progress: bool = False) -> TransitionBatch:
    """Sample ``n_states`` states and expand each with ``k_actions`` actions."""
    if k_actions < 2:
        raise ValueError(
            f"k_actions={k_actions} gives one action per state, which is the degenerate "
            "case this function exists to avoid — the predictor cannot learn to "
            "condition on the action from it"
        )
    rng = np.random.default_rng(seed)
    env.rng = rng
    edges = _Edges(*_label_ids(env))

    for group in _progress(range(n_states), progress, patient_id or "states"):
        obs, info = env.reset(patient_id=patient_id)
        anchor = edges.frame(obs, info)
        actions = sample_actions(rng, k_actions, env.task.max_action)
        for action, (obs_next, info_next) in zip(actions, env.look_ahead(actions)):
            edges.add(anchor, edges.frame(obs_next, info_next), action, info, info_next,
                      kind=BRANCH, group=group)
    return edges.batch()


def rollout_transitions(env: USNavEnv, n_episodes: int, episode_len: int, *,
                        patient_id: str | None = None, seed: int = 0,
                        progress: bool = False) -> TransitionBatch:
    """Contiguous random walks — the chains a temporal world model trains on.

    The walk is uniform over the action box rather than goal-directed. A demonstration
    would visit only the states an expert visits, and a world model asked to evaluate a
    candidate action has to be right about the states it has *not* been steered into.
    Coverage, not competence, is what this data is for.

    Appearance is drawn once at ``reset`` and held for the episode, so the only thing
    changing along a chain is the anatomy the probe is looking at.
    """
    if n_episodes < 1:
        raise ValueError(f"n_episodes must be >= 1, got {n_episodes}")
    if episode_len < 1:
        raise ValueError(f"episode_len must be >= 1, got {episode_len}")
    if episode_len > env.task.max_steps:
        raise ValueError(
            f"episode_len={episode_len} exceeds the task's max_steps="
            f"{env.task.max_steps}; raise NavTask.max_steps rather than generating "
            "episodes the environment would truncate"
        )
    rng = np.random.default_rng(seed)
    env.rng = rng
    edges = _Edges(*_label_ids(env))

    for episode in _progress(range(n_episodes), progress, patient_id or "episodes"):
        obs, info = env.reset(patient_id=patient_id)
        src = edges.frame(obs, info)
        for timestep in range(episode_len):
            action = sample_actions(rng, 1, env.task.max_action, include_zero=False)[0]
            obs_next, _, _, _, info_next = env.step(action)
            dst = edges.frame(obs_next, info_next)
            edges.add(src, dst, action, info, info_next,
                      kind=ROLLOUT, episode=episode, timestep=timestep)
            src, info = dst, info_next
    return edges.batch()


def generate_patient(env: USNavEnv, patient_id: str, *, n_states: int, k_actions: int,
                     n_episodes: int, episode_len: int, seed: int = 0,
                     progress: bool = False) -> TransitionBatch:
    """One patient's shard: both edge kinds, in one file.

    The two generators are seeded apart so the rollout starts are not the branch anchors
    replayed; sharing a seed would quietly halve the states the shard covers.
    """
    parts = []
    if n_episodes and episode_len:
        parts.append(rollout_transitions(env, n_episodes, episode_len,
                                         patient_id=patient_id, seed=seed,
                                         progress=progress))
    if n_states and k_actions:
        parts.append(branch_transitions(env, n_states, k_actions, patient_id=patient_id,
                                        seed=seed + 500_000, progress=progress))
    if not parts:
        raise ValueError("asked for neither rollouts nor branches")
    return parts[0] if len(parts) == 1 else TransitionBatch.concat(parts)


def generate_population(env: USNavEnv, out_dir, n_states: int, k_actions: int = 8, *,
                        n_episodes: int = 0, episode_len: int = 0,
                        seed: int = 0, progress: bool = True) -> dict[str, int]:
    """One shard per patient. Embarrassingly parallel — split across array-job tasks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for i, pid in enumerate(sorted(env.patients)):
        batch = generate_patient(env, pid, n_states=n_states, k_actions=k_actions,
                                 n_episodes=n_episodes, episode_len=episode_len,
                                 seed=seed + 1000 * i, progress=progress)
        batch.save(out_dir / f"{pid}.npz")
        counts[pid] = len(batch)
    return counts


#: Bump when a change alters the pixels or the semantics of a generated shard, so that
#: two manifests that disagree here are known to be incomparable without reading further.
MANIFEST_VERSION = 2

#: The only field a policy may consume under the `US-only` protocol. Everything else in a
#: shard is supervision, evaluation or provenance. Recorded in the manifest rather than
#: left to a convention, because a convention is what a future loader silently breaks:
#: `command` is the probe's pose in the *patient's own* surface frame, which a real robot
#: cannot obtain without the registration this project exists to avoid needing.
POLICY_INPUTS = ("images",)


def generation_manifest(env: USNavEnv, **extra) -> dict:
    """Everything needed to say what a shard is, and to know when two are incomparable.

    A shard records what was generated; this records *how*. The distinction matters
    because none of it is recoverable from the arrays: two runs whose randomization
    ranges or renderer flags differ produce images that look alike and are not the same
    distribution. Without this, a train set and a test set generated a month apart cannot
    be shown to share a renderer -- and the cross-patient claim rests on their doing so.
    """
    cfg, task = env.imaging, env.task

    def numbers(obj, names):
        return {name: _jsonable(getattr(obj, name)) for name in names}

    geometry = {"class": type(cfg.geometry).__name__}
    geometry.update({f.name: _jsonable(getattr(cfg.geometry, f.name))
                     for f in fields(cfg.geometry)})

    imaging = {
        "renderer": cfg.renderer,
        "use_ct": bool(cfg.use_ct),
        "randomize_appearance": bool(cfg.randomize),
        "sonogym_exact": bool(cfg.sonogym_exact),
        "truncate_voxels": bool(cfg.truncate_voxels),
        "device": cfg.device,
        "geometry": geometry,
        "params": {f.name: _jsonable(getattr(cfg.params, f.name))
                   for f in fields(cfg.params)},
    }
    if cfg.mb_ranges is not None:
        imaging["randomization_ranges"] = {
            f.name: _jsonable(getattr(cfg.mb_ranges, f.name))
            for f in fields(cfg.mb_ranges)}

    return {
        "manifest_version": MANIFEST_VERSION,
        "generator_commit": _git_commit(),
        "imaging": imaging,
        "task": numbers(task, (
            "target", "goal_alpha", "w_pos", "max_steps", "bounds", "init_bounds",
            "action_scale", "max_action", "per_patient_bounds", "goal_in_plane",
            "goal_search_radius", "success_mm", "terminate_on_success",
            "clamp_init_to_bounds")),
        "protocol": {
            "policy_inputs": list(POLICY_INPUTS),
            "note": ("every other column is supervision, evaluation or provenance; "
                     "`command` in particular is already expressed in the patient's own "
                     "surface frame and must never be fed to a policy"),
        },
        **extra,
    }


def _git_commit() -> str | None:
    """The generating commit, or None outside a checkout. Never fatal."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return value


def _label_ids(env: USNavEnv) -> tuple[int, tuple[int, ...]]:
    """The ids to count in a label slice: the task's target, and the lumbar column.

    The target's id comes from the patient's own ``TargetInfo``, because that is by
    definition the id present in *that* volume. The lumbar ids come from the shared
    TotalSegmentator table instead, because a task's ``OrganSet`` need not list every
    level — an organ set that happens to omit L2 must not make L2 invisible here.

    Ids are taken from one patient: the population is required to agree on them
    (``build_population_atlas`` rejects a patient that does not), and a generator run
    covers one patient in practice.
    """
    patient = next(iter(env.patients.values()))
    return (int(patient.target(env.task.target).label_id),
            tuple(totalseg_label_id(name) for name in LUMBAR))


def _progress(iterable, enabled: bool, desc: str):
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc)


def _u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
