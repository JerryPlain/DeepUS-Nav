"""The navigation MDP — SonoGym's protocol, on our generator.

One object, two uses:

* **as a data generator** — roll random actions to produce ``(o, a, o')`` transitions
  with exact labels, which is what the world model trains on
  (:func:`deepusnav.envs.generate.branch_transitions`);
* **as an environment** — ``reset`` / ``step`` for closed-loop evaluation and for
  training a model-free baseline.

They are the same thing, so writing the environment costs almost nothing over writing
the generator, and it keeps the closed-loop experiment available without committing to
it now. The main line (one-step decision accuracy, evaluated offline) never calls
``step``.

Everything the protocol needs is taken from SonoGym rather than invented, so the two are
comparable by construction:

============== ==========================================================
observation    the ultrasound image alone (their ``state_space = 0``)
state          ``(x, z, α)`` on the skin height map, in voxel-index units
action         ``(Δx, Δz, Δα)``, scaled by ``[2, 2, 0.1]``, clamped to
               ``[4, 4, 0.2]`` — 4 index units is 6 mm at 1.5 mm/voxel
goal           the target vertebra's ``(x, z)`` plus a fixed goal angle
reward         potential-based, ``r_t = d_{t-1} - d_t`` with
               ``d = w₁‖Δpos‖ + |Δangle|`` and ``w₁ = 0.03``
termination    timeout only — their ``out_of_bounds`` is hard-coded to zero
============== ==========================================================

Four deliberate departures:

* SonoGym defines **no success threshold** and does **not report step counts**, so
  ``success_mm`` and the step-to-success counter are ours. Their two metrics (final
  position and rotation error) are reported alongside, unchanged, so nothing rests on
  our additions alone. Success is reported in two tiers (``protocol.FINE_MM`` = 10 mm,
  ``protocol.COARSE_MM`` = 20 mm) plus a level-scale flag (target vertebra in view),
  because a population point target cannot promise better than its own ~20 mm spread
  and must not be scored as if it could. Final error alone rewards standing still --
  ``no_op`` scores the mean initial error there -- so it is never the headline;
* ``goal_in_plane`` puts the goal where the target is actually visible rather than where
  its indices match;
* the default movement and initial angle ranges both end at ``pi``, so the canonical
  transverse goal is reachable and every initial state is valid. SonoGym instead sets
  the goal to 3.14, caps motion at 3.0, and samples initial angles up to 3.5;
* ``clamp_init_to_bounds`` starts an episode only where it can also move. Their two
  rectangles disagree about the rotation, which makes the null action rotate the probe
  on a fifth of states — see :meth:`NavTask.init_bounds_for`.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from ..anatomy.patient import PatientAsset
from ..probe.imaging import ImagingConfig, render_view
from ..probe.pose import target_in_probe_frame
from ..probe.surface_cmd import (
    NAV_INIT_RANGE,
    NAV_RANGE,
    SONOGYM_ACTION_SCALE,
    SONOGYM_MAX_ACTION,
    SurfaceCommand,
    SurfaceDelta,
    anatomy_centred_bounds,
    apply,
    sample_command,
)


@dataclass
class NavTask:
    """Task definition with SonoGym's protocol and corrected angular bounds."""

    target: str = "vertebrae_L4"
    goal_alpha: float = np.pi  # canonical transverse plane; SonoGym uses 3.14
    w_pos: float = 0.03  # their `reward.w_pos`
    max_steps: int = 100
    bounds: np.ndarray = field(default_factory=lambda: NAV_RANGE.copy())
    init_bounds: np.ndarray = field(default_factory=lambda: NAV_INIT_RANGE.copy())
    action_scale: np.ndarray = field(default_factory=lambda: SONOGYM_ACTION_SCALE.copy())
    max_action: np.ndarray = field(default_factory=lambda: SONOGYM_MAX_ACTION.copy())
    # Anchor the command range to each subject's own lumbar spine. False reproduces
    # SonoGym's fixed rectangle, which is only meaningful on their 12 subjects.
    per_patient_bounds: bool = True
    # Choose the goal so its imaging plane cuts the target, rather than so its (x, z)
    # indices match the target's. False restores SonoGym's literal definition.
    goal_in_plane: bool = True
    # Start only where the probe can also move. See `init_bounds_for`.
    clamp_init_to_bounds: bool = True
    goal_search_radius: float = 25.0  # index units; 25 is ~37 mm at 1.5 mm/voxel
    # Execution noise: the probe lands off the commanded motion by a zero-mean Gaussian
    # per step (sd per translation axis in mm, rotation in rad) while the robot keeps
    # believing it went where it was told -- skin slip, tissue give. The policy is shown
    # the believed pose; the image, the reward and every metric use the true one. 0 is the
    # noiseless environment, bit for bit.
    motion_noise_mm: float = 0.0
    motion_noise_rad: float = 0.0
    _goal_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def bounds_for(self, patient: PatientAsset) -> np.ndarray:
        if not self.per_patient_bounds:
            return self.bounds
        return anatomy_centred_bounds(patient, self.bounds, self.target)

    def init_bounds_for(self, patient: PatientAsset) -> np.ndarray:
        """Where an episode may start — by default, only where it may also move.

        The corrected defaults already agree. SonoGym's literal two rectangles do not:
        `init_x_z_range` spans alpha in [1.5, 3.5] while the movement range spans
        [1.0, 3.0]. A fifth of starts therefore land outside the reachable set, and the
        first `apply` drags alpha back by up to 0.5 rad **whatever action was requested**.
        Measured on the old debug shards: 20.8 % of anchors sit above alpha = 3.0, and on
        those the null action rotates the probe by as much as 0.44 rad.

        For a policy that is a slightly odd first step. For a world model it is
        poison, and precisely in the samples that matter most: the null action is the
        one that teaches what "nothing happens" looks like, and on a fifth of states it
        is teaching the opposite. Intersecting the two rectangles costs 25 % of the
        rotation range and makes the requested action equal the executed one.

        `clamp_init_to_bounds=False` restores their literal pair of rectangles.
        """
        bounds = (self.init_bounds if not self.per_patient_bounds
                  else anatomy_centred_bounds(patient, self.init_bounds, self.target))
        if not self.clamp_init_to_bounds:
            return bounds
        reachable = self.bounds_for(patient)
        low = np.maximum(bounds[0], reachable[0])
        high = np.minimum(bounds[1], reachable[1])
        if np.any(low > high):
            raise ValueError(
                f"{patient.pid}: the start and movement rectangles do not overlap"
            )
        return np.stack([low, high])

    # Ours, because their protocol has no equivalent. Reported *alongside* their two
    # metrics, never instead of them.
    success_mm: float = 10.0
    terminate_on_success: bool = False  # False = their behaviour: run to timeout

    def projected_goal(self, patient: PatientAsset) -> SurfaceCommand:
        """SonoGym's goal: the target's (x, z) indices, plus the fixed goal angle.

        Their `use_vertebra_goal` puts the goal directly on the target vertebra with a
        zero offset, so this is the centroid taken back through the affine into voxel
        indices — the same units the command lives in.
        """
        inv = np.linalg.inv(patient.affine)
        vox = inv[:3, :3] @ patient.target(self.target).centroid_mm + inv[:3, 3]
        return SurfaceCommand(float(vox[0]), float(vox[2]), self.goal_alpha)

    def goal_command(self, patient: PatientAsset,
                     geometry=None) -> SurfaceCommand:
        """The goal pose, chosen so its imaging plane actually cuts the target.

        Matching the target's (x, z) indices does *not* put the target in the image.
        The probe enters along the surface normal, and on the lower back that normal is
        not perpendicular to the spine, so following it inward lands a median 12 mm off
        along the spine — while a B-mode slice is thin in exactly that direction and
        the vertebrae are only ~30 mm apart. Measured over all 417 subjects at the
        projected goal: L4 out of plane by more than 3 mm on 84 %, the most-visible
        vertebra on only 63 %, and the one usually seen instead is its caudal
        neighbour L5.

        That would have been a task whose distance labels are exactly right and whose
        goal view does not show the target. Solving for the plane instead lifts "L4 is
        the most-visible vertebra" from 63.3 % to 98.3 % and "L4 visible at all" from
        86.1 % to 99.5 %.

        ``goal_in_plane=False`` restores their literal definition for comparison.
        """
        if not self.goal_in_plane:
            return self.projected_goal(patient)

        key = (patient.pid, self.target, float(self.goal_alpha),
               None if geometry is None else float(geometry.depth_mm))
        cached = self._goal_cache.get(key)
        if cached is None:
            cached = self._solve_goal(patient, geometry)
            self._goal_cache[key] = cached
        return cached

    def _solve_goal(self, patient: PatientAsset, geometry) -> SurfaceCommand:
        """Grid search on the skin for the command whose plane contains the target."""
        hm = patient.heightmap
        centre = patient.target(self.target).centroid_mm
        start = self.projected_goal(patient)

        # Read the extent off the sampling grid rather than off named fields: the convex
        # and linear geometries share `plane_grid` but not `pitch_mm` or `fov_deg`.
        half_lat = depth = None
        if geometry is not None:
            grid = geometry.plane_grid()
            half_lat, depth = float(np.abs(grid[0]).max()), float(grid[2].max())

        offsets = np.arange(-self.goal_search_radius, self.goal_search_radius + 1.0, 1.0)
        best, best_cost = start, np.inf
        for dx in offsets:
            for dz in offsets:
                x, z = hm.snap_to_valid(start.x + dx, start.z + dz)
                cmd = SurfaceCommand(x, z, self.goal_alpha)
                v = target_in_probe_frame(cmd.pose(hm), centre)
                # Elevation dominates: the slice is thin there, so a millimetre out of
                # plane costs more than a millimetre off-centre inside it. Keeping the
                # target inside the fan laterally is worth 2.4 points of "L4 is the
                # most-visible vertebra" — measured, not assumed.
                cost = abs(float(v[1])) + 0.5 * max(0.0, -float(v[2]))
                if half_lat is not None:
                    cost += 0.25 * max(0.0, abs(float(v[0])) - half_lat)
                    cost += 0.5 * max(0.0, float(v[2]) - 0.8 * depth)
                if cost < best_cost:
                    best, best_cost = cmd, cost
        return best


@dataclass
class StepInfo:
    """Everything about a step that is not the observation. Never shown to a policy."""

    command: np.ndarray  # (3,) the (x, z, α) state
    goal: np.ndarray  # (3,)
    pose: np.ndarray  # (4, 4) T_world_from_probe
    target_in_probe_mm: np.ndarray  # (3,) the localisation label
    pos_error_mm: float
    angle_error_rad: float
    distance: float  # the reward potential
    labels: np.ndarray | None = None
    patient_id: str = ""
    step: int = 0
    #: (2,) signed ``current - goal`` in mm along CT axis 0 (lateral) and CT axis 2
    #: (cranio-caudal) -- the two components of ``pos_error_mm``.
    pos_error_xy_mm: np.ndarray | None = None
    #: (4, 4) where the probe really is, when execution noise separates it from ``pose``
    #: (which is then the robot's belief). ``None`` means they are the same.
    true_pose: np.ndarray | None = None

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "labels"}
        return d


class USNavEnv:
    """Navigate the probe to a target vertebra, seeing only the ultrasound image."""

    def __init__(self, patients: list[PatientAsset], task: NavTask | None = None,
                 imaging: ImagingConfig | None = None, seed: int = 0,
                 randomize_appearance: bool = True):
        if not patients:
            raise ValueError("USNavEnv needs at least one patient")
        self.patients = {p.pid: p for p in patients}
        self.task = task or NavTask()
        self.imaging = imaging or ImagingConfig(randomize=randomize_appearance)
        self.rng = np.random.default_rng(seed)

        missing = [p.pid for p in patients if self.task.target not in p.targets]
        if missing:
            raise ValueError(f"{self.task.target!r} absent in patients: {missing}")

        self._patient: PatientAsset | None = None
        self._cmd: SurfaceCommand | None = None
        self._nominal: SurfaceCommand | None = None  # the robot's belief under noise
        self._noise_rng: np.random.Generator | None = None
        self._goal: SurfaceCommand | None = None
        self._params = None
        self._step = 0
        self._distance = 0.0

    # ------------------------------------------------------------ gym-ish ----
    def reset(self, patient_id: str | None = None,
              command: SurfaceCommand | None = None) -> tuple[np.ndarray, StepInfo]:
        """Place the probe at a random valid start on a (random) patient."""
        pid = patient_id or str(self.rng.choice(sorted(self.patients)))
        self._patient = self.patients[pid]
        self._goal = self.task.goal_command(self._patient, self.imaging.geometry)
        self._cmd = command or sample_command(self._patient.heightmap, self.rng,
                                              self.task.init_bounds_for(self._patient))
        self._nominal = self._cmd
        if self._noisy:
            # Seeded from the episode generator's state without drawing from it, so the
            # start, the appearance and the speckle stay those of the noiseless episode,
            # and from the patient, so two patients' episode k do not share one noise draw.
            self._noise_rng = np.random.default_rng(
                [int(self.rng.bit_generator.state["state"]["state"]) % (2 ** 63),
                 zlib.crc32(pid.encode())])
        # Appearance is drawn once per episode: redrawing per frame would make it
        # flicker into noise no forward model could predict.
        self._params = self.imaging.sample_params(self.rng)
        self._step = 0
        obs, info = self._observe()
        self._distance = info.distance
        return obs, info

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, StepInfo]:
        """Apply a raw policy output. Returns ``(obs, reward, terminated, truncated, info)``."""
        if self._cmd is None:
            raise RuntimeError("call reset() before step()")
        delta = (action if isinstance(action, SurfaceDelta)
                 else SurfaceDelta.from_policy(action, self.task.action_scale,
                                               self.task.max_action))
        if self._noisy:
            self._nominal = self._move(self._nominal, delta)
            sp = self.patient.heightmap.spacing_mm
            n = self._noise_rng.standard_normal(3) * np.array(
                [self.task.motion_noise_mm / sp[0], self.task.motion_noise_mm / sp[2],
                 self.task.motion_noise_rad])
            executed = SurfaceDelta(delta.dx + n[0], delta.dz + n[1], delta.dalpha + n[2])
            self._cmd = self._move(self._cmd, executed)
        else:
            self._cmd = self._move(self._cmd, delta)
            self._nominal = self._cmd
        self._step += 1

        obs, info = self._observe()
        reward = self._distance - info.distance  # potential-based, exactly as theirs
        self._distance = info.distance

        reached = info.pos_error_mm <= self.task.success_mm
        terminated = bool(reached and self.task.terminate_on_success)
        truncated = self._step >= self.task.max_steps
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------ internals ----
    def _observe(self) -> tuple[np.ndarray, StepInfo]:
        assert self._patient is not None and self._cmd is not None and self._goal is not None
        p, hm = self._patient, self._patient.heightmap
        # `nearest` is upstream's truncated height-map lookup; see ImagingConfig.
        pose = self._cmd.pose(hm, nearest=self.imaging.sonogym_exact)
        # Speckle is redrawn every frame (see deepusnav.us.sonogym_mb) but drawn from the
        # env's own generator, so a seeded episode is reproducible frame for frame.
        image, labels = render_view(p, pose, self.imaging, params=self._params,
                                    rng=self.rng)

        cur, goal = self._cmd.as_array(), self._goal.as_array()
        spacing = hm.spacing_mm
        d_index = cur[:2] - goal[:2]
        d_mm = d_index * spacing[[0, 2]]
        pos_error_mm = float(np.linalg.norm(d_mm))
        angle_error = float(_wrap_pi(cur[2] - goal[2]))

        believed, believed_pose = cur, pose
        if self._noisy and self._nominal is not None:
            believed = self._nominal.as_array()
            believed_pose = self._nominal.pose(hm, nearest=self.imaging.sonogym_exact)
        info = StepInfo(
            command=believed, goal=goal, pose=believed_pose,
            target_in_probe_mm=target_in_probe_frame(
                pose, p.target(self.task.target).centroid_mm),
            pos_error_mm=pos_error_mm,
            angle_error_rad=abs(angle_error),
            # The reward potential is in *command* units, matching their w_pos.
            distance=float(self.task.w_pos * np.linalg.norm(d_index) + abs(angle_error)),
            labels=labels, patient_id=p.pid, step=self._step,
            pos_error_xy_mm=np.asarray(d_mm, dtype=float),
            true_pose=pose if self._noisy else None,
        )
        return image, info

    # ------------------------------------------------------------ helpers ----
    @property
    def _noisy(self) -> bool:
        return self.task.motion_noise_mm > 0 or self.task.motion_noise_rad > 0

    @property
    def command(self) -> SurfaceCommand:
        if self._cmd is None:
            raise RuntimeError("call reset() first")
        return self._cmd

    @property
    def patient(self) -> PatientAsset:
        if self._patient is None:
            raise RuntimeError("call reset() first")
        return self._patient

    def look_ahead(self, actions) -> list[tuple[np.ndarray, StepInfo]]:
        """Render what each candidate action *would* produce, without moving.

        The ground truth a look-ahead planner has to approximate, and the label for
        one-step decision accuracy: which of these actions actually helps.
        """
        assert self._cmd is not None
        saved, saved_step = self._cmd, self._step
        out = []
        try:
            for a in actions:
                self._cmd = self._move(saved, a if isinstance(a, SurfaceDelta)
                                       else SurfaceDelta.from_policy(
                                           a, self.task.action_scale, self.task.max_action))
                out.append(self._observe())
        finally:
            self._cmd, self._step = saved, saved_step
        return out

    def candidate_poses(self, actions) -> np.ndarray:
        """``(N, 4, 4)`` world poses each candidate action would put the probe at.

        The kinematic half of `look_ahead` without the render: what the robot itself
        knows about a command before executing it -- its own surface model and the
        clamping `_move` applies. A policy that plans on position (the retrieval belief)
        needs this and not the image, and eight renders a step would be the whole budget.
        """
        assert self._cmd is not None
        # From the believed command: this is the robot's own kinematics, which under
        # execution noise do not know where the probe actually is.
        return np.stack([self._move(self._nominal, a if isinstance(a, SurfaceDelta)
                                    else SurfaceDelta.from_policy(
                                        a, self.task.action_scale, self.task.max_action)
                                    ).pose(self.patient.heightmap) for a in actions])

    def _move(self, cmd: SurfaceCommand, delta: SurfaceDelta) -> SurfaceCommand:
        """Clamp to the command rectangle, then slide onto the body if that left it.

        Two constraints, not one: SonoGym's rectangle bounds the *command*, but on our
        subjects up to a third of that rectangle hangs off the torso, where there is no
        surface normal and therefore no probe pose. Their 12 subjects never exposed it.
        """
        moved = apply(cmd, delta, self.task.bounds_for(self.patient))
        x, z = self.patient.heightmap.snap_to_valid(moved.x, moved.z)
        return SurfaceCommand(x, z, moved.alpha)


def _wrap_pi(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi
