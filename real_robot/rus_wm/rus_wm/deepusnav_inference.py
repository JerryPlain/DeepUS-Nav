"""
ROS 2 inference worker for DeepUSNav world models and population-atlas localisation.

The worker deliberately publishes policy-space proposals on its own topic.  It never
publishes Cartesian jog commands: converting the SonoGym surface action ``(dx, dz,
dalpha)`` to an FR3 motion requires a calibrated probe/surface adapter and safety checks
on the controller computer.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import SetBool

from .atlas_runtime import AtlasRuntime
from .model_profiles import resolve_model_profile
from .surface_motion import SurfaceMotionModel, basis_from_axes
from .fan_rectify import FanGeometry, FanRectifier
from .wm_planner import (AppearanceGoalCost, CEMPlanner, GreedyPlanner,
                         ImageGoalCost, check_goal_set, command_from_raw)


def _sensor_qos() -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


class DeepUSNavInference(Node):
    """Load selected model components and run guarded inference on the latest frame."""

    def __init__(self) -> None:
        super().__init__("deepusnav_inference")
        default_root = Path(os.environ.get("DEEPUSNAV_ROOT",
                                           Path.home() / "deepusnav")).expanduser()
        defaults = {
            "deepusnav_root": str(default_root),
            "model_profile": "atlas",
            # Empty selects the checkpoint belonging to model_profile.
            "checkpoint_path": "",
            "goal_image_path": "",
            # Used only by the fully manual custom profile.
            "atlas_enabled": False,
            "atlas_index_path": str(default_root.joinpath(
                "checkpoints/robot/atlas/",
                "vjepa2_vitl__grid4x4__metric.pt",
            )),
            "atlas_target_path": str(
                default_root / "checkpoints/robot/atlas/target_spine_cpr.json"
            ),
            "atlas_result_topic": "/deepusnav/atlas/localisation",
            "atlas_k": 8,
            "atlas_target_tolerance_mm": 20.0,
            # The retrieval *belief*: single-frame posteriors folded along the probe's own
            # odometry. Needs population_frame.json; empty leaves the node on the
            # single-frame localisation, which is the control arm, not the policy.
            "atlas_population_frame_path": str(
                default_root / "checkpoints/robot/atlas/population_frame.json"
            ),
            "atlas_belief_enabled": True,
            "atlas_belief_window": 3,
            "atlas_belief_k": 32,
            "atlas_belief_h_mm": 10.0,
            # "none" reports the belief and proposes nothing; "cem" runs the search the
            # simulated controller runs. Neither moves the robot: the proposal topic is not
            # wired to the jog adapter.
            "atlas_planner": "cem",
            "cem_num_samples": 300,
            "cem_opt_steps": 10,
            "cem_topk": 30,
            "cem_seed": 0,
            # The surface motion model, which is the one calibrated quantity in the loop.
            # Defaults are SonoGym's isotropic 1.5 mm grid aligned with the base axes: a
            # starting point to be replaced by a measured basis, not a measurement.
            "surface_voxel_mm": 1.5,
            "surface_rotation_rpy": [0.0, 0.0, 0.0],
            "surface_depth_per_step_mm": 0.0,
            # A measured basis, which is what a calibration on the phantom produces: the
            # base-frame millimetres of ONE grid index step along the two in-plane
            # anatomical axes. Both empty falls back to the isotropic grid above. Filling
            # them is the whole of the surface calibration.
            "surface_lateral_mm": [0.0, 0.0, 0.0],
            "surface_cranio_caudal_mm": [0.0, 0.0, 0.0],
            # Into the body, in base mm per index step. Zero derives it as the normal of
            # the other two; on a phantom lying on the table it is simply base -Z.
            "surface_depth_mm": [0.0, 0.0, 0.0],
            "device": "cuda",
            "ultrasound_topic": "/frame_grabber/us_img",
            "robot_pose_topic": "/fr3/current_pose",
            "status_topic": "/deepusnav/inference/status",
            "proposal_topic": "/deepusnav/inference/action_proposal",
            "enable_service": "/deepusnav/inference/set_enabled",
            "state_timeout_sec": 0.5,
            # How long the pose's own header stamp may stand still while messages keep
            # coming. Generous against state_timeout_sec: a real controller republishing at
            # 100 Hz advances its stamp every message, so anything beyond a second of a
            # standing stamp is a stuck relay rather than a slow one.
            "pose_stamp_timeout_sec": 2.0,
            # True refuses to run at all without a live robot, which is what a system that
            # will eventually drive one should default to. False runs anyway and degrades
            # explicitly: single-frame localisation still works because it never reads the
            # pose, while the belief and the planner are skipped and the status says so.
            # That is the shadow-evaluation setting -- hand-guiding the probe releases FCI
            # on an FR3, and the sweep test does not need odometry to be meaningful.
            "require_live_pose": True,
            "image_timeout_sec": 1.0,
            # The picture's own content must change. A source in FREEZE (the Siemens
            # auto-freezes after minutes without probe activity) keeps the capture card
            # emitting one frame at full rate, so arrival time and rate both stay green
            # while inference would fold live odometry against a static image.
            "image_frozen_timeout_sec": 2.0,
            "inference_rate_hz": 1.0,
            # The probe on the rig is a curved array and the atlas was fitted on a linear
            # one. With rectify_fan on, the sector is resampled into the atlas's own
            # 75 x 100 mm window before anything encodes it (rus_wm.fan_rectify). The fan
            # geometry is in pixels of the frame this node receives and the scale in mm
            # per screen pixel; tools/fan_fit.py measures both and can set them live.
            # Zeros mean "not fitted yet": the raw sector is fed and the status says so.
            "rectify_fan": False,
            "fan_apex_px": [0.0, 0.0],
            "fan_face_radius_px": 0.0,
            "fan_half_fov_deg": 0.0,
            "fan_bottom_radius_px": 0.0,
            "fan_mm_per_px": 0.0,
            "fan_lateral_offset_mm": 0.0,
            "rectified_topic": "/deepusnav/inference/encoder_input",
            # The world-model route, as the simulated world-model runs ran it. The goal is
            # the appearance goal set (`atlas_goal_image`, deployable) or one picture
            # (`image_goal`, the oracle protocol); the planner is MPC around CEM with
            # DINO-WM's constants, or the one-step greedy ablation. See wm_planner.py.
            "wm_goal": "atlas_appearance",
            "atlas_goal_feats_path": str(default_root / "checkpoints/robot/atlas/goal_feats_15mm.npy"),
            "wm_goal_k": 5,
            "wm_planner": "cem",
            "wm_horizon": 5,
            "wm_num_samples": 300,
            "wm_opt_steps": 10,
            "wm_topk": 30,
            "wm_var_scale": 1.0,
            "wm_n_taken_actions": 5,
            "wm_momentum": 0.0,
            "wm_chunk": 100,
            "wm_seed": 0,
            "wm_candidates": 8,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.params = {name: self.get_parameter(name).value for name in defaults}
        # One root moves every asset: an empty `deepusnav_root` falls back to
        # $DEEPUSNAV_ROOT (else ~/deepusnav), and relative asset paths resolve against it.
        root = Path(str(self.params["deepusnav_root"]).strip() or default_root).expanduser()
        self.params["deepusnav_root"] = str(root)
        for key in ("checkpoint_path", "goal_image_path", "atlas_index_path",
                    "atlas_target_path", "atlas_population_frame_path",
                    "atlas_goal_feats_path"):
            value = str(self.params[key]).strip()
            if value and not Path(value).expanduser().is_absolute():
                self.params[key] = str(root / value)
        self.rectifier: FanRectifier | None = self._build_rectifier(self.params)
        self.rectified_publisher = self.create_publisher(
            Image, str(self.params["rectified_topic"]), 1)
        self.add_on_set_parameters_callback(self._reject_runtime_change)
        self.model_profile = resolve_model_profile(
            self.params["model_profile"],
            self.params["deepusnav_root"],
            self.params["checkpoint_path"],
            bool(self.params["atlas_enabled"]),
        )

        self.bridge = CvBridge()
        self._lock = threading.Lock()
        self._image: Image | None = None
        self._pose: PoseStamped | None = None
        self._received_at: dict[str, float] = {}
        self._enabled = False
        self._busy = False
        self._last_wait_reason = "disabled"
        self._pose_stamp: tuple[int, int] | None = None
        self._pose_stamp_changed_at = -math.inf
        self._image_digest: bytes | None = None
        self._image_digest_changed_at = -math.inf

        callbacks = ReentrantCallbackGroup()
        qos = _sensor_qos()
        self.create_subscription(
            Image, self.params["ultrasound_topic"], self._on_image, qos,
            callback_group=callbacks,
        )
        self.create_subscription(
            PoseStamped, self.params["robot_pose_topic"], self._on_pose, qos,
            callback_group=callbacks,
        )
        status_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.status_publisher = self.create_publisher(
            String, self.params["status_topic"], status_qos
        )
        self.proposal_publisher = self.create_publisher(
            Float32MultiArray, self.params["proposal_topic"], 10
        )
        self.atlas_publisher = self.create_publisher(
            String, self.params["atlas_result_topic"], status_qos
        )
        self.create_service(
            SetBool, self.params["enable_service"], self._set_enabled,
            callback_group=callbacks,
        )

        self.world_model = None
        self.wm_goal_cost = None
        self.wm_planner = None
        self.device = str(self.params["device"])
        if self.model_profile.world_model_enabled:
            self._publish_status(f"loading {self.model_profile.name} world model")
            self._load_model(self.model_profile.checkpoint_path)
        # Both routes turn a raw action into base-frame millimetres through the same
        # calibrated motion model; the atlas additionally folds its odometry through it.
        surface_measured = self._build_surface_motion()
        self.atlas = None
        if self.model_profile.atlas_enabled:
            self._publish_status("loading population atlas")
            encoder_cache = {}
            if self.model_profile.world_model_enabled:
                encoder_cache[self.encoder_name] = (
                    self.encoder,
                    self.input_size,
                    self.patch,
                    self.feature_key,
                )
            frame_path = str(self.params["atlas_population_frame_path"]).strip()
            if not bool(self.params["atlas_belief_enabled"]):
                frame_path = ""
            self.atlas = AtlasRuntime(
                deepusnav_root=self.params["deepusnav_root"],
                index_path=self.params["atlas_index_path"],
                target_path=self.params["atlas_target_path"],
                device=self.device,
                k=int(self.params["atlas_k"]),
                target_tolerance_mm=float(self.params["atlas_target_tolerance_mm"]),
                encoder_cache=encoder_cache,
                population_frame_path=frame_path or None,
                belief_window=int(self.params["atlas_belief_window"]),
                belief_k=int(self.params["atlas_belief_k"]),
                belief_h_mm=float(self.params["atlas_belief_h_mm"]),
            )
            self.device = self.atlas.device
            # The belief's odometry has to see displacements in the frame A was fitted in.
            self.atlas.world_to_anatomical = self.surface_motion.base_to_anatomical_mm()
            self.atlas_planner = str(self.params["atlas_planner"]).strip().lower()
            if self.atlas_planner not in {"none", "cem"}:
                raise ValueError(
                    f"atlas_planner must be 'none' or 'cem', not {self.atlas_planner!r}"
                )
            if self.atlas_planner == "cem" and not self.atlas.belief_enabled:
                raise ValueError(
                    "atlas_planner=cem needs the belief; set atlas_population_frame_path "
                    "to population_frame.json or use atlas_planner=none"
                )
            self.get_logger().info(
                f"Atlas belief: window={self.atlas.belief_window} k={self.atlas.belief_k} "
                f"h={self.atlas.belief_h_mm:g} mm, planner={self.atlas_planner}, "
                f"step <= {self.surface_motion.policy_step_mm():.1f} mm "
                f"(clamp {self.surface_motion.max_step_mm():.1f} mm)"
                if self.atlas.belief_enabled
                else "Atlas belief disabled; reporting single-frame localisation only"
            )
            info = String()
            info.data = json.dumps({"status": "ready", **self.atlas.model_info()})
            self.atlas_publisher.publish(info)
        self._shared_encoder = (
            self.atlas is not None
            and self.model_profile.world_model_enabled
            and self.atlas.encoder is self.encoder
        )
        if self.atlas is not None and self.model_profile.world_model_enabled:
            self.get_logger().info(
                "Atlas shares the world-model encoder; each frame is encoded once"
                if self._shared_encoder
                else "Atlas uses its own encoder; each frame is encoded twice"
            )
        self._warm_up()
        period = 1.0 / max(0.1, float(self.params["inference_rate_hz"]))
        self.create_timer(period, self._tick, callback_group=callbacks)
        if self.model_profile.world_model_enabled:
            mode = ("goal-directed" if self.wm_goal_cost is not None
                    else "shadow (wm_goal=none: no proposals)")
        else:
            mode = "atlas-only"
        self._publish_status(
            f"ready (profile={self.model_profile.name}, {mode}, {self.device})"
        )

    #: Two things are worth changing mid-session, and a restart costs fifteen seconds of
    #: model loading and re-placing the probe on the phantom. The surface calibration:
    #: finding a sign inverted is what a first run is for, and rebuilding the motion model
    #: touches nothing the encoder or the bank depend on. And the fan rectification: its
    #: geometry is measured off the live picture with the node already running.
    _SURFACE_PARAMS = ("surface_lateral_mm", "surface_cranio_caudal_mm", "surface_depth_mm",
                       "surface_depth_per_step_mm")
    _FAN_PARAMS = ("rectify_fan", "fan_apex_px", "fan_face_radius_px", "fan_half_fov_deg",
                   "fan_bottom_radius_px", "fan_mm_per_px", "fan_lateral_offset_mm")
    _LIVE_PARAMS = _SURFACE_PARAMS + _FAN_PARAMS

    def _build_rectifier(self, params: dict) -> FanRectifier | None:
        """The sector-to-window resampler these parameters describe, or None.

        None with ``rectify_fan`` on is a fan that has not been fitted yet, and it is
        logged rather than raised so the node comes up and the fit can be done against
        its live picture; the status line then carries ``RAW FAN`` until it is.
        """
        if not bool(params["rectify_fan"]):
            return None
        try:
            geometry = FanGeometry.from_params(params)
            return FanRectifier(geometry, float(params["fan_mm_per_px"]),
                                lateral_offset_mm=float(params["fan_lateral_offset_mm"]))
        except (ValueError, TypeError, KeyError) as exc:
            self.get_logger().warning(
                f"rectify_fan is on but the fan is not usable ({exc}); feeding the RAW "
                "sector to the encoder. Run tools/fan_fit.py --apply against the live "
                "picture to set the geometry.")
            return None

    def _rectify_tag(self) -> str:
        if not bool(self.params.get("rectify_fan")):
            return ""
        rectifier = getattr(self, "rectifier", None)
        if rectifier is None:
            return " | RAW FAN (rectifier unset)"
        shape = getattr(rectifier, "_frame_shape", None)
        cov = f" {rectifier.coverage(shape):.0%}" if shape else ""
        return f" | rectified{cov}"

    def _reject_runtime_change(self, parameters) -> SetParametersResult:
        """Apply a surface-calibration or fan change; refuse every other parameter, loudly.

        ``self.params`` is a snapshot taken in ``__init__`` and the model, the Atlas and the
        timer are all built from it there, so a later change to those reaches nothing.  Left
        unguarded, ``ros2 param set model_profile atlas`` answers "Set parameter
        successful" and ``ros2 param get`` then reports ``atlas`` while the node goes on
        running ``dino`` -- a disagreement between what the operator was told and what is
        loaded, which is the kind that ends up in a bag's metadata unnoticed.
        """
        fixed = sorted(p.name for p in parameters if p.name not in self._LIVE_PARAMS)
        if fixed:
            reason = (f"deepusnav_inference reads its parameters once at start-up; "
                      f"{', '.join(fixed)} cannot change at runtime. Restart the node (or "
                      "the launch) with the new value instead.")
            self.get_logger().warning(f"refused parameter change: {reason}")
            return SetParametersResult(successful=False, reason=reason)
        pending = dict(self.params)
        for prm in parameters:
            pending[prm.name] = prm.value
        names = {p.name for p in parameters}
        surface_changed = bool(names & set(self._SURFACE_PARAMS))
        fan_changed = bool(names & set(self._FAN_PARAMS))

        motion = None
        if surface_changed:
            if getattr(self, "surface_motion", None) is None:
                return SetParametersResult(
                    successful=False,
                    reason="no surface motion model on this profile; the calibration is unused")
            try:
                motion = SurfaceMotionModel(
                    basis_mm=basis_from_axes(
                        [float(v) for v in pending["surface_lateral_mm"]],
                        [float(v) for v in pending["surface_cranio_caudal_mm"]],
                        depth_mm=([float(v) for v in pending["surface_depth_mm"]]
                                  if any(pending["surface_depth_mm"]) else None)),
                    depth_per_step_mm=float(pending["surface_depth_per_step_mm"]),
                )
            except (ValueError, TypeError) as exc:
                return SetParametersResult(successful=False, reason=f"invalid calibration: {exc}")

        rectifier = getattr(self, "rectifier", None)
        if fan_changed and bool(pending["rectify_fan"]):
            try:
                rectifier = FanRectifier(
                    FanGeometry.from_params(pending), float(pending["fan_mm_per_px"]),
                    lateral_offset_mm=float(pending["fan_lateral_offset_mm"]))
            except (ValueError, TypeError, KeyError) as exc:
                return SetParametersResult(successful=False, reason=f"invalid fan: {exc}")
        elif fan_changed:
            rectifier = None

        self.params = pending
        if motion is not None:
            self.surface_motion = motion
            if self.atlas is not None:
                self.atlas.world_to_anatomical = motion.base_to_anatomical_mm()
            self.get_logger().warning(
                "surface calibration changed live: lateral="
                f"{pending['surface_lateral_mm']} cranio={pending['surface_cranio_caudal_mm']} "
                f"depth={pending['surface_depth_mm']}; belief window reset")
        if fan_changed:
            self.rectifier = rectifier
            self.get_logger().warning(
                "fan rectification changed live: "
                + ("off, feeding the raw sector" if rectifier is None else
                   f"{rectifier.describe()['fan']} at {rectifier.mm_per_px:.4f} mm/px")
                + "; belief window reset")
        # The window was folded with the old map or the old picture; carrying it across
        # would mix two frames.
        if self.atlas is not None:
            self.atlas.reset_belief()
        return SetParametersResult(successful=True)

    def _publish_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.status_publisher.publish(msg)
        self.get_logger().info(text)

    def _build_surface_motion(self) -> bool:
        """The calibrated skin-plane motion model; True when it is measured, not a
        placeholder. Built before either route, because both convert a raw action into
        base-frame millimetres through it."""
        lateral = [float(v) for v in self.params["surface_lateral_mm"]]
        cranio = [float(v) for v in self.params["surface_cranio_caudal_mm"]]
        measured = any(lateral) or any(cranio)
        if measured:
            if not (any(lateral) and any(cranio)):
                raise ValueError(
                    "surface_lateral_mm and surface_cranio_caudal_mm are measured "
                    "together; one of them is still zero"
                )
            depth = [float(v) for v in self.params["surface_depth_mm"]]
            self.surface_motion = SurfaceMotionModel(
                basis_mm=basis_from_axes(lateral, cranio,
                                         depth_mm=depth if any(depth) else None),
                depth_per_step_mm=float(self.params["surface_depth_per_step_mm"]),
            )
        else:
            self.surface_motion = SurfaceMotionModel.isotropic(
                float(self.params["surface_voxel_mm"]),
                rx=float(self.params["surface_rotation_rpy"][0]),
                ry=float(self.params["surface_rotation_rpy"][1]),
                rz=float(self.params["surface_rotation_rpy"][2]),
                depth_per_step_mm=float(self.params["surface_depth_per_step_mm"]),
            )
        self.get_logger().info(
            "surface motion: measured basis from the phantom" if measured
            else "surface motion: UNCALIBRATED isotropic placeholder -- the proposed "
                 "direction is only meaningful once surface_lateral_mm and "
                 "surface_cranio_caudal_mm are measured"
        )
        return measured

    def _load_model(self, checkpoint_path: Path | None) -> None:
        root = Path(str(self.params["deepusnav_root"])).expanduser().resolve()
        if checkpoint_path is None:
            raise ValueError("world-model profile did not resolve a checkpoint")
        checkpoint = checkpoint_path
        if not (root / "src" / "deepusnav").is_dir():
            raise FileNotFoundError(f"DeepUSNav source package not found under {root}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

        os.environ.setdefault("TORCH_HOME", str(root / "checkpoints" / "torch"))
        sys.path.insert(0, str(root / "src"))
        sys.path.insert(0, str(root))
        previous_cwd = Path.cwd()
        # The shared encoder loader resolves V-JEPA2 source and weights relative to the repo.
        os.chdir(root)
        try:
            self._load_model_in_repo(checkpoint, root, requested_device=str(self.params["device"]))
        finally:
            os.chdir(previous_cwd)

    def _load_model_in_repo(self, checkpoint: Path, root: Path, requested_device: str) -> None:
        import torch
        from deepusnav.models.world_model import LatentWorldModel, load_weights
        from deepusnav.models.world_model_data import ActionStats

        requested = requested_device
        if requested.startswith("cuda") and not torch.cuda.is_available():
            self.get_logger().warning("CUDA is unavailable; falling back to CPU")
            requested = "cpu"
        self.torch = torch
        self.device = requested

        blob = torch.load(checkpoint, map_location=requested, weights_only=False)
        self.world_model = LatentWorldModel(**blob["config"]).to(requested)
        load_weights(self.world_model, blob["state_dict"])
        self.world_model.eval()
        self.action_stats = ActionStats.from_dict(blob["action_stats"])
        self.encoder_name = str(blob["encoder"])
        self.checkpoint_name = checkpoint.name
        # Both checkpoints are called ..._dino_wm_main.pt, because DINO-WM is the recipe;
        # what differs is the frozen encoder inside. Say which file and which encoder are
        # actually loaded, so "the dino one" and "the vjepa one" cannot be told apart only
        # by the launch argument that was typed.
        self.get_logger().info(
            f"world model: {checkpoint.name} -- DINO-WM over {self.encoder_name}, "
            f"feature {self.world_model.feature_dim}, {self.world_model.n_frames} frames "
            f"x {blob['config'].get('n_patches')} patches")

        loader_path = root / "scripts" / "data" / "cache_latents.py"
        spec = importlib.util.spec_from_file_location("_deepusnav_encoder_loader", loader_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not import encoder loader: {loader_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.encoder, self.input_size, self.patch, self.feature_key = module.load_encoder(
            self.encoder_name, requested
        )

        self._build_world_model_route(torch, requested)

    def _build_world_model_route(self, torch, device: str) -> None:
        """The goal cost and the planner the simulated world-model runs used.

        Neither existed here before 2026-09-21: the node ranked seven fixed axis moves
        against a single goal picture that the yaml never named, so with the world model
        in the loop it produced no proposal at all, and what it would have produced
        matched no simulated run. The route now plans as ``run_closed_loop.py`` does
        and hands the loop a plan in the same shape the atlas route does, so everything
        downstream -- the loop, its guards, the recording, the scoring -- is unchanged.
        """
        goal = str(self.params["wm_goal"]).strip().lower()
        fd = int(self.world_model.feature_dim)
        if goal == "atlas_appearance":
            path = Path(str(self.params["atlas_goal_feats_path"])).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"appearance goal set not found: {path}")
            goals = np.load(path, mmap_mode="r")
            check_goal_set(int(goals.shape[1]), fd, self.encoder_name, path.name)
            self.wm_goal_cost = AppearanceGoalCost(
                goals=torch.as_tensor(np.asarray(goals, dtype=np.float32), device=device),
                k=int(self.params["wm_goal_k"]))
            self.get_logger().info(
                f"world-model goal: appearance set, {goals.shape[0]} bank frames within "
                f"15 mm of L4, k={int(self.params['wm_goal_k'])} ({path.name})")
        elif goal == "image":
            goal_path = str(self.params["goal_image_path"]).strip()
            if not goal_path:
                raise ValueError("wm_goal=image needs goal_image_path -- a frame taken at "
                                 "L4. This is the oracle protocol and is recorded as such.")
            picture = cv2.imread(str(Path(goal_path).expanduser()), cv2.IMREAD_GRAYSCALE)
            if picture is None:
                raise FileNotFoundError(f"goal image is unreadable: {goal_path}")
            self.wm_goal_cost = ImageGoalCost(z_goal=self._encode(picture))
            self.get_logger().warning(
                f"world-model goal: ONE picture ({goal_path}) -- the oracle protocol, an "
                "upper bound and not a deployable score")
        elif goal == "none":
            self.wm_goal_cost = None
            self.get_logger().warning("wm_goal=none: the world model runs in shadow and "
                                      "proposes nothing; the loop cannot drive")
        else:
            raise ValueError(f"wm_goal must be atlas_appearance, image or none, not {goal!r}")

        wm, stats = self.world_model, self.action_stats

        @torch.inference_mode()
        def predict(z, raw_actions: np.ndarray):
            # make_predict: the world model was trained on command-unit actions,
            # normalised; the planner searches in raw units. Two-frame window of the
            # current frame, the prediction read off the last position.
            cmd = command_from_raw(np.asarray(raw_actions, dtype=np.float32))
            a = torch.from_numpy(np.asarray(stats.normalize(cmd), dtype=np.float32)).to(device)
            a = a[:, None].expand(-1, 2, -1)
            window = z[None, None].expand(len(cmd), 2, -1, -1)
            return wm(window, a).predicted[:, -1]

        @torch.inference_mode()
        def rollout(z, sequences: np.ndarray):
            # make_rollout: imagine the whole sequence from a one-frame history and hand
            # back only its final latent -- DINO-WM's `objective_fn_last`.
            b, h, _ = sequences.shape
            cmd = command_from_raw(np.asarray(sequences, dtype=np.float32).reshape(-1, 3))
            a = torch.from_numpy(np.asarray(stats.normalize(cmd), dtype=np.float32)
                                 .reshape(b, h, 3)).to(device)
            history = z[None, None].expand(b, 1, -1, -1)
            return wm.rollout(history, a)[:, -1]

        planner = str(self.params["wm_planner"]).strip().lower()
        if planner == "cem":
            self.wm_planner = CEMPlanner(
                rollout=rollout, horizon=int(self.params["wm_horizon"]),
                num_samples=int(self.params["wm_num_samples"]),
                opt_steps=int(self.params["wm_opt_steps"]), topk=int(self.params["wm_topk"]),
                var_scale=float(self.params["wm_var_scale"]),
                n_taken_actions=int(self.params["wm_n_taken_actions"]),
                momentum=float(self.params["wm_momentum"]), chunk=int(self.params["wm_chunk"]),
                seed=int(self.params["wm_seed"]))
        elif planner == "greedy":
            self.wm_planner = GreedyPlanner(predict=predict,
                                            n_candidates=int(self.params["wm_candidates"]),
                                            seed=int(self.params["wm_seed"]))
            self.wm_planner.reset()
        else:
            raise ValueError(f"wm_planner must be cem or greedy, not {planner!r}")
        self.get_logger().info(f"world-model planner: {self.wm_planner.describe()}")

    def _on_image(self, msg: Image) -> None:
        # Keep the message and convert it in ``_snapshot`` instead of here.  The camera
        # publishes at 15 Hz while inference ticks at 1 Hz, so converting on arrival spent
        # fourteen of every fifteen conversions on a frame that was about to be replaced --
        # and it spent them on the same cores the encoder's preprocessing needs.
        # A strided sample of the payload is enough to tell "same frame again" from a live
        # picture: speckle differs everywhere, a frozen source differs nowhere. Hashing the
        # whole 1 MB at 15 Hz would cost the CPU this callback was made lazy to spare.
        digest = hashlib.blake2b(bytes(msg.data)[::64], digest_size=16).digest()
        now = time.monotonic()
        with self._lock:
            if digest != self._image_digest:
                self._image_digest = digest
                self._image_digest_changed_at = now
            self._image = msg
            self._received_at["image"] = now

    def _on_pose(self, msg: PoseStamped) -> None:
        # Arrival time is not freshness.  A republisher that has lost its own source keeps
        # sending its last message at full rate, so every arrival-based check passes while
        # the data is hours old -- observed on this rig: 1 193 poses in twelve seconds, one
        # distinct header stamp and one distinct position among them.  The stamp is the only
        # thing that distinguishes a live robot from a stuck relay, so it is tracked here.
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        now = time.monotonic()
        with self._lock:
            if stamp != self._pose_stamp:
                self._pose_stamp = stamp
                self._pose_stamp_changed_at = now
            self._pose = msg
            self._received_at["pose"] = now

    @staticmethod
    def _pose_valid(msg: PoseStamped | None) -> bool:
        if msg is None:
            return False
        p, q = msg.pose.position, msg.pose.orientation
        values = np.asarray([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=float)
        q_norm = float(np.linalg.norm(values[3:]))
        return bool(np.isfinite(values).all() and 0.5 <= q_norm <= 1.5)

    def _snapshot(self) -> tuple[np.ndarray | None, PoseStamped | None, str | None]:
        now = time.monotonic()
        with self._lock:
            message = self._image
            pose = self._pose
            image_age = now - self._received_at.get("image", -math.inf)
            pose_age = now - self._received_at.get("pose", -math.inf)
            stamp_age = now - self._pose_stamp_changed_at
            picture_age = now - self._image_digest_changed_at
        if message is None or image_age > float(self.params["image_timeout_sec"]):
            return None, None, "waiting for a fresh ultrasound image"
        if picture_age > float(self.params["image_frozen_timeout_sec"]):
            return None, None, (
                f"ultrasound picture is frozen: identical frames for {picture_age:.1f} s "
                f"although they keep arriving -- is the scanner in FREEZE?"
            )
        live = (
            pose_age <= float(self.params["state_timeout_sec"])
            and stamp_age <= float(self.params["pose_stamp_timeout_sec"])
            and self._pose_valid(pose)
        )
        if not live:
            if bool(self.params["require_live_pose"]):
                if pose_age > float(self.params["state_timeout_sec"]):
                    return None, None, "waiting for a fresh robot pose"
                if stamp_age > float(self.params["pose_stamp_timeout_sec"]):
                    return None, None, (
                        f"robot pose is frozen: its header stamp has not advanced for "
                        f"{stamp_age:.1f} s although messages keep arriving"
                    )
                return None, None, "robot pose contains invalid values"
            # Degraded, deliberately: the frame is still localised, the belief is not.
            pose = None
        try:
            image = np.ascontiguousarray(
                self.bridge.imgmsg_to_cv2(message, desired_encoding="mono8")
            )
        except (CvBridgeError, cv2.error, ValueError) as exc:
            return None, None, f"ultrasound conversion failed: {exc}"
        rectifier = getattr(self, "rectifier", None)
        if rectifier is not None:
            # What the encoder sees is published, so the operator can look at it too.
            image = rectifier.apply(image)
            publisher = getattr(self, "rectified_publisher", None)
            if publisher is not None:
                out = self.bridge.cv2_to_imgmsg(image, encoding="mono8")
                out.header = message.header
                publisher.publish(out)
        return image, pose, None

    @staticmethod
    def _position_mm(pose: PoseStamped) -> np.ndarray:
        """The pose's position in millimetres.

        ``/fr3/current_pose`` is in metres and the belief filter's odometry is in
        millimetres, because the atlas's scale is millimetres per canonical unit. Getting
        this factor wrong does not raise: it produces a motion a thousand times too large,
        which the filter absorbs as an uninformative frame.
        """
        p = pose.pose.position
        return np.array([p.x, p.y, p.z], dtype=float) * 1000.0

    def _set_enabled(self, request: SetBool.Request, response: SetBool.Response):
        if request.data:
            _, _, reason = self._snapshot()
            if reason is not None:
                response.success = False
                response.message = f"inference not started: {reason}"
                return response
            # A fresh window: whatever the probe did while inference was off is not odometry
            # this belief may fold across -- nor a queue of actions planned from where it was.
            if self.atlas is not None:
                self.atlas.reset_belief()
            if self.wm_planner is not None:
                self.wm_planner.reset()
            self._enabled = True
            response.success = True
            response.message = "inference enabled"
            self._publish_status("running")
        else:
            self._enabled = False
            response.success = True
            response.message = "inference disabled"
            self._publish_status("ready (disabled)")
        return response

    def _encode(self, image: np.ndarray):
        from deepusnav.models.world_model_data import as_unit_interval, letterbox

        unit = as_unit_interval(image)
        x = letterbox(self.torch.from_numpy(unit[None]), self.input_size, self.patch)
        with self.torch.inference_mode():
            return self.encoder.forward_features(x.to(self.device))[self.feature_key][0].float()

    def _sync(self) -> None:
        torch = getattr(self, "torch", None) or (self.atlas.torch if self.atlas else None)
        if torch is not None and str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

    def _infer(self, tokens) -> tuple[np.ndarray | None, dict]:
        """The planner's next raw action for this frame, and what it cost.

        ``cost_now`` is the current frame scored as if it were the imagined one -- how far
        from an L4 view the probe looks right now -- and ``cost_after`` the best imagined
        cost the planner found. Neither is a millimetre; the route has none.
        """
        if self.wm_goal_cost is None or self.wm_planner is None:
            return None, {}
        if isinstance(self.wm_planner, CEMPlanner) and not self.wm_planner.queued:
            # A plan can take minutes on this machine, and the tick that makes it publishes
            # nothing until it is done. Without this the console's last line simply stops
            # and the run looks hung. It still starts with "running", because that word is
            # the loop's and the arm button's contract.
            self._publish_status(
                f"running | planning: imagining {self.wm_planner.num_samples} x "
                f"{self.wm_planner.horizon} steps, the probe holds still")
        action = np.asarray(self.wm_planner.act(tokens, self.wm_goal_cost), dtype=np.float32)
        info = {"cost_now": float(self.wm_goal_cost(tokens[None])[0]),
                "cost_unit": "latent", "planned": bool(self.wm_planner.planned_this_tick)}
        if isinstance(self.wm_planner, CEMPlanner):
            info["cost_after"] = self.wm_planner.last_loss
            info["plan_ms"] = self.wm_planner.last_plan_ms
            info["queued"] = self.wm_planner.queued
        else:
            scores = self.wm_planner.last_scores
            info["cost_after"] = None if scores is None else float(np.min(scores))
        return action, info

    def _run_once(
        self, image: np.ndarray, pose: PoseStamped | None
    ) -> tuple[np.ndarray | None, dict[str, float], dict | None]:
        """Encode the frame once, then run every enabled component on those tokens.

        Each stage is timed after a CUDA synchronise, so the reported numbers are what
        the stage actually cost rather than how long it took to enqueue its kernels.
        """
        timings: dict[str, float] = {}
        proposal = None
        tokens = None
        wm_info: dict = {}
        if self.model_profile.world_model_enabled:
            started = time.perf_counter()
            tokens = self._encode(image)
            self._sync()
            timings["encode"] = (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            proposal, wm_info = self._infer(tokens)
            self._sync()
            timings["WM"] = (time.perf_counter() - started) * 1000.0
        atlas_result = None
        if self.atlas is not None:
            # One encode per frame, whoever needs it.  With the world model in the loop its
            # tokens are reused; without it the Atlas encodes here -- and either way
            # ``localise`` and the belief are handed the same tensor rather than each paying
            # for a ViT-L forward of their own.
            if self._shared_encoder:
                atlas_tokens = tokens
            else:
                started = time.perf_counter()
                atlas_tokens = self.atlas.encode(image)
                self._sync()
                timings["encode"] = timings.get("encode", 0.0) + (
                    time.perf_counter() - started) * 1000.0
            atlas_result = self.atlas.localise(tokens=atlas_tokens)
            timings["Atlas"] = float(atlas_result["latency_ms"])
            if self.atlas.belief_enabled and pose is None:
                # Nothing to fold a motion with; the window would otherwise carry a stale
                # displacement across the gap when the pose comes back.
                self.atlas.reset_belief()
                atlas_result["belief"] = {
                    "status": "unavailable",
                    "reason": "no live robot pose; single-frame localisation only",
                }
            if self.atlas.belief_enabled and pose is not None:
                started = time.perf_counter()
                belief = self.atlas.update_belief(
                    self._position_mm(pose), tokens=atlas_tokens
                )
                atlas_result["belief"] = self.atlas.belief_summary(belief)
                self._sync()
                timings["belief"] = (time.perf_counter() - started) * 1000.0
                if self.atlas_planner == "cem":
                    plan = self.atlas.plan_cem(
                        belief,
                        self.surface_motion,
                        num_samples=int(self.params["cem_num_samples"]),
                        opt_steps=int(self.params["cem_opt_steps"]),
                        topk=int(self.params["cem_topk"]),
                        seed=int(self.params["cem_seed"]),
                    )
                    plan["surface_motion"] = self.surface_motion.describe()
                    atlas_result["plan"] = plan
                    timings["CEM"] = float(plan["latency_ms"])
                    proposal = np.asarray(plan["action"], dtype=np.float32)
        # With no atlas planner in the loop, the world model's action is the plan, in the
        # same shape the atlas route publishes, so the loop and everything behind it read
        # it unchanged. Where both are enabled the atlas planner drives, as before, and
        # the world model's proposal goes out on action_proposal only.
        wm_drives = (proposal is not None and wm_info
                     and (self.atlas is None or self.atlas_planner != "cem"))
        if wm_drives:
            displacement, d_alpha = self.surface_motion.displacements(
                np.asarray(proposal, dtype=float)[None])
            plan = {
                "action": [float(v) for v in proposal],
                "displacement_mm": [float(v) for v in displacement[0]],
                "step_mm": float(np.linalg.norm(displacement[0])),
                "d_alpha_rad": float(d_alpha[0]),
                "cost_now": wm_info.get("cost_now"),
                "cost_after": wm_info.get("cost_after"),
                "cost_unit": wm_info.get("cost_unit", "latent"),
                "planned_this_tick": wm_info.get("planned"),
                "plan_ms": wm_info.get("plan_ms"),
                "queued": wm_info.get("queued"),
                "planner": self.wm_planner.describe(),
                "goal": self.wm_goal_cost.describe(),
                "surface_motion": self.surface_motion.describe(),
                "latency_ms": timings.get("WM"),
            }
            atlas_result = {
                "status": "ok", "route": "world_model",
                "profile": self.model_profile.name, "encoder": self.encoder_name,
                "checkpoint": self.checkpoint_name,
                "feature_dim": int(self.world_model.feature_dim),
                "latency_ms": timings.get("WM"),
                "belief": {"status": "ok", "route": "world_model",
                           "note": "no millimetre estimate on this route"},
                "plan": plan,
            }
        timings["total"] = sum(timings.values())
        return proposal, timings, atlas_result

    @staticmethod
    def _format_timings(timings: dict[str, float]) -> str:
        return " | ".join(f"{name} {value:.0f} ms" for name, value in timings.items())

    def _warm_up(self) -> None:
        """Run the whole inference path on a blank frame before reporting ready.

        This initialises CUDA and cuDNN so the first real tick is representative, and it
        makes a broken model path fail at launch instead of when the operator presses start.
        """
        blank = np.zeros((600, 600), dtype=np.uint8)
        timings: dict[str, float] = {}
        for _ in range(2):
            _, timings, _ = self._run_once(blank, None)
        # The warm-up's frames are blank and its odometry is nothing, so they must not become
        # the first two frames of a real belief -- nor a plan the loop would then execute.
        if self.atlas is not None:
            self.atlas.reset_belief()
        if isinstance(self.wm_planner, CEMPlanner):
            ms = self.wm_planner.last_plan_ms or 0.0
            period = 1.0 / max(0.1, float(self.params["inference_rate_hz"]))
            budget = period * self.wm_planner.n_taken_actions * 1000.0
            self.get_logger().info(
                f"world-model plan on a blank frame: {ms:.0f} ms for "
                f"{self.wm_planner.num_samples} x {self.wm_planner.horizon} imagined steps")
            if ms > budget:
                self.get_logger().warning(
                    f"one plan takes {ms / 1000:.1f} s, more than the {budget / 1000:.0f} s "
                    f"its {self.wm_planner.n_taken_actions} queued actions cover at "
                    f"{1 / period:g} Hz: the loop will pause while it plans. That is the "
                    "reference's own cost, not a bug; wm_planner: greedy is the one-step "
                    "ablation if the pause matters more than fidelity.")
        if self.wm_planner is not None:
            self.wm_planner.reset()
        self.get_logger().info(f"warm-up: {self._format_timings(timings)}")

    def _tick(self) -> None:
        with self._lock:
            if not self._enabled or self._busy:
                return
            self._busy = True
        try:
            image, pose, reason = self._snapshot()
            if reason is not None:
                if reason != self._last_wait_reason:
                    self._publish_status(f"paused: {reason}")
                    self._last_wait_reason = reason
                # The stream broke, so the next frame's motion is not this frame's odometry.
                if self.atlas is not None:
                    self.atlas.reset_belief()
                return
            self._last_wait_reason = ""
            proposal, timings, atlas_result = self._run_once(image, pose)
            if atlas_result is not None:
                atlas_result["stamp"] = self.get_clock().now().nanoseconds / 1e9
                atlas_msg = String()
                atlas_msg.data = json.dumps(atlas_result, separators=(",", ":"))
                self.atlas_publisher.publish(atlas_msg)
            timing = self._format_timings(timings)
            belief = (atlas_result or {}).get("belief")
            if belief is not None and belief.get("status") == "unavailable":
                timing = "NO POSE: single-frame only | " + timing
            elif belief is not None and "expected_goal_distance_mm" in belief:
                timing = (
                    f"{belief['expected_goal_distance_mm']:.0f} mm to L4 | "
                    f"{belief['belief_frames']}f {belief['hypotheses']}h "
                    f"{belief['entropy_bits']:.1f} bits | " + timing
                )
            elif (atlas_result or {}).get("route") == "world_model":
                plan = atlas_result["plan"]
                after = plan.get("cost_after")
                tag = (f"WM {plan['planner']['planner']} cost {plan['cost_now']:.3f}"
                       + (f"->{after:.3f}" if isinstance(after, (int, float)) else "")
                       + (f" | plan {plan['plan_ms']:.0f} ms" if plan.get("planned_this_tick")
                          and plan.get("plan_ms") else
                          (f" | queued {plan['queued']}" if plan.get("queued") is not None else "")))
                timing = tag + " | " + timing
            if proposal is None:
                run_mode = (
                    "atlas" if not self.model_profile.world_model_enabled else "shadow"
                )
                self._publish_status(
                    f"running {run_mode} | profile={self.model_profile.name} | {timing}"
                )
                return
            msg = Float32MultiArray()
            msg.data = [float(v) for v in proposal]
            self.proposal_publisher.publish(msg)
            action = ", ".join(f"{v:+.2f}" for v in proposal)
            self._publish_status(f"running | action [{action}] | {timing}{self._rectify_tag()}")
        except Exception as exc:
            self._enabled = False
            self._publish_status(f"error: {type(exc).__name__}: {exc}")
            self.get_logger().error(f"inference failed: {exc}")
        finally:
            self._busy = False


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DeepUSNavInference()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
