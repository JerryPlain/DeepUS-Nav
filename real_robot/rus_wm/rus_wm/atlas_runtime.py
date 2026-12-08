"""Runtime population-atlas localisation for one ultrasound frame.

This module is ROS-independent so the model contract can be tested without importing
``rclpy`` or Qt.  It deliberately exposes anatomical estimates only: canonical atlas
coordinates are not robot Cartesian coordinates and must never be sent to a controller.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Belief:
    """A posterior over anatomical position at the latest frame.

    ``weights`` and ``hypotheses`` are what :func:`deepusnav.atlas.belief.window_posterior`
    returned: one weight per hypothesis and the hypotheses' canonical coordinates moved to
    the current time.  They are kept as a distribution rather than collapsed to a mean --
    a belief split between L3 and L5 has its mean on L4, which is exactly the failure the
    window is there to expose.
    """

    weights: np.ndarray            # (H,)
    hypotheses: np.ndarray         # (H, 3) canonical, at the latest frame
    frames: int                    # how many frames folded into it
    uninformative_frames: int      # frames that gave every hypothesis only the floor
    entropy_bits: float
    single_frame_weights: np.ndarray   # (k,) the latest frame's own posterior, for contrast
    single_frame_rows: np.ndarray      # (k, 3)


class AtlasRuntime:
    """Frozen V-JEPA2 encoder + learned metric head + population retrieval bank."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        *,
        deepusnav_root: str | Path,
        index_path: str | Path,
        target_path: str | Path,
        device: str = "cuda",
        k: int = 8,
        target_tolerance_mm: float = 20.0,
        encoder_cache: dict[str, tuple[Any, int, int, Any]] | None = None,
        population_frame_path: str | Path | None = None,
        belief_window: int = 3,
        belief_k: int = 32,
        belief_h_mm: float = 10.0,
    ) -> None:
        self.root = Path(deepusnav_root).expanduser().resolve()
        self.index_path = Path(index_path).expanduser().resolve()
        self.target_path = Path(target_path).expanduser().resolve()
        self.device = device
        self.k = int(k)
        self.target_tolerance_mm = float(target_tolerance_mm)
        self.belief_window = int(belief_window)
        self.belief_k = int(belief_k)
        self.belief_h_mm = float(belief_h_mm)
        if self.belief_window < 1:
            raise ValueError("belief_window must be at least 1")
        if self.belief_k < 1:
            raise ValueError("belief_k must be at least 1")
        if self.belief_h_mm <= 0:
            raise ValueError("belief_h_mm must be positive")

        if not (self.root / "src" / "deepusnav").is_dir():
            raise FileNotFoundError(f"DeepUSNav source package not found under {self.root}")
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Atlas metric index not found: {self.index_path}")
        if not self.target_path.is_file():
            raise FileNotFoundError(f"Atlas target not found: {self.target_path}")
        if self.k < 1:
            raise ValueError("atlas k must be at least 1")
        if self.target_tolerance_mm <= 0:
            raise ValueError("atlas target tolerance must be positive")

        os.environ.setdefault("TORCH_HOME", str(self.root / "checkpoints" / "torch"))
        for path in (self.root / "src", self.root):
            value = str(path)
            if value not in sys.path:
                sys.path.insert(0, value)

        import torch
        from deepusnav.models.atlas_probe import load_metric_index

        self.torch = torch
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"

        target = json.loads(self.target_path.read_text())
        head, bank_z, bank_u, meta = load_metric_index(self.index_path, self.device)
        required_meta = ("encoder", "representation", "frame", "scale_mm_per_unit")
        missing = [key for key in required_meta if key not in meta]
        if missing:
            raise ValueError(f"Atlas metric index is missing metadata: {missing}")
        if target.get("frame") != meta["frame"]:
            raise ValueError(
                f"Atlas target uses {target.get('frame')!r}, metric index uses "
                f"{meta['frame']!r}"
            )
        if meta["representation"] != "grid4x4":
            raise ValueError(
                "Online Atlas runtime currently requires a grid4x4 metric index; got "
                f"{meta['representation']!r}"
            )
        if len(bank_z) != len(bank_u) or not len(bank_z):
            raise ValueError(
                f"Atlas bank has {len(bank_z)} embeddings and {len(bank_u)} coordinates"
            )

        self.head = head
        self.meta = meta
        self.encoder_name = str(meta["encoder"])
        self.representation = str(meta["representation"])
        self.frame = str(meta["frame"])
        self.target_name = str(target.get("target", "unknown"))
        self.target_u = torch.as_tensor(
            target["mu"], dtype=torch.float32, device=self.device
        )
        self.scale = torch.as_tensor(
            target["scale_mm_per_unit"], dtype=torch.float32, device=self.device
        )
        self.bank_z = torch.as_tensor(bank_z, dtype=torch.float32, device=self.device)
        self.bank_u = torch.as_tensor(bank_u, dtype=torch.float32, device=self.device)
        self.k = min(self.k, len(self.bank_z))

        # NumPy views of the two population statistics: the belief filter is array code and
        # would otherwise round-trip a device tensor once per hypothesis.
        self.target_u_np = np.asarray(target["mu"], dtype=float)
        self.scale_np = np.asarray(target["scale_mm_per_unit"], dtype=float)

        self.population_frame_path = (
            None if population_frame_path is None
            else Path(population_frame_path).expanduser().resolve()
        )
        self.A = None
        if self.population_frame_path is not None:
            if not self.population_frame_path.is_file():
                raise FileNotFoundError(
                    f"Atlas population frame not found: {self.population_frame_path}"
                )
            frame_blob = json.loads(self.population_frame_path.read_text())
            if frame_blob.get("frame") != self.frame:
                raise ValueError(
                    f"population frame is {frame_blob.get('frame')!r}, metric index uses "
                    f"{self.frame!r}"
                )
            A = np.asarray(frame_blob["A"], dtype=float)
            if A.shape != (3, 3) or not np.isfinite(A).all():
                raise ValueError(f"population frame A must be a finite 3x3, got {A.shape}")
            if abs(float(np.linalg.det(A))) < 1e-18:
                raise ValueError("population frame A is singular; it cannot carry a motion")
            self.A = A
            self.A_patients = int(frame_blob.get("n", 0))

        self._belief_history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        # Base-frame mm -> anatomical mm, applied before A.  Identity until the node
        # installs the calibrated one; identity is what the uncalibrated run assumes.
        self.world_to_anatomical = np.eye(3)
        self.bank_owner = np.asarray(meta.get("bank_owner", []), dtype=np.int64)
        self.owner_pids = [str(pid) for pid in meta.get("owner_pids", [])]
        if len(self.bank_owner) not in (0, len(self.bank_z)):
            raise ValueError("Atlas bank_owner length does not match the retrieval bank")

        cached = (encoder_cache or {}).get(self.encoder_name)
        if cached is not None:
            self.encoder, self.input_size, self.patch, self.feature_key = cached
        else:
            loader_path = self.root / "scripts" / "data" / "cache_latents.py"
            spec = importlib.util.spec_from_file_location(
                "_deepusnav_atlas_encoder", loader_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not import encoder loader: {loader_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            previous = Path.cwd()
            try:
                # The shared loader resolves V-JEPA2 source and weights relative to the repo.
                os.chdir(self.root)
                spec.loader.exec_module(module)
                bundle = module.load_encoder(self.encoder_name, self.device)
                self.encoder, self.input_size, self.patch, self.feature_key = bundle
            finally:
                os.chdir(previous)

    def model_info(self) -> dict[str, Any]:
        """Return static provenance for a status panel or diagnostic command."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "encoder": self.encoder_name,
            "representation": self.representation,
            "canonical_frame": self.frame,
            "target": self.target_name,
            "target_u": self.target_u.detach().cpu().tolist(),
            "scale_mm_per_unit": self.scale.detach().cpu().tolist(),
            "bank_size": int(len(self.bank_z)),
            "embedding_dim": int(self.bank_z.shape[1]),
            "k": self.k,
            "target_tolerance_mm": self.target_tolerance_mm,
            "heldout_median_mm": self.meta.get("heldout_median_mm"),
            "heldout_mean_mm": self.meta.get("heldout_mean_mm"),
            "device": self.device,
            "index_path": str(self.index_path),
            "target_path": str(self.target_path),
        }

    def _encode(self, image: np.ndarray):
        from deepusnav.models.world_model_data import as_unit_interval, letterbox

        gray = np.asarray(image)
        if gray.ndim == 3:
            if gray.shape[2] not in (3, 4):
                raise ValueError(f"Unsupported ultrasound shape: {gray.shape}")
            rgb = gray[..., :3]
            gray = rgb.astype(np.float32).mean(axis=2)
            if image.dtype == np.uint8:
                gray = np.rint(gray).astype(np.uint8)
        if gray.ndim != 2:
            raise ValueError(f"Expected one grayscale ultrasound frame, got {gray.shape}")

        unit = as_unit_interval(gray)
        x = letterbox(self.torch.from_numpy(unit[None]), self.input_size, self.patch)
        with self.torch.inference_mode():
            return self.encoder.forward_features(x.to(self.device))[self.feature_key][0].float()

    def encode(self, image: np.ndarray):
        """Patch tokens for one frame, for a caller that will use them more than once.

        ``localise`` and ``update_belief`` are two read-outs of the same encode.  Letting
        each call ``_encode`` itself costs a second ViT-L forward -- around 300 ms here --
        for a tensor that is already in hand.
        """
        return self._encode(image)

    def _grid4x4(self, tokens):
        if tokens.ndim != 2:
            raise ValueError(f"Expected (patches, features), got {tuple(tokens.shape)}")
        patches, features = tokens.shape
        side = math.isqrt(patches)
        if side * side != patches or side % 4:
            raise ValueError(f"Cannot pool {patches} patch tokens into a 4x4 grid")
        return (
            tokens.reshape(1, side, side, features)
            .reshape(1, 4, side // 4, 4, side // 4, features)
            .mean(dim=(2, 4))
            .reshape(1, -1)
        )

    def localise(self, image: np.ndarray | None = None, *, tokens=None) -> dict[str, Any]:
        """Return a JSON-serialisable single-frame anatomical belief.

        ``tokens`` lets a caller that already ran this runtime's encoder on ``image``
        (the world model shares it under the ``vjepa_atlas`` profile) skip the second
        ViT forward; ``latency_ms`` then covers pooling, the metric head and retrieval only.
        """
        started = time.perf_counter()
        with self.torch.inference_mode():
            if tokens is None:
                if image is None:
                    raise ValueError("localise needs an ultrasound frame or encoder tokens")
                tokens = self._encode(image)
            feature = self._grid4x4(tokens)
            query = self.head(feature)
            distances = self.torch.cdist(query, self.bank_z)[0]
            nearest_distance, nearest_index = distances.topk(self.k, largest=False)
            weights = 1.0 / (nearest_distance + 1e-6)
            weights = weights / weights.sum()
            neighbour_u = self.bank_u[nearest_index]
            estimate_u = (weights[:, None] * neighbour_u).sum(dim=0)

            neighbour_goal_mm = self.torch.linalg.vector_norm(
                (neighbour_u - self.target_u) * self.scale, dim=1
            )
            expected_goal_mm = (weights * neighbour_goal_mm).sum()
            point_goal_mm = self.torch.linalg.vector_norm(
                (estimate_u - self.target_u) * self.scale
            )
            offset_mm = (estimate_u - self.target_u) * self.scale
            neighbour_offset_norm = self.torch.linalg.vector_norm(
                (neighbour_u - estimate_u) * self.scale, dim=1
            )
            neighbour_spread_mm = self.torch.sqrt(
                (weights * neighbour_offset_norm.square()).sum()
            )
            entropy_bits = -(weights * self.torch.log2(weights.clamp_min(1e-12))).sum()
            target_probability = weights[
                neighbour_goal_mm <= self.target_tolerance_mm
            ].sum()

        idx = nearest_index.detach().cpu().numpy()
        owners: list[str] = []
        if len(self.bank_owner):
            for row in idx:
                owner = int(self.bank_owner[int(row)])
                owners.append(
                    self.owner_pids[owner] if 0 <= owner < len(self.owner_pids) else str(owner)
                )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result = {
            "schema_version": self.SCHEMA_VERSION,
            "status": "ok",
            "encoder": self.encoder_name,
            "representation": self.representation,
            "canonical_frame": self.frame,
            "target": self.target_name,
            "coordinate_u": estimate_u.detach().cpu().tolist(),
            "target_u": self.target_u.detach().cpu().tolist(),
            "offset_to_target_mm": offset_mm.detach().cpu().tolist(),
            # The expected cost preserves multimodality; point distance is diagnostic only.
            "expected_goal_distance_mm": float(expected_goal_mm.item()),
            "point_goal_distance_mm": float(point_goal_mm.item()),
            "target_probability": float(target_probability.item()),
            "target_tolerance_mm": self.target_tolerance_mm,
            "within_target": bool(expected_goal_mm.item() <= self.target_tolerance_mm),
            "neighbour_spread_mm": float(neighbour_spread_mm.item()),
            "nearest_metric_distance": float(nearest_distance[0].item()),
            "entropy_bits": float(entropy_bits.item()),
            "entropy_bits_max": float(math.log2(self.k)),
            "effective_neighbours": float(2.0 ** entropy_bits.item()),
            "distinct_patients": len(set(owners)) if owners else None,
            "neighbour_patients": owners,
            "k": self.k,
            "bank_size": int(len(self.bank_z)),
            "latency_ms": elapsed_ms,
        }
        return result

    # ------------------------------------------------------- the belief over position ----
    @property
    def belief_enabled(self) -> bool:
        """Whether a population frame was supplied, without which a motion cannot be carried."""
        return self.A is not None

    def reset_belief(self) -> None:
        """Drop the window.  Call whenever the probe is moved by anything but a scored action.

        A manual jog, a re-placement on the skin or a gap in the pose stream all break the
        odometry the filter assumes, and folding across that break is worse than starting
        over: a stale frame's rows get carried by a motion that never happened.
        """
        self._belief_history = []

    def update_belief(
        self,
        world_position,
        *,
        image: np.ndarray | None = None,
        tokens=None,
    ) -> Belief:
        """Fold one frame into the belief and return the posterior at that frame.

        ``world_position`` is the probe's position in millimetres in the robot's own frame.
        Only *differences* between consecutive calls enter the filter, so a constant offset
        between the reported frame and the probe's imaging plane cancels exactly for a
        translation -- the probe's TCP calibration is not needed here, only by the planner's
        candidate displacements.  A rotation about the probe axis moves the tip by
        approximately nothing, so it cancels approximately; a large re-orientation does not,
        and :meth:`reset_belief` is the honest response to one.
        """
        # Argument checks first: they are the cheap failures, and a missing population frame
        # should not surface as an import error from a package this module loads lazily.
        if self.A is None:
            raise RuntimeError(
                "update_belief needs the population frame (population_frame.json); without "
                "A a world motion cannot be turned into a canonical one"
            )
        position = np.asarray(world_position, dtype=float).reshape(3)
        if not np.isfinite(position).all():
            raise ValueError(f"world_position must be finite, got {position}")

        from deepusnav.atlas.belief import window_posterior
        from deepusnav.atlas.localisation import posterior_entropy
        from deepusnav.models.atlas_probe import neighbour_weights

        with self.torch.inference_mode():
            if tokens is None:
                if image is None:
                    raise ValueError("update_belief needs an ultrasound frame or its tokens")
                tokens = self._encode(image)
            feature = self._grid4x4(tokens)
            query = self.head(feature)
            distances = self.torch.cdist(query, self.bank_z)[0]
            k = min(self.belief_k, len(self.bank_z))
            nearest_distance, nearest_index = distances.topk(k, largest=False)
            rows_u = self.bank_u[nearest_index].detach().cpu().numpy().astype(float)
            dist = nearest_distance.detach().cpu().numpy()[None, :]

        weights = np.asarray(neighbour_weights(dist), dtype=float)[0]
        self._belief_history.append((rows_u, weights, position))
        self._belief_history = self._belief_history[-self.belief_window:]

        rows = [entry[0] for entry in self._belief_history]
        likelihoods = [entry[1] for entry in self._belief_history]
        motions = [
            self.A @ (self.world_to_anatomical
                      @ (self._belief_history[s + 1][2] - self._belief_history[s][2]))
            for s in range(len(self._belief_history) - 1)
        ]
        w, hyp, uninformative = window_posterior(
            rows, likelihoods, motions, self.scale_np, self.belief_h_mm
        )
        return Belief(
            weights=w,
            hypotheses=hyp,
            frames=len(self._belief_history),
            uninformative_frames=int(uninformative),
            entropy_bits=float(posterior_entropy(w[None])[0]),
            single_frame_weights=weights,
            single_frame_rows=rows_u,
        )

    def belief_summary(self, belief: Belief) -> dict[str, Any]:
        """JSON-serialisable view of a belief, in the same vocabulary as :meth:`localise`."""
        expected = self.expected_distance_mm(belief)
        mean_u = (belief.weights[:, None] * belief.hypotheses).sum(axis=0)
        offset = (mean_u - self.target_u_np) * self.scale_np
        near = self._hypothesis_distances_mm(belief.hypotheses) <= self.target_tolerance_mm
        return {
            "schema_version": self.SCHEMA_VERSION,
            "status": "ok",
            "belief_frames": belief.frames,
            "belief_window": self.belief_window,
            "belief_k": self.belief_k,
            "belief_h_mm": self.belief_h_mm,
            "hypotheses": int(len(belief.hypotheses)),
            "uninformative_frames": belief.uninformative_frames,
            "entropy_bits": belief.entropy_bits,
            "entropy_bits_max": float(math.log2(max(len(belief.hypotheses), 1))),
            "effective_hypotheses": float(2.0 ** belief.entropy_bits),
            # The expectation is the cost the planner minimises; the mean coordinate is a
            # diagnostic only, and on a bimodal belief it names a place nothing believes in.
            "expected_goal_distance_mm": float(expected),
            "mean_coordinate_u": mean_u.tolist(),
            "mean_offset_to_target_mm": offset.tolist(),
            "target_probability": float(belief.weights[near].sum()),
            "target_tolerance_mm": self.target_tolerance_mm,
            "within_target": bool(expected <= self.target_tolerance_mm),
            "world_to_anatomical": self.world_to_anatomical.tolist(),
            "population_frame": str(self.population_frame_path),
            "population_frame_patients": getattr(self, "A_patients", 0),
        }

    def _hypothesis_distances_mm(self, hypotheses: np.ndarray) -> np.ndarray:
        """``(H,)`` anatomical millimetres from each hypothesis to the population target."""
        return np.linalg.norm((hypotheses - self.target_u_np) * self.scale_np, axis=1)

    def expected_distance_mm(self, belief: Belief) -> float:
        """The belief's expected distance to the target, the cost at zero displacement."""
        return float((belief.weights * self._hypothesis_distances_mm(belief.hypotheses)).sum())

    # --------------------------------------------------------------- scoring actions ----
    def score_displacements(self, belief: Belief, displacements_mm: np.ndarray) -> np.ndarray:
        """``(N,)`` expected millimetres to the target after each world displacement.

        The expectation over hypotheses, never the distance of their mean.  Nothing here
        consults the image: the displacement is odometry, so its error is common to every
        candidate and cannot reorder them.
        """
        d = np.atleast_2d(np.asarray(displacements_mm, dtype=float))
        if d.shape[-1] != 3:
            raise ValueError(f"displacements must be (N, 3) in mm, got {d.shape}")
        if not np.isfinite(d).all():
            raise ValueError("displacements must be finite")
        du = (d @ self.world_to_anatomical.T) @ self.A.T              # (N, 3) canonical
        moved = belief.hypotheses[None, :, :] + du[:, None, :]        # (N, H, 3)
        distance = np.linalg.norm((moved - self.target_u_np) * self.scale_np, axis=2)
        return (distance * belief.weights[None, :]).sum(axis=1)

    def plan_cem(
        self,
        belief: Belief,
        motion_model,
        *,
        num_samples: int = 300,
        opt_steps: int = 10,
        topk: int = 30,
        var_scale: float = 1.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        """CEM over raw actions, the search ``planner.ActionCEMPolicy`` runs.

        The belief cost is analytic in the action -- the belief is updated once from the
        frame, then displaced -- so the search is over the action and needs no rollout.  The
        horizon is one by construction, as it is there.  ``motion_model`` turns raw actions
        into world displacements and is the only part that knows about the skin.
        """
        if num_samples < 2 or opt_steps < 1 or not (1 <= topk <= num_samples):
            raise ValueError("need num_samples >= 2, opt_steps >= 1 and 1 <= topk <= samples")
        rng = np.random.default_rng(seed)
        mu, sigma = np.zeros(3), np.full(3, float(var_scale))
        best = float("inf")
        started = time.perf_counter()
        for _ in range(int(opt_steps)):
            a = np.clip(rng.standard_normal((int(num_samples), 3)) * sigma + mu, -1.0, 1.0)
            a[0] = mu
            displacement, _ = motion_model.displacements(a)
            loss = self.score_displacements(belief, displacement)
            elite = a[np.argsort(loss)[: int(topk)]]
            mu, sigma = elite.mean(axis=0), elite.std(axis=0)
            best = float(loss.min())
        chosen = np.clip(mu, -1.0, 1.0)
        displacement, d_alpha = motion_model.displacements(chosen[None])
        return {
            "action": chosen.tolist(),
            "displacement_mm": displacement[0].tolist(),
            "step_mm": float(np.linalg.norm(displacement[0])),
            "d_alpha_rad": float(d_alpha[0]),
            "expected_goal_distance_mm": float(self.score_displacements(belief,
                                                                       displacement)[0]),
            "expected_goal_distance_now_mm": self.expected_distance_mm(belief),
            "cem_best_sampled_mm": best,
            "cem": {"num_samples": int(num_samples), "opt_steps": int(opt_steps),
                    "topk": int(topk), "var_scale": float(var_scale), "seed": int(seed)},
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

