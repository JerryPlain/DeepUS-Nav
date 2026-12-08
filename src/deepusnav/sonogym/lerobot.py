"""Reader for SonoGym's released expert dataset (LeRobot format).

The navigation subsets live at ``yunkao/SonoGym_lerobot_dataset`` (CC-BY-4.0):

======================================= ======== ======== ======== ==============
subset                                  episodes   frames  patients renderer
======================================= ======== ======== ======== ==============
``Isaac-robot-US-guidance-5-models-v0``      872  365,368         1  learned, 4 nets
``Isaac-robot-US-guidance-v0-single-net``  1,566  468,234         1  learned
``Isaac-robot-US-guidance-v0-single``      2,052        -         1  model-based
======================================= ======== ======== ======== ==============

**"5-models" means five generative models, not five patients.**  Their README spells it
out: "ultrasound guidance, single patient, 4 learning-based US simulation networks".  So
the subset we hold is pix2pix output from one subject — it is their domain-randomisation
setting, and its out-of-domain axis is *ultrasound appearance*, not anatomy.  The
model-based subset is the one without ``-net``/``-models``.  This matters twice over: it
rules the data out for a cross-patient claim (below), and it means these frames are not
the observations :mod:`deepusnav.us.sonogym_mb` produces, so a model trained here cannot
be compared against one trained on ours.

Per frame there is exactly ``(image, action)``:

``observation.images``  PNG bytes, 200x150x3 (the ultrasound frame; grayscale in RGB)
``observation.state``   float32[2] -- named "empty" in the schema and **is all zeros**
``action``              float32[3] = (Δx, Δy, Δα) in the probe frame

The action is the label worth having.  SonoGym's expert is a proportional controller
on the *true* probe-to-goal pose,

    a_t = ρ₁ · [ ᴳ_U p_t · e_x ,  ᴳ_U p_t · e_y ,  ᴳ_U q_{t+1} · e_z ]

so up to the clamp, ``action / ρ₁`` **is** the offset to the goal.  Measured over
sampled episodes, the two translation components sit at the clamp in ~0.2% of frames
(1 of 419) and decay smoothly to ~0 as the episode converges — i.e. they are an
essentially unsaturated continuous readout of "how far, and which way".  The rotation
component is a different story: in some episodes it is clamped for the entire episode,
so the angle never converges, which matches the rotation errors the SonoGym publication reports.

Consequences worth knowing before you design an experiment on this data:

* **Regressing the action from one frame is exactly the ACT/DP ceiling.** Those agents
  are trained on this and nothing else, so a single-frame regressor bounds what a
  reactive policy can do here.
* **There is no patient identity.** Every episode carries the same placeholder task
  string (a LeRobot template that was never edited) and ``observation.state`` is zeros.
  Episode-mean images correlate at 0.92-1.00 across the whole index range with no block
  structure, so the ordering does not expose the 5 subjects either. A by-patient split
  is therefore **not possible** on this data — see :func:`episode_split`, which is
  honest about splitting by episode instead. For the cross-patient question, generate
  data from the released anatomy assets, where the subject is known by construction.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ID = "yunkao/SonoGym_lerobot_dataset"
NAV_5_MODELS = "Isaac-robot-US-guidance-5-models-v0"
NAV_SINGLE_NET = "Isaac-robot-US-guidance-v0-single-net"
NAV_SINGLE_MB = "Isaac-robot-US-guidance-v0-single"

ACTION_NAMES = ("tip_frame_x", "tip_frame_y", "tip_frame_z_angle")


@dataclass
class SonoGymFrames:
    """Decoded image-action frames from one or more expert episodes.

    SonoGym does not expose patient identity, so these records support episode-level
    analyses only and must not be used for the project's cross-patient claim.
    """

    images: np.ndarray  # (N, H, W) uint8
    actions: np.ndarray  # (N, 3) float32, (Δx, Δy, Δα) in the probe frame
    episode_index: np.ndarray  # (N,) int32
    frame_index: np.ndarray  # (N,) int32
    subset: str

    def __len__(self) -> int:
        return len(self.images)

    @property
    def n_episodes(self) -> int:
        return len(np.unique(self.episode_index))

    def save(self, path) -> None:
        np.savez_compressed(path, images=self.images, actions=self.actions,
                            episode_index=self.episode_index,
                            frame_index=self.frame_index, subset=self.subset)

    @classmethod
    def load(cls, path) -> SonoGymFrames:
        z = np.load(path)
        return cls(images=z["images"], actions=z["actions"],
                   episode_index=z["episode_index"], frame_index=z["frame_index"],
                   subset=str(z["subset"]))

    def action_stats(self) -> dict:
        """Saturation and magnitude per action dimension — read this before training.

        A dimension that is clamped in most frames carries direction but not distance,
        and a regressor trained on it will look better than the information warrants.
        """
        a = self.actions
        out = {}
        for k, name in enumerate(ACTION_NAMES):
            col = a[:, k]
            hi = np.abs(col).max()
            out[name] = {
                "abs_mean": float(np.abs(col).mean()),
                "abs_max": float(hi),
                "saturated_frac": float((np.abs(np.abs(col) - hi) < 1e-6).mean()),
            }
        return out


def read_episode(path) -> tuple[np.ndarray, np.ndarray]:
    """One episode parquet -> ``(images (T,H,W) uint8, actions (T,3) float32)``."""
    import pyarrow.parquet as pq
    from PIL import Image

    d = pq.read_table(path).to_pydict()
    imgs = np.stack([
        np.asarray(Image.open(io.BytesIO(rec["bytes"])).convert("L"), dtype=np.uint8)
        for rec in d["observation.images"]
    ])
    actions = np.asarray(d["action"], dtype=np.float32)
    return imgs, actions


def load_subset(root, subset: str = NAV_5_MODELS, *, stride: int = 1,
                max_episodes: int | None = None,
                progress: bool = True) -> SonoGymFrames:
    """Decode a downloaded subset into memory.

    ``stride`` subsamples frames within each episode.  Consecutive frames at 120 Hz are
    near-duplicates — the probe moves at most 4 mm per *control* step and the episodes
    are 419 frames long — so a stride of 4-8 costs almost no information and divides
    both the decode time and the memory.
    """
    root = Path(root) / subset
    data_dir = root / "data"
    files = sorted(data_dir.rglob("episode_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no episode parquet under {data_dir} — run "
            f"`EXPERT_SUBSET={subset} bash scripts/data/fetch_data.sh expert` first"
        )
    if max_episodes:
        files = files[:max_episodes]

    if progress:
        try:
            from tqdm import tqdm
            files = tqdm(files, desc=subset)
        except ImportError:
            pass

    imgs, acts, eps, frs = [], [], [], []
    for f in files:
        ep = int(f.stem.split("_")[-1])
        im, ac = read_episode(f)
        sel = np.arange(0, len(im), stride)
        imgs.append(im[sel])
        acts.append(ac[sel])
        eps.append(np.full(len(sel), ep, dtype=np.int32))
        frs.append(sel.astype(np.int32))

    return SonoGymFrames(images=np.concatenate(imgs), actions=np.concatenate(acts),
                         episode_index=np.concatenate(eps),
                         frame_index=np.concatenate(frs), subset=subset)


def episode_split(episode_indices: np.ndarray, test_frac: float = 0.2,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split by episode. **This is not a patient split** — the data has no patient id.

    Held-out episodes share their anatomy with training episodes, so a score computed
    here measures "can one frame localise the goal", *not* "does it transfer to an
    unseen patient". Do not report it as the latter.
    """
    eps = np.unique(episode_indices)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(eps)
    n_test = max(1, round(test_frac * len(eps)))
    test_eps = set(perm[:n_test].tolist())
    is_test = np.array([e in test_eps for e in episode_indices])
    return ~is_test, is_test


def read_info(root, subset: str = NAV_5_MODELS) -> dict:
    """The subset's ``meta/info.json`` (feature schema, episode and frame counts)."""
    return json.loads((Path(root) / subset / "meta" / "info.json").read_text())
