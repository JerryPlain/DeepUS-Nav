"""SonoGym's model-based renderer, wired to our anatomy, poses and seeding.

Their image formation (:mod:`._sonogym_conv`, vendored verbatim) is the convolutional
ray-tracing model of the original model-based ultrasound simulator (MICCAI 2015) with its
CT-based refinement (2009).  Despite the name there is no ray traversal: the plane is resampled once, then
everything is a ``cumsum`` down the depth axis plus two 2-D convolutions.  Output is
``I = E_S_ratio * R + B + noise``:

* **attenuation** ``E = exp(-cumsum(alpha - TGC) * pitch * f)`` — per-voxel, so a beam
  that crossed bone (``alpha = 7.8``, ×0.925 per pixel) arrives at 21 % after 10 mm.
  This, not a separate transmission term, is where the shadow behind a vertebra comes from;
* **reflection** ``R = E * ((z1-z2)/(z1+z2))^2 * edge * cos(theta)``, clamped at 0.1 and
  convolved with an 11×11 Gaussian (sigma = 3, 3);
* **backscatter** ``B = E * conv(S, PSF_B)`` with ``S = N0*s0 + mu0`` masked by
  ``N1 <= mu1`` and modulated by a coarse field ``(1 + Al*Vl)``, sigma = (1, 2).

Two things in their code depart from the published description.  We keep both, because
parity with the benchmark is the entire reason for using their renderer rather than ours:

* the impedance ratio is **squared** (an intensity reflection coefficient) where the
  publication writes ``|(z1-z2)/(z1+z2)|``;
* the PSF is written as a Gabor, ``exp(-x^2/2 sigma^2) * cos(2 pi f x)``, but ``f = 20``
  and ``x`` runs over integer pixel offsets, so ``cos(40 pi k) == 1`` exactly and the
  kernel is a plain Gaussian.  Neither kernel is normalised (they sum to 49.4 and 12.5),
  so there is a gain baked into the constants.

Two deliberate departures of our own, both about experimental integrity rather than physics:

* **Noise is redrawn every frame.**  Upstream samples ``N0``/``N1``/``Vl`` once per patient
  *in volume coordinates* and slices them with the probe pose, so the speckle pattern is a
  reproducible function of where the probe is.  An encoder trained to answer "where am I"
  can then read the speckle as a position fingerprint: localisation looks excellent within
  a patient and collapses on an unseen one, which is exactly the effect our cross-patient
  claim is supposed to measure.  Fresh noise per frame removes the shortcut;
  :func:`volume_noise_fields` is there if we ever want to reproduce their behaviour.
* **Randomness comes from a numpy Generator**, not torch's global RNG, so a seed reproduces
  a frame regardless of what else has run.

**On their CT refinement.**  ``if_use_ct: True`` is their shipped default, and their
released model-based dataset was rendered with it on -- ``scripts/renderer/mb_parity.py`` checks our
output against ``Isaac-robot-US-guidance-v0-single`` at matched poses on s0010 and the CT
path lands on it (mean 0.058 both; p99 0.231 vs 0.217; local-sd 0.0081 vs 0.0078) while the
label-only path does not (mean 0.076, p99 0.334, local-sd 0.0162, and ten times as many
pixels above 0.3).  That last number is the mechanism: label-driven rendering puts a bright
line at *every* segmentation boundary whose tissue classes differ, whether or not the CT
says there is acoustic contrast there.

It costs bone contrast, and that cost is theirs.  Windowing HU to ``[-300, 3000]`` and
rescaling to 0-255 lands vertebrae at 42 against soft tissue's 21, so the squared ratio at
a bone entry is ~0.013 where the label path gives 0.93 and saturates the 0.1 clamp -- 1.38x
soft tissue against 2.54x, measured over 2439 scan lines on s0004.  Their ACT/DP baselines
were trained on that image, so making the vertebra brighter than the benchmark makes it is
not a fix but a different task.  ``use_ct=False`` is there for the ablation.

One thing to get right if you re-measure any of this: the CT must be resliced with
**nearest neighbour**, as their slicer does (it indexes with truncated ints).  Trilinear
smears each interface across the 3 image rows that a 1.5 mm CT spans at a 0.5 mm pitch and
costs another factor of ten in reflected amplitude.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .reslice import LinearArrayGeometry

# NOTE: the tissue table lives in `probe.acoustics` and is imported inside the two
# functions that need it, not here. `deepusnav.probe.__init__` imports `probe.imaging`,
# which imports this module — so a module-level import here is a cycle that fires
# whenever this module is imported *first*. `tests/test_sonogym_mb.py` pins that order.

# --- us_cfg.yaml : system_params ---------------------------------------------
# Their values verbatim.  `element_size` is the sampling pitch in metres and is NOT
# independent of the geometry — MBRenderer overrides it from the geometry's pitch.
SYSTEM_PARAMS: dict[str, float] = {
    "frequency": 20.0,      # their comment says "10 MHz"; 20 is the committed value
    "I0": 1.0,
    "element_size": 0.0005,
    "sx_E": 3.0, "sy_E": 3.0,   # reflection PSF sigmas, px
    "sx_B": 1.0, "sy_B": 2.0,   # backscatter PSF sigmas, px
    "TGC_beta": 0.2,
    "TGC_edge": 0.0,
    "noise_I": 0.0001,
    "noise_mu0": 0.2,
    "noise_mu1": 0.7,
    "noise_s0": 0.0,
    "noise_f": 300.0,
    # Present in their system_params and never read: the constructor takes kernel_size
    # from the top level of the file, where it is [11, 11]. Kept so the parity test can
    # compare our table against their whole block rather than a chosen subset.
    "kernel_size": 11.0,
}

KERNEL_SIZE = (11, 11)
E_S_RATIO = 20.0
LARGE_SCALE_SPECKLE = True
LARGE_SCALE_RESOLUTION = 10          # side of the coarse noise cube, in blocks

# robotic_US_guidance.yaml: sim.ct_range, then rescaled to 0-255 before the renderer.
CT_RANGE = (-300.0, 3000.0)
# robotic_US_guidance.yaml: observation.scale, the value used for MB data collection
# (0.1 is theirs for the learning-based renderer).  Upstream does not clip afterwards.
OBS_SCALE = 0.02


@dataclass
class MBParams:
    """What an appearance draw may vary.  Defaults are SonoGym's committed values.

    Randomising these is the model-based renderer's one structural advantage over a GAN:
    appearance becomes a handful of physical knobs rather than a second trained model.
    Draw once per episode, never per frame — per-frame redraws make appearance flicker,
    and a world model would then have to predict noise it cannot know.
    """

    frequency: float = SYSTEM_PARAMS["frequency"]
    I0: float = SYSTEM_PARAMS["I0"]
    tgc_beta: float = SYSTEM_PARAMS["TGC_beta"]
    tgc_edge: float = SYSTEM_PARAMS["TGC_edge"]
    sx_E: float = SYSTEM_PARAMS["sx_E"]
    sy_E: float = SYSTEM_PARAMS["sy_E"]
    sx_B: float = SYSTEM_PARAMS["sx_B"]
    sy_B: float = SYSTEM_PARAMS["sy_B"]
    e_s_ratio: float = E_S_RATIO
    noise_I: float = SYSTEM_PARAMS["noise_I"]
    obs_scale: float = OBS_SCALE

    def as_us_cfg(self, pitch_mm: float) -> dict:
        """The nested dict ``USSimulatorConv.__init__`` expects."""
        from ..probe.acoustics import TISSUE_PARAMS

        system = dict(SYSTEM_PARAMS)
        system.update(
            frequency=self.frequency, I0=self.I0,
            element_size=pitch_mm / 1000.0,          # metres, tied to the geometry
            sx_E=self.sx_E, sy_E=self.sy_E, sx_B=self.sx_B, sy_B=self.sy_B,
            TGC_beta=self.tgc_beta, TGC_edge=self.tgc_edge, noise_I=self.noise_I,
        )
        return {
            "system_params": system,
            "label_to_ac_params_dict": {int(k): dict(v) for k, v in TISSUE_PARAMS.items()},
            "kernel_size": list(KERNEL_SIZE),
            "E_S_ratio": self.e_s_ratio,
            "large_scale_speckle": LARGE_SCALE_SPECKLE,
            "large_scale_resolution": LARGE_SCALE_RESOLUTION,
        }


@dataclass
class MBRandomization:
    """Ranges for :meth:`MBRenderer.sample_params`.  Multiplicative on the defaults.

    Kept narrow on purpose: these are physical parameters, and a draw that puts the bone
    interface below the noise floor is not a harder training example, it is a broken one.
    """

    frequency: tuple[float, float] = (0.85, 1.2)     # depth of penetration
    tgc_beta: tuple[float, float] = (0.5, 1.5)       # how flat the depth profile looks
    e_s_ratio: tuple[float, float] = (0.6, 1.6)      # specular vs speckle balance
    psf_E: tuple[float, float] = (0.8, 1.3)          # interface sharpness
    psf_B: tuple[float, float] = (0.8, 1.3)          # speckle grain
    noise_I: tuple[float, float] = (0.5, 3.0)
    obs_scale: tuple[float, float] = (0.7, 1.4)      # gain


def ct_to_renderer_units(hu: np.ndarray) -> np.ndarray:
    """HU -> the 0-255 scale their renderer expects (``sim.ct_range``, then rescale)."""
    lo, hi = CT_RANGE
    return (np.clip(np.asarray(hu, dtype=np.float64), lo, hi) - lo) / (hi - lo) * 255.0


def fork_rng_devices(device) -> list[int]:
    """Which CUDA devices ``torch.random.fork_rng`` must save and restore.

    ``torch.device("cuda").index`` is ``None`` -- a plain "cuda" names the *current*
    device rather than a numbered one -- and ``fork_rng`` then dereferences that None.
    Resolving it here is the difference between the GPU render path working and raising
    ``AttributeError: 'NoneType' object has no attribute 'index'`` on its first frame.
    Returns an empty list on CPU, where there is no device RNG to fork -- and imports
    torch only on that branch, so ``import deepusnav`` still costs nothing.
    """
    if "cuda" not in str(device):
        return []
    import torch

    index = torch.device(device).index
    return [torch.cuda.current_device() if index is None else index]


class MBRenderer:
    """Stateful wrapper: holds the torch simulator, converts at the numpy boundary.

    Stateful because ``USSimulatorConv`` caches its per-pixel parameter maps by shape;
    constructing one per frame would rebuild them every time.  One instance per
    (geometry, params) pair, reused across frames and patients.
    """

    def __init__(self, geometry=None, params: MBParams | None = None,
                 device: str = "cpu") -> None:
        self.geometry = geometry or LinearArrayGeometry()
        if not hasattr(self.geometry, "axial_pitch_mm"):
            raise TypeError(
                f"{type(self.geometry).__name__} has no axial_pitch_mm; the renderer "
                "integrates attenuation per row and needs to know what a row is worth in mm"
            )
        from ..probe.acoustics import class_lut

        self.params = params or MBParams()
        self.device = device
        self._lut = class_lut()
        self._sim = None  # built lazily so importing deepusnav never imports torch

    # -- torch is imported here and nowhere else in the package's import path --
    @property
    def sim(self):
        if self._sim is None:
            try:
                import torch  # noqa: F401
            except ImportError as exc:                      # pragma: no cover
                raise ImportError(
                    "the model-based renderer is SonoGym's torch implementation; "
                    "install with `pip install -e '.[render]'`"
                ) from exc
            from ._sonogym_conv import USSimulatorConv
            self._sim = USSimulatorConv(
                self.params.as_us_cfg(self.geometry.axial_pitch_mm), device=self.device)
        return self._sim

    def with_params(self, params: MBParams) -> MBRenderer:
        """A renderer with a different appearance draw (rebuilds the simulator)."""
        return MBRenderer(self.geometry, params, self.device)

    def sample_params(self, rng: np.random.Generator,
                      ranges: MBRandomization | None = None) -> MBParams:
        """One appearance draw.  Call per episode, not per frame."""
        r = ranges or MBRandomization()
        p, u = self.params, rng.uniform
        # One factor per PSF, applied to both its sigmas: scaling x and y independently
        # would stretch the beam, which is a geometry change, not an appearance one.
        f_E, f_B = u(*r.psf_E), u(*r.psf_B)
        return replace(
            p,
            frequency=p.frequency * u(*r.frequency),
            tgc_beta=p.tgc_beta * u(*r.tgc_beta),
            e_s_ratio=p.e_s_ratio * u(*r.e_s_ratio),
            sx_E=p.sx_E * f_E, sy_E=p.sy_E * f_E,
            sx_B=p.sx_B * f_B, sy_B=p.sy_B * f_B,
            noise_I=p.noise_I * u(*r.noise_I),
            obs_scale=p.obs_scale * u(*r.obs_scale),
        )

    def tissue_classes(self, totalseg_ids: np.ndarray) -> np.ndarray:
        """Raw TotalSegmentator ids -> their ~15 acoustic classes (label_conversion.yaml)."""
        ids = np.asarray(totalseg_ids)
        return self._lut[np.clip(ids, 0, len(self._lut) - 1).astype(np.intp)]

    def render(self, totalseg_ids: np.ndarray, ct_hu: np.ndarray | None = None, *,
               rng: np.random.Generator | None = None, clip: bool = True,
               noise: bool = False) -> np.ndarray:
        """One frame, or a batch.  ``(H, W)`` in, ``(H, W)`` out; ``(n, H, W)`` likewise.

        ``ct_hu`` in Hounsfield units enables their CT refinement (their default). Pass
        None for the label-only mode.

        ``noise`` is their additive term, and it is **off** because their environment turns
        it off: ``US_slicer.py`` passes ``if_noise=False`` positionally, even though the
        function's own default is True. It is not a small term — it is scaled by
        ``exp(TGC_beta * pitch * noise_f * row)``, which is 403x by the bottom of a 200-row
        image, so leaving it on fills the acoustic shadow with a depth-rising noise floor
        and lightens exactly the region a vertebra is recognised by.
        """
        ids = np.asarray(totalseg_ids)
        single = ids.ndim == 2
        ids = ids[None] if single else ids
        if ids.shape[1:] != (self.geometry.n_ax, self.geometry.n_lat):
            raise ValueError(
                f"label slice {ids.shape[1:]} does not match the geometry "
                f"({self.geometry.n_ax}, {self.geometry.n_lat}) — the renderer integrates "
                "attenuation down axis 1, so depth must be the first image axis"
            )
        import torch

        cls = torch.as_tensor(self.tissue_classes(ids).astype(np.int64), device=self.device)
        ct_t = None
        if ct_hu is not None:
            ct = np.asarray(ct_hu)
            ct = ct[None] if single else ct
            ct_t = torch.as_tensor(ct_to_renderer_units(ct).astype(np.float32),
                                   device=self.device)

        rng = rng or np.random.default_rng()
        n, H, W = cls.shape
        L = LARGE_SCALE_RESOLUTION
        def as_t(a):
            return torch.as_tensor(a.astype(np.float32), device=self.device)

        T0, T1 = as_t(rng.standard_normal((n, H, W))), as_t(rng.standard_normal((n, H, W)))
        Vl = as_t(rng.standard_normal((n, L, L)))

        # Their additive noise term (`generate_noise_map`) draws from torch's *global* RNG,
        # which our numpy generator cannot reach — so seeding numpy alone does not
        # reproduce a frame. Seed torch from the same generator, inside fork_rng so we
        # hand the global state back untouched: dataset generation and model training can
        # share a process, and a renderer that silently reseeds training would be a
        # nasty thing to debug.
        devices = fork_rng_devices(self.device)
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
            us = self.sim.simulate_US_image_given_rand_map(
                cls, T0, T1, Vl, if_noise=noise,
                if_ct=ct_t is not None, ct_img=ct_t,
            )
        out = us.cpu().numpy() * self.params.obs_scale
        if clip:
            out = np.clip(out, 0.0, 1.0)
        return (out[0] if single else out).astype(np.float32)


# Kept out of MBRenderer so callers can see it is a separate, opt-in behaviour.
def volume_noise_fields(shape: tuple[int, int, int], rng: np.random.Generator
                        ) -> dict[str, np.ndarray]:  # pragma: no cover - reference only
    """Their frozen-in-3D speckle fields, for reproducing upstream behaviour.

    See the module docstring for why this is not the default: speckle sampled in volume
    coordinates is a position fingerprint, and an encoder asked "where am I" will read it
    instead of the anatomy.
    """
    return {"T0": rng.standard_normal(shape), "T1": rng.standard_normal(shape)}
