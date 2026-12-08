"""Our own B-mode model — the independent baseline, driven by Hounsfield units.

This exists so that "does the conclusion depend on SonoGym's renderer?" is answerable.
It shares no code with :mod:`deepusnav.us.sonogym_mb` and it takes its acoustics from the
CT rather than from a tissue table, so agreement between the two is evidence and not
tautology.

**It used to have a label-driven path, and that path was broken.** Impedance came from the
tissue table and was then min-max normalised, which put soft tissue at 0.018 against bone's
1.0 — below the log window — so tissue read black and bone saturated into slabs. Measured
against 27 real ex-vivo frames it used 0.76x their grey-level entropy. It is deleted rather
than fixed: the tissue table is SonoGym's, and a second renderer reading it would not be an
independent check of anything.

The pipeline, per scan line, top to bottom:

1. **HU -> impedance and attenuation.** Both from the CT, on a fixed physical scale
   (soft tissue Z = 1); nothing is renormalised per frame, so the same anatomy renders the
   same way regardless of what else is in view.
2. **Interface reflection** ``r = |dZ| / (Z_i + Z_{i+1})`` between axially adjacent
   samples — amplitude, not intensity.
3. **Transmission loss** ``prod(1 - r^2)`` above each sample. Energy reflected at an
   interface does not continue downward, so a bright reflector shadows what is behind it
   *whatever it is made of*. SonoGym's renderer has no such term — its shadows come only
   from bone's large attenuation coefficient — which is the one place this model is the
   more physical of the two.
4. **Tissue-dependent attenuation** ``exp(-2 * alpha(HU) * f * depth)``, integrated along
   the beam rather than assumed uniform, partially undone by TGC.
5. **Backscatter** from a per-tissue coefficient, *not* proportional to impedance: bone
   interior is not a strong diffuse scatterer, it is a shadow. Making backscatter track
   impedance is what turned vertebrae into bright slabs in the old model.
6. Speckle, then log compression into a dynamic-range window.

Still omitted: refraction, reverberation, beam-width variation with depth, elevation
thickness.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reslice import ProbeGeometry

# --- HU -> acoustics ---------------------------------------------------------
# Anchor tables, linearly interpolated. Written as (HU, value) pairs because that is how
# they are reasoned about and checked, and because the earlier piecewise version hid a
# real error: its air ramp started at -100 HU, so ordinary subcutaneous fat behaved like
# near-air and every fat/muscle boundary reflected as hard as a bone surface. Fat is a
# mild dip (Z ~ 0.9 against muscle's 1.0), not a slide toward air.
AIR_HU = -500.0                     # "outside the body" threshold, used by tissue_fraction

# Impedance relative to soft tissue. Cortical bone is ~4.5x, fat ~0.9x, air ~0.
_Z_HU = np.array([-1000.0, -700.0, -200.0, -50.0, 100.0, 700.0, 3000.0])
_Z_VAL = np.array([0.02, 0.05, 0.88, 1.00, 1.06, 4.50, 5.50])

# Attenuation, dB/(cm MHz). Bone at 7.8 is SonoGym's number and is what empties a shadow;
# air is high so a fan that has left the body goes dark instead of imaging noise.
_A_HU = np.array([-1000.0, -700.0, -200.0, 100.0, 700.0, 3000.0])
_A_VAL = np.array([10.0, 8.0, 0.45, 0.60, 7.80, 9.00])

# Diffuse backscatter, on the same scale as the reflection term. Bone interior barely
# contributes -- it is a shadow, not a scatterer. Making this track impedance is what
# turned vertebrae into bright slabs in the model this replaced.
_B_HU = np.array([-1000.0, -700.0, -200.0, 0.0, 300.0, 700.0, 3000.0])
_B_VAL = np.array([0.0, 0.02, 0.70, 1.00, 0.60, 0.15, 0.10])

Z_AIR, Z_SOFT, Z_BONE = float(_Z_VAL[0]), 1.0, float(_Z_VAL[5])
HU_BONE = 700.0


@dataclass
class RendererParams:
    freq_mhz: float = 5.0
    atten_scale: float = 1.0         # multiplies the HU-derived attenuation map
    # Time-gain compensation, dB/cm. Soft tissue costs 2*alpha*f = 6 dB/cm round trip at
    # 5 MHz, and a scanner puts most of that back -- otherwise nothing past 4 cm is
    # visible. Partial compensation leaves the gentle depth falloff a real B-mode has.
    tgc_db_cm: float = 4.0
    reflect_scale: float = 1.0
    scatter_scale: float = 0.03      # weight of diffuse backscatter against reflection
    shadow_scale: float = 1.0        # transmission loss; 0 disables
    beam_width_px: float = 0.0       # lateral beam-width blur; 0 = independent scan lines
    speckle_sigma: float = 0.4
    gain_db: float = 0.0
    dynamic_range_db: float = 50.0
    # Envelope amplitude that maps to the top of the display. FIXED, not a percentile of
    # the frame: a scanner's gain does not change because a rib entered the fan, and an
    # anchor that does makes the same anatomy render differently depending on what else is
    # in view -- which is exactly how the deleted label path blew out. Set by measurement
    # on s0010 so that diffuse soft-tissue backscatter lands near 0.35 and a bone surface
    # near 0.5, which is roughly where a real B-mode puts them. Note the separation is only
    # ~10 dB: at 1.5 mm the CT cannot represent a cortical surface sharply enough for the
    # reflection *amplitude* to single bone out. What identifies a vertebra here is the
    # shadow under it, not the brightness of its rim.
    reference_amplitude: float = 1.2
    seed: int | None = 0


def hu_to_impedance(hu: np.ndarray) -> np.ndarray:
    """CT number -> relative acoustic impedance, soft tissue = 1."""
    return np.interp(np.asarray(hu, dtype=float), _Z_HU, _Z_VAL)


def hu_to_attenuation(hu: np.ndarray) -> np.ndarray:
    """CT number -> attenuation, dB/(cm MHz)."""
    return np.interp(np.asarray(hu, dtype=float), _A_HU, _A_VAL)


def hu_to_backscatter(hu: np.ndarray) -> np.ndarray:
    """CT number -> diffuse backscatter strength. Deliberately not a function of Z."""
    return np.interp(np.asarray(hu, dtype=float), _B_HU, _B_VAL)


def bmode(hu: np.ndarray, depth_mm: np.ndarray,
          params: RendererParams | None = None,
          mask: np.ndarray | None = None) -> np.ndarray:
    """Hounsfield units on an axial-major grid (rows = depth) -> B-mode in [0, 1].

    ``mask`` is the fan-content region; pass it when the input has a black surround so the
    content-to-background border is not treated as one giant interface.
    """
    params = params or RendererParams()
    hu = np.asarray(hu, dtype=float)
    if mask is None:
        mask = np.ones(hu.shape, dtype=bool)
    from scipy.ndimage import binary_erosion
    inner = binary_erosion(mask, iterations=2) if not mask.all() else mask

    z = hu_to_impedance(hu)
    alpha = hu_to_attenuation(hu) * params.atten_scale
    backscatter = hu_to_backscatter(hu)

    # (1) Axial interface reflectivity, amplitude.
    refl = np.zeros_like(z)
    z_lo, z_hi = z[:-1, :], z[1:, :]
    refl[1:, :] = np.abs(z_hi - z_lo) / (z_hi + z_lo)
    refl = np.clip(refl * params.reflect_scale, 0.0, 1.0) * inner

    # (2) Transmission loss: what a reflector takes out of the beam never comes back.
    if params.shadow_scale > 0:
        step = np.clip(1.0 - params.shadow_scale * refl ** 2, 0.0, 1.0)
        trans = np.cumprod(step, axis=0)
        trans_excl = np.ones_like(trans)
        trans_excl[1:, :] = trans[:-1, :]
        shadow = trans_excl ** 2                       # down and back
    else:
        shadow = 1.0

    # (3) Attenuation, integrated along each beam through the tissue actually crossed.
    d = np.asarray(depth_mm, dtype=float) / 10.0       # cm
    dz = np.gradient(d) if len(d) > 1 else np.array([0.0])
    atten_db = 2.0 * params.freq_mhz * np.cumsum(alpha * dz[:, None], axis=0)
    atten_db -= params.tgc_db_cm * d[:, None]
    atten_lin = 10.0 ** (-atten_db / 20.0)

    env = (refl + params.scatter_scale * backscatter * inner) * atten_lin * shadow

    if params.beam_width_px > 0:
        from scipy.ndimage import gaussian_filter1d
        env = gaussian_filter1d(env, params.beam_width_px, axis=1, mode="nearest")

    if params.speckle_sigma > 0:
        rng = np.random.default_rng(params.seed)
        env = env * rng.lognormal(0.0, params.speckle_sigma, size=env.shape)

    # (4) Log compression against a fixed reference amplitude -- see `reference_amplitude`.
    eps = 1e-6
    db = 20.0 * np.log10((env + eps) / params.reference_amplitude)
    db += params.gain_db
    out = (db + params.dynamic_range_db) / params.dynamic_range_db
    return np.clip(out, 0.0, 1.0) * mask


def render(hu: np.ndarray, geom: ProbeGeometry,
           params: RendererParams | None = None) -> np.ndarray:
    """Render a B-mode image from a resliced CT fan (n_ax, n_lat) in Hounsfield units."""
    img = np.asarray(hu, dtype=float)
    if img.shape != (geom.n_ax, geom.n_lat):
        raise ValueError(f"hu {img.shape} != geometry ({geom.n_ax}, {geom.n_lat})")
    return bmode(img, geom.axial_depths_mm(), params)
