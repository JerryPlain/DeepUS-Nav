"""SonoGym's tissue acoustic table — their numbers, not ours.

Their model-based renderer maps each TotalSegmentator label to one of ~15 acoustic tissue
classes (``label_conversion.yaml``) and looks up that class's properties (``us_cfg.yaml``).
Hounsfield units enter too, and by default: with ``if_use_ct: True`` — the shipped value in
every one of their task configs — the impedance map becomes ``ct * 1e2`` and the interface
map comes from the CT gradient instead of the label boundaries, while attenuation and the
scattering parameters still come from the table below. See
:mod:`deepusnav.us.sonogym_mb`. Adopting the same table does two things:

* **Removes a guess.** We were inferring impedance from HU with a hand-fitted piecewise
  ramp, plus a hand-tuned ``shadow_scale`` to stop bone blacking out the image. Their
  values are published and are what their baselines were trained against.
* **Makes the rendering comparable.** With the same anatomy, the same surface
  parameterisation and the same tissue properties, the simulator side matches and the
  only thing left that differs is the method.

The number that matters most is bone: ``z = 9e6`` against soft tissue's ``1.63e5``, a
ratio of 55, so the reflection coefficient at a bone interface is
``(55-1)/(55+1) ≈ 0.96`` — near-total reflection and a hard shadow behind it. That is the
signature of a vertebra in a real B-mode image, and it is the feature the whole navigation
task keys on. (Taken at face value: the ratio is larger than the ~5 of tabulated physical
impedances, but it is their published choice and it produces the right phenomenology.)

``label_conversion.yaml`` maps 1-117 plus 120; anything unmapped is background. Note 120
(``body_trunc``) maps to soft tissue, which is what keeps unsegmented flesh from rendering
as air.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- us_cfg.yaml : label_to_ac_params_dict -----------------------------------
# alpha   attenuation [dB/(cm MHz)]
# z       acoustic impedance
# mu0     mean scatterer amplitude          } their speckle model: an N(0,1) field
# s0      std-dev of the scatterer amplitude} scaled by s0 and offset by mu0, then
# mu1     scatterer *density* threshold     } zeroed where a second N(0,1) field > mu1
# Al/fl   amplitude and block size (px) of the large-scale speckle modulation
#
# Note s0 = 0 for almost every tissue, so the amplitude is deterministic per class and
# essentially all of the texture comes from the mu1 occupancy mask (bone's mu1 = 0.56
# leaves ~71 % of pixels scattering).
TISSUE_PARAMS: dict[int, dict[str, float]] = {
    0:  {"alpha": 0.2,  "z": 0.04e5, "mu0": 0.0,  "mu1": 0.0,  "s0": 0.0,  "Al": 0.08, "fl": 30},   # background
    2:  {"alpha": 0.2,  "z": 0.4e5,  "mu0": 0.7,  "mu1": 0.65, "s0": 0.0,  "Al": 0.08, "fl": 30},   # lung
    3:  {"alpha": 0.48, "z": 1.42e5, "mu0": 0.5,  "mu1": 0.5,  "s0": 0.0,  "Al": 0.08, "fl": 30},
    4:  {"alpha": 0.2,  "z": 1.5e5,  "mu0": 0.0,  "mu1": 0.0,  "s0": 0.0,  "Al": 0.08, "fl": 30},
    6:  {"alpha": 0.2,  "z": 1.06e5, "mu0": 0.49, "mu1": 0.2,  "s0": 0.0,  "Al": 0.08, "fl": 30},
    8:  {"alpha": 1.09, "z": 0.4e5,  "mu0": 0.7,  "mu1": 0.65, "s0": 0.0,  "Al": 0.08, "fl": 30},   # muscle
    9:  {"alpha": 1.09, "z": 1.63e5, "mu0": 0.53, "mu1": 0.51, "s0": 0.0,  "Al": 0.08, "fl": 30},
    10: {"alpha": 0.54, "z": 0.8e5,  "mu0": 0.5,  "mu1": 0.35, "s0": 0.0,  "Al": 0.08, "fl": 30},
    11: {"alpha": 0.2,  "z": 1.06e5, "mu0": 0.49, "mu1": 0.4,  "s0": 0.0,  "Al": 0.08, "fl": 30},
    12: {"alpha": 1.09, "z": 1.63e5, "mu0": 0.43, "mu1": 0.41, "s0": 0.0,  "Al": 0.08, "fl": 30},   # skin / soft
    13: {"alpha": 7.8,  "z": 9e6,    "mu0": 0.78, "mu1": 0.56, "s0": 0.1,  "Al": 0.08, "fl": 30},   # bone
    14: {"alpha": 0.2,  "z": 1.63e5, "mu0": 0.53, "mu1": 0.5,  "s0": 0.0,  "Al": 0.08, "fl": 30},
    15: {"alpha": 0.5,  "z": 1.06e5, "mu0": 0.9,  "mu1": 0.65, "s0": 0.24, "Al": 0.08, "fl": 30},
}

BACKGROUND_CLASS = 0
SOFT_CLASS = 12
BONE_CLASS = 13

# --- label_conversion.yaml : TotalSegmentator id -> acoustic class ------------
_CONVERSION_RUNS: list[tuple[range | tuple[int, ...], int]] = [
    ((1, 4, 6, 7, 8, 9), 12), ((2, 3), 6), ((5,), 11), (range(10, 15), 2),
    (range(15, 23), 12), ((23, 24), 6), (range(25, 51), 13), ((51,), 8),
    (range(52, 69), 15), (range(69, 79), 13), ((79,), 10), (range(80, 90), 8),
    ((90,), 9), ((91,), 14), (range(92, 118), 13), ((120,), 12),
]
LABEL_TO_CLASS: dict[int, int] = {
    int(i): c for keys, c in _CONVERSION_RUNS for i in keys
}


@dataclass(frozen=True)
class AcousticVolume:
    """Per-voxel acoustic properties, derived once per patient from the label map."""

    impedance: np.ndarray  # float32, same grid as the label volume
    attenuation: np.ndarray  # float32, dB/(cm MHz)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.impedance.shape


def class_lut(max_label: int = 255) -> np.ndarray:
    """TotalSegmentator label id -> acoustic class id, as a lookup array."""
    lut = np.full(max_label + 1, BACKGROUND_CLASS, dtype=np.uint8)
    for label, cls in LABEL_TO_CLASS.items():
        if label <= max_label:
            lut[label] = cls
    return lut


def property_lut(key: str, max_label: int = 255) -> np.ndarray:
    """TotalSegmentator label id -> one acoustic property, as a lookup array."""
    cls = class_lut(max_label)
    out = np.empty(max_label + 1, dtype=np.float32)
    default = TISSUE_PARAMS[BACKGROUND_CLASS][key]
    for label in range(max_label + 1):
        out[label] = TISSUE_PARAMS.get(int(cls[label]), {}).get(key, default)
    return out


def from_labels(labels: np.ndarray, normalize: bool = True) -> AcousticVolume:
    """Label volume (raw TotalSegmentator ids) -> impedance and attenuation volumes.

    ``normalize`` rescales impedance so soft tissue is 1.0. The renderer's reflection
    term is a ratio, so this changes nothing physically, but it keeps the numbers in a
    range where the log compression's constants stay meaningful.
    """
    lab = np.asarray(labels)
    z = property_lut("z")[lab]
    a = property_lut("alpha")[lab]
    if normalize:
        z = z / TISSUE_PARAMS[SOFT_CLASS]["z"]
    return AcousticVolume(impedance=z.astype(np.float32),
                          attenuation=a.astype(np.float32))


def reflection_coefficient(z1: float, z2: float) -> float:
    """Amplitude reflection at an interface — what the bone ratio buys us."""
    return abs(z2 - z1) / (z2 + z1)
