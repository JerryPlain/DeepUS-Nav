"""deepusnav: cross-patient ultrasound navigation with latent world models.

The active pipeline renders ultrasound from patient CT anatomy, stores contiguous
rollouts and counterfactual action branches, encodes frames with frozen DINOv2 or V-JEPA
backbones, and trains an action-conditioned latent predictor. Canonical anatomical frames
and Atlas probes evaluate localization in a coordinate system shared across patients.

Modules:

``anatomy``
    Patient assets, skin geometry, patient-to-canonical transforms, and population Atlas.
``probe`` and ``us``
    Surface-constrained probe commands, reslicing, and ultrasound rendering.
``envs``
    Navigation environment, transition schema, rollout/branch generation, and metrics.
``models``
    World-model datasets and predictors plus Atlas representation helpers.

Only model and renderer execution requires torch; importing :mod:`deepusnav` itself does
not.
"""

__version__ = "0.1.0"

from . import geometry

__all__ = ["__version__", "geometry"]
