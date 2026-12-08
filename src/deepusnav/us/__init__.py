"""Ultrasound image formation: geometric reslicing followed by acoustic rendering.

``reslice.py`` samples CT and segmentation volumes at a probe pose. ``sonogym_mb.py`` is
the active, vendored SonoGym model-based renderer; ``_sonogym_conv.py`` is its upstream
convolution kernel. ``renderer.py`` is an independent NumPy ablation, while
``sonogym_lb.py`` loads the released learned renderer for appearance-shift experiments.
They are retained baselines, not alternative definitions of the navigation state.

SonoGym's torch renderer is imported lazily through ``ImagingConfig`` so geometry and
anatomy code remain usable without importing torch.
"""

from .renderer import RendererParams, render
from .reslice import LinearArrayGeometry, ProbeGeometry, reslice, reslice_volume

__all__ = ["LinearArrayGeometry", "ProbeGeometry", "RendererParams", "render",
           "reslice", "reslice_volume"]
