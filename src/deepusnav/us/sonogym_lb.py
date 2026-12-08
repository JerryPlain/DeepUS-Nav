"""SonoGym's learning-based (pix2pix) renderer, wired to our slices.

Their `simulate_US_network.py` is 202 lines needing torch + monai + PIL, and its only
Isaac-adjacent imports are two path constants — so, like the model-based one, it runs
standalone.  This is the wrapper; the network is theirs and so are the weights.

**Not the default, and not a training distribution.**  It is here as the appearance-shift
*test* arm: train on the model-based renderer, evaluate on this one.  That is SonoGym's own
stated out-of-domain axis for navigation, and it is the only proxy we have for a modality
gap without real data.  Two reasons it must not become the training source:

* it was trained on seven ex-vivo spine specimens, so its behaviour on twelve unseen
  in-vivo CT volumes is unvalidated, which would put an uncontrolled confound inside the
  cross-patient claim;
* measured on s0010, a 6 mm probe step moves an LB frame less than half as far as it moves
  a model-based one (0.17 against 0.40 in 1 - correlation), so it carries the least
  positional signal per millimetre of the renderers available.

**The trap, which cost an afternoon:** their net path feeds the network the *transpose* of
what the model-based path gets — ``ct_img_tensor.permute(0, 3, 1, 2)`` is ``(W, H)`` — and
transposes the output back.  Fed depth-major, the network returns streaky nonsense with no
spine in it.  It looks like a bad generative model rather than a wiring bug, which is what
makes it expensive.

Weights: ``models.tar.gz`` from ``huggingface.co/datasets/yunkao/SonoGym_assets_models``
(public, ungated, 720 MB).  It also carries the 27 real ex-vivo frames their histogram
matching uses, which double as the only real-ultrasound reference we have.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# us_generative_cfg.yaml
CT_RANGE = (0.0, 150.0)      # CT.range, applied on the 0-255 scale the slicer produces
NET_SIZE = (256, 256)        # CT.size
NUM_BINS = 256               # num_bins, for the histogram match
DOWNSAMPLE = 4               # their blur augmentation: down by 4, then back up
MODEL_KW = {
    "spatial_dims": 2, "in_channels": 1, "out_channels": 1,
    "channels": [64, 128, 512, 512, 512, 512, 512],
    "strides": [2, 2, 2, 2, 2, 2], "num_res_units": 1, "dropout": 0.0,
}
DEFAULT_WEIGHTS = "pix2pix_rand_down_up.pth"   # the one their config leaves uncommented


@dataclass
class LBAssets:
    """Where the downloaded weights and reference frames live."""

    root: Path = Path("data_raw/models")

    @property
    def weights(self) -> Path:
        return self.root / DEFAULT_WEIGHTS

    @property
    def samples(self) -> Path:
        return self.root / "training_samples"

    def check(self) -> None:
        if not self.weights.exists() or not self.samples.exists():
            raise FileNotFoundError(
                f"missing {self.weights} or {self.samples}. Fetch with:\n"
                "  curl -sL -o data_raw/sonogym_models.tar.gz https://huggingface.co/"
                "datasets/yunkao/SonoGym_assets_models/resolve/main/models.tar.gz\n"
                "  tar -xzf data_raw/sonogym_models.tar.gz -C data_raw"
            )


class LBRenderer:
    """CT slice -> ultrasound, through their pix2pix generator."""

    def __init__(self, assets: LBAssets | None = None, device: str = "cpu") -> None:
        self.assets = assets or LBAssets()
        self.assets.check()
        self.device = device
        self._model = None

    def _build(self):
        import glob

        import torch
        from monai.networks.nets.unet import UNet
        from PIL import Image

        model = UNet(act=("leakyrelu", {"negative_slope": 0.2}), **MODEL_KW).to(self.device)
        model.load_state_dict(torch.load(str(self.assets.weights), map_location=self.device))
        model.eval()

        files = sorted(glob.glob(str(self.assets.samples / "*.jpeg")))
        if not files:
            raise FileNotFoundError(f"no reference frames under {self.assets.samples}")
        src = torch.cat([
            torch.as_tensor(np.asarray(Image.open(f).convert("L"), np.float32) / 255.0).flatten()
            for f in files]).to(self.device)
        lo, hi = src.min(), src.max()
        hist = torch.histc((src - lo) / (hi - lo + 1e-8), bins=NUM_BINS, min=0.0, max=1.0)
        cdf = torch.cumsum(hist, 0)
        edges = torch.linspace(0.0, 1.0, NUM_BINS + 1, device=self.device)
        self._model = model
        self._src = (lo, hi, cdf / cdf[-1].clone(), edges, (edges[:-1] + edges[1:]) / 2)
        self._n_samples = len(files)
        return model

    @property
    def model(self):
        return self._model if self._model is not None else self._build()

    def _match_histogram(self, x):
        """Match x onto the real-frame histogram, as their `test_match_train` does."""
        import torch

        lo_s, hi_s, src_cdf, edges, centres = self._src
        lo, hi = x.min(), x.max()
        xn = ((x - lo) / (hi - lo + 1e-8)).flatten()
        cdf = torch.cumsum(torch.histc(xn, bins=NUM_BINS, min=0.0, max=1.0), 0)
        cdf = cdf / cdf[-1].clone()
        lut = centres[torch.clamp(torch.searchsorted(src_cdf, cdf), 0, NUM_BINS - 1)]
        bins = torch.clamp(torch.bucketize(xn, edges[:-1], right=False), 1, NUM_BINS) - 1
        return (lut[bins] * (hi_s - lo_s) + lo_s).reshape_as(x)

    def render(self, ct_0_255: np.ndarray) -> np.ndarray:
        """CT slice on their 0-255 scale, ``(H, W)`` or ``(n, H, W)``, same shape out."""
        import torch
        import torch.nn.functional as F

        a = np.asarray(ct_0_255, dtype=np.float32)
        single = a.ndim == 2
        a = a[None] if single else a
        H, W = a.shape[-2:]
        model = self.model
        # Transposed on the way in and back on the way out — see the module docstring.
        x = torch.as_tensor(np.ascontiguousarray(np.swapaxes(a, -1, -2)),
                            device=self.device)[:, None]
        with torch.no_grad():
            lo, hi = CT_RANGE
            x = (torch.clamp(x, lo, hi) - lo) / (hi - lo)
            x = F.interpolate(x, size=NET_SIZE, mode="nearest-exact")
            small = (NET_SIZE[0] // DOWNSAMPLE, NET_SIZE[1] // DOWNSAMPLE)
            x = F.interpolate(x, size=small, mode="nearest-exact")
            x = F.interpolate(x, size=NET_SIZE, mode="bilinear", align_corners=False)
            x = self._match_histogram(x)
            us = F.interpolate(model(x), size=(W, H), mode="bilinear", align_corners=False)
        out = np.swapaxes(us[:, 0].cpu().numpy(), -1, -2)
        return (out[0] if single else out).astype(np.float32)
