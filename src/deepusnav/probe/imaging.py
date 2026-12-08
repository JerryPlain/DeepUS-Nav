"""Observation model: (patient, probe pose) -> a B-mode-like image and its label slice.

This is model-based (MB) ultrasound rendering: a deterministic acoustic model applied to
a resliced label + CT plane.  No GAN, no training, no paired data — which is precisely why
it works on a patient it has never seen, and why the population can be scaled to whatever
the public CT dataset provides.

By default the acoustic model is **SonoGym's own**, vendored in
:mod:`deepusnav.us.sonogym_mb`; ``ImagingConfig.renderer`` switches to ours.  Using theirs
is not an admission that ours was nearly right — it makes the observation the *same
observation* their benchmark reports numbers on, which is what a cross-patient comparison
against their ACT/DP baselines needs.  Their published claim, worth stating plainly, is
that their **learning-based** (pix2pix) renderer is the visually realistic one and the
model-based one is 12x faster; we take the model-based one anyway, because a GAN trained
on 7 ex-vivo specimens has no validated behaviour on 12 unseen CT volumes and would put an
uncontrolled confound inside the only claim we are making.  Their LB weights are released,
so LB stays available as an appearance-shift **test** arm — which is their own stated
out-of-domain axis for navigation.

Two things happen here that the raw reslice does not do:

* **Tissue -> acoustics.** CT numbers are X-ray attenuation, not acoustic impedance, and
  the difference matters most exactly where ultrasound is most distinctive: bone reflects
  almost everything and casts a total shadow, and that bright-line-plus-shadow is *the*
  signature of a vertebra in a real B-mode image.

* **Appearance randomisation.** The acoustic model is a handful of physical parameters, so
  randomising appearance costs one line rather than a second generative model.  That is a
  real advantage of MB over LB, not a consolation: the LB renderer has no such knob.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..us.renderer import (  # noqa: F401  (re-exported: these were imaging's before
    AIR_HU,  #  the legacy renderer took ownership of the HU model)
    Z_AIR,
    Z_BONE,
    Z_SOFT,
    RendererParams,
    bmode,
    hu_to_impedance,
)
from ..us.reslice import LinearArrayGeometry, ProbeGeometry, reslice
from ..us.sonogym_mb import MBParams, MBRandomization, MBRenderer


@dataclass
class ImagingConfig:
    """Probe geometry, the renderer to use, and the appearance-randomisation ranges.

    ``renderer`` selects the image-formation model:

    ``"sonogym_mb"`` (default)
        SonoGym's own model-based renderer, vendored in :mod:`deepusnav.us.sonogym_mb`.
        Their geometry (linear array, 200 x 150 at 0.5 mm), their tissue table, their
        constants.  This is what makes the observation comparable to their benchmark
        instead of merely inspired by it.  Needs torch.
    ``"legacy"``
        Our own B-mode model (:mod:`deepusnav.us.renderer`), driven by Hounsfield units
        and sharing no code or constants with theirs.  That independence is the point: it
        is what makes "the conclusion does not depend on the renderer" evidence rather
        than a tautology.  Needs only numpy.  Its label-driven path was deleted — it
        min-max normalised the impedance, which put soft tissue below the log window and
        rendered vertebrae as bright slabs.
    """

    geometry: ProbeGeometry | LinearArrayGeometry = None  # type: ignore[assignment]
    params: RendererParams | MBParams = None  # type: ignore[assignment]
    renderer: str = "sonogym_mb"
    randomize: bool = True
    # sonogym_mb only: their `if_use_ct`, and their released MB data was rendered with it
    # on. Measured against `Isaac-robot-US-guidance-v0-single` at matched poses on s0010
    # (`scripts/renderer/mb_parity.py`) -- mean 0.058 / p99 0.231 / local-sd 0.0081 / 0.23 % of
    # pixels above 0.3 for theirs, against 0.058 / 0.217 / 0.0078 / 0.25 % for us with CT
    # and 0.076 / 0.334 / 0.0162 / 2.4 % without. Label-driven rendering lights up every
    # segmentation boundary whose tissue classes differ, so it puts ten times as many
    # bright pixels in the frame as their data has.
    #
    # The cost is real and is theirs, not a bug of ours: their CT window ([-300, 3000] ->
    # 0-255) lands vertebrae at 42 against soft tissue's 21, and since the reflection term
    # is a ratio between axially adjacent pixels the bone entry echo drops to 1.38x soft
    # tissue against 2.54x on the label path. Their ACT/DP baselines were trained on that
    # image. Turning CT off would make the vertebra easier to see than the benchmark makes
    # it, which is not a fix, it is a different task.
    use_ct: bool = True
    device: str = "cpu"                 # sonogym_mb only
    # Flip every remaining behavioural difference from upstream at once. Two things are
    # ours by choice and stay off by default, each for a reason recorded where it lives:
    # speckle is redrawn per frame (`deepusnav.us.sonogym_mb`: frozen speckle is a
    # position fingerprint), and the height map is sampled bilinearly rather than
    # truncated (`SurfaceHeightmap.pose`: truncation makes probe orientation a staircase
    # in the action, which a forward model would have to spend capacity fitting).
    # Turning this on reproduces upstream exactly and lets `scripts/renderer/mb_parity.py` price
    # both decisions instead of arguing about them.
    sonogym_exact: bool = False
    # Their slicer indexes the volume with `coords.int()` (truncate); map_coordinates
    # rounds. These differ by exactly half a voxel, because `round(c) == floor(c + 0.5)` --
    # so truncating is the same as rounding with the probe moved 0.75 mm (half of 1.5 mm)
    # further out of the skin, and it is a sampling convention rather than a physical
    # choice. `scripts/renderer/mb_parity.py` confirms the arithmetic empirically: truncation at
    # zero standoff scores 0.22 against their released frames, truncation at -0.75 mm
    # scores 0.05, and rounding at zero standoff scores 0.05. We keep rounding because it
    # needs no compensating offset. `sonogym_exact` turns truncation on for the ablation.
    truncate_voxels: bool = False
    # legacy only. `atten_range` scales the HU-derived attenuation map rather than
    # replacing it, so bone stays 13x soft tissue at every draw.
    speckle_sigma_range: tuple[float, float] = (0.3, 0.8)
    atten_range: tuple[float, float] = (0.7, 1.4)
    tgc_range: tuple[float, float] = (3.0, 5.0)
    gain_db_range: tuple[float, float] = (-6.0, 6.0)
    dynamic_range_db_range: tuple[float, float] = (40.0, 65.0)
    scatter_range: tuple[float, float] = (0.01, 0.05)
    mb_ranges: MBRandomization = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.renderer not in ("sonogym_mb", "legacy"):
            raise ValueError(f"unknown renderer {self.renderer!r}")
        if self.renderer == "sonogym_mb":
            if self.geometry is None:
                self.geometry = LinearArrayGeometry()      # their 200 x 150 at 0.5 mm
            if self.params is None:
                self.params = MBParams()
            if self.mb_ranges is None:
                self.mb_ranges = MBRandomization()
        else:
            if self.geometry is None:
                # 128 x 128 is what the encoder eats; the 512 x 256 default exists to
                # look good in a figure, and costs 8x the samples per frame.
                self.geometry = ProbeGeometry(radius_mm=52.5, fov_deg=68.1, depth_mm=101.5,
                                              n_lat=128, n_ax=128)
            if self.params is None:
                self.params = RendererParams(speckle_sigma=0.5, shadow_scale=1.0,
                                             scatter_scale=0.3, dynamic_range_db=50.0)
        self._mb: MBRenderer | None = None

    def mb_renderer(self, params: MBParams | None = None) -> MBRenderer:
        """The model-based renderer for ``params``, rebuilt only when they change.

        ``USSimulatorConv`` caches its per-pixel parameter maps by shape, so holding one
        instance across frames is the whole point; appearance is drawn per episode, so
        rebuilding on a params change costs two PSF kernels once per episode.
        """
        params = params or self.params
        if self._mb is None or self._mb.params is not params:
            self._mb = MBRenderer(self.geometry, params, device=self.device)
        return self._mb

    def sample_params(self, rng: np.random.Generator) -> RendererParams | MBParams:
        """Draw one appearance — call once per episode, not per frame.

        Per-frame redraws would make the appearance flicker, and a world model would
        then have to predict noise it cannot know.  Per-episode keeps the domain gap
        as a *nuisance variable the latent must be invariant to*, which is the point.
        (Speckle is the exception: it is redrawn every frame, deliberately — see
        :mod:`deepusnav.us.sonogym_mb`.)
        """
        if not self.randomize:
            return self.params
        if self.renderer == "sonogym_mb":
            return MBRenderer(self.geometry, self.params).sample_params(rng, self.mb_ranges)
        u = rng.uniform
        return replace(
            self.params,
            speckle_sigma=u(*self.speckle_sigma_range),
            atten_scale=u(*self.atten_range),
            tgc_db_cm=u(*self.tgc_range),
            gain_db=u(*self.gain_db_range),
            dynamic_range_db=u(*self.dynamic_range_db_range),
            scatter_scale=u(*self.scatter_range),
            seed=int(rng.integers(0, 2**31 - 1)),
        )


def render_view(patient, T_world_from_probe: np.ndarray, cfg: ImagingConfig,
                params: RendererParams | MBParams | None = None,
                with_labels: bool = True,
                rng: np.random.Generator | None = None,
                ) -> tuple[np.ndarray, np.ndarray | None]:
    """Render one observation. Returns ``(image[0,1] float32, label_slice | None)``.

    The label slice is resliced at the *same* pose with nearest-neighbour sampling,
    so image and anatomy are pixel-aligned by construction — no registration, ever.
    That alignment is free here and was a months-long problem in the real-to-sim
    direction; it is the single biggest reason the simulator is the training source.

    ``rng`` seeds the speckle, which the model-based renderer redraws per frame; pass one
    to make a frame reproducible.  The returned label slice carries **raw TotalSegmentator
    ids**, not the renderer's ~15 acoustic classes — the supervision needs to tell L3 from
    L4, and the acoustic table maps every lumbar vertebra to the same "bone".
    """
    geom = cfg.geometry
    params = params or cfg.params
    mb = cfg.renderer == "sonogym_mb"
    trunc = mb and (cfg.truncate_voxels or cfg.sonogym_exact)

    # Labels are resliced first because they drive the acoustics as well as the
    # supervision.  cval = 0 (background) so a fan leaving the volume reads as air
    # rather than inventing tissue outside the scan.  The model-based path truncates the
    # voxel coordinate rather than rounding it, because that is what their slicer's
    # `coords.int()` does; see `reslice`.
    labels = reslice(np.asarray(patient.labels), patient.affine, T_world_from_probe,
                     geom, order=0, cval=0.0, truncate=trunc).astype(np.uint8)

    if mb:
        ct = None
        if cfg.use_ct:
            # Nearest neighbour, not trilinear, because their slicer indexes the volume
            # with truncated integer coordinates. This is not a detail: their reflection
            # term is the ratio between *axially adjacent pixels*, so interpolating a
            # 1.5 mm CT onto a 0.5 mm grid spreads every interface over 3-4 pixels and
            # divides the per-pixel step by as much. Measured on s0004, trilinear put the
            # squared impedance ratio at a bone entry at 0.0018 against nearest's ~0.1
            # clamp — a vertebra stopped being the brightest thing in the frame.
            ct = reslice(np.asarray(patient.ct), patient.affine, T_world_from_probe,
                         geom, order=0, cval=-1024.0, truncate=trunc)
        # Note `sonogym_exact` does NOT reproduce their frozen speckle. Theirs is frozen in
        # *volume* coordinates and sliced by the pose, so the pattern travels with the
        # anatomy; a fixed seed here would weld a fixed pattern to the image frame instead,
        # which is a third behaviour rather than theirs. Doing it properly means carrying
        # two N(0,1) volumes per patient (~150 MB each at these grid sizes) through the
        # reslice. It is not done because it cannot change any distributional comparison —
        # the speckle distribution is identical either way — and because the shortcut it
        # opens is one we do not want; see `deepusnav.us.sonogym_mb`.
        image = cfg.mb_renderer(params).render(labels, ct, rng=rng)
        return image.astype(np.float32), (labels if with_labels else None)

    # Nearest, not trilinear. Interpolating a 1.5 mm CT onto 0.5 mm rows spreads every
    # interface over three of them and divides the per-row impedance step by as much:
    # measured on s0010, the reflection at a vertebra surface falls from 0.57 to 0.38,
    # into the range ordinary fat/muscle boundaries already occupy. Partial volume is a
    # scanner artefact, not anatomy, and smoothing it further is not free.
    hu = reslice(np.asarray(patient.ct), patient.affine, T_world_from_probe, geom,
                 order=0, cval=-1024.0)
    # Speckle has to be redrawn per frame here too. `RendererParams.seed` is fixed, so
    # without this every frame carries an identical speckle pattern -- a position
    # fingerprint welded to the image frame, which is the exact failure this codebase
    # avoids in the model-based path. Caught by the benchmark: the frame-to-frame noise
    # floor came out at exactly zero.
    if rng is not None:
        params = replace(params, seed=int(rng.integers(0, 2**31 - 1)))
    image = bmode(hu, geom.axial_depths_mm(), params,
                  mask=np.ones(labels.shape, dtype=bool))
    return image.astype(np.float32), (labels if with_labels else None)


def tissue_fraction(patient, T_world_from_probe: np.ndarray,
                    cfg: ImagingConfig) -> float:
    """Fraction of the fan that is inside the body — the "is this a usable view" gate."""
    hu = reslice(np.asarray(patient.ct), patient.affine, T_world_from_probe,
                 cfg.geometry, order=1, cval=-1024.0)
    return float(np.mean(hu > AIR_HU))
