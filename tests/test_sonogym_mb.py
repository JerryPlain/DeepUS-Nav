"""SonoGym's model-based renderer: geometry, constants, physics, and our two departures.

The constants tests are the important ones. The whole reason for vendoring their renderer
is "their numbers, not our guesses", and that claim is only worth anything if the numbers
are checked against their files rather than against what we remember typing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from deepusnav.probe.acoustics import TISSUE_PARAMS, class_lut
from deepusnav.probe.imaging import ImagingConfig, render_view
from deepusnav.probe.surface_cmd import SurfaceCommand
from deepusnav.us.reslice import LinearArrayGeometry, reslice
from deepusnav.us.sonogym_mb import (
    CT_RANGE,
    E_S_RATIO,
    KERNEL_SIZE,
    SYSTEM_PARAMS,
    MBParams,
    MBRenderer,
    ct_to_renderer_units,
)

torch = pytest.importorskip("torch", reason="the model-based renderer is SonoGym's torch code")


CFG_DIR = Path(__file__).resolve().parents[1] / "src/deepusnav/us/sonogym_cfgs"


def _load_yaml(name):
    import yaml
    return yaml.safe_load((CFG_DIR / name).read_text())


# --- their constants, checked against their files ----------------------------

def test_importing_the_renderer_first_does_not_deadlock_on_a_cycle():
    """`deepusnav.probe` imports `probe.imaging`, which imports this module.

    So a module-level `from ..probe.acoustics import ...` here is a cycle that only fires
    when someone imports the renderer before the probe package — which is exactly what a
    script doing `from deepusnav.us.sonogym_mb import MBRenderer` does, and what the rest
    of this file never does.
    """
    import subprocess

    r = subprocess.run(
        [sys.executable, "-c",
         "import deepusnav.us.sonogym_mb as m; print(m.MBRenderer.__name__)"],
        capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert r.returncode == 0, r.stderr
    assert "MBRenderer" in r.stdout


def test_tissue_table_matches_upstream_us_cfg():
    """Every tissue parameter we carry is the one in their us_cfg.yaml.

    Their YAML writes impedances as `0.04e5`, which is not a legal YAML float, so a
    strict loader hands back strings — hence the float() on both sides.
    """
    upstream = _load_yaml("us_cfg.yaml")["label_to_ac_params_dict"]
    assert set(upstream) == set(TISSUE_PARAMS)
    for cls, params in upstream.items():
        for key, value in params.items():
            assert TISSUE_PARAMS[cls][key] == pytest.approx(float(value)), (cls, key)


def test_system_params_match_upstream_us_cfg():
    upstream = _load_yaml("us_cfg.yaml")
    for key, value in upstream["system_params"].items():
        assert SYSTEM_PARAMS[key] == pytest.approx(float(value)), key
    assert E_S_RATIO == pytest.approx(float(upstream["E_S_ratio"]))
    assert list(KERNEL_SIZE) == list(upstream["kernel_size"])


def test_label_conversion_matches_upstream():
    """TotalSegmentator id -> acoustic class, against their label_conversion.yaml."""
    upstream = _load_yaml("label_conversion.yaml")
    lut = class_lut()
    for label, cls in upstream.items():
        assert lut[int(label)] == int(cls), label
    # Anything they do not map is background, not a silent nearest neighbour.
    unmapped = set(range(1, 256)) - {int(k) for k in upstream}
    assert all(lut[i] == 0 for i in unmapped)


def test_geometry_matches_upstream_us_cfg():
    upstream = _load_yaml("us_cfg.yaml")
    geom = LinearArrayGeometry()
    assert [geom.n_lat, geom.n_ax] == list(upstream["image_size"])
    assert geom.pitch_mm == pytest.approx(float(upstream["resolution"]) * 1000.0)


# --- geometry ----------------------------------------------------------------

def test_linear_array_grid_is_cartesian_and_centred():
    geom = LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)
    assert geom.depth_mm == pytest.approx(100.0)
    assert geom.width_mm == pytest.approx(75.0)

    grid = geom.plane_grid().reshape(4, geom.n_ax, geom.n_lat)
    x, y, z = grid[0], grid[1], grid[2]
    assert np.allclose(y, 0.0)                       # a thin 2D slice, no elevation
    assert np.allclose(z[0], 0.0)                    # first row sits on the face
    assert np.allclose(z[-1], (geom.n_ax - 1) * 0.5)
    assert np.allclose(x[:, geom.n_lat // 2], 0.0)   # centre column on the axis
    # Unlike the convex fan, every column is parallel: x does not vary with depth.
    assert np.allclose(x[0], x[-1])


# --- the acoustics -----------------------------------------------------------

def _slab(n_ax=200, n_lat=32, bone_from=80, bone_to=100):
    """Soft tissue with a bone slab in it, in raw TotalSegmentator ids."""
    ids = np.full((n_ax, n_lat), 120, dtype=np.uint8)   # body_trunc -> soft tissue
    ids[bone_from:bone_to] = 28                          # vertebrae_L4 -> bone
    return ids


def test_tissue_classes_map_vertebra_to_bone_and_trunk_to_soft():
    r = MBRenderer(LinearArrayGeometry(n_lat=32))
    cls = r.tissue_classes(_slab(n_lat=32))
    assert cls[0, 0] == 12          # body_trunc -> soft tissue
    assert cls[90, 0] == 13         # vertebrae_L4 -> bone
    assert TISSUE_PARAMS[13]["z"] / TISSUE_PARAMS[12]["z"] > 50   # the reflector


def test_bone_gives_a_bright_entry_echo_and_a_shadow_behind_it():
    """The signature of a vertebra: a bright line, then nothing underneath.

    Note the shadow here comes from their per-voxel attenuation (bone alpha = 7.8), not
    from any explicit transmission term — there isn't one.
    """
    geom = LinearArrayGeometry(n_lat=32)
    img = MBRenderer(geom).render(_slab(n_lat=32), rng=np.random.default_rng(0))
    profile = img.mean(axis=1)

    entry = profile[78:86].max()
    above = profile[40:75].mean()
    below = profile[130:].mean()
    assert entry > 3 * above, (entry, above)
    assert below < 0.25 * above, (below, above)


def test_ct_windowing_matches_their_preprocessing():
    hu = np.array([[-2000.0, CT_RANGE[0], 0.0, CT_RANGE[1], 5000.0]])
    out = ct_to_renderer_units(hu)
    assert out.min() == 0.0 and out.max() == pytest.approx(255.0)
    assert out[0, 2] == pytest.approx((0.0 - CT_RANGE[0]) / (CT_RANGE[1] - CT_RANGE[0]) * 255.0)


def test_render_shape_range_and_batching():
    geom = LinearArrayGeometry(n_lat=32)
    r = MBRenderer(geom)
    ids = _slab(n_lat=32)
    one = r.render(ids, rng=np.random.default_rng(0))
    assert one.shape == (geom.n_ax, geom.n_lat)
    assert one.dtype == np.float32
    assert one.min() >= 0.0 and one.max() <= 1.0

    batch = r.render(np.stack([ids, ids, ids]), rng=np.random.default_rng(0))
    assert batch.shape == (3, geom.n_ax, geom.n_lat)


def test_render_rejects_a_slice_whose_depth_axis_is_wrong_way_round():
    r = MBRenderer(LinearArrayGeometry(n_lat=32))
    with pytest.raises(ValueError, match="depth must be the first image axis"):
        r.render(_slab(n_lat=32).T)


# --- our two deliberate departures -------------------------------------------

def test_speckle_is_redrawn_every_frame_but_a_seed_reproduces_it():
    """Upstream freezes the noise in volume coordinates; we do not.

    Frozen speckle is a position fingerprint, and an encoder asked "where am I" will read
    it instead of the anatomy — which would fake exactly the effect we want to measure.
    """
    r = MBRenderer(LinearArrayGeometry(n_lat=32))
    ids = _slab(n_lat=32)
    a = r.render(ids, rng=np.random.default_rng(0))
    b = r.render(ids, rng=np.random.default_rng(0))
    c = r.render(ids, rng=np.random.default_rng(1))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    # Same anatomy, so the difference must be texture, not structure.
    assert np.corrcoef(a.ravel(), c.ravel())[0, 1] > 0.5


def test_ct_refinement_is_on_by_default():
    """Their shipped default, and what their released MB dataset was rendered with.

    `scripts/renderer/mb_parity.py` is the evidence: at matched poses on s0010 the CT path lands on
    their frame statistics and the label-only path puts ten times as many bright pixels in
    the image, because it lights up every segmentation boundary.
    """
    assert ImagingConfig().use_ct is True
    geom = LinearArrayGeometry(n_lat=32)
    r = MBRenderer(geom)
    ids = _slab(n_lat=32)
    hu = np.where(ids == 28, 800.0, 40.0) + np.random.default_rng(0).normal(0, 25, ids.shape)

    label_only = r.render(ids, rng=np.random.default_rng(0))
    with_ct = r.render(ids, hu, rng=np.random.default_rng(0))
    assert not np.allclose(label_only, with_ct)


def test_appearance_draw_varies_and_is_per_episode():
    r = MBRenderer(LinearArrayGeometry(n_lat=32))
    rng = np.random.default_rng(0)
    p1, p2 = r.sample_params(rng), r.sample_params(rng)
    assert p1 != p2
    assert (p1.sx_E / p1.sy_E) == pytest.approx(SYSTEM_PARAMS["sx_E"] / SYSTEM_PARAMS["sy_E"])

    ids = _slab(n_lat=32)
    a = r.with_params(p1).render(ids, rng=np.random.default_rng(0))
    b = r.with_params(p2).render(ids, rng=np.random.default_rng(0))
    assert not np.allclose(a, b)


# --- integration through the observation model -------------------------------

def test_render_view_uses_the_mb_renderer_by_default(synthetic_patient):
    cfg = ImagingConfig(geometry=LinearArrayGeometry(n_lat=48, n_ax=64), randomize=False)
    assert cfg.renderer == "sonogym_mb"
    T = np.eye(4)
    T[:3, 3] = [0.0, -40.0, 0.0]
    img, labels = render_view(synthetic_patient, T, cfg, rng=np.random.default_rng(0))
    assert img.shape == (64, 48) == labels.shape
    assert img.dtype == np.float32 and 0.0 <= img.min() and img.max() <= 1.0
    # Raw TotalSegmentator ids, not the renderer's ~15 acoustic classes: the supervision
    # has to tell L3 from L4, and both are "bone" to the acoustic table.
    assert set(np.unique(labels)) <= {0, 1}


def test_legacy_renderer_still_reachable(synthetic_patient):
    cfg = ImagingConfig(renderer="legacy", randomize=False)
    img, _ = render_view(synthetic_patient, np.eye(4), cfg)
    assert img.shape == (cfg.geometry.n_ax, cfg.geometry.n_lat)


def test_unknown_renderer_is_rejected():
    with pytest.raises(ValueError, match="unknown renderer"):
        ImagingConfig(renderer="pix2pix")


def test_sonogym_exact_actually_changes_something():
    """A flag that silently does nothing is worse than no flag.

    It reaches the pose, not the renderer: upstream looks the height map up by truncating
    the index, we interpolate. Pinned because the pose is computed by the *caller* of
    `render_view`, so it is easy for this to become dead — which it was, briefly.
    """
    from deepusnav.anatomy.heightmap import SurfaceHeightmap

    shape = (40, 30)
    lowest = np.zeros(shape, dtype=np.int32)
    axial = np.zeros((*shape, 3))
    for i in range(shape[0]):
        # One voxel of rise per column, so interpolating vs truncating the lookup gives
        # genuinely different skin heights. A gentler slope rounds to the same integer on
        # both sides and the test passes for the wrong reason.
        lowest[i, :] = i
        axial[i, :] = [0.0, 1.0, 0.0]
    affine = np.eye(4)
    affine[:3, :3] = np.eye(3) * 1.5
    hm = SurfaceHeightmap(lowest_j=lowest, axial=axial, affine=affine)

    c = SurfaceCommand(x=12.4, z=15.4, alpha=0.3)     # deliberately between voxels
    assert not np.allclose(c.pose(hm, nearest=False), c.pose(hm, nearest=True))
    assert ImagingConfig().sonogym_exact is False     # ours is the default


def test_voxel_coordinates_are_truncated_for_the_mb_path():
    """Their slicer indexes with `coords.int()`; map_coordinates rounds. Half a voxel."""
    affine = np.eye(4)
    geom = LinearArrayGeometry(pitch_mm=1.0, n_lat=1, n_ax=4)
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, 3.6]        # depth runs along +z, i.e. the k axis, from 3.6
    data3 = np.arange(8, dtype=np.float64).reshape(1, 1, 8)
    rounded = reslice(data3, affine, T, geom, order=0, cval=-1.0, truncate=False)
    floored = reslice(data3, affine, T, geom, order=0, cval=-1.0, truncate=True)
    assert not np.array_equal(rounded, floored)
    assert np.all(floored <= rounded)
    with pytest.raises(ValueError, match="only makes sense for nearest"):
        reslice(data3, affine, T, geom, order=1, truncate=True)


def test_mb_renderer_is_rebuilt_only_when_params_change():
    cfg = ImagingConfig(geometry=LinearArrayGeometry(n_lat=32))
    first = cfg.mb_renderer()
    assert cfg.mb_renderer() is first
    assert cfg.mb_renderer(MBParams(frequency=15.0)) is not first
