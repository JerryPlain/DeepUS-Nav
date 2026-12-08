"""Probe layer: pose construction, the surface-constrained action space, imaging."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.anatomy.surface import body_mask, surface_manifold
from deepusnav.probe.imaging import (
    Z_AIR,
    Z_BONE,
    ImagingConfig,
    hu_to_impedance,
    render_view,
)
from deepusnav.probe.pose import (
    ProbeAction,
    ProbeState,
    apply_action,
    pose_on_surface,
    sample_state,
    target_in_probe_frame,
)
from deepusnav.us.reslice import ProbeGeometry
from tests.conftest import make_synthetic_ct


def _manifold(seed=0):
    ct, _, affine = make_synthetic_ct()
    return surface_manifold(body_mask(ct), affine, n_points=500,
                            rng=np.random.default_rng(seed))


def test_pose_is_a_rotation_and_aims_into_the_tissue():
    p = np.array([10.0, 0.0, 0.0])
    n = np.array([1.0, 0.0, 0.0])
    T = pose_on_surface(p, n, yaw_rad=0.7)

    R = T[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) > 0, "must be a right-handed frame, not a reflection"
    # +z is the axial direction and points INTO the body, i.e. against the normal.
    np.testing.assert_allclose(R[:, 2], -n, atol=1e-9)
    np.testing.assert_allclose(T[:3, 3], p, atol=1e-9)


def test_yaw_spins_about_the_normal_and_leaves_the_axial_alone():
    p, n = np.zeros(3), np.array([0.0, 0.0, 1.0])
    a = pose_on_surface(p, n, 0.0)
    b = pose_on_surface(p, n, 0.9)
    np.testing.assert_allclose(a[:3, 2], b[:3, 2], atol=1e-9)
    assert not np.allclose(a[:3, 0], b[:3, 0]), "yaw must actually rotate the fan"
    # ...and by exactly the requested angle.
    assert abs(np.arccos(np.clip(a[:3, 0] @ b[:3, 0], -1, 1)) - 0.9) < 1e-6


def test_standoff_lifts_the_probe_along_the_outward_normal():
    p, n = np.zeros(3), np.array([0.0, 1.0, 0.0])
    T = pose_on_surface(p, n, 0.0, standoff_mm=5.0)
    np.testing.assert_allclose(T[:3, 3], n * 5.0, atol=1e-9)


def test_action_slides_along_the_surface_and_stays_on_it():
    m = _manifold()
    rng = np.random.default_rng(0)
    state = sample_state(m, rng)

    new, moved = apply_action(m, state, ProbeAction(8.0, 0.0, 0.0))
    assert moved
    assert new.index != state.index, "a tangential slide must change the point"
    # The new point is a surface point by construction -- that IS the constraint.
    assert new.index in range(len(m))
    d = np.linalg.norm(m.points[new.index] - m.points[state.index])
    assert 0 < d < 20.0, f"snapped {d:.1f} mm away; the manifold is too sparse"


def test_zero_action_is_a_no_op_and_yaw_wraps():
    m = _manifold()
    state = ProbeState(3, 6.0)
    same, moved = apply_action(m, state, ProbeAction(0.0, 0.0, 0.0))
    assert same.index == state.index and moved

    spun, _ = apply_action(m, state, ProbeAction(0.0, 0.0, 1.0))
    assert 0.0 <= spun.yaw_rad < 2 * np.pi, "yaw must stay wrapped into [0, 2pi)"


def test_infeasible_points_are_never_selected():
    m = _manifold()
    state = ProbeState(0, 0.0)
    # Mark everything except the current point unreachable, as the Genesis contact
    # pass would for a region the arm cannot get to.
    m.feasible[:] = False
    m.feasible[state.index] = True
    new, moved = apply_action(m, state, ProbeAction(30.0, 0.0, 0.0))
    assert not moved
    assert new.index == state.index


def test_target_in_probe_frame_is_the_inverse_of_the_pose():
    T = pose_on_surface(np.array([3.0, -2.0, 7.0]), np.array([0.0, 0.0, 1.0]), 0.4)
    world = np.array([11.0, 5.0, -3.0])
    local = target_in_probe_frame(T, world)
    back = T[:3, :3] @ local + T[:3, 3]
    np.testing.assert_allclose(back, world, atol=1e-9)


def test_impedance_map_is_monotone_with_the_right_endpoints():
    hu = np.array([-1000.0, -600.0, -300.0, 0.0, 50.0, 300.0, 900.0])
    z = hu_to_impedance(hu)
    assert np.all(np.diff(z) >= -1e-6), "impedance must be non-decreasing in HU"
    assert z[0] == pytest.approx(Z_AIR)
    assert z[-1] >= Z_BONE                       # 900 HU is past the bone anchor
    # Bone must stand far above soft tissue -- that contrast is what makes the
    # bright interface and the shadow behind it, the signature of a vertebra.
    assert z[-1] / z[3] > 3.0


def test_fat_is_a_dip_not_a_slide_towards_air():
    """The error this table replaced: the air ramp began at -100 HU.

    Subcutaneous fat then sat halfway to air, so every fat/muscle boundary reflected about
    as hard as a bone surface and the vertebra stopped being the brightest thing in the
    frame. Fat and muscle differ by roughly 10 % in impedance, not by a factor of four.
    """
    z_fat, z_muscle, z_bone = hu_to_impedance(np.array([-90.0, 50.0, 900.0]))
    r_fat = abs(z_muscle - z_fat) / (z_muscle + z_fat)
    r_bone = abs(z_bone - z_muscle) / (z_bone + z_muscle)
    assert r_fat < 0.1, f"fat/muscle interface reflects {r_fat:.2f}"
    assert r_bone > 5 * r_fat, (r_bone, r_fat)


def test_render_view_produces_an_image_aligned_with_its_labels(synthetic_patient):
    cfg = ImagingConfig(geometry=ProbeGeometry(radius_mm=30.0, fov_deg=60.0,
                                               depth_mm=60.0, n_lat=48, n_ax=48),
                        randomize=False)
    m = synthetic_patient.surface
    state = sample_state(m, np.random.default_rng(0))
    img, lab = render_view(synthetic_patient, state.pose(m), cfg)

    assert img.shape == (48, 48) == lab.shape
    assert img.dtype == np.float32 and 0.0 <= img.min() and img.max() <= 1.0
    assert img.max() > 0.0, "a probe on the skin must image something"
    # Same pose, same grid -> image and label are pixel-aligned by construction.
    # This is the alignment that costs a registration pipeline in the real world.


def test_appearance_randomisation_changes_look_not_geometry(synthetic_patient):
    cfg = ImagingConfig(geometry=ProbeGeometry(radius_mm=30.0, fov_deg=60.0,
                                               depth_mm=60.0, n_lat=32, n_ax=32),
                        randomize=True)
    m = synthetic_patient.surface
    T = ProbeState(5, 0.0).pose(m)
    rng = np.random.default_rng(0)

    a, lab_a = render_view(synthetic_patient, T, cfg, params=cfg.sample_params(rng))
    b, lab_b = render_view(synthetic_patient, T, cfg, params=cfg.sample_params(rng))

    assert not np.allclose(a, b), "randomisation must actually vary the appearance"
    np.testing.assert_array_equal(lab_a, lab_b)  # geometry is untouched


def test_a_seeded_render_is_reproducible_but_speckle_is_not_frozen(synthetic_patient):
    """`randomize=False` fixes the *appearance parameters*; speckle is a separate draw.

    Speckle has to be redrawn per frame — frozen speckle is a position fingerprint an
    encoder will read instead of the anatomy (see `deepusnav.us.sonogym_mb`). So the
    reproducibility contract is "same rng, same frame", not "same call, same frame".
    """
    cfg = ImagingConfig(geometry=ProbeGeometry(radius_mm=30.0, fov_deg=60.0,
                                               depth_mm=60.0, n_lat=32, n_ax=32),
                        randomize=False)
    T = ProbeState(5, 0.0).pose(synthetic_patient.surface)
    a, _ = render_view(synthetic_patient, T, cfg, rng=np.random.default_rng(3))
    b, _ = render_view(synthetic_patient, T, cfg, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)

    c, _ = render_view(synthetic_patient, T, cfg, rng=np.random.default_rng(4))
    assert not np.array_equal(a, c)
    assert np.corrcoef(a.ravel(), c.ravel())[0, 1] > 0.5  # same anatomy, new texture


def test_a_step_shorter_than_the_sampling_spacing_is_a_no_op():
    """The failure that motivates `check_resolves`, pinned.

    Snapping to the nearest surface point means a step below the point spacing lands
    back where it started. Nothing raises; the transition just silently has o' == o,
    and a world model trained on those learns the identity map.
    """
    ct, _, affine = make_synthetic_ct()
    coarse = surface_manifold(body_mask(ct), affine, n_points=200,
                              rng=np.random.default_rng(0))
    fine = surface_manifold(body_mask(ct), affine, n_points=6000,
                            rng=np.random.default_rng(0))

    step = 2.0
    assert coarse.spacing_mm() > step, "fixture must be coarser than the step"
    assert coarse.noop_rate(step) > fine.noop_rate(step)

    with pytest.raises(ValueError, match="no-ops"):
        coarse.check_resolves(step)


def test_density_follows_surface_area_not_a_fixed_count():
    """A larger body needs more points for the same spacing.

    A fixed point budget silently under-samples big subjects, which is exactly how the
    no-op problem hid: the count looked fine, the spacing did not.
    """
    small, _, aff_s = make_synthetic_ct(shape=(48, 48, 40), spacing_mm=2.0)
    large, _, aff_l = make_synthetic_ct(shape=(96, 96, 80), spacing_mm=2.0)

    ms = surface_manifold(body_mask(small), aff_s, target_spacing_mm=3.0)
    ml = surface_manifold(body_mask(large), aff_l, target_spacing_mm=3.0)

    assert len(ml) > 2 * len(ms), "bigger body must get proportionally more points"
    assert abs(ms.spacing_mm() - ml.spacing_mm()) < 1.0, "spacing must be comparable"


def test_sonogym_acoustic_table_makes_bone_a_near_total_reflector():
    """The number the whole spine task keys on.

    Their table puts bone at z = 9e6 against soft tissue's 1.63e5 — a ratio of 55, so
    the interface reflects ~96% of the amplitude and shadows everything behind it. That
    bright contour with a dark band under it is the signature of a vertebra in real
    B-mode, and it is what a navigation policy has to read.
    """
    from deepusnav.probe.acoustics import (
        BONE_CLASS,
        LABEL_TO_CLASS,
        SOFT_CLASS,
        TISSUE_PARAMS,
        from_labels,
        reflection_coefficient,
    )

    zs = TISSUE_PARAMS[SOFT_CLASS]["z"]
    zb = TISSUE_PARAMS[BONE_CLASS]["z"]
    assert zb / zs > 20
    assert reflection_coefficient(zs, zb) > 0.9

    # Lumbar vertebrae must land in the bone class, or they render as soft tissue.
    for ts_id in (27, 28, 29, 30, 31, 25):  # L5..L1, sacrum
        assert LABEL_TO_CLASS[ts_id] == BONE_CLASS
    assert LABEL_TO_CLASS[120] == SOFT_CLASS, "body_trunc must not render as air"

    labels = np.array([[[0, 120, 28]]], dtype=np.uint8)
    z = from_labels(labels).impedance
    assert z[0, 0, 0] < z[0, 0, 1] < z[0, 0, 2], "air < soft < bone"
    # soft tissue is normalised to 1.0
    np.testing.assert_allclose(z[0, 0, 1], 1.0, atol=1e-5)


def test_the_two_renderers_are_independent(synthetic_patient):
    """Ours reads the CT, theirs reads the tissue table. Agreement must be evidence.

    If both took their acoustics from SonoGym's table, "the conclusion survives a change
    of renderer" would be a statement about two skins on one model.
    """
    geom = ProbeGeometry(radius_mm=30.0, fov_deg=60.0, depth_mm=60.0, n_lat=32, n_ax=32)
    T = ProbeState(5, 0.0).pose(synthetic_patient.surface)

    ours, _ = render_view(synthetic_patient, T,
                          ImagingConfig(renderer="legacy", geometry=geom, randomize=False))
    theirs, _ = render_view(synthetic_patient, T,
                            ImagingConfig(geometry=geom, randomize=False),
                            rng=np.random.default_rng(0))
    for img in (ours, theirs):
        assert img.shape == (32, 32) and 0.0 <= img.min() and img.max() <= 1.0
    assert not np.allclose(ours, theirs)


def test_legacy_shadows_behind_bone_and_does_not_fill_it(synthetic_patient):
    """The defect that killed the old label path: bone rendering as a bright slab.

    A vertebra is a bright interface with a dark band under it. If the interior is as
    bright as the rim, the model has painted a segmentation map, not an echo.
    """
    from deepusnav.us.renderer import RendererParams, bmode

    n_ax, n_lat = 200, 16
    hu = np.full((n_ax, n_lat), 40.0)       # soft tissue
    hu[80:110] = 900.0                       # a slab of bone
    img = bmode(hu, np.arange(n_ax) * 0.5, RendererParams(speckle_sigma=0.0, seed=0))
    prof = img.mean(axis=1)

    rim = prof[80:86].max()
    above = prof[40:75].mean()
    interior = prof[95:108].mean()
    below = prof[130:].mean()
    assert rim > 1.5 * above, (rim, above)          # the interface is bright
    assert interior < 0.6 * rim, (interior, rim)    # the inside of the bone is not
    assert below < 0.35 * above, (below, above)     # and it shadows what is behind it


def test_cuda_rng_forking_resolves_a_device_index():
    """`torch.device("cuda").index` is None, and `fork_rng` dereferences it.

    The GPU render path had never been exercised, so this failed on its first frame with
    an AttributeError from inside torch. CPU returns an empty list and must not import
    torch at all, which is what keeps `import deepusnav` free of it.
    """
    import sys

    from deepusnav.us.sonogym_mb import fork_rng_devices

    assert fork_rng_devices("cpu") == []
    assert fork_rng_devices("cuda:1") == [1]
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            assert fork_rng_devices("cuda") == [torch.cuda.current_device()]
