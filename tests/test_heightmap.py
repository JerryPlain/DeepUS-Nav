"""The skin height map and SonoGym's (x, z, alpha) command space."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.anatomy.heightmap import NO_BODY, SurfaceHeightmap
from deepusnav.probe.surface_cmd import (
    SONOGYM_ACTION_SCALE,
    SONOGYM_MAX_ACTION,
    SONOGYM_RANGE,
    SurfaceCommand,
    SurfaceDelta,
    apply,
    sample_command,
    step_size_mm,
)
from tests.conftest import make_synthetic_ct


def _heightmap(shape=(40, 30), spacing=1.5, tilt=0.0):
    """A wedge of body: the skin sits at j = 5 + tilt*i, everything below is body."""
    ni = shape[0]
    lowest = np.zeros(shape, dtype=np.int32)
    axial = np.zeros((*shape, 3))
    for i in range(ni):
        lowest[i, :] = int(5 + tilt * i)
        axial[i, :] = [0.0, 1.0, 0.0]  # +j, i.e. into the body
    affine = np.eye(4)
    affine[:3, :3] = np.eye(3) * spacing
    return SurfaceHeightmap(lowest_j=lowest, axial=axial, affine=affine)


def test_pose_is_rigid_and_aims_along_the_stored_normal():
    hm = _heightmap()
    T = hm.pose(12.0, 9.0, alpha=0.6)

    R = T[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) > 0, "must be right-handed, not a reflection"
    # +z of the probe is the surface normal, pointing into the body.
    np.testing.assert_allclose(R[:, 2], [0.0, 1.0, 0.0], atol=1e-9)


def test_pose_sits_on_the_skin():
    hm = _heightmap(spacing=1.5)
    T = hm.pose(12.0, 9.0, 0.0)
    # position = (x, lowest_j, z) taken to world mm
    np.testing.assert_allclose(T[:3, 3], np.array([12.0, 5.0, 9.0]) * 1.5, atol=1e-6)


def test_standoff_lifts_against_the_axial():
    hm = _heightmap()
    on = hm.pose(12.0, 9.0, 0.0)
    off = hm.pose(12.0, 9.0, 0.0, standoff_mm=10.0)
    np.testing.assert_allclose(off[:3, 3] - on[:3, 3], [0.0, -10.0, 0.0], atol=1e-9)


def test_alpha_spins_about_the_normal_and_leaves_the_axial_alone():
    hm = _heightmap()
    a, b = hm.pose(12.0, 9.0, 0.0), hm.pose(12.0, 9.0, 0.8)
    np.testing.assert_allclose(a[:3, 2], b[:3, 2], atol=1e-9)
    assert not np.allclose(a[:3, 0], b[:3, 0])
    assert abs(np.arccos(np.clip(a[:3, 0] @ b[:3, 0], -1, 1)) - 0.8) < 1e-6


def test_position_is_continuous_in_the_command():
    """The whole reason for switching off a point cloud.

    A sub-voxel step must produce a sub-voxel move. On a snapped point cloud it would
    land back on the point it started from and the transition would silently be a no-op.
    """
    hm = _heightmap(spacing=1.5)
    base = hm.pose(12.0, 9.0, 0.0)[:3, 3]
    for step in (0.05, 0.2, 1.0):
        moved = hm.pose(12.0 + step, 9.0, 0.0)[:3, 3]
        np.testing.assert_allclose(np.linalg.norm(moved - base), step * 1.5, atol=1e-6)


def test_interpolation_beats_truncation_on_a_sloped_surface():
    """SonoGym truncates the lookup, which staircases the height between voxels."""
    hm = _heightmap(tilt=0.5)  # skin rises half a voxel per step in i
    xs = np.linspace(10.0, 14.0, 21)
    interp = np.array([hm.pose(x, 9.0, 0.0)[1, 3] for x in xs])
    nearest = np.array([hm.pose(x, 9.0, 0.0, nearest=True)[1, 3] for x in xs])

    assert np.abs(np.diff(interp)).max() < np.abs(np.diff(nearest)).max()
    assert np.abs(np.diff(nearest)).max() > 0, "the fixture must actually be sloped"


def test_invalid_columns_are_reported():
    hm = _heightmap()
    hm.lowest_j[0, :] = NO_BODY
    assert not hm.is_valid(0, 5)
    assert hm.is_valid(10, 5)
    assert not hm.is_valid(-1, 5) and not hm.is_valid(1000, 5)
    assert hm.valid_fraction < 1.0


def test_built_from_a_label_map_matches_the_body():
    ct, _, affine = make_synthetic_ct()
    labels = np.where(ct > -500, 120, 0).astype(np.int16)  # 120 = body_trunc
    hm = SurfaceHeightmap.from_label_map(labels, affine)

    assert hm.shape == (ct.shape[0], ct.shape[2])
    assert 0.2 < hm.valid_fraction <= 1.0

    ii, kk = np.nonzero(hm.valid_mask())
    jj = hm.lowest_j[ii, kk]
    at = ct[ii, jj, kk]
    above = ct[ii, np.maximum(jj - 4, 0), kk]
    assert np.mean(at > -500) > 0.95, "the stored j must be inside the body"
    assert np.mean(above > -500) < 0.3, "4 voxels before it must be mostly air"


def test_columns_clipped_by_the_scan_fov_are_not_probe_positions():
    """Body touching j = 0 is a cut plane, not skin -- and the normal there points out."""
    ct, _, affine = make_synthetic_ct()
    labels = np.where(ct > -500, 120, 0).astype(np.int16)
    hm = SurfaceHeightmap.from_label_map(labels, affine)
    assert hm.valid_fraction > 0.2

    clipped = labels.copy()
    clipped[:, :6, :] = 120  # simulate a FOV that cropped the anterior surface off
    hm2 = SurfaceHeightmap.from_label_map(clipped, affine)
    assert hm2.valid_fraction == 0.0, "no column has an observable surface any more"
    assert np.all(hm2.lowest_j == NO_BODY)


def test_a_floating_membrane_does_not_become_the_skin():
    """`argmax` takes the first body voxel, so a gown or a skin fold becomes "skin".

    On s0006 that was an 8x47 patch one voxel thick sitting over L2 and L3, and the height
    map described it instead of the body. The column is dropped rather than repaired by
    searching deeper: a rule that hunts for the next solid surface cannot tell a blanket
    from an arm, and on an arm it would place the probe 40 mm inside the patient.
    """
    ct, _, affine = make_synthetic_ct()
    labels = np.where(ct > -500, 120, 0).astype(np.int16)
    hm = SurfaceHeightmap.from_label_map(labels, affine)

    ii, kk = np.nonzero(hm.valid_mask())
    i0, k0 = ii[len(ii) // 2], kk[len(kk) // 2]
    j0 = hm.lowest_j[i0, k0]
    assert j0 > 3, "need air above the surface to put a membrane in"

    with_fold = labels.copy()
    with_fold[i0, j0 - 3, k0] = 120  # one detached voxel, three above the real skin
    hm2 = SurfaceHeightmap.from_label_map(with_fold, affine)
    assert hm2.lowest_j[i0, k0] != j0 - 3, "the membrane must not be reported as skin"
    assert hm2.lowest_j[i0, k0] == NO_BODY
    # and it must not have disturbed the neighbours
    assert np.array_equal(np.delete(hm2.lowest_j, i0, axis=0),
                          np.delete(hm.lowest_j, i0, axis=0))


def test_a_column_without_an_orientation_is_not_a_probe_position():
    """A flat patch of mask has a vanishing gradient, so the probe frame is 0/0.

    Left alone that is a NaN pose, a NaN frame, and a dataset of plausible-looking numbers.
    The column is dropped when the map is built, and asking for a frame there anyway is an
    error rather than a NaN.
    """
    ct, _, affine = make_synthetic_ct()
    labels = np.where(ct > -500, 120, 0).astype(np.int16)
    hm = SurfaceHeightmap.from_label_map(labels, affine)

    ii, kk = np.nonzero(hm.valid_mask())
    assert not np.any(np.all(hm.axial[ii, kk] == 0.0, axis=-1)), \
        "a valid column must carry a usable normal"

    hm.axial[ii[0], kk[0]] = 0.0
    with pytest.raises(ValueError, match="degenerate"):
        hm.pose(float(ii[0]), float(kk[0]), 0.0)


def test_a_target_with_no_skin_above_it_is_not_a_navigation_goal():
    """The gate that keeps unreachable targets out of the population."""
    from deepusnav.anatomy.totalseg import _reachable_fraction

    ct, _, affine = make_synthetic_ct()
    labels = np.where(ct > -500, 120, 0).astype(np.int16)
    hm = SurfaceHeightmap.from_label_map(labels, affine)

    ii, kk = np.nonzero(hm.valid_mask())
    mid = np.array([ii[len(ii) // 2], ct.shape[1] // 2, kk[len(kk) // 2]], float)
    inside = affine[:3, :3] @ mid + affine[:3, 3]
    assert _reachable_fraction(hm, affine, inside, 6.0) > 0.9

    off = affine[:3, :3] @ np.array([-40.0, mid[1], -40.0]) + affine[:3, 3]
    assert _reachable_fraction(hm, affine, off, 6.0) == 0.0


# ------------------------------------------------------------- command ----

def test_sonogym_action_limit_is_six_millimetres_not_four():
    """`max_action` is in voxel-index units, so 4 units at 1.5 mm/voxel is 6 mm."""
    hm = _heightmap(spacing=1.5)
    np.testing.assert_allclose(step_size_mm(hm), [6.0, 6.0])
    assert SONOGYM_MAX_ACTION[0] == 4.0 and SONOGYM_ACTION_SCALE[0] == 2.0


def test_policy_output_is_scaled_then_clamped_like_their_env():
    d = SurfaceDelta.from_policy([10.0, -10.0, 10.0])  # way past the limit, both signs
    np.testing.assert_allclose(d.as_array(), SONOGYM_MAX_ACTION * [1, -1, 1])
    d = SurfaceDelta.from_policy([1.0, 0.0, 0.5])
    np.testing.assert_allclose(d.as_array(), [2.0, 0.0, 0.05])


def test_apply_clamps_to_the_reachable_rectangle():
    lo, hi = SONOGYM_RANGE
    at_edge = SurfaceCommand(hi[0], hi[1], hi[2])
    out = apply(at_edge, SurfaceDelta(4.0, 4.0, 0.2))
    np.testing.assert_allclose(out.as_array(), hi)

    inside = apply(SurfaceCommand(140.0, 140.0, 2.0), SurfaceDelta(4.0, -4.0, 0.1))
    np.testing.assert_allclose(inside.as_array(), [144.0, 136.0, 2.1])
    assert np.all(inside.as_array() >= lo) and np.all(inside.as_array() <= hi)


def test_an_action_into_the_wall_slides_rather_than_failing():
    """Clamping keeps the action space a box with no invalid region to reason about."""
    out = apply(SurfaceCommand(SONOGYM_RANGE[1][0], 140.0, 2.0),
                SurfaceDelta(4.0, 4.0, 0.0))
    assert out.x == SONOGYM_RANGE[1][0], "blocked axis pinned"
    assert out.z == 144.0, "free axis still moved"


def test_sample_command_stays_inside_the_body():
    hm = _heightmap(shape=(220, 220))
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = sample_command(hm, rng)
        assert hm.is_valid(c.x, c.z)


def test_sample_command_fails_loudly_when_the_range_misses_the_grid():
    hm = _heightmap(shape=(40, 30))  # SonoGym's range starts at index 100 -> off-grid
    with pytest.raises(RuntimeError, match="voxel index units"):
        sample_command(hm, np.random.default_rng(0))
