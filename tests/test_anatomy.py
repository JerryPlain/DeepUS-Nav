"""Anatomy layer: body mask, surface normals, canonical frame, atlas occupancy."""
from __future__ import annotations

import numpy as np
import pytest

from deepusnav.anatomy.frame import CanonicalFrame, occupancy_grid
from deepusnav.anatomy.organs import ABDOMEN, SPINE, get_organ_set
from deepusnav.anatomy.patient import PatientAsset, centroid_mm
from deepusnav.anatomy.surface import body_mask, fov_truncation, surface_manifold
from deepusnav.models.atlas_probe import load_cached_latents
from tests.conftest import make_synthetic_ct


def test_sampled_latent_cache_keeps_its_transition_frame_indices(tmp_path):
    z = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.save(tmp_path / "s0001.npy", z)
    np.save(tmp_path / "s0001.index.npy", np.array([2, 7], dtype=np.int32))

    loaded, index = load_cached_latents(tmp_path, "s0001", n_frames=10)
    np.testing.assert_array_equal(loaded, z)
    np.testing.assert_array_equal(index, [2, 7])

    np.save(tmp_path / "s0001.index.npy", np.array([2], dtype=np.int32))
    with pytest.raises(ValueError, match="latent rows"):
        load_cached_latents(tmp_path, "s0001", n_frames=10)


def test_organ_set_resolves_to_totalsegmentator_ids():
    """An OrganSet is a task definition, not a relabelling scheme.

    Volumes keep raw TotalSegmentator ids, so `label_id` must return those. A compact
    renumbering was lossy (anything outside the set became background) and put two id
    systems in play at once.
    """
    for oset in (ABDOMEN, SPINE):
        ids = [oset.label_id(s) for s in oset.all_structures]
        assert len(set(ids)) == len(ids), "ids must be unique"
        assert 0 not in ids, "0 is reserved for background"
        assert max(ids) <= 120, "TotalSegmentator ids fit in uint8"
    assert SPINE.label_id("vertebrae_L4") == 28
    assert ids != list(range(1, len(ids) + 1)), "must NOT be a dense renumbering"


def test_organ_set_rejects_a_structure_it_does_not_contain():
    with pytest.raises(KeyError):
        SPINE.label_id("liver")


def test_spine_context_carries_the_disambiguating_landmarks():
    # Vertebrae are self-similar; the sacrum is what tells L5 from L2. If it ever
    # leaves the label set, the task silently loses the evidence look-ahead needs.
    assert "sacrum" in SPINE.context
    assert get_organ_set("spine") is SPINE


def test_body_mask_excludes_air_and_fills_interior():
    ct, _, _ = make_synthetic_ct()
    mask = body_mask(ct)
    assert mask.any()
    assert not mask[0, 0, 0], "corner is air and must be outside the body"
    # The mask is filled: no holes survive inside.
    from scipy import ndimage
    assert np.array_equal(mask, ndimage.binary_fill_holes(mask))


def test_fov_truncation_flags_a_clipped_body():
    ct, _, _ = make_synthetic_ct()
    assert fov_truncation(body_mask(ct)) < 0.02

    clipped = ct[:32]  # slice the ellipsoid in half -> body now touches a face
    assert fov_truncation(body_mask(clipped)) > 0.02


def test_surface_normals_point_out_of_the_body():
    ct, _, affine = make_synthetic_ct()
    mask = body_mask(ct)
    m = surface_manifold(mask, affine, n_points=400, rng=np.random.default_rng(0))

    assert len(m) > 0
    np.testing.assert_allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-6)

    # For a convex body centred at the origin, "outward" means "away from the centre".
    centre = centroid_mm(mask, affine)
    radial = m.points - centre
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    agree = np.einsum("ij,ij->i", radial, m.normals)
    assert np.mean(agree > 0) > 0.95, f"only {np.mean(agree > 0):.1%} normals point out"


def test_stepping_out_along_the_normal_leaves_the_body():
    ct, _, affine = make_synthetic_ct()
    mask = body_mask(ct)
    m = surface_manifold(mask, affine, n_points=200, rng=np.random.default_rng(2))

    inv = np.linalg.inv(affine)
    outside = m.points + m.normals * 12.0
    h = np.concatenate([outside, np.ones((len(outside), 1))], axis=1)
    vox = np.rint((h @ inv.T)[:, :3]).astype(int)
    ok, total = 0, 0
    for v in vox:
        if np.all(v >= 0) and np.all(v < mask.shape):
            total += 1
            ok += not mask[tuple(v)]
    assert total > 0 and ok / total > 0.9


def test_canonical_frame_normalises_the_body_into_the_unit_cube():
    ct, _, affine = make_synthetic_ct()
    mask = body_mask(ct)
    frame = CanonicalFrame.from_body_mask(mask, affine)

    idx = np.array(np.nonzero(mask)).T
    pts = (affine[:3, :3] @ idx.T).T + affine[:3, 3]
    u = frame.to_canonical(pts)
    # The fit uses robust percentiles, so a small tail deliberately falls outside
    # [0, 1] -- that is what stops one stray voxel from rescaling the patient.
    inside = np.all((u >= 0.0) & (u <= 1.0), axis=1)
    assert inside.mean() > 0.95
    assert u.min() > -0.15 and u.max() < 1.15
    np.testing.assert_allclose(frame.from_canonical(u), pts, atol=1e-6)


def test_two_patients_of_different_size_land_in_the_same_canonical_box():
    # This is the whole point of the frame: positions must be comparable across
    # subjects, otherwise "the organ is at u" means something different per patient.
    boxes = []
    for shape, spacing in [((64, 64, 48), 2.0), ((96, 80, 64), 1.5)]:
        ct, _, affine = make_synthetic_ct(shape=shape, spacing_mm=spacing)
        mask = body_mask(ct)
        frame = CanonicalFrame.from_body_mask(mask, affine)
        idx = np.array(np.nonzero(mask)).T
        pts = (affine[:3, :3] @ idx.T).T + affine[:3, 3]
        u = frame.to_canonical(pts)
        boxes.append((u.min(axis=0), u.max(axis=0)))
    np.testing.assert_allclose(boxes[0][0], boxes[1][0], atol=0.05)
    np.testing.assert_allclose(boxes[0][1], boxes[1][1], atol=0.05)


def test_occupancy_grid_is_the_atlas_and_sits_where_the_organ_is():
    ct, labels, affine = make_synthetic_ct()
    frame = CanonicalFrame.from_body_mask(body_mask(ct), affine)
    grid = occupancy_grid(labels, affine, frame, label_ids=[1], grid=(16, 16, 16))

    assert grid.shape == (1, 16, 16, 16)
    assert grid.min() >= 0.0 and grid.max() <= 1.0
    assert grid.sum() > 0, "the organ vanished from the atlas grid"

    # The occupancy mass must sit where the organ is once mapped into canonical
    # coordinates -- if these disagree, the atlas is not coordinate-bearing.
    # Use the weighted centroid, not argmax: a solid organ fills many cells to 1.0,
    # so argmax picks arbitrarily from a plateau.
    axes = [(np.arange(16) + 0.5) / 16.0] * 3
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    w = grid[0]
    grid_u = np.array([(gx * w).sum(), (gy * w).sum(), (gz * w).sum()]) / w.sum()
    centroid_u = frame.to_canonical(centroid_mm(labels == 1, affine))
    assert np.linalg.norm(grid_u - centroid_u) < 0.05


def test_patient_asset_round_trips_through_disk(synthetic_patient):
    reloaded = PatientAsset.load(synthetic_patient.root)
    assert reloaded.pid == synthetic_patient.pid
    assert sorted(reloaded.targets) == sorted(synthetic_patient.targets)
    np.testing.assert_allclose(reloaded.affine, synthetic_patient.affine)
    name = next(iter(synthetic_patient.targets))
    np.testing.assert_allclose(reloaded.target(name).centroid_mm,
                               synthetic_patient.target(name).centroid_mm)
    np.testing.assert_allclose(reloaded.frame.A, synthetic_patient.frame.A)
    assert reloaded.ct.shape == synthetic_patient.ct.shape
    assert len(reloaded.surface) == len(synthetic_patient.surface)
