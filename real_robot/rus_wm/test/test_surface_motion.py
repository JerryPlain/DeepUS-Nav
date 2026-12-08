"""The surface motion model, including that its scaling matches DeepUSNav's own."""

import math
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from rus_wm.surface_motion import (
    ACTION_SCALE,
    MAX_ACTION,
    VOXEL_MM,
    SurfaceMotionModel,
    basis_from_axes,
)


DEEPUSNAV_SRC = Path(os.environ.get("DEEPUSNAV_ROOT", "~/deepusnav")).expanduser() / "src"


def _surface_cmd():
    """``deepusnav.probe.surface_cmd``, or skip: the contract cannot be checked without it."""
    if not (DEEPUSNAV_SRC / "deepusnav" / "probe" / "surface_cmd.py").is_file():
        pytest.skip(f"DeepUSNav source not available under {DEEPUSNAV_SRC}")
    if str(DEEPUSNAV_SRC) not in sys.path:
        sys.path.insert(0, str(DEEPUSNAV_SRC))
    from deepusnav.probe import surface_cmd

    return surface_cmd


# ---------------------------------------------------------------- the shared contract ----
def test_constants_match_sonogym() -> None:
    surface_cmd = _surface_cmd()
    assert np.allclose(ACTION_SCALE, surface_cmd.SONOGYM_ACTION_SCALE)
    assert np.allclose(MAX_ACTION, surface_cmd.SONOGYM_MAX_ACTION)


def test_command_delta_matches_surface_delta_from_policy() -> None:
    """The scaling and clamping must be bit-for-bit what the trained policy's env applied."""
    surface_cmd = _surface_cmd()
    model = SurfaceMotionModel()
    rng = np.random.default_rng(0)
    # Inside the box, on its faces, and far outside so the clamp is exercised.
    raw = np.concatenate([
        rng.uniform(-1.0, 1.0, (64, 3)),
        np.array([[0, 0, 0], [1, 1, 1], [-1, -1, -1], [5, -5, 5], [0.5, -0.25, 1.0]], float),
    ])
    ours = model.command_delta(raw)
    theirs = np.stack([surface_cmd.SurfaceDelta.from_policy(r).as_array() for r in raw])
    assert np.array_equal(ours, theirs)


def test_the_clamp_never_binds_for_a_policy_inside_its_own_box() -> None:
    """``action_scale`` 2 against ``max_action`` 4: a raw 1.0 is two index steps, not four.

    So the 6 mm the clamp allows is unreachable from ``[-1, 1]``, and the step a planner
    actually commands on SonoGym's 1.5 mm grid is 3 mm.  Both numbers are reported because
    a guard is sized by the clamp and an experiment is described by the other.
    """
    model = SurfaceMotionModel.isotropic(VOXEL_MM)
    step, _ = model.displacements([[1.0, 0.0, 0.0]])
    assert float(np.linalg.norm(step)) == pytest.approx(2.0 * VOXEL_MM)  # 3.0 mm
    assert model.policy_step_mm() == pytest.approx(math.hypot(3.0, 3.0))
    assert model.max_step_mm() == pytest.approx(math.hypot(6.0, 6.0))
    assert model.policy_step_mm() < model.max_step_mm()


# ------------------------------------------------------------------------ the geometry ----
def test_displacement_uses_the_basis_columns() -> None:
    basis = np.diag([1.5, 2.0, 3.0])
    model = SurfaceMotionModel(basis_mm=basis)
    step, dalpha = model.displacements([[0.5, -0.5, 1.0]])
    # 0.5 * 2 = 1 index laterally, -1 index cranio-caudally, rotation 0.1 rad clamped from 0.1
    assert step[0] == pytest.approx([1.0 * 1.5, 0.0, -1.0 * 3.0])
    assert dalpha[0] == pytest.approx(0.1)


def test_rotation_is_not_folded_into_the_displacement() -> None:
    model = SurfaceMotionModel.isotropic()
    step, dalpha = model.displacements([[0.0, 0.0, 1.0]])
    assert np.allclose(step, 0.0)
    assert dalpha[0] == pytest.approx(ACTION_SCALE[2])   # 0.1 rad; the 0.2 clamp is inert
    assert ACTION_SCALE[2] < MAX_ACTION[2]


def test_a_rotated_grid_turns_the_displacement_but_keeps_its_length() -> None:
    upright = SurfaceMotionModel.isotropic(VOXEL_MM)
    turned = SurfaceMotionModel.isotropic(VOXEL_MM, rz=math.pi / 2)
    raw = [[1.0, 0.0, 0.0]]
    a, _ = upright.displacements(raw)
    b, _ = turned.displacements(raw)
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b))
    assert a[0] == pytest.approx([3.0, 0.0, 0.0])
    assert b[0] == pytest.approx([0.0, 3.0, 0.0], abs=1e-9)


def test_depth_term_is_off_by_default_and_leaves_the_plane_when_set() -> None:
    flat = SurfaceMotionModel.isotropic()
    assert flat.displacements([[1.0, 0.0, 0.0]])[0][0][1] == pytest.approx(0.0)
    curved = SurfaceMotionModel.isotropic(depth_per_step_mm=0.25)
    assert curved.displacements([[1.0, 0.0, 0.0]])[0][0][1] > 0.0


def test_max_step_mm_bounds_every_reachable_step() -> None:
    model = SurfaceMotionModel.isotropic(VOXEL_MM, rz=0.3)
    rng = np.random.default_rng(1)
    raw = rng.uniform(-3.0, 3.0, (256, 3))
    assert model.step_mm(raw).max() <= model.max_step_mm() + 1e-9


# --------------------------------------------------------------------- the calibration ----
def test_basis_from_axes_builds_a_right_handed_frame() -> None:
    basis = basis_from_axes((1.5, 0.0, 0.0), (0.0, 0.0, 1.5))
    model = SurfaceMotionModel(basis_mm=basis)
    step, _ = model.displacements([[1.0, 0.0, 0.0]])
    assert step[0] == pytest.approx([3.0, 0.0, 0.0])
    assert np.linalg.det(basis) != pytest.approx(0.0)


def test_basis_from_axes_rejects_parallel_axes() -> None:
    with pytest.raises(ValueError, match="parallel"):
        basis_from_axes((1.5, 0.0, 0.0), (3.0, 0.0, 0.0))


@pytest.mark.parametrize("bad", [
    {"basis_mm": np.zeros((3, 3))},
    {"basis_mm": np.eye(2)},
    {"basis_mm": np.full((3, 3), np.nan)},
    {"action_scale": (2.0, 2.0, 0.0)},
    {"max_action": (4.0, -4.0, 0.2)},
])
def test_invalid_configuration_is_refused(bad: dict) -> None:
    with pytest.raises(ValueError):
        SurfaceMotionModel(**bad)


def test_non_finite_actions_are_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        SurfaceMotionModel.isotropic().displacements([[np.nan, 0.0, 0.0]])


def test_describe_records_the_approximation_and_the_limit() -> None:
    import json

    described = SurfaceMotionModel.isotropic(VOXEL_MM).describe()
    assert described["max_step_mm"] == pytest.approx(math.hypot(6.0, 6.0))
    assert described["policy_step_mm"] == pytest.approx(math.hypot(3.0, 3.0))
    assert described["mm_per_index"] == pytest.approx([VOXEL_MM] * 3)
    assert "curvature" in described["approximation"]
    json.dumps(described)  # a bag records it, so it has to serialise
