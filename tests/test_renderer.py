import numpy as np

from deepusnav.us.renderer import RendererParams, render
from deepusnav.us.reslice import ProbeGeometry

# The renderer takes Hounsfield units now, not an abstract "intensity": it derives
# impedance, attenuation and backscatter from the CT itself.
SOFT_HU, BONE_HU, AIR_HU_ = 40.0, 900.0, -1000.0


def test_render_output_range_and_shape():
    geom = ProbeGeometry(n_lat=32, n_ax=64)
    rng = np.random.default_rng(0)
    hu = rng.uniform(-200, 600, (geom.n_ax, geom.n_lat))
    img = render(hu, geom, RendererParams(seed=0))
    assert img.shape == (geom.n_ax, geom.n_lat)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_interfaces_produce_echoes():
    geom = ProbeGeometry(n_lat=16, n_ax=64)
    hu = np.full((geom.n_ax, geom.n_lat), SOFT_HU)
    hu[32:, :] = BONE_HU               # one soft-tissue/bone interface at mid-depth
    img = render(hu, geom, RendererParams(speckle_sigma=0.0, seed=0))
    assert 30 <= int(np.argmax(img.mean(axis=1))) <= 36


def test_brightness_does_not_depend_on_what_else_is_in_the_fan():
    """A scanner's gain is fixed. Ours must be too, or the same anatomy renders twice.

    The percentile anchor this replaced made soft tissue jump to the top of the range
    whenever the frame happened to contain little bone.
    """
    geom = ProbeGeometry(n_lat=16, n_ax=64)
    plain = np.full((geom.n_ax, geom.n_lat), SOFT_HU)
    with_bone = plain.copy()
    with_bone[40:, :] = BONE_HU

    p = RendererParams(speckle_sigma=0.0, seed=0)
    a = render(plain, geom, p)
    b = render(with_bone, geom, p)
    # The shallow tissue is identical in both, so it must render identically.
    np.testing.assert_allclose(a[:30], b[:30], atol=1e-6)


def test_render_deterministic_with_seed():
    geom = ProbeGeometry(n_lat=16, n_ax=32)
    hu = np.random.default_rng(1).uniform(-200, 600, (geom.n_ax, geom.n_lat))
    a = render(hu, geom, RendererParams(seed=42))
    b = render(hu, geom, RendererParams(seed=42))
    assert np.allclose(a, b)
