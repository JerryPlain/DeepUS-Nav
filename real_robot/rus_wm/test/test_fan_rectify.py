"""The sector-to-linear-array resampling has to put tissue where a linear array would."""
import math

import cv2
import numpy as np
import pytest

from rus_wm.fan_rectify import (FanGeometry, FanRectifier, LinearWindow, brightest,
                                fit_fan, mm_per_px_from)


def _sector(apex=(400.0, -300.0), face_px=500.0, depth_px=600.0, half_fov=30.0,
            shape=(700, 800), fill=60):
    """A synthetic scanner display: grey tissue inside the sector, black outside."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    r = np.hypot(xx - apex[0], yy - apex[1])
    ang = np.degrees(np.arctan2(xx - apex[0], yy - apex[1]))
    inside = (r >= face_px) & (r <= face_px + depth_px) & (np.abs(ang) <= half_fov)
    img = np.zeros(shape, np.uint8)
    img[inside] = fill
    return img, inside


def test_fit_recovers_the_fan_from_a_clean_sector() -> None:
    img, _ = _sector(depth_px=400.0)                # far arc inside the frame
    g = fit_fan(img)
    assert g.apex_x == pytest.approx(400.0, abs=3.0)
    assert g.apex_y == pytest.approx(-300.0, abs=6.0)
    assert g.face_radius_px == pytest.approx(500.0, rel=0.01)
    assert g.half_fov_deg == pytest.approx(30.0, abs=1.0)
    assert g.bottom_radius_px == pytest.approx(900.0, rel=0.01)


def test_a_far_arc_below_the_frame_is_reported_as_unknown_not_guessed() -> None:
    img, _ = _sector(depth_px=600.0)                # far arc at y = 800 in a 700-row frame
    assert fit_fan(img).bottom_radius_px is None


def test_fit_ignores_the_frame_edge_when_the_crop_clips_the_fan() -> None:
    """The linear-probe crop on the rig cut the fan on both sides and the bottom. The
    boundary it made is the crop's, not the sector's, and must not enter the fit."""
    img, _ = _sector(shape=(700, 800))
    clipped = img[:, 100:700]                       # sides cut off below the near field
    g = fit_fan(clipped)
    assert g.apex_x == pytest.approx(400.0 - 100.0, abs=4.0)
    assert g.face_radius_px == pytest.approx(500.0, rel=0.02)
    # The half angle is now a lower bound: only the visible part of the edges is measured.
    assert g.half_fov_deg <= 30.0 + 1.0


def test_a_picture_that_is_not_a_sector_is_refused() -> None:
    with pytest.raises(ValueError):
        fit_fan(np.full((300, 300), 60, np.uint8))    # a full rectangle: no edges to see


def test_scale_from_probe_radius_and_from_depth_agree_on_a_consistent_frame() -> None:
    g = FanGeometry(apex_x=0, apex_y=0, face_radius_px=500.0, half_fov_deg=30.0,
                    bottom_radius_px=1100.0)
    # A 60 mm probe drawn at 500 px: 0.12 mm/px; 600 px of depth is then 72 mm.
    assert mm_per_px_from(g, probe_radius_mm=60.0) == pytest.approx(0.12)
    assert mm_per_px_from(g, depth_mm=72.0) == pytest.approx(0.12)
    with pytest.raises(ValueError):
        mm_per_px_from(g)


def test_depth_alone_cannot_pin_the_scale_when_the_far_arc_is_cut_off() -> None:
    g = FanGeometry(apex_x=0, apex_y=0, face_radius_px=500.0, half_fov_deg=30.0)
    with pytest.raises(ValueError, match="far arc"):
        mm_per_px_from(g, depth_mm=100.0)


def test_rectified_window_is_the_atlas_geometry() -> None:
    img, _ = _sector()
    g = fit_fan(img)
    out = FanRectifier(g, mm_per_px=0.12).apply(img)
    assert out.shape == (200, 150)                  # 100 mm deep, 75 mm wide at 0.5 mm
    assert out.dtype == np.uint8


def test_tissue_lands_at_its_millimetre_position() -> None:
    """A bone surface 30 mm under the skin on the centre line, and a bright speck 20 mm to
    the right of it at 50 mm depth, have to come out at rows 60 and 100 and columns 75
    and 115 -- the pixels a 0.5 mm linear array would put them in."""
    apex, face, s = (400.0, -300.0), 500.0, 0.12       # 0.12 mm/px on screen
    img, _ = _sector(apex=apex, face_px=face)
    skin_y = apex[1] + face                              # face arc's centre point
    bone_y = int(round(skin_y + 30.0 / s))
    cv2.line(img, (300, bone_y), (500, bone_y), 255, 3)
    speck = (int(round(apex[0] + 20.0 / s)), int(round(skin_y + 50.0 / s)))
    cv2.circle(img, speck, 4, 255, -1)

    out = FanRectifier(fit_fan(img), mm_per_px=s).apply(img)
    bone_rows = np.flatnonzero(out[:, 75] > 200)
    assert bone_rows.size and abs(bone_rows.mean() - 60) <= 1.5
    speck_rows, speck_cols = np.nonzero(out > 200)
    right = speck_cols > 100
    assert right.any()
    assert abs(speck_rows[right].mean() - 100) <= 1.5
    assert abs(speck_cols[right].mean() - 115) <= 1.5


def test_outside_the_sector_is_black_and_the_coverage_says_how_much() -> None:
    """A narrow fan does not fill a 75 mm window near the skin; what it cannot see is
    black, never invented, and the fraction is reported so a status line can show it."""
    img, _ = _sector(half_fov=12.0, fill=200)
    rect = FanRectifier(fit_fan(img), mm_per_px=0.12)
    out = rect.apply(img)
    assert out[0, 0] == 0 and out[0, -1] == 0        # top corners lie outside a 12 deg fan
    assert out[100, 75] == 200                        # the centre line is tissue
    assert 0.2 < rect.coverage(img.shape) < 1.0


def test_geometry_round_trips_through_node_parameters() -> None:
    g = FanGeometry(apex_x=402.9, apex_y=-589.6, face_radius_px=638.9, half_fov_deg=17.5)
    back = FanGeometry.from_params(g.as_params())
    assert back == g and back.bottom_radius_px is None
    assert LinearWindow().width_mm == 75.0 and LinearWindow().depth_mm == 100.0


def test_describe_records_what_the_frame_went_through() -> None:
    g = FanGeometry(apex_x=0, apex_y=-100, face_radius_px=300.0, half_fov_deg=30.0)
    d = FanRectifier(g, mm_per_px=0.1).describe()
    assert d["window_mm"] == [75.0, 100.0] and d["fan"]["face_radius_px"] == 300.0
    assert math.isclose(d["mm_per_px_on_screen"], 0.1)


def _rig_like(markers: bool):
    """The convex crop as the rig shows it: a wide fan whose face chord is a small part of
    the frame's width, the far arc inside the frame, and the scanner's own marks."""
    img, _ = _sector(apex=(445.0, -150.0), face_px=210.0, depth_px=560.0, half_fov=37.0,
                     shape=(660, 880), fill=70)
    if markers:
        cv2.rectangle(img, (66, 4), (84, 16), 230, -1)      # orientation mark, top-left
        cv2.circle(img, (3, 60), 3, 200, -1)                # a tick on the frame's edge
        cv2.putText(img, "1", (868, 652), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 220, 1)
    return img


def test_the_scanners_marks_do_not_become_the_fans_edge() -> None:
    """20260921_150038: the orientation mark in the corner was read as the left edge for
    the rows it occupied, the fit tilted through the tissue, and the fan came out with a
    990 px face on an 880 px frame."""
    clean, marked = fit_fan(_rig_like(False)), fit_fan(_rig_like(True))
    assert marked.apex_x == pytest.approx(clean.apex_x, abs=2.0)
    assert marked.apex_y == pytest.approx(clean.apex_y, abs=4.0)
    assert marked.face_radius_px == pytest.approx(clean.face_radius_px, rel=0.02)
    assert marked.half_fov_deg == pytest.approx(clean.half_fov_deg, abs=0.5)


def test_a_wide_fan_with_a_short_face_chord_is_fitted() -> None:
    """Most columns of a wide fan have a radial edge, not the face arc, for their top
    boundary; the face radius must be read from the few that have the arc."""
    g = fit_fan(_rig_like(False))
    assert g.apex_x == pytest.approx(445.0, abs=3.0)
    assert g.apex_y == pytest.approx(-150.0, abs=6.0)
    assert g.face_radius_px == pytest.approx(210.0, rel=0.03)
    assert g.half_fov_deg == pytest.approx(37.0, abs=1.0)
    assert g.bottom_radius_px == pytest.approx(770.0, rel=0.02)


# ------------------------------------------------- what spoiled both recorded runs ------
def _rig_sector() -> np.ndarray:
    """The rig's own sector (880 x 660 crop, scanner at 10 cm): the face arc has its centre
    at (439.5, -335) and a radius of 380.9 px, the far arc lies 611 px deeper, and the outer
    beams are steered outwards, so the two sides cross 73 px below the arc's centre."""
    yy, xx = np.mgrid[0:660, 0:880].astype(float)
    r = np.hypot(xx - 439.5, yy + 335.0)
    side = np.degrees(np.arctan2(np.abs(xx - 439.5), yy + 262.1))
    return np.where((r >= 380.9) & (r <= 991.9) & (side <= 34.6), 60, 0).astype(np.uint8)


def test_a_dark_side_does_not_move_the_fan() -> None:
    """Both recorded runs got a fan with a face radius of 302 px instead of 380.  The old fit
    put the centre where the two sides cross: 73 px too low on this scanner, and further off
    when one side of the probe stands off the phantom.  The face arc is bright in every
    picture and has its centre in the right place."""
    img = _rig_sector()
    yy, xx = np.mgrid[0:660, 0:880]
    img[(xx < 330 - 0.35 * yy) & (yy > 25)] = 0          # nothing on the left ...
    img[yy > 420] = 0                                    # ... and nothing deep down
    g = fit_fan(img)
    assert g.apex_x == pytest.approx(439.5, abs=0.5)
    assert g.apex_y == pytest.approx(-335.0, abs=1.0)
    assert g.face_radius_px == pytest.approx(380.9, abs=1.0)


def test_the_brightest_of_many_pictures_shows_the_far_arc_and_both_sides() -> None:
    whole = _rig_sector()
    pieces = [np.where((np.arange(880) // 110 == k)[None, :], whole, 0).astype(np.uint8)
              for k in range(8)]
    g = fit_fan(brightest(pieces))
    assert g.depth_px == pytest.approx(611.0, abs=1.5)
    assert g.half_fov_deg == pytest.approx(31.8, abs=0.4)     # seen from the arc's centre
    with pytest.raises(ValueError):
        brightest([])


def test_the_marks_and_a_hole_in_the_face_do_not_move_the_arc() -> None:
    img = _rig_sector()
    img[:140, 380:440] = 0                                # no contact in the middle of the face
    cv2.rectangle(img, (775, 2), (792, 16), 230, -1)      # the scanner's orientation mark
    g = fit_fan(img)
    assert g.apex_y == pytest.approx(-335.0, abs=2.0)
    assert g.face_radius_px == pytest.approx(380.9, abs=2.0)


def test_lengths_that_contradict_each_other_give_no_scale() -> None:
    g = FanGeometry(apex_x=439.5, apex_y=-335.0, face_radius_px=380.9, half_fov_deg=31.8,
                    bottom_radius_px=991.9)
    assert mm_per_px_from(g, depth_mm=100, probe_radius_mm=60) == pytest.approx(0.1637, abs=1e-4)
    assert mm_per_px_from(g, px_per_cm=60.9, depth_mm=100, probe_radius_mm=60) == pytest.approx(10 / 60.9)
    dark = FanGeometry(apex_x=439.5, apex_y=-335.0, face_radius_px=380.9, half_fov_deg=31.8,
                       bottom_radius_px=900.0)             # the deepest 15 mm gave no echo
    with pytest.raises(ValueError, match="still dark"):
        mm_per_px_from(dark, depth_mm=100, probe_radius_mm=60)
    with pytest.raises(ValueError, match="still dark"):
        mm_per_px_from(g, px_per_cm=50.0, probe_radius_mm=60)
    with pytest.raises(ValueError, match="positive"):
        mm_per_px_from(g, depth_mm=0)
