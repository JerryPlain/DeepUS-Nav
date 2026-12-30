"""Resample a convex-probe sector into the linear-array window the atlas was built on.

The population atlas was fitted on 90,800 frames rendered with SonoGym's linear array:
a Cartesian rectangle 150 px wide by 200 px deep at 0.5 mm per pixel, 75 mm by 100 mm,
the transducer face along row 0.  The probe on the rig is a curved array and the scanner
shows its image as a sector: an arc for the face, radial edges, black outside.  A metric
head that has only ever seen rectangles reads a sector as noise, which is what the first
tracking measurement on this rig found -- 5 % beyond the noise floor.

What makes a repair possible without retraining is that the scanner's display is already
scan-converted: every pixel is a Cartesian ``(x, z)`` millimetre position in the tissue,
the sector is only the region that is *valid*.  A linear array samples the same tissue on
a rectangle.  So inside the sector, a rectangle 75 mm wide and 100 mm deep whose top edge
touches the face arc at its centre is what a linear array standing on that skin point
would have imaged, up to the things this cannot fix: speckle statistics, the resolution
that a curved array loses with depth, and the reflectivity of surfaces that the fan's
outer beams strike obliquely.  Inside the central part of the fan those beams are close
to vertical and a bone surface reflects the way it does under a linear array.

Everything here is geometry in pixels of *whatever frame the node receives*: the fan is
fitted on that frame (:func:`fit_fan`), a scale in millimetres per pixel is pinned from
lengths the operator knows (:func:`mm_per_px_from`), and the window is resampled with one
``cv2.remap`` per frame (:class:`FanRectifier`).  Change the crop or the scanner's depth
and the fit has to be redone; the numbers are not portable across either.

One picture hardly ever shows the whole sector: where the tissue gives no echo it is as
black as the screen around it.  The transducer's face is the exception, its arc is bright
in every picture.  So the fan's centre and the face radius come from that arc alone.  The
first version put the centre where the two sides cross.  This scanner steers its outer
beams outwards, so they cross below the centre, and a dark side moves the point further:
both recorded runs got a window that was too small and too deep (docs/deployment.md,
section 6).  The far arc and the sides still have to light up once, so give the fit the
brightest value that every pixel shows over some seconds (:func:`brightest`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class FanGeometry:
    """Where the sector sits in the frame, in pixels of that frame.

    ``apex`` is the centre of the face arc; it usually lies above the frame.
    ``face_radius_px`` is the radius of the face arc (the skin line), ``bottom_radius_px``
    that of the far arc where the scanner stops drawing, measured on the axis -- ``None``
    when the frame cuts the fan off before it is visible.  ``half_fov_deg`` is the widest
    angle, seen from the apex, at which the frame shows tissue.  A scanner may steer its
    outer beams outwards, and then the sides meet below the apex (73 px below it on the
    rig): the angle grows with depth, and the widest one loses no tissue.  A crop that
    clips the sides gives a lower bound, and a rectifier fed a lower bound masks tissue it
    could have used but never invents any.
    """

    apex_x: float
    apex_y: float
    face_radius_px: float
    half_fov_deg: float
    bottom_radius_px: float | None = None

    def __post_init__(self) -> None:
        for name in ("apex_x", "apex_y", "face_radius_px", "half_fov_deg"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v)):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
        if self.face_radius_px <= 0:
            raise ValueError("face_radius_px must be positive")
        if not (0 < self.half_fov_deg < 90):
            raise ValueError("half_fov_deg must be in (0, 90)")
        if self.bottom_radius_px is not None and self.bottom_radius_px <= self.face_radius_px:
            raise ValueError("bottom_radius_px must be beyond face_radius_px")

    @property
    def depth_px(self) -> float | None:
        """Face to far arc, in pixels; None when the far arc is not in the frame."""
        return None if self.bottom_radius_px is None else self.bottom_radius_px - self.face_radius_px

    def as_params(self) -> dict:
        """The node's parameter values for this geometry (0 = unknown far arc)."""
        return {
            "fan_apex_px": [float(self.apex_x), float(self.apex_y)],
            "fan_face_radius_px": float(self.face_radius_px),
            "fan_half_fov_deg": float(self.half_fov_deg),
            "fan_bottom_radius_px": float(self.bottom_radius_px or 0.0),
        }

    @classmethod
    def from_params(cls, params: dict) -> "FanGeometry":
        apex = [float(v) for v in params["fan_apex_px"]]
        if len(apex) != 2:
            raise ValueError("fan_apex_px must be [x, y]")
        bottom = float(params.get("fan_bottom_radius_px", 0.0) or 0.0)
        return cls(apex_x=apex[0], apex_y=apex[1],
                   face_radius_px=float(params["fan_face_radius_px"]),
                   half_fov_deg=float(params["fan_half_fov_deg"]),
                   bottom_radius_px=bottom if bottom > 0 else None)


def sector_mask(gray: np.ndarray, threshold: int = 6) -> np.ndarray:
    """Where the scanner drew tissue: brighter than the black outside the sector.

    Closed with a small kernel so speckle-dark pixels inside the fan do not punch holes in
    the boundary the fit reads.
    """
    if gray.ndim != 2:
        raise ValueError(f"expected a grayscale frame, got shape {gray.shape}")
    mask = (gray > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # The scanner draws more than tissue: an orientation mark, depth ticks, a caliper. On
    # the rig's frame the mark sits in the top-left corner and became "the left edge" of
    # the fan for the rows it occupies, which tilted the edge fit through the tissue. The
    # fan is one blob and by far the largest; everything else is dropped.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def brightest(frames) -> np.ndarray:
    """The brightest value that every pixel shows in ``frames``."""
    out = None
    for frame in frames:
        out = frame.copy() if out is None else np.maximum(out, frame)
    if out is None:
        raise ValueError("no frames")
    return out


def _face_arc(top: np.ndarray, tolerance_px: float = 1.5, trials: int = 3000,
              min_columns: int = 40) -> tuple[float, float, float]:
    """``(centre_x, centre_y, radius)`` of the arc that most columns lie on.

    ``top`` holds the first bright pixel ``(x, y)`` of every column.  Many of them are not
    on the arc: beside the face a column starts at the side of the sector, and a dark spot
    under the skin moves its first bright pixel down.  So circles through three random
    columns are tried, the one with the most columns on it wins (the draw is seeded, the
    result is the same every time), and least squares over those columns gives the numbers.
    A circle counts only with a fifth of its columns on either side of its centre: along
    one straight side of the sector a very large circle would fit as well.
    """
    if len(top) < min_columns:
        raise ValueError("cannot see the face arc")
    rng = np.random.default_rng(0)
    a, b, c = (top[rng.integers(0, len(top), trials)] for _ in range(3))
    (bx, by), (cx, cy) = (b - a).T, (c - a).T
    det = 2.0 * (bx * cy - by * cx)
    ok = np.abs(det) > 1e-6
    a, bx, by, cx, cy, det = a[ok], bx[ok], by[ok], cx[ok], cy[ok], det[ok]
    bb, cc = bx ** 2 + by ** 2, cx ** 2 + cy ** 2
    ux, uy = (cy * bb - by * cc) / det, (bx * cc - cx * bb) / det
    x0, y0, radius = a[:, 0] + ux, a[:, 1] + uy, np.hypot(ux, uy)
    ok = (radius > 50.0) & (radius < 5000.0) & (y0 < top[:, 1].min())
    x0, y0, radius = x0[ok, None], y0[ok, None], radius[ok, None]
    if len(x0) == 0:
        raise ValueError("cannot see the face arc")
    on = np.abs(np.hypot(top[:, 0] - x0, top[:, 1] - y0) - radius) <= tolerance_px
    left, votes = (on & (top[:, 0] < x0)).sum(axis=1), on.sum(axis=1)
    votes = np.where(np.minimum(left, votes - left) >= 0.2 * votes, votes, 0)
    k = int(np.argmax(votes))
    if votes[k] < min_columns:
        raise ValueError("cannot see the face arc")
    x, y, r = float(x0[k, 0]), float(y0[k, 0]), float(radius[k, 0])
    for _ in range(5):
        p = top[np.abs(np.hypot(top[:, 0] - x, top[:, 1] - y) - r) <= tolerance_px]
        lhs = np.column_stack([2.0 * p, np.ones(len(p))])
        (x, y, q), *_ = np.linalg.lstsq(lhs, (p ** 2).sum(axis=1), rcond=None)
        r = math.sqrt(q + x * x + y * y)
    return float(x), float(y), r


def fit_fan(gray: np.ndarray, threshold: int = 6, min_run_px: int = 20) -> FanGeometry:
    """Fit the sector: its centre and the face radius from the face arc, the far arc on the
    axis below, and the widest angle at which either side shows tissue.

    Centre and face radius are right on a single picture; the far arc and the angle are only
    as wide as what has lit up, so pass :func:`brightest` of some seconds of scanning.

    Boundary pixels that sit on the frame's own edge are the crop, not the fan, and are
    left out of every fit.
    """
    mask = sector_mask(gray, threshold)
    h, w = mask.shape
    columns = np.flatnonzero(mask.any(axis=0))
    if len(columns) == 0:
        raise ValueError("the picture is black")
    first = mask[:, columns].argmax(axis=0)
    last = h - 1 - mask[::-1, columns].argmax(axis=0)
    seen = first > 2
    x, y, face = _face_arc(np.column_stack([columns, first])[seen].astype(float))

    near = (np.abs(columns - x) < 0.15 * w) & (last < h - 3)
    bottom = (float(np.median(np.hypot(columns[near] - x, last[near] - y)))
              if near.sum() >= 10 else None)
    if bottom is not None and bottom <= face + 5:
        bottom = None

    angles = []
    for row in range(h):
        xs = np.flatnonzero(mask[row])
        if len(xs) < min_run_px:
            continue
        if xs[0] > 2:
            angles.append(math.degrees(math.atan2(x - xs[0], row - y)))
        if xs[-1] < w - 3:
            angles.append(math.degrees(math.atan2(xs[-1] - x, row - y)))
    if len(angles) < 10:
        raise ValueError("cannot see either side of the fan; the frame is cropped too "
                         "tightly or the picture is not a sector")
    return FanGeometry(apex_x=x, apex_y=y, face_radius_px=face,
                       half_fov_deg=float(np.percentile(angles, 98)), bottom_radius_px=bottom)


def mm_per_px_from(geometry: FanGeometry, *, px_per_cm: float | None = None,
                   depth_mm: float | None = None, probe_radius_mm: float | None = None,
                   max_apart: float = 0.08) -> float:
    """Pin the display scale from the physical lengths the operator knows.

    The scanner's depth ticks give it without any fit (``px_per_cm``, counted on the
    screen), its depth setting from the distance between the two arcs, the probe's
    curvature radius from the face arc.  The first one given, in this order, sets the
    scale.  Every other one checks it: a far arc that is still dark, a wrong depth or a
    wrong fit puts them further than ``max_apart`` from each other, and then no scale is
    returned.  On the rig, depth and radius are 3 % apart, because the 60 mm are nominal.
    """
    given = {"depth ticks": px_per_cm, "depth setting": depth_mm, "probe radius": probe_radius_mm}
    if all(v is None for v in given.values()):
        raise ValueError("need px_per_cm, depth_mm or probe_radius_mm to pin the scale")
    for name, value in given.items():
        if value is not None and value <= 0:
            raise ValueError(f"the {name} must be positive")
    scales = {}
    if px_per_cm is not None:
        scales["depth ticks"] = 10.0 / px_per_cm
    if depth_mm is not None and geometry.depth_px is not None:
        scales["depth setting"] = depth_mm / geometry.depth_px
    if probe_radius_mm is not None:
        scales["probe radius"] = probe_radius_mm / geometry.face_radius_px
    if not scales:
        raise ValueError("the far arc is not in the frame, so the depth setting cannot pin "
                         "the scale; give the probe radius or the depth ticks instead")
    (first, scale), *others = scales.items()
    for name, other in others:
        if abs(other / scale - 1.0) > max_apart:
            raise ValueError(f"{scale:.4f} mm per pixel from the {first}, but {other:.4f} from the {name}: "
                             "part of the sector is still dark, or one of the two lengths is wrong")
    return scale


@dataclass(frozen=True)
class LinearWindow:
    """The atlas's own imaging window: SonoGym's linear array, ``us_cfg.yaml`` verbatim."""

    pitch_mm: float = 0.5
    width_px: int = 150
    depth_px: int = 200

    @property
    def width_mm(self) -> float:
        return self.width_px * self.pitch_mm

    @property
    def depth_mm(self) -> float:
        return self.depth_px * self.pitch_mm


class FanRectifier:
    """One ``cv2.remap`` from the sector to the linear-array window.

    Output row ``j`` is depth ``(j + 0.5) * pitch`` below the face arc's centre point,
    output column ``i`` is lateral offset ``(i - width/2 + 0.5) * pitch`` from the centre
    line.  Pixels whose source lies outside the sector, or outside the frame, are black --
    the same black the renderer puts outside its own image and ``letterbox`` pads with.
    """

    def __init__(self, geometry: FanGeometry, mm_per_px: float,
                 window: LinearWindow = LinearWindow(), frame_shape: tuple[int, int] | None = None,
                 lateral_offset_mm: float = 0.0) -> None:
        if not (isinstance(mm_per_px, (int, float)) and math.isfinite(mm_per_px) and mm_per_px > 0):
            raise ValueError(f"mm_per_px must be positive, got {mm_per_px!r}")
        self.geometry = geometry
        self.mm_per_px = float(mm_per_px)
        self.window = window
        self.lateral_offset_mm = float(lateral_offset_mm)
        self._maps: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._frame_shape = frame_shape
        if frame_shape is not None:
            self._build(frame_shape)

    def _build(self, frame_shape: tuple[int, int]) -> None:
        h, w = frame_shape
        g, win, s = self.geometry, self.window, self.mm_per_px
        j = np.arange(win.depth_px, dtype=np.float32)[:, None]
        i = np.arange(win.width_px, dtype=np.float32)[None, :]
        x_mm = (i - win.width_px / 2.0 + 0.5) * win.pitch_mm + self.lateral_offset_mm
        z_mm = (j + 0.5) * win.pitch_mm
        # The window's top edge touches the face arc at the centre line.
        sx = (g.apex_x + x_mm / s).astype(np.float32)
        sy = (g.apex_y + g.face_radius_px + z_mm / s).astype(np.float32)
        sx, sy = np.broadcast_arrays(sx, sy)
        r = np.hypot(sx - g.apex_x, sy - g.apex_y)
        ang = np.degrees(np.arctan2(sx - g.apex_x, sy - g.apex_y))
        inside = (r >= g.face_radius_px - 0.5) & (np.abs(ang) <= g.half_fov_deg)
        if g.bottom_radius_px is not None:
            inside &= r <= g.bottom_radius_px + 0.5
        inside &= (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        self._maps = (np.ascontiguousarray(sx), np.ascontiguousarray(sy), inside)
        self._frame_shape = (h, w)

    def apply(self, gray: np.ndarray) -> np.ndarray:
        """``(H, W)`` uint8 sector frame -> ``(depth_px, width_px)`` uint8 window."""
        if gray.ndim != 2:
            raise ValueError(f"expected a grayscale frame, got shape {gray.shape}")
        if self._maps is None or self._frame_shape != gray.shape:
            self._build(gray.shape)
        sx, sy, inside = self._maps
        out = cv2.remap(gray, sx, sy, interpolation=cv2.INTER_AREA
                        if self.mm_per_px < self.window.pitch_mm else cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[~inside] = 0
        return out

    def coverage(self, frame_shape: tuple[int, int]) -> float:
        """Fraction of the window that the sector actually fills, for a status line."""
        if self._maps is None or self._frame_shape != frame_shape:
            self._build(frame_shape)
        return float(self._maps[2].mean())

    def describe(self) -> dict:
        """What was done to the frame, for the run's json."""
        return {
            "kind": "convex sector resampled to the atlas's linear-array window",
            "window_mm": [self.window.width_mm, self.window.depth_mm],
            "window_px": [self.window.width_px, self.window.depth_px],
            "pitch_mm": self.window.pitch_mm,
            "mm_per_px_on_screen": self.mm_per_px,
            "lateral_offset_mm": self.lateral_offset_mm,
            "fan": asdict(self.geometry),
        }
