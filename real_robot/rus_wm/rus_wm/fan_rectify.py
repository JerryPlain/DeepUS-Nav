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
either the probe's radius or the scanner's depth setting (:func:`mm_per_px_from`), and
the window is resampled with one ``cv2.remap`` per frame (:class:`FanRectifier`).  Change
the crop or the scanner's depth and the fit has to be redone; the numbers are not
portable across either.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class FanGeometry:
    """Where the sector sits in the frame, in pixels of that frame.

    ``apex`` is the virtual centre the face arc and the radial edges share; it usually
    lies above the frame.  ``face_radius_px`` is the radius of the face arc (the skin
    line), ``bottom_radius_px`` that of the far arc where the scanner stops drawing --
    ``None`` when the frame cuts the fan off before it is visible.  ``half_fov_deg`` is
    the half angle of the radial edges, as far as the frame lets it be measured: a crop
    that clips the sides gives a lower bound, and a rectifier fed a lower bound masks
    tissue it could have used but never invents any.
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


def _radial_edge(points: np.ndarray, tolerance_px: float = 4.0,
                 seed_fraction: float = 0.3) -> tuple[float, float, np.ndarray]:
    """Fit ``x = a*y + b`` to the straight part of one side's boundary.

    A side's boundary is the radial edge from the face down to wherever the far arc
    takes over, and from there it curves inward.  Fitting one line through all of it
    tilts the edge toward the arc -- on a synthetic sector by enough to turn the field
    of view negative, on the rig by enough to run the fitted edge through tissue.  So
    the fit starts from the rows nearest the face, where the boundary can only be the
    edge, and grows downward while the boundary stays on the line.
    """
    pts = points[np.argsort(points[:, 1])]
    n = len(pts)
    # The topmost rows belong to the face arc's ends, where the side boundary curves;
    # seed below them, then grow downward into the edge and upward into the arc, stopping
    # each way where the boundary leaves the line.
    lo, hi = int(n * 0.10), max(int(n * 0.10) + 10, int(n * (0.10 + seed_fraction)))
    kept = pts[lo:hi]
    a, b = np.polyfit(kept[:, 1], kept[:, 0], 1)
    for order in (pts[hi:], pts[:lo][::-1]):
        misses = 0
        for x, y in order:
            if abs(a * y + b - x) <= tolerance_px:
                kept = np.vstack([kept, (x, y)])
                misses = 0
                if len(kept) % 25 == 0:
                    a, b = np.polyfit(kept[:, 1], kept[:, 0], 1)
            else:
                misses += 1
                if misses >= 15:
                    break
    a, b = np.polyfit(kept[:, 1], kept[:, 0], 1)
    return float(a), float(b), kept


def fit_fan(gray: np.ndarray, threshold: int = 6, min_run_px: int = 20) -> FanGeometry:
    """Fit the sector in a frame: two radial edges meet at the apex, the face arc is
    the top boundary, the far arc the bottom one where the frame shows it.

    Boundary pixels that sit on the frame's own edge are the crop, not the fan, and are
    left out of every fit; that is what keeps a clipped sector from pulling the apex
    toward the frame corners.  Boundary pixels that lie on the far arc are told apart
    from the radial edges by being off the lines the edges make (:func:`_radial_edge`).
    """
    mask = sector_mask(gray, threshold)
    h, w = mask.shape
    left, right = [], []
    for y in range(h):
        xs = np.flatnonzero(mask[y])
        if len(xs) < min_run_px:
            continue
        if xs[0] > 2:
            left.append((xs[0], y))
        if xs[-1] < w - 3:
            right.append((xs[-1], y))
    if len(left) < 10 or len(right) < 10:
        raise ValueError("cannot see both radial edges of the fan; the frame is cropped "
                         "too tightly or the picture is not a sector")
    a_l, b_l, _ = _radial_edge(np.asarray(left, float))
    a_r, b_r, _ = _radial_edge(np.asarray(right, float))
    if abs(a_l - a_r) < 1e-6:
        raise ValueError("the two edges are parallel; this is not a sector")
    apex_y = (b_r - b_l) / (a_l - a_r)
    apex_x = a_l * apex_y + b_l
    half_fov = math.degrees(math.atan((a_r - a_l) / 2.0))
    if not (0 < half_fov < 90):
        raise ValueError(f"implausible half field of view {half_fov:.1f} deg")

    def radius(px: float, py: float) -> float:
        return math.hypot(px - apex_x, py - apex_y)

    def on_an_edge(px: float, py: float, tol: float = 4.0) -> bool:
        return min(abs(a_l * py + b_l - px), abs(a_r * py + b_r - px)) <= tol

    # Columns outside the face's chord have a radial edge for their top boundary, not the
    # arc, and a wide fan on a wide crop has far more of those than of the arc itself.
    tops = [(c, np.flatnonzero(mask[:, c])[0]) for c in range(w) if mask[:, c].any()]
    on_arc = [radius(c, y) for c, y in tops if y > 2 and not on_an_edge(c, y)]
    if len(on_arc) >= 10:
        face = float(np.median(on_arc))
    else:
        # The arc is cut by the frame's top: the nearest tissue to the apex is then on
        # that cut, which bounds the radius from above. Say so rather than guess.
        ys, xs = np.nonzero(mask)
        face = float(np.percentile(np.hypot(xs - apex_x, ys - apex_y), 0.5))
        if face <= 0:
            raise ValueError("cannot see the face arc; the frame starts below it")

    bottoms = []
    for c in range(w):
        ys = np.flatnonzero(mask[:, c])
        if ys.size and ys[-1] < h - 3 and not on_an_edge(c, ys[-1]):
            bottoms.append(radius(c, ys[-1]))
    bottom = float(np.median(bottoms)) if len(bottoms) >= 10 else None
    if bottom is not None and bottom <= face + 5:
        bottom = None
    return FanGeometry(apex_x=float(apex_x), apex_y=float(apex_y), face_radius_px=face,
                       half_fov_deg=float(half_fov), bottom_radius_px=bottom)


def mm_per_px_from(geometry: FanGeometry, *, probe_radius_mm: float | None = None,
                   depth_mm: float | None = None) -> float:
    """Pin the display scale from one physical length the operator knows.

    The face arc's radius in pixels *is* the probe's curvature radius, so a probe radius
    gives the scale directly; the scanner's depth setting spans face arc to far arc and
    gives it too, when the far arc is in the frame.  Given both, they are cross-checked
    and the probe radius wins, because a depth setting is read off a screen and a radius
    is stamped on the probe.
    """
    if probe_radius_mm is None and depth_mm is None:
        raise ValueError("need probe_radius_mm or depth_mm to pin the scale")
    from_radius = from_depth = None
    if probe_radius_mm is not None:
        if probe_radius_mm <= 0:
            raise ValueError("probe_radius_mm must be positive")
        from_radius = probe_radius_mm / geometry.face_radius_px
    if depth_mm is not None:
        if depth_mm <= 0:
            raise ValueError("depth_mm must be positive")
        if geometry.depth_px is None:
            if from_radius is None:
                raise ValueError("the far arc is not in the frame, so the depth setting "
                                 "cannot pin the scale; give the probe radius instead")
        else:
            from_depth = depth_mm / geometry.depth_px
    return from_radius if from_radius is not None else float(from_depth)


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
