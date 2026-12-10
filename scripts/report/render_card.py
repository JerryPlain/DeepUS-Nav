#!/usr/bin/env python
"""The homepage card and the README video: the representative atlas navigating in simulation.

    <python with pyvista> scripts/report/render_card.py --episodes results/episodes \\
        --font Regular.ttf Semibold.ttf --frames-dir frames --out card

A 1472 x 920 loop in three acts, joined by slides rather than fades:

1. **the arm scanning**: a test patient the models never saw, built from its CT (L4 in gold, the
   target plane outlined), and an FR3 holding the probe, from one camera that only drifts a
   little; the first logged steps play;
2. **the two representations**: the episode's first frame goes through the same frozen encoder
   into the world model (which predicts the next view's features and scores how much they look
   like L4) and into the representative atlas (whose 32 matched atlas frames, the guesses of where
   the probe is, are drawn from the recording for that same frame), then into the same planner;
3. **the result**: the recorded episode plays again from its start, beside a panel.

In act 3 the representative atlas's episode plays from its start towards L4, one step and then a
pause, the way the real robot moves. On the right, read from the logs of that episode and of the
world model's from the same start, at every step:

- **what the probe sees**: the simulated B-mode frame the atlas was given;
- **where each probe is**: both probes' true positions and paths on this patient's lumbar spine,
  seen from the back;
- **the distance to the L4 plane**, the atlas's and the world model's.

Once the logged distance is within 30 mm, L4 and the target plane light up.

Display only: the FR3 (``_fr3.py`` places it by inverse kinematics so that its probe sits at each
logged pose, within 0.05 mm; between two logged poses the probe moves on a straight line and a
slerp, ``_robot_scene.py``), the colours, lights, camera and vignette, the panel's layout, the
B-mode's display stretch, and the spine map's silhouettes (this patient's L1-L5 labels carried up
to the skin and mapped into the canonical frame).

Writes ``<out>.mp4`` (1472 x 920, 30 fps), ``<out>-sd.mp4`` (960 x 600) and a still ``<out>.jpg``.
``--frames-dir`` keeps every frame as a PNG and skips those already there, so an interrupted render
resumes; ``--shard K N`` lets several processes share it; ``--sim-cache`` keeps the raw 3-D renders.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_trailer import ROOT, build_scene, goal_pose, load_episode, smooth, smoother

W, H, GAP = 1472, 920, 8
LEFT = 820                           # the scene on the left, the panel on the right
COL = W - LEFT - GAP
FPS = 30
SS = 2                               # the panel is drawn at 2x and downsampled: smooth lines and text
# three acts, joined by slides (no fades): the arm scanning, the two representations, the result
INTRO_SIM = (0.5, 3.2)               # s: act 1, the first logged steps, the scene full width
AB = (3.6, 4.2)                      # s: the architecture slides in over the scene
BC = (11.4, 12.0)                    # s: ... and out, uncovering the scene beside the panel
SIM = (12.6, 18.9)                   # s: act 3, the logged steps play from the start
STEP_S, MOVE = 0.30, 0.72            # s per logged step; the share of it spent moving (then a pause)
SECONDS = 21.4                       # the last state is held after the steps; the loop has no fades
REACH = 30.0                         # mm: the reach radius of the evaluation
EXPOSURE = 0.92                      # a gamma on the scene: a little brighter (display only)
LUMBAR = ("L1", "L2", "L3", "L4", "L5")
BG, PANEL, TILE = (9, 11, 15), (12, 15, 21), (6, 8, 11)
INK, MUTED, FAINT, GRID, RULE = (232, 235, 241), (146, 153, 166), (96, 103, 116), (30, 34, 43), (40, 45, 56)
BLUE, RED, GOLD = (96, 152, 218), (238, 102, 119), (226, 180, 78)

# the panel, in final pixels: a header, two equal tiles, the two distances, the curve
M = 36                               # margin
TW, TH = 274, 365                    # each tile, 3:4 like the 75 x 100 mm B-mode
TILE_Y = 96
TILES = ((M, TILE_Y), (COL - M - TW, TILE_Y))
READ_Y = 566
CURVE = (76, 688, COL - M, 852)
#: the spine map: lateral x cranio-caudal millimetres from the population L4 target, cranial up
MAP_MM_PER_PX = 140.0 / TW
MAP_CC0 = 6.0                        # mm: the cranio-caudal value at the tile's centre


def vignette(size: tuple[int, int], strength: float) -> np.ndarray:
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((x - w / 2) / (0.62 * w), (y - h / 2) / (0.62 * h))
    return (1.0 - strength * smooth(r - 0.45))[..., None].astype(np.float32)


def mix(a, b, t):
    return tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b))


class SpineMap:
    """This patient's L1-L5 seen from the back, in the canonical spine frame the atlas works in,
    and a way to place any canonical position on it. Coordinates: (lateral, cranio-caudal) mm from
    the population L4 target, the frame of ``plot_atlas.py``'s panel (c).

    Probe positions are points on the skin, so each vertebra is drawn where the probe would sit to
    image it: every column of its voxels is carried straight up to the skin (the direction the
    probe presses and images in) before it is mapped into the canonical frame. Mapping the
    vertebra's own voxels instead would put it at a different canonical height than the skin
    above it, because the frame follows the curved spine."""

    def __init__(self, pid: str, mu: np.ndarray, scale: np.ndarray):
        from scipy import ndimage

        from deepusnav.anatomy.heightmap import NO_BODY
        from deepusnav.anatomy.patient import PatientAsset
        from deepusnav.models.atlas_probe import patient_frame

        self.mu, self.s = np.asarray(mu, float), np.asarray(scale, float)
        p = PatientAsset.load(ROOT / "data/patients" / pid)
        self.frame = patient_frame(p, "spine_cpr")
        labels = np.asarray(p.labels)
        hm = p.heightmap
        top = np.asarray(hm.lowest_j)
        w, h = TW * SS, TH * SS
        yy, xx = np.mgrid[-5:6, -5:6]
        disk = (xx ** 2 + yy ** 2) <= 16                     # one column's footprint, ~1.5 mm across
        self.masks = {}
        for name in LUMBAR:
            cols = np.unique(np.argwhere(labels == p.target(f"vertebrae_{name}").label_id)[:, [0, 2]], axis=0)
            j = top[cols[:, 0], cols[:, 1]]
            cols, j = cols[j != NO_BODY], j[j != NO_BODY]
            skin = np.c_[cols[:, 0], j, cols[:, 1], np.ones(len(j))] @ np.asarray(hm.affine).T
            px = self.px(self.mm_of_world(skin[:, :3])) * SS
            occ = np.zeros((h, w), bool)
            ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            occ[px[ok, 1].astype(int), px[ok, 0].astype(int)] = True
            occ = ndimage.binary_dilation(occ, disk)
            occ = ndimage.gaussian_filter(occ.astype(np.float32), 6.0) > 0.5   # round, smooth outline
            self.masks[name] = ndimage.gaussian_filter(occ.astype(np.float32), 1.2)
        cy = {n: float(np.argwhere(self.masks[n] > 0.5)[:, 0].mean()) / SS for n in LUMBAR}
        self.level_y = cy

    def mm_of_world(self, xyz: np.ndarray) -> np.ndarray:
        d = (np.asarray(self.frame.to_canonical(np.asarray(xyz, float)), float) - self.mu) * self.s
        return np.c_[d[..., 0], d[..., 2]]

    def mm_of_u(self, u: np.ndarray) -> np.ndarray:
        d = (np.asarray(u, float) - self.mu) * self.s
        return np.c_[d[..., 0], d[..., 2]]

    @staticmethod
    def px(mm: np.ndarray) -> np.ndarray:
        """mm -> tile pixels (x right, y down), final scale."""
        mm = np.atleast_2d(mm)
        return np.c_[TW / 2 + mm[:, 0] / MAP_MM_PER_PX, TH / 2 - (mm[:, 1] - MAP_CC0) / MAP_MM_PER_PX]

    def base(self, glow: float) -> Image.Image:
        """The silhouettes, at SS x: grey vertebrae with a lighter rim, L4 in gold."""
        from scipy import ndimage
        img = np.zeros((TH * SS, TW * SS, 3), np.float32) + np.array(TILE, np.float32)
        for name in LUMBAR:
            m = np.clip(self.masks[name], 0, 1)[..., None]
            rim = np.clip(m[..., 0] - ndimage.grey_erosion(m[..., 0], size=(5, 5)), 0, 1)[..., None]
            if name == "L4":
                fill = np.array(mix((70, 56, 24), (128, 100, 40), glow), np.float32)
                edge = np.array(mix((176, 140, 62), GOLD, glow), np.float32)
            else:
                fill, edge = np.array((34, 38, 47), np.float32), np.array((78, 85, 99), np.float32)
            img = img * (1 - m) + fill * m
            img = img * (1 - rim) + edge * rim
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"),
                    help="the recorded episodes (record_episode.py) and the scene cache")
    ap.add_argument("--wm-episodes", type=Path, default=None,
                    help="where the world model's episode is (default: --episodes)")
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--policy", default="retrieval_single_cem")
    ap.add_argument("--wm-policy", default="atlas_goal_image", help="the world model, for its distance curve")
    ap.add_argument("--hypotheses", type=Path, default=None,
                    help="an atlas recording with hyp_u/hyp_w whose first frame is this episode's (default: the "
                         "episode itself, else results/episodes_hyp/<same name>); drawn in the architecture act")
    ap.add_argument("--font", type=Path, nargs=2, required=True, metavar=("REGULAR", "BOLD"))
    ap.add_argument("--out", type=Path, default=Path("card"))
    ap.add_argument("--still", type=float, default=None)
    ap.add_argument("--fr3", type=Path, default=None,
                    help="MuJoCo Menagerie's franka_fr3 folder (default third_party/mujoco_menagerie/franka_fr3)")
    ap.add_argument("--frames-dir", type=Path, default=None, help="keep the frames here; resume from them")
    ap.add_argument("--sim-cache", type=Path, default=None,
                    help="keep the raw 3-D renders here, so a change of layout does not re-render them "
                         "(clear it when the scene, the episode or the camera changes)")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="with --frames-dir: render only frames i with i %% N == K, then stop (no video), so "
                         "several processes can share a render; a run without --shard finishes it")
    args = ap.parse_args()

    from _robot_scene import RobotStage
    from scipy.spatial.transform import Rotation, Slerp

    wm_dir = args.wm_episodes or args.episodes
    ep = load_episode(args.episodes / f"{args.policy}__{args.patient}__ep{args.episode}.npz")
    wm = load_episode(wm_dir / f"{args.wm_policy}__{args.patient}__ep{args.episode}.npz")
    if not np.allclose(ep["pose"][0], wm["pose"][0], atol=1e-6):
        raise SystemExit("the two episodes do not share their start pose")
    scene_npz = next((d / f"scene_{args.patient}.npz" for d in (args.episodes, wm_dir)
                      if (d / f"scene_{args.patient}.npz").exists()), args.episodes / f"scene_{args.patient}.npz")
    scene = build_scene(args.patient, scene_npz)
    gT = goal_pose(args.patient, ep["goal"][0])
    stage = RobotStage(scene, gT, (W, H), fr3_dir=args.fr3)
    n_show = int(round((SIM[1] - SIM[0]) / STEP_S)) + 1    # logged states shown: 0 .. n_show - 1
    P = ep["pose"][:n_show]
    slerp = Slerp(np.arange(n_show), Rotation.from_matrix(P[:, :3, :3]))
    within = np.flatnonzero(ep["err"][:n_show] < REACH)
    t_reach = SIM[0] + (within[0] - 1 + MOVE) * STEP_S if len(within) else math.inf

    n_intro = int(round((INTRO_SIM[1] - INTRO_SIM[0]) / STEP_S)) + 1

    def play(t: float, t0: float, n: int) -> float:
        """Step, then pause: the continuous state index at time t of a playback from t0."""
        u = max(0.0, t - t0) / STEP_S
        i = int(u)
        if i >= n - 1:
            return float(n - 1)
        return i + float(smooth(min(1.0, (u - i) / MOVE)))

    def state_at(t: float) -> float:
        """Act 1 plays the first steps; act 3 plays the episode again from its start."""
        return play(t, INTRO_SIM[0], n_intro) if t < AB[1] else play(t, SIM[0], n_show)

    def pose_at(s: float) -> np.ndarray:
        i = min(int(s), n_show - 2)
        f = s - i
        T = np.eye(4)
        T[:3, :3] = slerp([s]).as_matrix()[0]
        T[:3, 3] = (1 - f) * P[i, :3, 3] + f * P[i + 1, :3, 3]
        return T

    n_frames = round(SECONDS * FPS)
    joint, worst = [], 0.0
    for i in range(n_frames):
        q, pe, _ = stage.solve(pose_at(state_at(i / FPS)))
        joint.append(q)
        worst = max(worst, pe)
    print(f"IK: worst probe-position error {worst:.2f} mm; logged steps 0-{n_show - 1} "
          f"(error {ep['err'][0]:.0f} -> {ep['err'][n_show - 1]:.0f} mm; within {REACH:.0f} mm from step "
          f"{within[0] if len(within) else '-'})", flush=True)

    # the atlas's 32 hypotheses for the first frame, for the architecture act: from this recording, or
    # from a re-recording of the same start whose first frame is identical
    hyp = None
    name = f"{args.policy}__{args.patient}__ep{args.episode}.npz"
    for src in ([args.hypotheses] if args.hypotheses else [args.episodes / name, ROOT / "results/episodes_hyp" / name]):
        if src.exists():
            z = load_episode(src)
            if "hyp_u" in z and np.array_equal(z["frame"][0], ep["frame"][0]):
                hyp = (z["hyp_u"][0], np.nan_to_num(z["hyp_w"][0]))
                break
    print("hypotheses for the first frame:", "found" if hyp is not None else "none (the map is drawn without them)")

    # the spine map: both probes' true paths on this patient's L1-L5
    smap = SpineMap(args.patient, ep["mu"], ep["scale"])
    paths = {"atlas": smap.px(smap.mm_of_world(ep["pose"][:n_show, :3, 3])),
             "wm": smap.px(smap.mm_of_world(wm["pose"][:n_show, :3, 3]))}

    def camera(t: float):
        """One three-quarter view that keeps the whole arm, the spine and L4 in frame, drifting a
        little and back over the loop. The framing never changes, so neither does the scene's
        brightness, and the loop closes without a jump."""
        w = math.sin(2 * math.pi * t / SECONDS)
        az = -21 + 2.5 * w
        el = 34.5
        dist = 1760 - 25 * w
        focal = np.array([420.0, 10.0, 590.0])
        a, e = math.radians(az), math.radians(el)
        pos = focal + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        return pos, focal, (0.0, 0.0, 1.0)

    reg, bold = (str(f) for f in args.font)
    F = {k: ImageFont.truetype(bold if b else reg, px * SS) for k, (px, b) in {
        "title": (21, True), "sub": (15, False), "label": (15, False), "note": (13, False),
        "big": (46, True), "unit": (20, False), "tick": (13, False),
        "a_title": (30, True), "a_sub": (17, False), "a_head": (19, True), "a_box": (16, True),
        "a_note": (14, False), "a_take": (19, True), "a_sym": (34, False)}.items()}

    # ---- drawing at SS x: every coordinate below is in final pixels, scaled on the way in
    def text(d, xy, s, f, c, anchor="la"):
        d.text((xy[0] * SS, xy[1] * SS), s, font=F[f], fill=c, anchor=anchor)

    def dot(d, x, y, r, c, outline=None, width=1.0):
        box = ((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS)
        d.ellipse(box, fill=c, outline=outline, width=round(width * SS) if outline else 0)

    def number(d, x, y, value: float, c):
        s = f"{value:.1f}"
        text(d, (x, y), s, "big", c)
        w = d.textlength(s, font=F["big"]) / SS
        text(d, (x + w + 7, y + 25), "mm", "unit", c)

    def partial(values: np.ndarray, s: float):
        """A logged series up to the continuous index s (the last point interpolated)."""
        k = int(s)
        xs = list(range(k + 1))
        ys = [float(v) for v in values[: k + 1]]
        if s > k and k + 1 < len(values):
            xs.append(s)
            ys.append(float(values[k] + (s - k) * (values[k + 1] - values[k])))
        return xs, ys

    ymax = 20 * math.ceil(max(ep["err"][:n_show].max(), wm["err"][:n_show].max()) / 20 + 0.25)

    def curve(img: Image.Image, s: float, glow: float) -> Image.Image:
        x0, y0, x1, y1 = CURVE
        X = lambda v: (x0 + (x1 - x0) * v / (n_show - 1)) * SS          # noqa: E731
        Y = lambda v: (y1 - (y1 - y0) * min(v, ymax) / ymax) * SS        # noqa: E731
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(over).rectangle((x0 * SS, Y(REACH), x1 * SS, y1 * SS), fill=(*GOLD, int(6 + 14 * glow)))
        img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
        d = ImageDraw.Draw(img)
        for v in range(0, int(ymax) + 1, 20):
            d.line((x0 * SS, Y(v), x1 * SS, Y(v)), fill=GRID, width=SS)
            text(d, (x0 - 12, Y(v) / SS), f"{v} mm" if v == int(ymax) else f"{v}", "tick", FAINT, "rm")
        gold = mix((150, 124, 66), GOLD, glow)
        for xx in np.arange(x0, x1, 9):
            d.line((xx * SS, Y(REACH), min(xx + 4.5, x1) * SS, Y(REACH)), fill=gold, width=SS)
        text(d, (x1, Y(REACH) / SS - 5), f"within {REACH:.0f} mm", "tick", gold, "rb")
        text(d, (x0, y1 + 9), "step 0", "tick", FAINT)
        text(d, (x1, y1 + 9), f"step {n_show - 1}", "tick", FAINT, "ra")
        series = [(wm["err"][:n_show], RED, 2.0), (ep["err"][:n_show], BLUE, 3.0)]
        ends = []
        for values, c, w in series:
            xs, ys = partial(values, s)
            if len(xs) > 1:
                d.line([(X(a), Y(b)) for a, b in zip(xs, ys)], fill=c, width=round(w * SS), joint="curve")
            ends.append((X(xs[-1]), Y(ys[-1]), c, w))
        for x, y, c, w in ends:
            halo = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(halo).ellipse((x - 10 * SS, y - 10 * SS, x + 10 * SS, y + 10 * SS), fill=(*c, 55))
            img = Image.alpha_composite(img.convert("RGBA"), halo).convert("RGB")
            d = ImageDraw.Draw(img)
            dot(d, x / SS, y / SS, w + 2.2, c)
        return img

    def spine_tile(s: float, glow: float) -> Image.Image:
        """The map at SS x: the silhouettes, then each probe's true path so far and where it is."""
        k = int(s)
        img = smap.base(glow).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        o = ImageDraw.Draw(over)
        x0, y0 = paths["atlas"][0]
        o.ellipse(((x0 - 4) * SS, (y0 - 4) * SS, (x0 + 4) * SS, (y0 + 4) * SS), outline=(*MUTED, 255),
                  width=round(1.4 * SS))                      # the shared start
        for key, c, w in (("wm", RED, 2.0), ("atlas", BLUE, 2.6)):
            xy = paths[key]
            i = min(k, n_show - 2)
            now = xy[i] + (s - i) * (xy[i + 1] - xy[i]) if s < n_show - 1 else xy[-1]
            upto = np.vstack([xy[: k + 1], [now]])
            o.line([(x * SS, y * SS) for x, y in upto], fill=(*c, 200), width=round(w * SS), joint="curve")
            x, y = now
            o.ellipse(((x - 9) * SS, (y - 9) * SS, (x + 9) * SS, (y + 9) * SS), fill=(*c, 60))
            o.ellipse(((x - 5.5) * SS, (y - 5.5) * SS, (x + 5.5) * SS, (y + 5.5) * SS), fill=(*c, 255),
                      outline=(*INK, 255), width=round(1.4 * SS))
        img = Image.alpha_composite(img, over)
        d = ImageDraw.Draw(img)
        for name in LUMBAR:              # level labels at the tile's right edge
            c = mix((176, 140, 62), GOLD, glow) if name == "L4" else FAINT
            text(d, (TW - 10, smap.level_y[name]), name, "note", c, "rm")
        return img.convert("RGB")

    def bmode_tile(k: int) -> Image.Image:
        f = np.asarray(ep["frame"][k], float)
        b = np.clip(f / max(np.percentile(f, 99.6), 1.0), 0, 1) ** 0.85
        return Image.fromarray((b * 255).astype(np.uint8)).convert("RGB").resize((TW * SS, TH * SS), Image.BICUBIC)

    def panel(t: float) -> Image.Image:
        s = state_at(t)
        k = int(s)
        g = float(smoother((t - t_reach) / 0.5))
        img = Image.new("RGB", (COL * SS, H * SS), PANEL)
        d = ImageDraw.Draw(img)
        text(d, (M, 28), "Navigating to L4", "title", INK)
        text(d, (COL - M, 31), f"step {k}", "sub", MUTED, "ra")
        text(d, (M, 60), "simulation  ·  a test patient the models never saw, built from its CT", "sub", FAINT)
        # the two tiles, equal size, a label pair under each
        img.paste(bmode_tile(k), (TILES[0][0] * SS, TILES[0][1] * SS))
        img.paste(spine_tile(s, g), (TILES[1][0] * SS, TILES[1][1] * SS))
        d = ImageDraw.Draw(img)
        for (x, y) in TILES:
            d.rectangle(((x - 1) * SS, (y - 1) * SS, (x + TW) * SS, (y + TH) * SS), outline=RULE, width=SS)
        ly = TILE_Y + TH + 12
        text(d, (TILES[0][0], ly), "what the arm's probe sees", "label", INK)
        text(d, (TILES[0][0], ly + 21), "simulated B-mode; the arm runs the atlas", "note", MUTED)
        text(d, (TILES[1][0], ly), "where each probe is", "label", INK)
        x = TILES[1][0]
        for name, c in (("atlas", BLUE), ("world model", RED)):
            dot(d, x + 4, ly + 29, 4, c)
            text(d, (x + 12, ly + 21), name, "note", MUTED)
            x += 12 + d.textlength(name, font=F["note"]) / SS + 12
        text(d, (x, ly + 21), "·  from the back", "note", MUTED)
        # the two distances to the target, one under each tile
        d.line((M * SS, (READ_Y - 38) * SS, (COL - M) * SS, (READ_Y - 38) * SS), fill=RULE, width=SS)
        text(d, (M, READ_Y - 26), "distance to the L4 plane", "note", FAINT)
        text(d, (COL - M, READ_Y - 26), "lower is better", "note", FAINT, "ra")
        for (x, _), name, dc, c, values in (
                (TILES[0], "representative atlas", BLUE, mix(BLUE, GOLD, g), ep["err"]),
                (TILES[1], "world model, same start", RED, RED, wm["err"])):
            dot(d, x + 5, READ_Y + 11, 5, dc)
            text(d, (x + 17, READ_Y), name, "label", MUTED)
            number(d, x, READ_Y + 22, float(values[k]), c)
        if g > 0:
            x = TILES[0][0] + d.textlength(f"{float(ep['err'][k]):.1f}", font=F["big"]) / SS + 52
            text(d, (x, READ_Y + 34), f"within {REACH:.0f} mm", "note", mix(PANEL, GOLD, g))
            text(d, (x, READ_Y + 52), f"from step {within[0]}", "note", mix(PANEL, GOLD, g))
        img = curve(img, s, g)
        return img.resize((COL, H), Image.LANCZOS)

    vig = vignette((W, H), 0.20)

    def sim_render(t: float) -> Image.Image:
        """The 3-D scene at t (act 1 and act 3; act 2 covers it)."""
        i = min(round(t * FPS), n_frames - 1)
        cached = args.sim_cache / f"{i:04d}.png" if args.sim_cache else None
        if cached is not None and cached.exists():
            return Image.open(cached).convert("RGB")
        s = state_at(t)
        k = int(s)
        path = np.vstack([P[: k + 1, :3, 3], pose_at(s)[None, :3, 3]]) if s > 0 else None
        stage.set_state(pose_at(s), ep["frame"][k], path, q=joint[i])
        stage.glow(float(smoother((t - t_reach) / 0.5)))
        stage.camera(*camera(t))
        img = Image.fromarray((np.asarray(stage.render(), np.float32) * vig).astype(np.uint8))
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            img.save(cached.with_suffix(".tmp.png"))
            cached.with_suffix(".tmp.png").rename(cached)
        return img

    def lit(img: Image.Image) -> Image.Image:
        a = np.asarray(img, np.float32)
        return Image.fromarray((255.0 * (a / 255.0) ** EXPOSURE).astype(np.uint8))

    def card(t: float) -> Image.Image:
        """Act 3: the scene and the panel side by side."""
        pic = Image.new("RGB", (W, H), BG)
        x0 = (W - LEFT) // 2
        pic.paste(lit(sim_render(t).crop((x0, 0, x0 + LEFT, H))), (0, 0))
        pic.paste(panel(t), (W - COL, 0))
        return pic

    # ---- act 2: the two representations, built up element by element (drawn at SS x)
    map_small = (180, 240)

    def arch_map() -> Image.Image:
        """The spine map with the atlas's 32 hypotheses for the first frame and the probe's start."""
        img = smap.base(0.0).convert("RGBA")
        o = ImageDraw.Draw(img)
        if hyp is not None:
            pts, w = smap.px(smap.mm_of_u(hyp[0])), hyp[1]
            for (x, y), wj in sorted(zip(pts, w), key=lambda q: q[1]):
                if np.isfinite(x) and wj > 0:
                    r = 2.4 + 15.0 * math.sqrt(wj)
                    o.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=(*BLUE, 170),
                              outline=(*mix(BLUE, INK, 0.5), 230), width=SS)
        x, y = paths["atlas"][0]
        o.ellipse(((x - 9) * SS, (y - 9) * SS, (x + 9) * SS, (y + 9) * SS), outline=(*INK, 255), width=round(2.4 * SS))
        d = ImageDraw.Draw(img)
        for name in LUMBAR:
            text(d, (TW - 10, smap.level_y[name]), name, "note", mix((176, 140, 62), GOLD, 0.0) if name == "L4" else FAINT, "rm")
        return img.convert("RGB").resize((map_small[0] * SS, map_small[1] * SS), Image.LANCZOS)

    first_frame = None
    atlas_map = None

    def arch(tau: float) -> Image.Image:
        """The architecture at tau seconds into act 2: one image, one encoder, two predictions, one
        planner. Elements appear in order; nothing fades the whole frame."""
        nonlocal first_frame, atlas_map
        if first_frame is None:
            f = np.asarray(ep["frame"][0], float)
            b = np.clip(f / max(np.percentile(f, 99.6), 1.0), 0, 1) ** 0.85
            first_frame = Image.fromarray((b * 255).astype(np.uint8)).convert("RGB").resize(
                (map_small[0] * SS, map_small[1] * SS), Image.BICUBIC)
            atlas_map = arch_map()
        img = Image.new("RGBA", (W * SS, H * SS), (*PANEL, 255))

        def show(t0, draw, dur=0.45):
            a = float(smoother((tau - t0) / dur))
            if a <= 0:
                return
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw(layer, ImageDraw.Draw(layer))
            if a < 1:
                layer.putalpha(layer.getchannel("A").point(lambda v: int(v * a)))
            img.alpha_composite(layer)

        def box(d, x0, y0, x1, y1, head, sub, edge):
            d.rounded_rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), radius=10 * SS, fill=(*TILE, 255),
                                outline=(*edge, 255), width=round(1.6 * SS))
            text(d, ((x0 + x1) / 2, (y0 + y1) / 2 - 11), head, "a_box", INK, "mm")
            text(d, ((x0 + x1) / 2, (y0 + y1) / 2 + 13), sub, "a_note", MUTED, "mm")

        def arrow(d, pts, c, w=2.0):
            d.line([(x * SS, y * SS) for x, y in pts], fill=(*c, 255), width=round(w * SS), joint="curve")
            (xa, ya), (xb, yb) = pts[-2], pts[-1]
            ang = math.atan2(yb - ya, xb - xa)
            hx, hy = xb, yb
            p = [(hx, hy), (hx - 11 * math.cos(ang - 0.42), hy - 11 * math.sin(ang - 0.42)),
                 (hx - 11 * math.cos(ang + 0.42), hy - 11 * math.sin(ang + 0.42))]
            d.polygon([(x * SS, y * SS) for x, y in p], fill=(*c, 255))

        def picture(layer, im, x, y, label, sub):
            layer.paste(im, (x * SS, y * SS))
            d = ImageDraw.Draw(layer)
            d.rectangle(((x - 1) * SS, (y - 1) * SS, (x + map_small[0]) * SS, (y + map_small[1]) * SS),
                        outline=(*RULE, 255), width=SS)
            text(d, (x, y + map_small[1] + 12), label, "label", INK)
            text(d, (x, y + map_small[1] + 33), sub, "note", MUTED)

        # header and the shared input
        show(-1, lambda L, d: (text(d, (70, 46), "Two ways to choose the next move", "a_title", INK),
                               text(d, (70, 92), "The same image, the same frozen encoder and the same planner: "
                                    "only what each one predicts differs.", "a_sub", MUTED)))
        IN = (70, 312)
        show(-1, lambda L, d: picture(L, first_frame, IN[0], IN[1], "the probe's image", "step 0, this test patient"))
        ENC = (300, 392, 470, 472)
        show(0.3, lambda L, d: (arrow(d, [(IN[0] + map_small[0] + 8, 432), (ENC[0] - 6, 432)], MUTED),
                                box(d, *ENC, "frozen V-JEPA 2", "image encoder", FAINT)))
        # the world model, top row
        WY = 245
        show(1.1, lambda L, d: (text(d, (530, 146), "World model", "a_head", RED),
                                text(d, (530 + d.textlength("World model", font=F["a_head"]) / SS + 10, 148),
                                     "predicts what it will see", "a_sub", MUTED)))
        PR = (530, WY - 40, 700, WY + 40)
        show(1.3, lambda L, d: (arrow(d, [(ENC[2] + 4, 422), (500, 422), (500, WY), (PR[0] - 6, WY)], RED),
                                box(d, *PR, "predictor", "imagines the next view", RED)))

        def features(L, d):
            rng = np.random.default_rng(3)
            x0, y0, c = 760, WY - 72, 36
            for i in range(4):
                for j in range(4):
                    a = int(70 + 150 * rng.random())
                    d.rectangle(((x0 + j * c) * SS, (y0 + i * c) * SS, (x0 + j * c + c - 4) * SS,
                                 (y0 + i * c + c - 4) * SS), fill=(*RED, a))
            arrow(d, [(PR[2] + 6, WY), (x0 - 10, WY)], RED)
            text(d, (x0, y0 + 4 * c + 10), "next view's features", "label", INK)
            text(d, (x0, y0 + 4 * c + 31), "a vector, not an image", "note", MUTED)
        show(1.8, features)

        def appearance(L, d):
            x0, y0 = 1000, WY - 62
            for k in range(3):
                d.rounded_rectangle(((x0 + 16 - 8 * k) * SS, (y0 + 8 * k) * SS, (x0 + 136 - 8 * k) * SS,
                                     (y0 + 100 + 8 * k) * SS), radius=6 * SS, fill=(*TILE, 255),
                                    outline=(*mix(RULE, RED, 0.35), 255), width=SS)
            text(d, (x0 + 68 - 8, y0 + 66), "L4", "a_head", mix(FAINT, GOLD, 0.6), "mm")
            text(d, (948, WY), "≈ ?", "a_sym", RED, "mm")
            text(d, (x0 - 16, y0 + 128), "looks like L4?", "label", INK)
            text(d, (x0 - 16, y0 + 149), "vs 1,998 training frames near L4", "note", MUTED)
        show(2.3, appearance)
        # the representative atlas, bottom row
        AY = 628
        show(2.9, lambda L, d: (text(d, (530, 452), "Representative atlas", "a_head", BLUE),
                                text(d, (530 + d.textlength("Representative atlas", font=F["a_head"]) / SS + 10, 454),
                                     "predicts where it will be", "a_sub", MUTED)))
        MH = (530, AY - 40, 700, AY + 40)
        show(3.1, lambda L, d: (arrow(d, [(ENC[2] + 4, 442), (500, 442), (500, AY), (MH[0] - 6, AY)], BLUE),
                                box(d, *MH, "metric head", "distance = millimetres", BLUE)))
        MP = (760, AY - 120)
        show(3.6, lambda L, d: (arrow(d, [(MH[2] + 6, AY), (MP[0] - 10, AY)], BLUE),
                                picture(L, atlas_map, MP[0], MP[1], "32 matched atlas frames",
                                        "its guesses of where it is; ring: the probe")))

        def position(L, d):
            x0 = 1000
            arrow(d, [(MP[0] + map_small[0] + 8, AY), (x0 - 8, AY)], BLUE)
            box(d, x0, AY - 40, x0 + 176, AY + 40, "how far from L4?", "guesses + robot motion", BLUE)
        show(4.2, position)
        # the shared planner and the step
        PL = (1206, 392, 1416, 472)

        def planner(L, d):
            arrow(d, [(1136, WY), (1311, WY), (1311, PL[1] - 6)], RED)
            arrow(d, [(1176, AY), (1311, AY), (1311, PL[3] + 6)], BLUE)
            box(d, *PL, "same CEM planner", "picks the best of 300 moves", FAINT)
        show(4.8, planner)

        def takeaway(L, d):
            d.line((70 * SS, 842 * SS, (W - 70) * SS, 842 * SS), fill=(*RULE, 255), width=SS)
            text(d, (70, 858), "L3, L4 and L5 look alike in ultrasound, so a goal set by appearance is often "
                 "met in the wrong place.", "a_take", INK)
            text(d, (70, 888), "Ends on the right vertebra, 83 unseen patients:  world model 30.9 %  ·  "
                 "representative atlas 62.7 %", "a_sub", MUTED)
        show(5.6, takeaway)
        return img.convert("RGB").resize((W, H), Image.LANCZOS)

    def frame(t: float) -> np.ndarray:
        """Act 1, the scene full width; act 2, the architecture slides over it; act 3, it slides away
        from the scene and the panel."""
        if t < AB[0]:
            return np.asarray(lit(sim_render(t)))
        if t < AB[1]:
            pic = lit(sim_render(t))
            pic.paste(arch(0.0), (round(W * (1 - smoother((t - AB[0]) / (AB[1] - AB[0])))), 0))
            return np.asarray(pic)
        if t < BC[0]:
            return np.asarray(arch(t - AB[1]))
        if t < BC[1]:
            pic = card(t)
            pic.paste(arch(BC[0] - AB[1]), (-round(W * smoother((t - BC[0]) / (BC[1] - BC[0]))), 0))
            return np.asarray(pic)
        return np.asarray(card(t))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        Image.fromarray(frame(args.still)).save(args.out.with_suffix(".jpg"), quality=92)
        print(f"wrote {args.out.with_suffix('.jpg')}")
        return
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = args.out.with_suffix(".mp4")
    poster = round((SECONDS - 0.6) * FPS)
    if args.frames_dir is not None:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_frames):
            if args.shard and i % args.shard[1] != args.shard[0]:
                continue
            png = args.frames_dir / f"{i:04d}.png"
            if not png.exists():
                tmp = png.with_suffix(".tmp.png")
                Image.fromarray(frame(i / FPS)).save(tmp)
                tmp.rename(png)                       # atomic: a frame that exists is complete
        if args.shard:
            return
        Image.open(args.frames_dir / f"{poster:04d}.png").convert("RGB").save(args.out.with_suffix(".jpg"), quality=92)
        src = ["-framerate", str(FPS), "-i", str(args.frames_dir / "%04d.png")]
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", *src, "-c:v", "libx264", "-crf", "19", "-preset",
                        "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    else:
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19",
                                 "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                stdin=subprocess.PIPE)
        for i in range(n_frames):
            f = frame(i / FPS)
            proc.stdin.write(f.tobytes())
            if i == poster:
                Image.fromarray(f).save(args.out.with_suffix(".jpg"), quality=92)
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(out), "-vf", "scale=960:600:flags=lanczos",
                    "-c:v", "libx264", "-crf", "22", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out.with_name(out.stem + "-sd.mp4"))], check=True)
    print(f"wrote {out} and {out.stem}-sd.mp4")


if __name__ == "__main__":
    main()
