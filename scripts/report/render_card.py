#!/usr/bin/env python
"""The homepage card and the README video: the representative atlas navigating in simulation.

    <python with pyvista> scripts/report/render_card.py --episodes results/episodes \\
        --font Regular.ttf Semibold.ttf --frames-dir frames --out card

A 1472 x 920 loop. On the left, a test patient the models never saw, built from its CT (L4 in
gold, the target plane outlined), and an FR3 holding the probe, the whole arm in view while the
camera moves slowly in. The representative atlas's recorded episode plays from its start towards
L4, one step and then a pause, the way the real robot moves. On the right, read from the logs of
that episode and of the world model's from the same start, at every step:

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
SPLIT = (0.4, 1.3)                   # s: the panel slides in ...
DOLLY = (0.0, 2.0)                   # s: ... while the camera moves in
SIM = (1.6, 7.9)                     # s: the logged steps play
STEP_S, MOVE = 0.30, 0.72            # s per logged step; the share of it spent moving (then a pause)
CAM_END = 9.2                        # s: the camera's drift ends; the last state is held
SECONDS = 10.2
REACH = 30.0                         # mm: the reach radius of the evaluation
LUMBAR = ("L1", "L2", "L3", "L4", "L5")
BG, PANEL, TILE = (20, 25, 34), (27, 33, 44), (10, 13, 18)
INK, MUTED, FAINT, GRID, RULE = (236, 239, 244), (160, 167, 180), (120, 128, 142), (50, 57, 71), (64, 71, 86)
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

    def state_at(t: float) -> float:
        """Step, then pause: the continuous state index at time t."""
        u = max(0.0, t - SIM[0]) / STEP_S
        i = int(u)
        if i >= n_show - 1:
            return float(n_show - 1)
        return i + float(smooth(min(1.0, (u - i) / MOVE)))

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

    # the spine map: both probes' true paths on this patient's L1-L5
    smap = SpineMap(args.patient, ep["mu"], ep["scale"])
    paths = {"atlas": smap.px(smap.mm_of_world(ep["pose"][:n_show, :3, 3])),
             "wm": smap.px(smap.mm_of_world(wm["pose"][:n_show, :3, 3]))}

    def camera(t: float):
        """Slowly in from a three-quarter view that keeps the whole arm, the spine and L4 in frame."""
        u = smoother((t - DOLLY[0]) / (DOLLY[1] - DOLLY[0]))
        v = smoother((t - DOLLY[1]) / (CAM_END - DOLLY[1]))
        az = -34 + 10 * u + 5 * v
        el = 30 + 4 * u + 1 * v
        dist = 2300 - 500 * u - 80 * v
        focal = np.array([400.0, 0.0, 560.0]) + u * np.array([20.0, 10.0, 30.0])
        a, e = math.radians(az), math.radians(el)
        pos = focal + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        return pos, focal, (0.0, 0.0, 1.0)

    reg, bold = (str(f) for f in args.font)
    F = {k: ImageFont.truetype(bold if b else reg, px * SS) for k, (px, b) in {
        "title": (21, True), "sub": (15, False), "label": (15, False), "note": (13, False),
        "big": (46, True), "unit": (20, False), "tick": (13, False)}.items()}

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

    vig = vignette((W, H), 0.12)

    def sim_render(t: float) -> Image.Image:
        i = min(round(t * FPS), n_frames - 1)
        cached = args.sim_cache / f"{i:04d}.png" if args.sim_cache else None
        if cached is not None and cached.exists():
            return Image.open(cached).convert("RGB")
        s = state_at(t)
        k = int(s)
        path = np.vstack([P[: k + 1, :3, 3], pose_at(s)[None, :3, 3]]) if s > 0 else None
        stage.set_state(pose_at(s), ep["frame"][k], path, q=joint[i])
        stage.glow(float(smoother((t - t_reach) / 0.5)))
        stage.camera(*camera(min(t, CAM_END)))
        img = Image.fromarray((np.asarray(stage.render(), np.float32) * vig).astype(np.uint8))
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            img.save(cached.with_suffix(".tmp.png"))
            cached.with_suffix(".tmp.png").rename(cached)
        return img

    def frame(t: float) -> np.ndarray:
        a = float(smoother((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0])))
        pic = Image.new("RGB", (W, H), BG)
        sim = sim_render(t)
        sim_w = round(W - a * (COL + GAP))
        pic.paste(sim.crop(((W - sim_w) // 2, 0, (W - sim_w) // 2 + sim_w, H)), (0, 0))
        if a > 0:
            pic.paste(panel(t), (round(W - a * COL), 0))
        fade = float(min(1.0, smoother(t / 0.4), smoother((SECONDS - t) / 0.5)))
        return (np.asarray(pic, float) * fade).astype(np.uint8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        Image.fromarray(frame(args.still)).save(args.out.with_suffix(".jpg"), quality=92)
        print(f"wrote {args.out.with_suffix('.jpg')}")
        return
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = args.out.with_suffix(".mp4")
    poster = round(8.4 * FPS)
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
