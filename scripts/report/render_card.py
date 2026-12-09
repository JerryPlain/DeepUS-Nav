#!/usr/bin/env python
"""The homepage card and the README video: the representative atlas navigating in simulation.

    <python with pyvista> scripts/report/render_card.py --episodes results/episodes \\
        --font Regular.ttf Semibold.ttf --frames-dir frames --out card

A 1472 x 920 loop:

1. **the scene**: a test patient the models never saw, built from its CT (L4 in gold, the target
   plane outlined), and an FR3 holding the probe. The camera circles it once.
2. **navigation**: the camera moves in on the probe and the spine, and the representative atlas's
   logged episode plays from its start towards L4. Beside it: the B-mode frame it was given at each
   step, its distance to the goal, and the world model's distance from the same start. Once the
   logged distance is within 30 mm, L4 and the target plane light up; the last state is held.

The probe moves the way the real robot does, one step and then a pause, through the logged poses.
The simulator moves the probe directly, so the FR3 is display only: ``_fr3.py`` places it by inverse
kinematics so that its probe sits at each pose (within 0.05 mm), and between two logged poses the
probe moves on a straight line and a slerp (``_robot_scene.py``). Also display only: colours,
lights, the vignette, the camera and the panel's layout.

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

from render_trailer import build_scene, goal_pose, load_episode, smooth, smoother

W, H, GAP = 1472, 920, 8
LEFT = 820                           # the scene on the left, the panel on the right
COL = W - LEFT - GAP
FPS = 30
SS = 2                               # the panels are drawn at 2x and downsampled: smooth lines
ORBIT = (0.0, 3.8)                   # s: the camera circles the scene once
SPLIT = (3.8, 4.6)                   # s: the panel slides in ...
DOLLY = (3.8, 5.3)                   # s: ... while the camera moves in on the probe
SIM = (5.0, 11.3)                    # s: the logged steps play
STEP_S, MOVE = 0.30, 0.72            # s per logged step; the share of it spent moving (then a pause)
CAM_END = 12.4                       # s: the camera's drift ends; the last state is held
SECONDS = 13.4
REACH = 30.0                         # mm: the reach radius of the evaluation
BG, PANEL = (9, 11, 15), (12, 15, 21)
INK, MUTED, FAINT, GRID = (230, 233, 240), (138, 145, 158), (92, 98, 110), (30, 34, 43)
BLUE, RED, GOLD = (96, 152, 218), (238, 102, 119), (226, 180, 78)
FOCAL = np.array([330.0, 0.0, 430.0])


def vignette(size: tuple[int, int], strength: float) -> np.ndarray:
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((x - w / 2) / (0.62 * w), (y - h / 2) / (0.62 * h))
    return (1.0 - strength * smooth(r - 0.45))[..., None].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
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
                         "(clear it when the scene or the camera changes)")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="with --frames-dir: render only frames i with i %% N == K, then stop (no video), so "
                         "several processes can share a render; a run without --shard finishes it")
    args = ap.parse_args()

    from _robot_scene import RobotStage
    from scipy.spatial.transform import Rotation, Slerp

    ep = load_episode(args.episodes / f"{args.policy}__{args.patient}__ep{args.episode}.npz")
    wm = load_episode(args.episodes / f"{args.wm_policy}__{args.patient}__ep{args.episode}.npz")
    if not np.allclose(ep["pose"][0], wm["pose"][0], atol=1e-6):
        raise SystemExit("the two episodes do not share their start pose")
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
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
    sim_frames = n_frames
    joint, worst = [], 0.0
    for i in range(sim_frames):
        q, pe, _ = stage.solve(pose_at(state_at(i / FPS)))
        joint.append(q)
        worst = max(worst, pe)
    print(f"IK: worst probe-position error {worst:.2f} mm; logged steps 0-{n_show - 1} "
          f"(error {ep['err'][0]:.0f} -> {ep['err'][n_show - 1]:.0f} mm; within {REACH:.0f} mm from step "
          f"{within[0] if len(within) else '-'})", flush=True)

    # where the camera moves in to: between the start and the goal, a little below the skin
    close = 0.5 * (stage.world(P[0, :3, 3]) + stage.world(gT[:3, 3])) - np.array([0.0, 0.0, 35.0])

    def camera(t: float):
        """One full turn; then in on the probe and the spine; then a slow drift while it navigates."""
        if t < ORBIT[1]:
            u = smoother(t / ORBIT[1])
            az, el, dist, focal = -40 - 360 * (1 - u), 36 - 12 * u, 2650 - 550 * u, FOCAL
        else:
            u = smoother((t - DOLLY[0]) / (DOLLY[1] - DOLLY[0]))
            v = smoother((t - DOLLY[1]) / (CAM_END - DOLLY[1]))
            az, el, dist = -40 + 10 * u + 12 * v, 24 + 10 * u + 2 * v, 2100 - 1180 * u - 90 * v
            focal = FOCAL + u * (close - FOCAL)
        a, e = math.radians(az), math.radians(el)
        pos = focal + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        return pos, focal, (0.0, 0.0, 1.0)

    reg, bold = (str(f) for f in args.font)

    def font(path, px):
        return ImageFont.truetype(path, px * SS)

    F = {"label": ImageFont.truetype(bold, 26), "small": ImageFont.truetype(reg, 17),
         "head": font(reg, 19), "big": font(bold, 64), "unit": font(reg, 24), "mid": font(bold, 30),
         "text": font(reg, 17), "tiny": font(reg, 15)}
    vig_sim = vignette((W, H), 0.45)

    def tag(pic: Image.Image, x: int, head: str, sub: str) -> None:
        d = ImageDraw.Draw(pic)
        for dx, fill_h, fill_s in ((1, (0, 0, 0), (0, 0, 0)), (0, (240, 242, 246), (214, 220, 230))):
            d.text((x + dx, 26 + dx), head, font=F["label"], fill=fill_h)
            d.text((x + dx, 62 + dx), sub, font=F["small"], fill=fill_s)

    # ---- drawing at SS x: every coordinate below is in final pixels, scaled on the way in
    def dot(d, x, y, r, c):
        d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=c)

    def text(d, xy, s, f, c, anchor="la"):
        d.text((xy[0] * SS, xy[1] * SS), s, font=F[f], fill=c, anchor=anchor)

    def number(d, x, y, value: float, c, unit="mm"):
        s = f"{value:.1f}"
        text(d, (x, y), s, "big", c)
        w = d.textlength(s, font=F["big"]) / SS
        text(d, (x + w + 8, y + 34), unit, "unit", c)

    def mix(a, b, t):
        return tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b))

    def plot(img: Image.Image, box, xmax, ymax, series, xlabel, glow=0.0, marker=None) -> Image.Image:
        """Axes, the reach band and the curves so far. series: [(xs, ys, colour, width, fill)]."""
        x0, y0, x1, y1 = box
        X = lambda v: (x0 + (x1 - x0) * v / xmax) * SS                  # noqa: E731
        Y = lambda v: (y1 - (y1 - y0) * min(v, ymax) / ymax) * SS       # noqa: E731
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        o = ImageDraw.Draw(over)
        o.rectangle((x0 * SS, Y(REACH), x1 * SS, y1 * SS), fill=(*GOLD, int(5 + 16 * glow)))
        for xs, ys, c, w, fill in series:
            if fill and len(xs) > 1:
                pts = [(X(a), Y(b)) for a, b in zip(xs, ys)]
                o.polygon(pts + [(pts[-1][0], y1 * SS), (pts[0][0], y1 * SS)], fill=(*c, 40))
        img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
        d = ImageDraw.Draw(img)
        for v in range(0, int(ymax) + 1, 20):
            d.line((x0 * SS, Y(v), x1 * SS, Y(v)), fill=GRID, width=SS)
            text(d, (x0 - 12, Y(v) / SS), f"{v}", "tiny", FAINT, "rm")
        gold = mix((150, 124, 66), GOLD, glow)
        for xx in np.arange(x0, x1, 10):
            d.line((xx * SS, Y(REACH), (xx + 5) * SS, Y(REACH)), fill=gold, width=SS)
        text(d, (x1, Y(REACH) / SS - 6), f"within {REACH:.0f} mm", "tiny", gold, "rb")
        text(d, (x0, y1 + 10), "0", "tiny", FAINT)
        text(d, (x1, y1 + 10), xlabel, "tiny", FAINT, "ra")
        for xs, ys, c, w, _ in series:
            if len(xs) > 1:
                d.line([(X(a), Y(b)) for a, b in zip(xs, ys)], fill=c, width=w * SS, joint="curve")
        for xs, ys, c, w, _ in series:
            if len(xs):
                halo = Image.new("RGBA", img.size, (0, 0, 0, 0))
                ImageDraw.Draw(halo).ellipse((X(xs[-1]) - 11 * SS, Y(ys[-1]) - 11 * SS,
                                              X(xs[-1]) + 11 * SS, Y(ys[-1]) + 11 * SS), fill=(*c, 60))
                img = Image.alpha_composite(img.convert("RGBA"), halo).convert("RGB")
                d = ImageDraw.Draw(img)
                dot(d, X(xs[-1]) / SS, Y(ys[-1]) / SS, w + 2.5, c)
        if marker is not None:
            mx, my = marker
            d.ellipse((X(mx) - 7 * SS, Y(my) - 7 * SS, X(mx) + 7 * SS, Y(my) + 7 * SS), outline=GOLD, width=2 * SS)
        return img

    def partial(values: np.ndarray, s: float):
        """A logged series up to the continuous index s (the last point interpolated)."""
        k = int(s)
        xs = list(range(k + 1))
        ys = [float(v) for v in values[: k + 1]]
        if s > k and k + 1 < len(values):
            xs.append(s)
            ys.append(float(values[k] + (s - k) * (values[k + 1] - values[k])))
        return xs, ys

    # ---- one panel for both acts: the image top left, the numbers top right, the curve below
    BOX = (32, 80, 332, 480)                          # the B-mode at exactly 2x, 300 x 400
    NX = 366                                          # the numbers
    CURVE = (72, 566, COL - 32, 846)
    ymax_sim = 10 * math.ceil(max(ep["err"][:n_show].max(), wm["err"][:n_show].max()) / 10 + 0.5)

    def frame_panel(title, right, caption, value, unit_label, g, extra, curve_args, legend, image):
        img = Image.new("RGB", (COL * SS, H * SS), PANEL)
        d = ImageDraw.Draw(img)
        dot(d, 38, 46, 6, BLUE)
        text(d, (54, 34), title, "head", INK)
        text(d, (COL - 32, 36), right, "text", MUTED, "ra")
        d.rectangle(tuple(v * SS for v in BOX), fill=(7, 9, 12))
        text(d, (BOX[0], BOX[3] + 12), caption, "tiny", FAINT)
        number(d, NX, BOX[1] - 6, value, mix(BLUE, GOLD, g))
        text(d, (NX, BOX[1] + 80), unit_label, "text", MUTED)
        text(d, (NX, BOX[1] + 104), "lower is better", "tiny", FAINT)
        extra(d)
        img = plot(img, CURVE, *curve_args[:4], glow=g, marker=curve_args[4])
        d = ImageDraw.Draw(img)
        x = CURVE[0]
        for name, c in legend:
            dot(d, x + 5, H - 34, 5, c)
            text(d, (x + 18, H - 45), name, "tiny", INK)
            x += 26 + d.textlength(name, font=F["tiny"]) / SS + 28
        img = img.resize((COL, H), Image.LANCZOS)
        bw, bh = BOX[2] - BOX[0], BOX[3] - BOX[1]
        img.paste(image, (BOX[0] + (bw - image.width) // 2, BOX[1] + (bh - image.height) // 2))
        ImageDraw.Draw(img).rectangle((BOX[0] - 1, BOX[1] - 1, BOX[2], BOX[3]), outline=(48, 53, 64))
        return img

    def sim_panel(t: float) -> Image.Image:
        s = state_at(t)
        k = int(s)
        g = float(smoother((t - t_reach) / 0.5))
        f = np.asarray(ep["frame"][k], float)
        b = np.clip(f / max(np.percentile(f, 99.5), 1.0), 0, 1) ** 0.8
        tile = Image.fromarray((b * 255).astype(np.uint8)).convert("RGB").resize((300, 400), Image.NEAREST)

        def extra(d):
            dot(d, NX + 6, BOX[1] + 172, 5, RED)
            text(d, (NX + 20, BOX[1] + 161), "world model, same start", "tiny", MUTED)
            text(d, (NX, BOX[1] + 186), f"{float(wm['err'][k]):.1f} mm", "mid", RED)
            if g > 0:                         # the moment the logged distance came within reach
                text(d, (NX, BOX[1] + 251), f"within {REACH:.0f} mm", "tiny", mix(PANEL, GOLD, g))
                text(d, (NX, BOX[1] + 276), f"step {within[0]}", "mid", mix(PANEL, GOLD, g))

        a_xs, a_ys = partial(ep["err"][:n_show], s)
        w_xs, w_ys = partial(wm["err"][:n_show], s)
        return frame_panel("representative atlas", f"simulation  ·  step {k}",
                           "what the probe sees  ·  simulated B-mode", float(ep["err"][k]), "to the L4 plane",
                           g, extra, (n_show - 1, ymax_sim, [(w_xs, w_ys, RED, 2, False), (a_xs, a_ys, BLUE, 3, True)],
                                      f"step {n_show - 1}", None),
                           [("representative atlas", BLUE), ("world model, same start", RED)], tile)

    def sim_render(t: float) -> Image.Image:
        i = min(round(t * FPS), sim_frames - 1)
        cached = args.sim_cache / f"{i:04d}.png" if args.sim_cache else None
        if cached is not None and cached.exists():
            return Image.open(cached).convert("RGB")
        s = state_at(t)
        k = int(s)
        path = np.vstack([P[: k + 1, :3, 3], pose_at(s)[None, :3, 3]]) if s > 0 else None
        stage.set_state(pose_at(s), ep["frame"][k], path, q=joint[i])
        stage.glow(float(smoother((t - t_reach) / 0.5)))
        stage.camera(*camera(min(t, CAM_END)))
        img = Image.fromarray((np.asarray(stage.render(), np.float32) * vig_sim).astype(np.uint8))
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
        sim = sim.crop(((W - sim_w) // 2, 0, (W - sim_w) // 2 + sim_w, H))
        tag(sim, 32, "simulation", "an unseen CT patient")
        pic.paste(sim, (0, 0))
        if a > 0:
            pic.paste(sim_panel(t), (round(W - a * COL), 0))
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
    poster = round(11.6 * FPS)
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
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", *src, "-c:v", "libx264", "-crf", "20", "-preset",
                        "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    else:
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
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
                    "-c:v", "libx264", "-crf", "23", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out.with_name(out.stem + "-sd.mp4"))], check=True)
    print(f"wrote {out} and {out.stem}-sd.mp4")


if __name__ == "__main__":
    main()
