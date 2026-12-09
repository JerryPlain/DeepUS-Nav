#!/usr/bin/env python
"""The homepage card and the README video: the controller in simulation, then on the real robot.

    <python with pyvista> scripts/report/render_card.py --episodes results/episodes \\
        --phone real_robot/runs/camera/real_deployment_atlas.mp4 \\
        --console real_robot/runs/atlas/<run>.mp4 --font Regular.ttf Semibold.ttf \\
        --frames-dir frames --out card

A 1472 x 920 loop in three parts:

1. **the scene**: a test patient the models never saw, built from its CT (L4 in gold, the target
   plane outlined), and an FR3 holding the probe. The camera circles it once.
2. **simulation**: the representative atlas's logged episode plays from its start towards L4; on
   the right, the B-mode frame it was given at each step and its distance to the goal, with the
   world model's distance from the same start beside it. The probe moves the way the real robot
   does, one step and then a pause, through the logged poses. The simulator moves the probe
   directly, so the FR3 is display only: ``_fr3.py`` places it by inverse kinematics so that its
   probe sits at each pose (within 0.05 mm), and between two logged poses the probe moves on a
   straight line and a slerp (``_robot_scene.py``).
3. **real robot**, sliding in: the phone video of the representative atlas's phantom run (the
   whole frame: the arm, the scanner and the lumbar phantom); on the right, the scanner's live
   B-mode of that run (cropped from the console's screen recording, the image only) and the
   distance to L4 along the spine from the run's log. Video, recording and log play at one
   speed-up from their starts; they were recorded separately and are not claimed frame-synchronous.

Writes ``<out>.mp4`` (1472 x 920, 30 fps), ``<out>-sd.mp4`` (960 x 600) and a still ``<out>.jpg``.
``--frames-dir`` keeps every frame as a PNG and skips those already there, so an interrupted render
resumes; ``--shard K N`` lets several processes share it.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_trailer import CONSOLE_US, build_scene, goal_pose, load_episode, smooth, smoother, video_frames

W, H, GAP = 1472, 920, 8
COL = 560                            # the panel beside the simulation
FPS = 30
ORBIT = (0.0, 3.8)                   # s: the camera circles the scene once
SPLIT = (3.8, 4.5)                   # s: the panel slides in
SIM = (4.6, 10.9)                    # s: the logged steps play
STEP_S, MOVE = 0.30, 0.72            # s per logged step; the share of it spent moving (then a pause)
WIPE = (11.2, 11.9)                  # s: the real robot slides in
REAL_SPEED = 14.0                    # the real run, its video and its log, sped up
SECONDS = 19.2
BG, PANEL = (9, 11, 15), (13, 16, 22)
INK, MUTED, GRID = (226, 230, 238), (140, 146, 158), (34, 38, 47)
ATLAS_RGB, WM_RGB = (68, 119, 170), (238, 102, 119)
FOCAL = np.array([330.0, 0.0, 430.0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--policy", default="retrieval_single_cem")
    ap.add_argument("--wm-policy", default="atlas_goal_image", help="the world model, for its distance curve")
    ap.add_argument("--phone", type=Path, required=True)
    ap.add_argument("--console", type=Path, required=True)
    ap.add_argument("--run", type=Path,
                    default=Path("real_robot/runs/atlas/20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.csv"),
                    help="the real run's log")
    ap.add_argument("--font", type=Path, nargs=2, required=True, metavar=("REGULAR", "BOLD"))
    ap.add_argument("--out", type=Path, default=Path("card"))
    ap.add_argument("--still", type=float, default=None)
    ap.add_argument("--fr3", type=Path, default=None,
                    help="MuJoCo Menagerie's franka_fr3 folder (default third_party/mujoco_menagerie/franka_fr3)")
    ap.add_argument("--frames-dir", type=Path, default=None, help="keep the frames here; resume from them")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="with --frames-dir: render only frames i with i %% N == K, then stop (no video), so "
                         "several processes can share a render; a run without --shard finishes it")
    args = ap.parse_args()

    from _robot_scene import RobotStage
    from scipy.spatial.transform import Rotation, Slerp
    sys.path.insert(0, str(ROOT / "real_robot" / "rus_wm"))
    from plot_real_robot import errors as run_errors

    ep = load_episode(args.episodes / f"{args.policy}__{args.patient}__ep{args.episode}.npz")
    wm = load_episode(args.episodes / f"{args.wm_policy}__{args.patient}__ep{args.episode}.npz")
    if not np.allclose(ep["pose"][0], wm["pose"][0], atol=1e-6):
        raise SystemExit("the two episodes do not share their start pose")
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
    gT = goal_pose(args.patient, ep["goal"][0])
    stage = RobotStage(scene, gT, (W, H), fr3_dir=args.fr3)
    n_show = int((SIM[1] - SIM[0]) / STEP_S) + 1       # logged states shown: 0 .. n_show - 1
    P = ep["pose"][:n_show]
    slerp = Slerp(np.arange(n_show), Rotation.from_matrix(P[:, :3, :3]))
    run = run_errors(ROOT / args.run)
    run_t, run_d = run["t"], np.abs(run["cranio_mm"])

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
    sim_frames = round(WIPE[1] * FPS) + 1
    joint, worst = [], 0.0
    for i in range(sim_frames):
        q, pe, _ = stage.solve(pose_at(state_at(i / FPS)))
        joint.append(q)
        worst = max(worst, pe)
    print(f"IK: worst probe-position error {worst:.2f} mm; logged steps 0-{n_show - 1} "
          f"(error {ep['err'][0]:.0f} -> {ep['err'][n_show - 1]:.0f} mm)", flush=True)

    def camera(t: float):
        """One full turn, easing down onto the side view; then a slow push-in while it navigates."""
        focal = FOCAL
        if t < ORBIT[1]:
            u = smoother(t / ORBIT[1])
            az, el, dist = -40 - 360 * (1 - u), 36 - 12 * u, 2650 - 550 * u
        else:
            u = smoother((t - ORBIT[1]) / (WIPE[1] - ORBIT[1]))
            az, el, dist = -40 + 10 * u, 24 + 5 * u, 2100 - 300 * u
            focal = FOCAL + u * np.array([40.0, 0.0, 10.0])        # towards the spine
        a, e = math.radians(az), math.radians(el)
        pos = focal + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        return pos, focal, (0.0, 0.0, 1.0)

    reg, bold = (str(f) for f in args.font)
    F = {"label": ImageFont.truetype(bold, 26), "small": ImageFont.truetype(reg, 17),
         "head": ImageFont.truetype(reg, 19), "num": ImageFont.truetype(bold, 40),
         "tiny": ImageFont.truetype(reg, 15)}

    def tag(pic: Image.Image, x: int, head: str, sub: str) -> None:
        d = ImageDraw.Draw(pic)
        for dx, fill_h, fill_s in ((1, (0, 0, 0), (0, 0, 0)), (0, (240, 242, 246), (214, 220, 230))):
            d.text((x + dx, 26 + dx), head, font=F["label"], fill=fill_h)
            d.text((x + dx, 62 + dx), sub, font=F["small"], fill=fill_s)

    def heading(d: ImageDraw.ImageDraw, x: int, y: int, text: str, c) -> None:
        d.ellipse((x, y + 6, x + 12, y + 18), fill=c)
        d.text((x + 22, y), text, font=F["head"], fill=INK)

    def curve(d, box, xs_max, ymax, series, xlabel, yref=30.0):
        """Axes and the curves drawn so far: series = [(xs, ys, colour, width)]."""
        x0, y0, x1, y1 = box
        X = lambda v: x0 + (x1 - x0) * v / xs_max                     # noqa: E731
        Y = lambda v: y1 - (y1 - y0) * min(v, ymax) / ymax            # noqa: E731
        for v in range(0, int(ymax) + 1, 20):
            d.line((x0, Y(v), x1, Y(v)), fill=GRID, width=1)
            d.text((x0 - 10, Y(v)), f"{v}", font=F["tiny"], fill=MUTED, anchor="rm")
        d.line((x0, y1, x1, y1), fill=(70, 74, 84), width=1)
        for xx in np.arange(x0, x1, 9):
            d.line((xx, Y(yref), xx + 4, Y(yref)), fill=(150, 126, 70), width=1)
        d.text((x1, Y(yref) - 4), f"{yref:.0f} mm", font=F["tiny"], fill=(170, 144, 82), anchor="rb")
        d.text((x0, y1 + 8), "0", font=F["tiny"], fill=MUTED)
        d.text((x1, y1 + 8), xlabel, font=F["tiny"], fill=MUTED, anchor="ra")
        for xs, ys, c, w in series:
            if len(xs) > 1:
                d.line([(X(a), Y(b)) for a, b in zip(xs, ys)], fill=c, width=w, joint="curve")
            if len(xs):
                r = w + 2
                d.ellipse((X(xs[-1]) - r, Y(ys[-1]) - r, X(xs[-1]) + r, Y(ys[-1]) + r), fill=c)

    def partial(values: np.ndarray, s: float):
        """A logged series up to the continuous index s (the last point interpolated)."""
        k = int(s)
        xs = list(range(k + 1))
        ys = [float(v) for v in values[: k + 1]]
        if s > k and k + 1 < len(values):
            xs.append(s)
            ys.append(float(values[k] + (s - k) * (values[k + 1] - values[k])))
        return xs, ys

    # ---- the simulation's panel: what the probe sees, and the distance so far
    ymax_sim = 10 * math.ceil(max(ep["err"][:n_show].max(), wm["err"][:n_show].max()) / 10 + 0.5)

    def sim_panel(t: float) -> Image.Image:
        s = state_at(t)
        k = int(s)
        pic = Image.new("RGB", (COL, H), PANEL)
        d = ImageDraw.Draw(pic)
        heading(d, 32, 34, "what the probe sees", ATLAS_RGB)
        f = np.asarray(ep["frame"][k], float)
        g = np.clip(f / max(np.percentile(f, 99.5), 1.0), 0, 1) ** 0.8
        img = Image.fromarray((g * 255).astype(np.uint8)).convert("RGB").resize((300, 400), Image.NEAREST)
        fx = (COL - 300) // 2
        pic.paste(img, (fx, 78))
        d.rectangle((fx - 1, 77, fx + 300, 478), outline=(52, 56, 66))
        d.text((32, 506), f"{float(ep['err'][k]):.1f} mm", font=F["num"], fill=ATLAS_RGB)
        d.text((32, 556), "to the L4 plane  ·  lower is better", font=F["small"], fill=MUTED)
        a_xs, a_ys = partial(ep["err"][:n_show], s)
        w_xs, w_ys = partial(wm["err"][:n_show], s)
        curve(d, (70, 612, COL - 28, 838), n_show - 1, ymax_sim,
              [(w_xs, w_ys, WM_RGB, 2), (a_xs, a_ys, ATLAS_RGB, 3)], f"step {n_show - 1}")
        d.ellipse((70, 879, 80, 889), fill=ATLAS_RGB)
        d.text((88, 875), "representative atlas", font=F["tiny"], fill=INK)
        d.ellipse((270, 879, 280, 889), fill=WM_RGB)
        d.text((288, 875), "world model, same start", font=F["tiny"], fill=INK)
        return pic

    # ---- the real robot: the whole phone frame; the live B-mode and the run's distance
    ph_h = H
    ph_w = round(H * 720 / 1280)                      # the phone video is 720 x 1280
    rp_w = W - ph_w - GAP
    us_w = 600
    us_h = round(us_w * (CONSOLE_US[3] - CONSOLE_US[1]) / (CONSOLE_US[2] - CONSOLE_US[0]))
    step = REAL_SPEED / FPS
    clips = {}

    def run_time(t: float) -> float:
        return min(max(0.0, t - WIPE[0]) * REAL_SPEED, float(run_t[-1]))

    def clip(key: str, t: float) -> np.ndarray:
        if not clips:
            clips["phone"] = video_frames(args.phone, (ph_w, ph_h), stride_s=step)
            clips["us"] = video_frames(args.console, (us_w, us_h), CONSOLE_US, stride_s=step)
        frames, fps = clips[key]
        return frames[min(int(run_time(t) * fps), len(frames) - 1)]

    def real_act(t: float) -> Image.Image:
        pic = Image.new("RGB", (W, H), BG)
        pic.paste(Image.fromarray(clip("phone", t)), (0, 0))
        tag(pic, 32, "real robot", f"lumbar phantom  ·  {REAL_SPEED:.0f}× speed")
        panel = Image.new("RGB", (rp_w, H), PANEL)
        d = ImageDraw.Draw(panel)
        heading(d, 40, 34, "live B-mode  ·  Siemens ACUSON Juniper", ATLAS_RGB)
        ux = (rp_w - us_w) // 2
        panel.paste(Image.fromarray(clip("us", t)), (ux, 78))
        tr = run_time(t)
        n = int(np.searchsorted(run_t, tr, side="right"))
        xs, ys = list(run_t[:n]), list(run_d[:n])
        now = ys[-1] if ys else float(run_d[0])
        d.text((40, 78 + us_h + 28), f"{now:.1f} mm", font=F["num"], fill=ATLAS_RGB)
        d.text((40, 78 + us_h + 78), "to L4 along the spine  ·  lower is better", font=F["small"], fill=MUTED)
        ymax = 10 * math.ceil(run_d.max() / 10 + 0.5)
        curve(d, (420, 78 + us_h + 24, rp_w - 40, H - 46), float(run_t[-1]), ymax,
              [(xs, ys, ATLAS_RGB, 3)], f"{run_t[-1]:.0f} s of the run")
        pic.paste(panel, (ph_w + GAP, 0))
        return pic

    def frame(t: float) -> np.ndarray:
        wipe = float(smoother((t - WIPE[0]) / (WIPE[1] - WIPE[0])))
        pic = Image.new("RGB", (W, H), BG)
        if wipe < 1:
            i = min(round(t * FPS), sim_frames - 1)
            s = state_at(t)
            k = int(s)
            path = np.vstack([P[: k + 1, :3, 3], pose_at(s)[None, :3, 3]]) if s > 0 else None
            stage.set_state(pose_at(s), ep["frame"][k], path, q=joint[i])
            stage.camera(*camera(min(t, WIPE[1])))
            sim = stage.render()
            a = float(smoother((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0])))
            sim_w = round(W - a * (COL + GAP))
            sim = sim.crop(((W - sim_w) // 2, 0, (W - sim_w) // 2 + sim_w, H))
            tag(sim, 32, "simulation", "an unseen CT patient")
            pic.paste(sim, (0, 0))
            if a > 0:
                pic.paste(sim_panel(t), (round(W - a * COL), 0))
        if wipe > 0:
            real = real_act(t)
            x = round(W * (1 - wipe))
            pic.paste(real.crop((0, 0, W - x, H)), (x, 0))
            if 0 < wipe < 1:
                ImageDraw.Draw(pic).line((x, 0, x, H), fill=(236, 238, 242), width=2)
        fade = float(min(1.0, smoother(t / 0.4), smoother((SECONDS - t) / 0.4)))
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
