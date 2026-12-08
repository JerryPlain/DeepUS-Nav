#!/usr/bin/env python
"""The homepage card: the same controller scanning in simulation and on the real robot.

    <python with pyvista> scripts/report/render_card.py --episodes results/episodes \\
        --phone real_robot/runs/camera/real_deployment_atlas.mp4 \\
        --console real_robot/runs/atlas/<run>.mp4 --font Regular.ttf Semibold.ttf --out card

A 1472 x 920 loop, two halves side by side:

- **simulation** (left): the representative atlas's logged episode on an unseen test patient,
  with the B-mode frame it was given at each step. An FR3 holds the probe: the navigation
  simulator moves the probe directly, so the arm is display only, placed by inverse kinematics
  (``_fr3.py``) at each logged probe pose and interpolated between them (``_robot_scene.py``);
- **real robot** (right): the phone video of the representative atlas's phantom run, with the
  scanner's live B-mode of that run (cropped from the console's screen recording, image only).

Writes ``<out>.mp4`` (1472 x 920, 30 fps), ``<out>-sd.mp4`` (960 x 600) and a still
``<out>.jpg``. ``--frames-dir`` keeps every frame as a PNG and skips those already there, so an
interrupted render resumes. Every B-mode frame is a logged step; between two logged poses the
probe moves on a straight line (positions) and a slerp (orientations). The real half plays the
recordings at one speed-up and is not claimed frame-synchronous with the simulation.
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

from render_trailer import CONSOLE_US, build_scene, goal_pose, load_episode, smoother, video_frames
from _robot_scene import RobotStage

W, H, GAP = 1472, 920, 6
SECONDS, FPS = 10.0, 30
PLAY = (0.5, 9.2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--policy", default="retrieval_single_cem")
    ap.add_argument("--phone", type=Path, required=True)
    ap.add_argument("--console", type=Path, required=True)
    ap.add_argument("--run-seconds", type=float, default=100.0, help="length of the real run shown")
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

    half = (W - GAP) // 2
    ep = load_episode(args.episodes / f"{args.policy}__{args.patient}__ep{args.episode}.npz")
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
    gT = goal_pose(args.patient, ep["goal"][0])
    stage = RobotStage(scene, gT, (half, H), fr3_dir=args.fr3)
    n = len(ep["pose"])
    from scipy.spatial.transform import Rotation, Slerp
    slerp = Slerp(np.arange(n), Rotation.from_matrix(ep["pose"][:, :3, :3]))

    def state_at(t: float) -> float:
        """The episode's continuous state index at time t: 0 .. n - 1 over PLAY."""
        return float(np.clip((t - PLAY[0]) / (PLAY[1] - PLAY[0]), 0.0, 1.0) * (n - 1))

    def pose_at(s_: float) -> np.ndarray:
        i = min(int(s_), n - 2)
        f = s_ - i
        T = np.eye(4)
        T[:3, :3] = slerp([s_]).as_matrix()[0]
        T[:3, 3] = (1 - f) * ep["pose"][i, :3, 3] + f * ep["pose"][i + 1, :3, 3]
        return T

    # the arm for every frame, in order, each IK warm-started from the previous one
    n_frames = round(SECONDS * FPS)
    joint = []
    worst = 0.0
    for i in range(n_frames):
        q, pe, _ = stage.solve(pose_at(state_at(i / FPS)))
        joint.append(q)
        worst = max(worst, pe)
    print(f"IK: worst probe-position error {worst:.2f} mm over {n_frames} frames")
    focal = np.array([360.0, 0.0, 420.0])

    def camera(t: float):
        u = smoother(t / SECONDS)
        az, el, dist = math.radians(-46 + 20 * u), math.radians(27 + 4 * u), 1560 - 110 * u
        pos = focal + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        return pos, focal, (0.0, 0.0, 1.0)

    speed = args.run_seconds / (PLAY[1] - PLAY[0])
    reg, bold = (str(f) for f in args.font)
    label = ImageFont.truetype(bold, 26)
    small = ImageFont.truetype(reg, 17)
    phone, phone_fps = video_frames(args.phone, (half, H), stride_s=speed / FPS)
    iw = 300
    ih = round(iw * (CONSOLE_US[3] - CONSOLE_US[1]) / (CONSOLE_US[2] - CONSOLE_US[0]))
    live, live_fps = video_frames(args.console, (iw, ih), CONSOLE_US, stride_s=speed / FPS)

    def clip(frames, fps, t):
        i = int(max(0.0, t - PLAY[0]) * speed * fps)
        return frames[min(i, len(frames) - 1)]

    def sim_bmode(k: int) -> Image.Image:
        f = np.asarray(ep["frame"][k], float)
        g = np.clip(f / max(np.percentile(f, 99.5), 1.0), 0, 1) ** 0.8
        return Image.fromarray((g * 255).astype(np.uint8)).convert("RGB").resize((225, 300), Image.LANCZOS)

    def inset(pic, img, x, y):
        d = ImageDraw.Draw(pic)
        d.rectangle((x - 2, y - 2, x + img.width + 1, y + img.height + 1), fill=(10, 12, 16))
        pic.paste(img, (x, y))
        d.rectangle((x - 2, y - 2, x + img.width + 1, y + img.height + 1), outline=(200, 206, 216), width=1)

    def frame(t: float) -> np.ndarray:
        s_ = state_at(t)
        k = int(s_)                                  # the last logged state reached
        path = np.vstack([ep["pose"][: k + 1, :3, 3], pose_at(s_)[None, :3, 3]])
        stage.set_state(pose_at(s_), ep["frame"][k], path, q=joint[min(round(t * FPS), n_frames - 1)])
        stage.camera(*camera(t))
        sim = stage.render()
        pic = Image.new("RGB", (W, H), (8, 10, 14))
        pic.paste(sim, (0, 0))
        pic.paste(Image.fromarray(clip(phone, phone_fps, t)), (half + GAP, 0))
        inset(pic, sim_bmode(k), 30, H - 300 - 30)
        inset(pic, Image.fromarray(clip(live, live_fps, t)), W - iw - 30, H - ih - 30)
        d = ImageDraw.Draw(pic)
        for x, head, sub in ((30, "simulation", "an unseen CT patient"),
                             (half + GAP + 30, "real robot", f"lumbar phantom · {speed:.0f}× speed")):
            d.text((x + 1, 27), head, font=label, fill=(0, 0, 0))
            d.text((x, 26), head, font=label, fill=(240, 242, 246))
            d.text((x + 1, 63), sub, font=small, fill=(0, 0, 0))
            d.text((x, 62), sub, font=small, fill=(214, 220, 230))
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
    poster = round(6.0 * FPS)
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
