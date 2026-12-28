#!/usr/bin/env python
"""Render the trailer: an unseen patient in simulation, both controllers on an FR3, the real robot.

One take, about 24 s:

    0    - 5.0 s   the simulation: a test patient the models never saw, built from its CT (skin,
                   lumbar spine, L4 in gold, the imaging plane through L4 the probe has to reach),
                   on a couch beside an FR3 holding the probe. The camera circles once.
    5.0  - 18.4 s  both controllers from the same start pose, side by side: the representative
                   atlas (blue) and the world model (red), each on its own copy of the scene. On
                   the right, the B-mode frame each was given and the distance to the goal so far.
    18.4 - 24.4 s  the real robot: phone videos of the two phantom runs, side by side, both at the
                   same speed-up, with each run's live B-mode and its distances along the spine.

``--sim-only`` ends after the simulation, at 19.2 s (the README links that version).

The probe poses, the B-mode frames and the errors are the logged steps of `record_episode.py`;
the numbers and frames shown are those of the last logged step reached. Display-only: the arm
(the simulator moves the probe directly; ``_fr3.py`` places an FR3 by inverse kinematics so that
its probe sits at each logged pose, within 0.05 mm), the probe's motion between two logged poses
(a straight line and a slerp), the couch, colours, lights, shadows, the camera, skin smoothing and
transparency, and the speed-up of the real videos (filmed separately from the console logs, so no
in-video number is claimed to be synchronous).

    <python with pyvista> scripts/report/render_trailer.py --episodes results/episodes \\
        --patient s0940 --episode 1 --real-atlas atlas.mp4 --real-wm world_model.mp4 \\
        --frames-dir frames --out docs/assets/trailer      # --scale 2: 4K;  --preview 2 6 9 14

writes ``<out>.mp4`` (1920 x 1080, or 3840 x 2160 with ``--scale 2``), ``<out>.gif`` (the picture
only, for the README) and a still ``<out>.png``. ``--frames-dir`` keeps every frame and resumes
from it; ``--shard K N`` lets several processes share one render (a run without it finishes it).
The FR3 comes from MuJoCo Menagerie (see ``_fr3.py``).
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: the 1080p layout (pixels); ``--scale 2`` doubles every size for 4K
#: RIGHT = 2 * 300 + 3 * GAP, so each 150 x 200 frame is shown at exactly 2x (4x in 4K), pixel for pixel
BASE = {"W": 1920, "H": 1080, "BAR": 132, "GAP": 14, "RIGHT": 642}
SECONDS = 24.4
ORBIT = 5.0                         # s: the opening orbit
SPLIT = (5.0, 5.8)                  # s: one scene becomes two, the frame column slides in
PLAY = (5.8, 17.8)                  # s: the 81 logged states
REAL = (18.4, 19.0)                 # s: the real robot slides in
REAL_SPEED = 20.0                   # both phone videos, the same speed-up
CAPTIONS = [
    (0.3, 4.9, "a test patient the models never saw, built from its CT: reach the imaging plane through L4"),
    (5.4, 11.4, "same start, same frozen encoder, same planner: only the representation differs"),
    (11.7, 17.9, "each controller sees only its B-mode frame and its own motion; no CT, no registration"),
    (19.1, 24.0, f"moved unchanged to a Franka FR3 on a lumbar phantom: the arm and its live B-mode ({REAL_SPEED:.0f}× speed)"),
]
ATLAS_RGB, WM_RGB, GOLD = (68, 119, 170), (238, 102, 119), (224, 176, 72)
BG_PIC, BG_CANVAS, MUTED = (9, 11, 15), (6, 7, 10), (140, 146, 158)
#: the camera's target (mm, robot world frame), shared by every shot
FOCAL = np.array([360.0, 0.0, 420.0])
# TotalSegmentator v2 label ids
LUMBAR = {"L1": 31, "L2": 30, "L3": 29, "L4": 28, "L5": 27}
CONTEXT = {"T12": 32, "T11": 33, "T10": 34, "S1": 26, "sacrum": 25, "hip_left": 77,
           "hip_right": 78, **{f"rib_{i}": i for i in range(92, 116)}}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


# ---------------------------------------------------------------- the scene --------------------
def bone_mesh(labels: np.ndarray, label_id: int, affine: np.ndarray, sigma: float = 1.0):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    idx = np.argwhere(labels == label_id)
    if len(idx) < 50:
        return None
    lo = np.maximum(idx.min(0) - 4, 0)
    hi = np.minimum(idx.max(0) + 5, labels.shape)
    sub = gaussian_filter((labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == label_id).astype(float), sigma)
    verts, faces, _, _ = marching_cubes(sub, 0.5)
    world = (verts + lo) @ affine[:3, :3].T + affine[:3, 3]
    return world.astype(np.float32), faces.astype(np.int32)


def skin_mesh(ct: np.ndarray, affine: np.ndarray, k_range: tuple[int, int], stride: int = 2):
    """The body surface from the CT (HU > -350, largest component), cropped along axis 2."""
    from scipy.ndimage import binary_fill_holes, gaussian_filter, label
    from skimage.measure import marching_cubes
    k0, k1 = k_range
    sub = np.asarray(ct[::stride, ::stride, k0:k1:stride]) > -350
    lab, n = label(sub)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        sub = lab == int(np.argmax(sizes))
    for z in range(sub.shape[2]):
        sub[:, :, z] = binary_fill_holes(sub[:, :, z])
    sub = np.pad(sub, 1)
    verts, faces, _, _ = marching_cubes(gaussian_filter(sub.astype(float), 1.2), 0.5)
    vox = (verts - 1) * stride + np.array([0, 0, k0])
    return (vox @ affine[:3, :3].T + affine[:3, 3]).astype(np.float32), faces.astype(np.int32)


def build_scene(pid: str, cache: Path) -> dict:
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k].item() if z[k].dtype == object else z[k] for k in z.files}
    from deepusnav.anatomy.patient import PatientAsset
    p = PatientAsset.load(ROOT / "data/patients" / pid)
    A, labels = p.affine, np.asarray(p.labels)
    meshes = {}
    for name, lid in {**LUMBAR, **CONTEXT}.items():
        m = bone_mesh(labels, lid, A)
        if m is not None:
            meshes[name] = m
    lum = np.argwhere(np.isin(labels, list(LUMBAR.values()) + [25]))
    k0 = max(0, int(lum[:, 2].min()) - 40)
    k1 = min(labels.shape[2], int(lum[:, 2].max()) + 40)
    meshes["skin"] = skin_mesh(np.asarray(p.ct), A, (k0, k1))
    centre = np.vstack([meshes[n][0] for n in LUMBAR if n in meshes]).mean(0)
    z_lo, z_hi = (np.array([[0, 0, k, 1] for k in (k0, k1)]) @ A.T)[:, 2]
    out = {"meshes": meshes, "centre": centre, "crop_z": np.array(sorted([z_lo, z_hi])),
           "l4": p.target("vertebrae_L4").centroid_mm}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{k: np.array(v, dtype=object) if isinstance(v, dict) else v
                                  for k, v in out.items()})
    return out


def goal_pose(pid: str, goal: np.ndarray) -> np.ndarray:
    from deepusnav.anatomy.patient import PatientAsset
    p = PatientAsset.load(ROOT / "data/patients" / pid)
    return np.asarray(p.heightmap.pose(float(goal[0]), float(goal[1]), float(goal[2])), float)


# ---------------------------------------------------------------- inputs -----------------------
def load_episode(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


#: the live-ultrasound image in the operator console's screen recording (2494 x 1400): the
#: scanner's B-mode only, none of the console's text
CONSOLE_US = (330, 125, 1300, 1000)


def video_frames(path: Path, size: tuple[int, int], box=None, stride_s: float = 0.0) -> tuple[list[np.ndarray], float]:
    """The frames of a video, cropped to ``box`` if given, then centre-cropped to ``size``'s
    aspect and resized. With ``stride_s`` only one frame per ``stride_s`` seconds of video is
    kept (decoded all the same), and the returned rate is the kept one."""
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    src = tuple(meta["size"])
    fps = float(meta["fps"])
    out = []
    aspect = size[0] / size[1]
    step = max(1, int(stride_s * fps)) if stride_s else 1
    for n, raw in enumerate(reader):
        if n % step:
            continue
        im = Image.frombytes("RGB", src, raw)
        if box is not None:
            im = im.crop(box)
        w, h = im.size
        if w / h > aspect:
            cw = round(h * aspect)
            im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
        else:
            ch = round(w / aspect)
            im = im.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))
        out.append(np.asarray(im.resize(size, Image.LANCZOS)))
    return out, fps / step


class Motion:
    """One logged episode as a continuous motion: state index s in [0, n-1] -> probe pose."""

    def __init__(self, ep: dict, n: int):
        from scipy.spatial.transform import Rotation, Slerp
        self.P = ep["pose"][:n]
        self.n = n
        self.slerp = Slerp(np.arange(n), Rotation.from_matrix(self.P[:, :3, :3]))

    def pose(self, s: float) -> np.ndarray:
        i = min(int(s), self.n - 2)
        f = s - i
        T = np.eye(4)
        T[:3, :3] = self.slerp([s]).as_matrix()[0]
        T[:3, 3] = (1 - f) * self.P[i, :3, 3] + f * self.P[i + 1, :3, 3]
        return T

    def path(self, s: float) -> np.ndarray:
        k = int(s)
        return np.vstack([self.P[: k + 1, :3, 3], self.pose(s)[None, :3, 3]])


def orbit_camera(az_deg: float, el_deg: float, dist: float):
    a, e = math.radians(az_deg), math.radians(el_deg)
    pos = FOCAL + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return pos, FOCAL, (0.0, 0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--atlas-policy", default="retrieval_single_cem")
    ap.add_argument("--wm-policy", default="atlas_goal_image")
    ap.add_argument("--real-atlas", type=Path, required=True)
    ap.add_argument("--real-wm", type=Path, required=True)
    ap.add_argument("--console-atlas", type=Path, default=None,
                    help="the operator console's screen recording of the atlas run; its live B-mode is shown")
    ap.add_argument("--console-wm", type=Path, default=None, help="the same for the world-model run")
    ap.add_argument("--atlas-run", type=Path,
                    default=Path("real_robot/runs/atlas/20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.csv"))
    ap.add_argument("--wm-run", type=Path, default=Path(
        "real_robot/runs/world_model/20260921_1856__vjepa__wm-greedy-atlas_appearance__step4.5mm_int1.0s__run01.csv"))
    ap.add_argument("--fr3", type=Path, default=None,
                    help="MuJoCo Menagerie's franka_fr3 folder (default third_party/mujoco_menagerie/franka_fr3)")
    ap.add_argument("--out", type=Path, default=Path("docs/assets/trailer"))
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--gif-fps", type=float, default=10.0)
    ap.add_argument("--preview", type=float, nargs="*", default=None)
    ap.add_argument("--still", type=float, default=None, help="write only the frame at this time to <out>.png")
    ap.add_argument("--frames-dir", type=Path, default=None, help="keep the frames here; resume from them")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="with --frames-dir: render only frames i with i %% N == K, then stop (no video), so "
                         "several processes can share a render; a run without --shard finishes it")
    ap.add_argument("--sim-only", action="store_true",
                    help="end after the simulation: no real-robot part (the README's video)")
    ap.add_argument("--font", type=Path, nargs=2, default=None, metavar=("REGULAR", "BOLD"),
                    help="TrueType files for all text, e.g. Source Serif 4 Regular and Semibold "
                         "(github.com/adobe-fonts/source-serif, OFL); default DejaVu Sans")
    args = ap.parse_args()

    from _robot_scene import RobotStage

    S = args.scale
    W, H, BAR, GAP, RIGHT = (BASE[k] * S for k in ("W", "H", "BAR", "GAP", "RIGHT"))
    PH = H - 2 * BAR
    PW = (W - RIGHT - 3 * GAP) // 2                  # one controller's scene
    FPS = args.fps
    seconds = REAL[0] + 0.8 if args.sim_only else SECONDS
    n_frames = round(seconds * FPS)

    eps = {"atlas": load_episode(args.episodes / f"{args.atlas_policy}__{args.patient}__ep{args.episode}.npz"),
           "wm": load_episode(args.episodes / f"{args.wm_policy}__{args.patient}__ep{args.episode}.npz")}
    n_states = min(len(e["pose"]) for e in eps.values())
    if not np.allclose(eps["atlas"]["pose"][0], eps["wm"]["pose"][0], atol=1e-6):
        raise SystemExit("the two episodes do not share their start pose")
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
    gT = goal_pose(args.patient, eps["atlas"]["goal"][0])
    motion = {k: Motion(e, n_states) for k, e in eps.items()}
    rgb = {"atlas": ATLAS_RGB, "wm": WM_RGB}
    wide = RobotStage(scene, gT, (W, PH), fr3_dir=args.fr3, rgb=ATLAS_RGB)
    pair = {k: RobotStage(scene, gT, (PW, PH), fr3_dir=args.fr3, rgb=rgb[k]) for k in eps}

    def state_at(t: float) -> float:
        return float(np.clip((t - PLAY[0]) / (PLAY[1] - PLAY[0]), 0.0, 1.0) * (n_states - 1))

    def step_at(t: float) -> int:
        return int(state_at(t))

    # the arm for every frame, in order, each IK warm-started from the previous one
    joint = {k: [] for k in eps}
    worst = 0.0
    for i in range(n_frames):
        for k in eps:
            q, pe, _ = pair[k].solve(motion[k].pose(state_at(i / FPS)))
            joint[k].append(q)
            worst = max(worst, pe)
    q0 = joint["atlas"][0]
    print(f"IK: worst probe-position error {worst:.2f} mm over {n_frames} frames x 2 arms", flush=True)

    def wide_cam(t: float):
        """One full turn, easing in towards the side the controllers are then watched from."""
        u = smoother(t / ORBIT)
        return orbit_camera(-46 - 360 * (1 - u), 40 - 12 * u, 2350 - 520 * u)

    def pair_cam(t: float):
        u = smoother((t - SPLIT[0]) / (REAL[1] - SPLIT[0]))
        return orbit_camera(-46 + 16 * u, 27 + 3 * u, 1580 - 80 * u)

    from matplotlib import font_manager
    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    reg, bold = (str(f) for f in args.font) if args.font else (font_path, bold_path)
    F = {"title": ImageFont.truetype(bold, 31 * S), "small": ImageFont.truetype(reg, 21 * S),
         "caption": ImageFont.truetype(reg, 26 * S), "label": ImageFont.truetype(reg, 20 * S),
         "num": ImageFont.truetype(bold, 32 * S), "tiny": ImageFont.truetype(reg, 18 * S),
         "tag": ImageFont.truetype(bold, 22 * S)}

    # ---- the right column: two frames and the distance so far
    fw = (RIGHT - 3 * GAP) // 2
    fh = round(fw * 200 / 150)

    def frame_img(frame: np.ndarray) -> Image.Image:
        g = np.clip(np.asarray(frame, float) / max(np.percentile(frame, 99.5), 1.0), 0, 1) ** 0.8
        img = Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")
        # An integer zoom keeps every simulated pixel sharp; anything else is resampled.
        exact = fw % frame.shape[1] == 0 and fh == fw * frame.shape[0] // frame.shape[1]
        return img.resize((fw, fh), Image.NEAREST if exact else Image.LANCZOS)

    def column(k: int, alpha: float) -> Image.Image:
        col = Image.new("RGB", (RIGHT, PH), BG_PIC)
        d = ImageDraw.Draw(col)
        y0 = 54 * S
        for j, (key, name, c) in enumerate((("atlas", "representative atlas", ATLAS_RGB),
                                            ("wm", "world model", WM_RGB))):
            x = GAP + j * (fw + GAP)
            d.ellipse((x, y0 - 34 * S, x + 12 * S, y0 - 22 * S), fill=c)
            d.text((x + 20 * S, y0 - 38 * S), name, font=F["label"], fill=(214, 218, 226))
            col.paste(frame_img(eps[key]["frame"][k]), (x, y0))
            d.rectangle((x, y0, x + fw - 1, y0 + fh - 1), outline=(48, 52, 62), width=max(1, S))
            err = float(eps[key]["err"][k])
            d.text((x, y0 + fh + 12 * S), f"{err:5.1f} mm", font=F["num"], fill=c)
            d.text((x, y0 + fh + 50 * S), "to L4 · lower is better", font=F["tiny"], fill=MUTED)
        # distance so far, both controllers
        py0, py1 = y0 + fh + 86 * S, PH - 34 * S
        px0, px1 = GAP + 44 * S, RIGHT - GAP
        ymax = 10 * math.ceil(max(float(np.max(e["err"][:n_states])) for e in eps.values()) / 10 + 0.5)
        X = lambda s: px0 + (px1 - px0) * s / (n_states - 1)          # noqa: E731
        Y = lambda v: py1 - (py1 - py0) * v / ymax                    # noqa: E731
        d.line((px0, py1, px1, py1), fill=(70, 74, 84), width=S)
        for v in range(0, int(ymax) + 1, 20 if ymax <= 100 else 40):
            d.line((px0, Y(v), px1, Y(v)), fill=(32, 35, 43), width=S)
            d.text((px0 - 8 * S, Y(v)), f"{v}", font=F["tiny"], fill=MUTED, anchor="rm")
        d.line((px0, Y(30), px1, Y(30)), fill=(110, 96, 60), width=S)
        d.text((px1, Y(30) - 4 * S), "30 mm", font=F["tiny"], fill=(150, 130, 80), anchor="rb")
        for key, c in (("wm", WM_RGB), ("atlas", ATLAS_RGB)):
            e = eps[key]["err"][: k + 1]
            if len(e) > 1:
                d.line([(X(s), Y(v)) for s, v in enumerate(e)], fill=c, width=3 * S, joint="curve")
            d.ellipse((X(k) - 4 * S, Y(e[-1]) - 4 * S, X(k) + 4 * S, Y(e[-1]) + 4 * S), fill=c)
        d.text((px0, py1 + 8 * S), f"step {k}", font=F["tiny"], fill=MUTED)
        d.text((px1, py1 + 8 * S), f"of {n_states - 1}", font=F["tiny"], fill=MUTED, anchor="ra")
        if alpha < 1:
            col = Image.blend(Image.new("RGB", col.size, BG_PIC), col, alpha)
        return col

    # ---- the real robot: per run, the phone video outside and the live B-mode inside
    vh = PH
    vw = round(vh * 0.6)
    uw = (W - 2 * vw - 5 * GAP) // 2                        # the live-ultrasound panel
    uh = round(uw * (CONSOLE_US[3] - CONSOLE_US[1]) / (CONSOLE_US[2] - CONSOLE_US[0]))
    real, live = {}, {}
    step_s = REAL_SPEED / FPS                          # video seconds per output frame

    def load_clips() -> None:
        """Decoded on first use: renders that end before the real robot never pay for it."""
        if real:
            return
        real.update(atlas=video_frames(args.real_atlas, (vw, vh), stride_s=step_s),
                    wm=video_frames(args.real_wm, (vw, vh), stride_s=step_s))
        if args.console_atlas and args.console_wm:
            live.update(atlas=video_frames(args.console_atlas, (uw, uh), CONSOLE_US, stride_s=step_s),
                        wm=video_frames(args.console_wm, (uw, uh), CONSOLE_US, stride_s=step_s))
    sys.path.insert(0, str(ROOT / "real_robot" / "rus_wm"))
    from plot_real_robot import errors as run_errors
    runs = {"atlas": run_errors(ROOT / args.atlas_run), "wm": run_errors(ROOT / args.wm_run)}

    def clip_at(clips: dict, key: str, t: float) -> np.ndarray:
        frames, fps = clips[key]
        i = int((t - REAL[0]) * REAL_SPEED * fps)
        return frames[int(np.clip(i, 0, len(frames) - 1))]

    def real_panel(t: float) -> Image.Image:
        load_clips()
        pic = Image.new("RGB", (W, PH), BG_PIC)
        d = ImageDraw.Draw(pic)
        vy = (PH - vh) // 2
        xa_phone, xw_phone = GAP, W - GAP - vw
        xa_us, xw_us = xa_phone + vw + GAP, xa_phone + vw + 2 * GAP + uw + GAP
        pic.paste(Image.fromarray(clip_at(real, "atlas", t)), (xa_phone, vy))
        pic.paste(Image.fromarray(clip_at(real, "wm", t)), (xw_phone, vy))
        uy = (PH - (uh + 162 * S)) // 2 + 46 * S
        for key, x, name, c in (("atlas", xa_us, "representative atlas", ATLAS_RGB),
                                ("wm", xw_us, "world model", WM_RGB)):
            d.ellipse((x, uy - 34 * S, x + 12 * S, uy - 22 * S), fill=c)
            d.text((x + 20 * S, uy - 38 * S), f"{name}  ·  live B-mode", font=F["label"], fill=(214, 218, 226))
            if live:
                pic.paste(Image.fromarray(clip_at(live, key, t)), (x, uy))
            along = runs[key]["cranio_mm"]          # signed: the atlas run passes L4
            beyond = along[0] * along[-1] < 0
            rows = [(f"{abs(along[0]):.1f}", "start"),
                    (f"{abs(along[-1]):.1f}", "end, beyond L4" if beyond else "end")]
            ny = uy + uh + 26 * S
            cw = uw // 2
            for j, (num, lab) in enumerate(rows):
                d.text((x + j * cw, ny), num, font=F["num"], fill=c)
                d.text((x + j * cw, ny + 42 * S), lab, font=F["tiny"], fill=MUTED)
            d.text((x, ny + 72 * S), "mm to L4 along the spine  ·  lower is better", font=F["tiny"], fill=MUTED)
        return pic

    # ---- the simulation
    def tag(img: Image.Image, text: str, c) -> None:
        d = ImageDraw.Draw(img)
        x, y = 22 * S, 20 * S
        d.ellipse((x, y + 7 * S, x + 13 * S, y + 20 * S), fill=c)
        d.text((x + 22 * S + 1, y + 1), text, font=F["tag"], fill=(0, 0, 0))
        d.text((x + 22 * S, y), text, font=F["tag"], fill=(238, 240, 244))

    def sim_frame(t: float) -> Image.Image | None:
        """The left part of the picture: the wide shot, then the two controllers."""
        if t >= REAL[1] and not args.sim_only:
            return None
        i = min(round(t * FPS), n_frames - 1)
        a = float(smoother((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0])))
        if a < 0.5:                           # the wide shot, dipping to black as the column comes in
            wide.set_state(motion["atlas"].pose(0.0), eps["atlas"]["frame"][0], None, q=q0)
            wide.camera(*wide_cam(min(t, ORBIT)))
            shot = wide.render()
            if a <= 0:
                return shot
            sim_w = round(W - a * (RIGHT + GAP))
            shot = shot.crop(((W - sim_w) // 2, 0, (W - sim_w) // 2 + sim_w, PH))
            return Image.blend(Image.new("RGB", shot.size, BG_PIC), shot, 1 - 2 * a)
        s = state_at(t)
        two = Image.new("RGB", (W - RIGHT - GAP, PH), BG_PIC)
        for j, (key, name) in enumerate((("atlas", "representative atlas"), ("wm", "world model"))):
            st = pair[key]
            st.set_state(motion[key].pose(s), eps[key]["frame"][int(s)],
                         motion[key].path(s) if s > 0 else None, q=joint[key][i])
            st.camera(*pair_cam(t))
            img = st.render()
            tag(img, name, rgb[key])
            two.paste(img, (GAP + j * (PW + GAP), 0))
        if a < 1:                             # ... and the two controllers rising out of it
            two = Image.blend(Image.new("RGB", two.size, BG_PIC), two, 2 * a - 1)
        return two

    def compose(t: float, sim: Image.Image | None) -> np.ndarray:
        split = float(smoother((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0])))
        realw = 0.0 if args.sim_only else float(smoother((t - REAL[0]) / (REAL[1] - REAL[0])))
        pic = Image.new("RGB", (W, PH), BG_PIC)
        if realw < 1 and sim is not None:
            pic.paste(sim.crop((0, 0, min(sim.width, W), PH)), (0, 0))
            if split > 0:
                pic.paste(column(step_at(t), split), (round(W - split * RIGHT), 0))
        if realw > 0:
            rp = real_panel(t)
            pic = Image.blend(pic, rp, realw) if realw < 1 else rp
        canvas = Image.new("RGB", (W, H), BG_CANVAS)
        fade = float(min(1.0, t / 0.6, (seconds - t) / 0.6)) if args.preview is None else 1.0
        canvas.paste(Image.fromarray((np.asarray(pic, float) * max(fade, 0.0)).astype(np.uint8)), (0, BAR))
        d = ImageDraw.Draw(canvas)
        d.text((48 * S, (BAR - 32 * S) / 2), "DeepUS-Nav", font=F["title"], fill=(236, 238, 242))
        head = "simulation  ·  CT of an unseen test patient" if realw < 0.5 else "real robot  ·  lumbar phantom"
        a_head = abs(1 - 2 * realw) if 0 < realw < 1 else 1.0
        d.text((W - 48 * S, BAR / 2), head, font=F["small"], anchor="rm",
               fill=tuple(int(c * a_head) for c in MUTED))
        for c0, c1, text in CAPTIONS:
            if c0 <= t <= c1 or (args.preview is not None and c0 <= t <= c1 + 0.5):
                a = 1.0 if args.preview is not None else float(min(1.0, (t - c0) / 0.3, (c1 - t) / 0.3))
                d.text((W / 2, H - BAR / 2), text, font=F["caption"], anchor="mm",
                       fill=tuple(int(228 * a) for _ in range(3)))
        return np.asarray(canvas)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        Image.fromarray(compose(args.still, sim_frame(args.still))).save(args.out.with_suffix(".png"))
        print(f"wrote {args.out.with_suffix('.png')}")
        return
    if args.preview is not None:
        shots = [Image.fromarray(compose(t, sim_frame(t))) for t in sorted(args.preview)]
        cols = 2
        sheet = Image.new("RGB", (W // 2 * cols, H // 2 * ((len(shots) + cols - 1) // cols)))
        for j, im in enumerate(shots):
            sheet.paste(im.resize((W // 2, H // 2), Image.LANCZOS), (W // 2 * (j % cols), H // 2 * (j // cols)))
        sheet.save(args.out.with_suffix(".preview.png"))
        print(f"wrote {args.out.with_suffix('.preview.png')}")
        return

    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = args.out.with_suffix(".mp4")
    still_i = round((PLAY[0] + 0.55 * (PLAY[1] - PLAY[0])) * FPS)
    if args.frames_dir is not None:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_frames):
            if args.shard and i % args.shard[1] != args.shard[0]:
                continue
            png = args.frames_dir / f"{i:05d}.png"
            if not png.exists():
                tmp = png.with_suffix(".tmp.png")
                Image.fromarray(compose(i / FPS, sim_frame(i / FPS))).save(tmp)
                tmp.rename(png)                       # atomic: a frame that exists is complete
            if i % FPS == 0:
                print(f"  {i / FPS:4.1f} s", flush=True)
        if args.shard:
            return
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                        str(args.frames_dir / "%05d.png"), "-c:v", "libx264", "-crf", str(args.crf),
                        "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
        Image.open(args.frames_dir / f"{still_i:05d}.png").convert("RGB").save(args.out.with_suffix(".png"))
        if S == 1:
            gw, gh = args.gif_width, round(args.gif_width * PH / W)
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(out), "-vf",
                            f"crop={W}:{PH}:0:{BAR},fps={args.gif_fps},scale={gw}:{gh}:flags=lanczos,split[a][b];"
                            "[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                            str(args.out.with_suffix(".gif"))], check=True)
    else:
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                                 "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                 "-c:v", "libx264", "-crf", str(args.crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                                 "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        for i in range(n_frames):
            f = compose(i / FPS, sim_frame(i / FPS))
            proc.stdin.write(f.tobytes())
            if i == still_i:
                Image.fromarray(f).save(args.out.with_suffix(".png"))
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(f"wrote {out} ({n_frames} frames, {seconds:.1f} s)")


if __name__ == "__main__":
    main()
