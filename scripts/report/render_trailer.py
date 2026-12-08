#!/usr/bin/env python
"""Render the trailer: an unseen patient in simulation, both controllers, the real robot.

One take, about 19 s:

    0    - 5.0 s   the simulation alone: a test patient the models never saw, built from its CT
                   (skin, lumbar spine and pelvis; L4 in gold) and the imaging plane
                   through L4 the probe has to reach. The camera circles the patient once.
    5.0  - 13.4 s  both controllers from the same start pose, step by step: the representative
                   atlas (blue) and the world model (red). Each probe carries the B-mode frame it
                   was given, drawn on its own imaging plane; on the right, the same two frames
                   and the distance to the goal so far.
    13.4 - 19.4 s  the real robot: phone videos of the two phantom runs, side by side, both at the
                   same speed-up, with each run's distances along the spine from its own log.

Every simulated frame shows a logged step of `record_episode.py` -- the probe pose, the
rendered B-mode and the true error; nothing is interpolated, a step is held for the frames
it lasts. Display-only: colours, the camera, skin smoothing and transparency, the probe's
shape, and the speed-up of the real videos (which were filmed separately from the console
logs, so no in-video number is claimed to be synchronous).

    <python with pyvista> scripts/report/render_trailer.py --episodes results/episodes \\
        --patient s0940 --episode 1 --real-atlas atlas.mp4 --real-wm world_model.mp4 \\
        --out docs/assets/trailer            # --scale 2: 4K;  --preview 2 6 9 14: a contact sheet

writes ``<out>.mp4`` (1920 x 1080, 3840 x 2160 with ``--scale 2``, or the 1472 x 920 homepage card with
``--layout card``). A long render runs as segments (``--segment K N``, then ``--join N``), and the
join also cuts ``<out>.gif`` (the picture only, for the README) and a still ``<out>.png``.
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

#: the 1080p layout (pixels); ``--scale 2`` doubles every size for 4K
#: RIGHT = 2 * 300 + 3 * GAP, so each 150 x 200 frame is shown at exactly 2x (4x in 4K), pixel for pixel
BASE = {"W": 1920, "H": 1080, "BAR": 132, "GAP": 14, "RIGHT": 642}
#: the homepage card: the picture alone at 8:5, no bars, no captions (``--layout card``)
CARD = {"W": 1472, "H": 920, "BAR": 0, "GAP": 12, "RIGHT": 470}
SECONDS = 19.4
ORBIT = 5.0                         # s: the opening orbit ends on the working view
SPLIT = (5.0, 5.8)                  # s: the frame column slides in
PLAY = (5.8, 12.8)                  # s: the 81 logged states
REAL = (13.4, 14.0)                 # s: the real robot slides in
REAL_SPEED = 20.0                   # both phone videos, the same speed-up
CAPTIONS = [
    (0.3, 4.9, "a test patient the models never saw, built from its CT: reach the imaging plane through L4"),
    (5.4, 9.2, "same start, same frozen encoder, same planner: only the representation differs"),
    (9.4, 13.2, "each controller sees only its B-mode frame and its own motion; no CT, no registration"),
    (14.1, 19.0, f"moved unchanged to a Franka FR3 on a lumbar phantom: the arm and its live B-mode ({REAL_SPEED:.0f}× speed)"),
]
ATLAS_RGB, WM_RGB, GOLD = (68, 119, 170), (238, 102, 119), (224, 176, 72)
BG_PIC, BG_CANVAS, MUTED = (9, 11, 15), (6, 7, 10), (140, 146, 158)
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


# ---------------------------------------------------------------- 3-D renderer ------------------
class Stage:
    """The pyvista scene: anatomy once, then per frame the camera, both probes, their image
    planes and paths."""

    IMG_W, IMG_D = 75.0, 100.0          # the linear array's window, mm (150 x 200 px at 0.5 mm)

    def __init__(self, scene: dict, eps: dict, goal_T: np.ndarray, size: tuple[int, int]):
        import pyvista as pv
        self.pv = pv
        pv.OFF_SCREEN = True
        self.size = size
        pl = pv.Plotter(off_screen=True, window_size=size, lighting="light kit")
        pl.set_background((24 / 255, 27 / 255, 34 / 255), top=(40 / 255, 44 / 255, 54 / 255))
        # SSAA, not MSAA: with multisampling VTK drops translucent geometry under depth peeling
        pl.enable_anti_aliasing("ssaa")
        pl.enable_depth_peeling(number_of_peels=6)
        self.pl = pl
        M = scene["meshes"]

        def poly(name):
            v, f = M[name]
            return pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel())

        # skin: translucent, fading out towards the crop so the slab dissolves
        skin = poly("skin").smooth(n_iter=30, relaxation_factor=0.1).decimate(0.4)
        zc = skin.points[:, 2]
        z0, z1 = scene["crop_z"]
        edge = np.minimum(zc - z0, z1 - zc)
        alpha = 0.28 * smooth(edge / 60.0)
        rgba = np.zeros((skin.n_points, 4), np.uint8)
        rgba[:, :3] = (222, 210, 200)
        rgba[:, 3] = np.round(255 * alpha).astype(np.uint8)
        skin["rgba"] = rgba
        pl.add_mesh(skin, scalars="rgba", rgba=True, smooth_shading=True, specular=0.45,
                    specular_power=30, show_scalar_bar=False)
        for name in M:
            if name == "skin":
                continue
            mesh = poly(name)
            if not z0 + 20 < float(np.median(mesh.points[:, 2])) < z1 - 20:
                continue                                  # outside the skin slab
            mesh = mesh.smooth(n_iter=15).decimate(0.3)
            if name == "L4":
                pl.add_mesh(mesh, color=tuple(c / 255 for c in GOLD), smooth_shading=True,
                            specular=0.5, specular_power=25, ambient=0.25)
            elif name in LUMBAR or name in ("T12", "T11", "T10", "S1", "sacrum"):
                pl.add_mesh(mesh, color=(0.91, 0.88, 0.81), smooth_shading=True, specular=0.3,
                            specular_power=20, ambient=0.12)
            else:
                if name.startswith(("rib", "hip")):        # context that only clutters
                    continue
                pl.add_mesh(mesh, color=(0.80, 0.78, 0.74), smooth_shading=True, opacity=0.30,
                            specular=0.2, ambient=0.1)

        # the goal plane: a gold outline with a faint fill, where the image through L4 lies
        w, d = self.IMG_W / 2, self.IMG_D
        corners = np.array([[-w, 0, 0], [w, 0, 0], [w, 0, d], [-w, 0, d]], float)
        gc = corners @ goal_T[:3, :3].T + goal_T[:3, 3]
        loop = pv.lines_from_points(np.vstack([gc, gc[:1]]))
        self.goal_line = pl.add_mesh(loop.tube(radius=0.7), color=tuple(c / 255 for c in GOLD),
                                     ambient=0.6)
        quad = pv.PolyData(gc, np.array([4, 0, 1, 2, 3]))
        self.goal_fill = pl.add_mesh(quad, color=tuple(c / 255 for c in GOLD), opacity=0.12,
                                     ambient=1.0)

        # one probe, one image plane and one path per controller
        self.eps = eps
        self.actors = {}
        for key, rgb in (("atlas", ATLAS_RGB), ("wm", WM_RGB)):
            if key not in eps:
                continue
            def shell(r, z, n=0.18):
                m = pv.ParametricSuperEllipsoid(xradius=r[0], yradius=r[1], zradius=r[2], n1=n, n2=n,
                                                u_res=60, v_res=60, w_res=60)
                return m.translate((0, 0, z), inplace=False)
            tint = np.array(rgb) / 255.0
            plastic = {"color": tuple(0.85 + 0.12 * tint), "smooth_shading": True, "specular": 0.6,
                           "specular_power": 40, "diffuse": 0.85, "ambient": 0.12}
            body = [pl.add_mesh(shell((39, 9.5, 11), -11), **plastic),              # transducer head
                    pl.add_mesh(shell((27, 8.5, 9), -27, 0.3), **plastic),          # neck
                    pl.add_mesh(shell((14, 9.5, 24), -56, 0.35), **plastic),        # handle
                    pl.add_mesh(shell((15, 10.3, 2.6), -38, 0.3), color=tuple(c / 255 for c in rgb),
                                smooth_shading=True, specular=0.4, ambient=0.25),   # colour band
                    pl.add_mesh(shell((38.6, 9.2, 0.8), -0.6, 0.1), color=(0.16, 0.17, 0.19),
                                smooth_shading=True),                                # lens
                    pl.add_mesh(pv.lines_from_points(np.array([[-w, 0, 0], [-w, 0, d], [w, 0, d], [w, 0, 0]],
                                                              float)).tube(radius=0.35),
                                color=(0.82, 0.84, 0.88), ambient=0.7)]              # the image frame
            plane = pv.PolyData(np.array([[-w, 0, 0], [w, 0, 0], [w, 0, d], [-w, 0, d]], float),
                                np.array([4, 0, 1, 2, 3]))
            plane.active_texture_coordinates = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
            img = pl.add_mesh(plane, texture=self._texture(eps[key]["frame"][0]), ambient=1.0,
                              diffuse=0.0, opacity=0.99)
            self.actors[key] = {"body": body, "plane": img, "path": None, "rgb": rgb}

    def _texture(self, frame: np.ndarray):
        g = np.clip(np.asarray(frame, float) / max(np.percentile(frame, 99.5), 1.0), 0, 1) ** 0.75
        rgba = np.empty(g.shape + (4,), np.uint8)
        rgba[..., :3] = (g[..., None] * np.array([255, 250, 240])).astype(np.uint8)
        rgba[..., 3] = np.round(255 * (0.10 + 0.90 * np.sqrt(g))).astype(np.uint8)
        return self.pv.Texture(np.ascontiguousarray(rgba))

    def set_step(self, k: int, show_probes: float = 1.0) -> None:
        pv = self.pv
        for key, a in self.actors.items():
            ep = self.eps[key]
            i = min(k, len(ep["pose"]) - 1)
            T = ep["pose"][i]
            M = pv.vtkmatrix_from_array(T)
            for actor in a["body"]:
                actor.user_matrix = M
                actor.GetProperty().SetOpacity(0.55 * show_probes)
            a["plane"].user_matrix = M
            a["plane"].texture = self._texture(ep["frame"][i])
            a["plane"].GetProperty().SetOpacity(show_probes)
            if a["path"] is not None:
                self.pl.remove_actor(a["path"])
                a["path"] = None
            if i >= 1:
                pts = ep["pose"][: i + 1, :3, 3] - 2.5 * ep["pose"][: i + 1, :3, 2]
                line = pv.lines_from_points(pts)
                a["path"] = self.pl.add_mesh(line.tube(radius=2.0), color=tuple(c / 255 for c in a["rgb"]),
                                             ambient=0.4, smooth_shading=True)

    def camera(self, pos, focal, up) -> None:
        self.pl.camera_position = [tuple(pos), tuple(focal), tuple(up)]
        self.pl.camera.view_angle = 30.0

    def render(self) -> Image.Image:
        self.pl.render()
        return Image.fromarray(self.pl.screenshot(return_img=True))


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
    ap.add_argument("--out", type=Path, default=Path("docs/assets/trailer"))
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--layout", choices=("trailer", "card"), default="trailer",
                    help="card: the picture only at 1472 x 920, for the homepage")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--gif-fps", type=float, default=10.0)
    ap.add_argument("--preview", type=float, nargs="*", default=None)
    ap.add_argument("--still", type=float, default=None, help="write only the frame at this time to <out>.png")
    ap.add_argument("--segment", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="render only the K-th of N equal time segments to <out>.segK.mp4, so a long "
                         "render can run as several short processes")
    ap.add_argument("--join", type=int, default=None, metavar="N",
                    help="join <out>.seg0..N-1.mp4 into <out>.mp4 (stream copy) and cut the GIF and "
                         "the still from it")
    ap.add_argument("--font", type=Path, nargs=2, default=None, metavar=("REGULAR", "BOLD"),
                    help="TrueType files for all text, e.g. Source Serif 4 Regular and Semibold "
                         "(github.com/adobe-fonts/source-serif, OFL); default DejaVu Sans")
    args = ap.parse_args()

    S = args.scale
    L = CARD if args.layout == "card" else BASE
    W, H, BAR, GAP, RIGHT = (L[k] * S for k in ("W", "H", "BAR", "GAP", "RIGHT"))
    PH = H - 2 * BAR
    FPS = args.fps

    eps = {"atlas": load_episode(args.episodes / f"{args.atlas_policy}__{args.patient}__ep{args.episode}.npz"),
           "wm": load_episode(args.episodes / f"{args.wm_policy}__{args.patient}__ep{args.episode}.npz")}
    n_states = min(len(e["pose"]) for e in eps.values())
    if not np.allclose(eps["atlas"]["pose"][0], eps["wm"]["pose"][0], atol=1e-6):
        raise SystemExit("the two episodes do not share their start pose")
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
    gT = goal_pose(args.patient, eps["atlas"]["goal"][0])

    stage = Stage(scene, eps, gT, (W, PH))
    centre = np.asarray(scene["centre"], float)
    up = -gT[:3, 2] / np.linalg.norm(gT[:3, 2])                 # out of the back
    cran = np.array([0.0, 0.0, 1.0])
    cran -= up * (cran @ up)
    cran /= np.linalg.norm(cran)
    right = np.cross(cran, up)
    work_focal = (centre + eps["atlas"]["pose"][0, :3, 3] + gT[:3, 3]) / 3 + 25.0 * up

    def cam_at(t: float):
        """One full turn, easing down onto the working view; then a slow drift."""
        if t < ORBIT:
            u = smoother(t / ORBIT)
            az, el, dist = 178 + 360 * u - 360, 26 + 28 * u, 800 - 130 * u
            focal = (1 - u) * centre + u * work_focal
        else:
            u = (t - ORBIT) / (SECONDS - ORBIT)
            az, el, dist = 178 + 14 * u, 54 + 4 * u, 670 - 50 * u
            focal = work_focal
        a, e = math.radians(az), math.radians(el)
        pos = focal + dist * (math.cos(e) * (math.cos(a) * right + math.sin(a) * cran) + math.sin(e) * up)
        return pos, focal, up

    def step_at(t: float) -> int:
        return int(np.clip(math.floor((t - PLAY[0]) / (PLAY[1] - PLAY[0]) * n_states), 0, n_states - 1))

    from matplotlib import font_manager
    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    F = {"title": ImageFont.truetype(bold_path, 28 * S), "small": ImageFont.truetype(font_path, 19 * S),
         "caption": ImageFont.truetype(font_path, 24 * S), "label": ImageFont.truetype(font_path, 18 * S),
         "num": ImageFont.truetype(bold_path, 30 * S), "big": ImageFont.truetype(bold_path, 52 * S),
         "tiny": ImageFont.truetype(font_path, 17 * S)}
    if args.font:
        reg, bold = (str(f) for f in args.font)
        F = {"title": ImageFont.truetype(bold, 31 * S), "small": ImageFont.truetype(reg, 21 * S),
             "caption": ImageFont.truetype(reg, 26 * S), "label": ImageFont.truetype(reg, 20 * S),
             "num": ImageFont.truetype(bold, 32 * S),
             "big": ImageFont.truetype(bold, (46 if args.layout == "card" else 54) * S),
             "tiny": ImageFont.truetype(reg, 18 * S)}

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
        for j, (key, name, rgb) in enumerate((("atlas", "representative atlas", ATLAS_RGB),
                                              ("wm", "world model", WM_RGB))):
            x = GAP + j * (fw + GAP)
            d.ellipse((x, y0 - 34 * S, x + 12 * S, y0 - 22 * S), fill=rgb)
            d.text((x + 20 * S, y0 - 38 * S), name, font=F["label"], fill=(214, 218, 226))
            col.paste(frame_img(eps[key]["frame"][k]), (x, y0))
            d.rectangle((x, y0, x + fw - 1, y0 + fh - 1), outline=(48, 52, 62), width=max(1, S))
            err = float(eps[key]["err"][k])
            d.text((x, y0 + fh + 12 * S), f"{err:5.1f} mm", font=F["num"], fill=rgb)
            d.text((x, y0 + fh + 50 * S), "to L4 · lower is better", font=F["tiny"], fill=MUTED)
        # distance so far, both controllers
        py0, py1 = y0 + fh + 86 * S, PH - 34 * S
        px0, px1 = GAP + 44 * S, RIGHT - GAP
        ymax = 10 * math.ceil(max(float(np.max(e["err"][:n_states])) for e in eps.values()) / 10 + 0.5)
        X = lambda s: px0 + (px1 - px0) * s / (n_states - 1)
        Y = lambda v: py1 - (py1 - py0) * v / ymax
        d.line((px0, py1, px1, py1), fill=(70, 74, 84), width=S)
        for v in range(0, int(ymax) + 1, 20 if ymax <= 100 else 40):
            d.line((px0, Y(v), px1, Y(v)), fill=(32, 35, 43), width=S)
            d.text((px0 - 8 * S, Y(v)), f"{v}", font=F["tiny"], fill=MUTED, anchor="rm")
        d.line((px0, Y(30), px1, Y(30)), fill=(110, 96, 60), width=S)
        d.text((px1, Y(30) - 4 * S), "30 mm", font=F["tiny"], fill=(150, 130, 80), anchor="rb")
        for key, rgb in (("wm", WM_RGB), ("atlas", ATLAS_RGB)):
            e = eps[key]["err"][: k + 1]
            if len(e) > 1:
                d.line([(X(s), Y(v)) for s, v in enumerate(e)], fill=rgb, width=3 * S, joint="curve")
            d.ellipse((X(k) - 4 * S, Y(e[-1]) - 4 * S, X(k) + 4 * S, Y(e[-1]) + 4 * S), fill=rgb)
        d.text((px0, py1 + 8 * S), f"step {k}", font=F["tiny"], fill=MUTED)
        d.text((px1, py1 + 8 * S), f"of {n_states - 1}", font=F["tiny"], fill=MUTED, anchor="ra")
        if alpha < 1:
            col = Image.blend(Image.new("RGB", col.size, BG_PIC), col, alpha)
        return col

    # ---- the real robot: per run, the phone video outside and the live B-mode inside
    vh = PH if args.layout == "trailer" else round(0.74 * PH)
    vw = round(vh * 0.6)
    uw = (W - 2 * vw - 5 * GAP) // 2                        # the live-ultrasound panel
    uh = round(uw * (CONSOLE_US[3] - CONSOLE_US[1]) / (CONSOLE_US[2] - CONSOLE_US[0]))
    real, live = {}, {}
    step_s = REAL_SPEED / FPS                          # video seconds per output frame

    def load_clips() -> None:
        """Decoded on first use: segments that end before the real robot never pay for it."""
        if real:
            return
        real.update(atlas=video_frames(args.real_atlas, (vw, vh), stride_s=step_s),
                    wm=video_frames(args.real_wm, (vw, vh), stride_s=step_s))
        if args.console_atlas and args.console_wm:
            live.update(atlas=video_frames(args.console_atlas, (uw, uh), CONSOLE_US, stride_s=step_s),
                        wm=video_frames(args.console_wm, (uw, uh), CONSOLE_US, stride_s=step_s))
    sys.path.insert(0, str(ROOT / "real_robot" / "rus_wm"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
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
        for key, x, name, rgb in (("atlas", xa_us, "representative atlas", ATLAS_RGB),
                                  ("wm", xw_us, "world model", WM_RGB)):
            d.ellipse((x, uy - 34 * S, x + 12 * S, uy - 22 * S), fill=rgb)
            d.text((x + 20 * S, uy - 38 * S), f"{name}  ·  live B-mode", font=F["label"], fill=(214, 218, 226))
            if live:
                pic.paste(Image.fromarray(clip_at(live, key, t)), (x, uy))
            along = np.abs(runs[key]["cranio_mm"])
            rows = [(f"{along[0]:.1f}", "start"), (f"{along.min():.1f}", "closest"), (f"{along[-1]:.1f}", "end")]
            ny = uy + uh + 26 * S
            cw = uw // 3
            for j, (num, lab) in enumerate(rows):
                d.text((x + j * cw, ny), num, font=F["num"], fill=rgb)
                d.text((x + j * cw, ny + 42 * S), lab, font=F["tiny"], fill=MUTED)
            d.text((x, ny + 72 * S), "mm to L4 along the spine  ·  lower is better", font=F["tiny"], fill=MUTED)
        return pic

    def compose(t: float, sim: Image.Image | None) -> np.ndarray:
        split = float(smoother((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0])))
        realw = float(smoother((t - REAL[0]) / (REAL[1] - REAL[0])))
        pic = Image.new("RGB", (W, PH), BG_PIC)
        if realw < 1 and sim is not None:
            sim_w = round(W - split * (RIGHT + GAP))
            left = sim.crop(((W - sim_w) // 2, 0, (W - sim_w) // 2 + sim_w, PH))
            pic.paste(left, (0, 0))
            if split > 0:
                k = step_at(t)
                pic.paste(column(k, split), (round(W - split * RIGHT), 0))
        if realw > 0:
            rp = real_panel(t)
            pic = Image.blend(pic, rp, realw) if realw < 1 else rp
        canvas = Image.new("RGB", (W, H), BG_CANVAS)
        fade = float(min(1.0, t / 0.6, (SECONDS - t) / 0.6)) if args.preview is None else 1.0
        canvas.paste(Image.fromarray((np.asarray(pic, float) * max(fade, 0.0)).astype(np.uint8)), (0, BAR))
        if args.layout == "card":
            return np.asarray(canvas)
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

    def sim_frame(t: float) -> Image.Image | None:
        if t >= REAL[1]:
            return None
        k = step_at(t) if t >= PLAY[0] else 0
        stage.set_step(k, show_probes=float(smooth((t - 1.2) / 0.8)) if t < ORBIT else 1.0)
        stage.camera(*cam_at(t))
        return stage.render()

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
    n = round(SECONDS * FPS)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    still_t = PLAY[0] + 0.55 * (PLAY[1] - PLAY[0])
    if args.join is not None:
        parts = [args.out.with_suffix(f".seg{k}.mp4") for k in range(args.join)]
        listing = args.out.with_suffix(".segments.txt")
        listing.write_text("".join(f"file '{q.resolve()}'\n" for q in parts))
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-movflags", "+faststart", str(args.out.with_suffix(".mp4"))], check=True)
        listing.unlink()
        for q in parts:
            q.unlink()
        if S == 1:
            step, gif = max(1, round(FPS / args.gif_fps)), []
            gh = round(args.gif_width * PH / W)
            reader = imageio_ffmpeg.read_frames(str(args.out.with_suffix(".mp4")))
            meta = next(reader)
            for i, raw in enumerate(reader):
                frame = np.frombuffer(raw, np.uint8).reshape(meta["size"][1], meta["size"][0], 3)
                if i % step == 0:
                    gif.append(Image.fromarray(frame[BAR:H - BAR]).resize((args.gif_width, gh), Image.LANCZOS))
                if abs(i / FPS - still_t) < 0.5 / FPS:
                    Image.fromarray(frame).save(args.out.with_suffix(".png"))
            pal = [g.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
            pal[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=pal[1:],
                        duration=int(1000 / args.gif_fps), loop=0, optimize=True, disposal=1)
        print(f"wrote {args.out}.mp4 from {args.join} segments")
        return

    first, last = 0, n
    target = args.out.with_suffix(".mp4")
    if args.segment is not None:
        k, parts = args.segment
        first, last = k * n // parts, (k + 1) * n // parts
        target = args.out.with_suffix(f".seg{k}.mp4")
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-crf", str(args.crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(target)], stdin=subprocess.PIPE)
    if first > 0:                       # the stage holds no history, but warm the camera and paths
        sim_frame((first - 1) / FPS)
    for i in range(first, last):
        t = i / FPS
        proc.stdin.write(compose(t, sim_frame(t)).tobytes())
        if i % FPS == 0:
            print(f"  {t:4.1f} s", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {target} (frames {first}-{last - 1} of {n}, {SECONDS:.1f} s)")


if __name__ == "__main__":
    main()
