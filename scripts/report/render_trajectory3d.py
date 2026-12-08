"""Offscreen 3-D render of one closed-loop episode (pyvista, run under xvfb-run).

    xvfb-run -a <pyvista-env>/bin/python scripts/report/render_trajectory3d.py \
        <dir>/p25.npz <dir>/p25.png [--azim 25 --elev 35]

Draws the scene `export_trajectory3d.py` wrote: the patient's skin (translucent), L1-L5
and the sacrum from the patient's own labels (target L4 tinted), the probe paths of the
two controllers on the skin, the shared start, the two end points, the goal pose with its
imaging plane and the 30-mm acquisition circle. Writes a transparent PNG plus
`<out>_anchors.npy` with pixel positions for the labels matplotlib adds.
"""
from __future__ import annotations

import argparse

import numpy as np

def _pyvista():
    """Imported on use, not on import: the render needs pyvista, `--help` does not.

    pyvista is an optional dependency of this repository -- the figure scripts that draw
    3-D views run in their own environment under xvfb (see docs). Importing it at module
    level made this script unusable, and untestable, anywhere else.
    """
    global pv
    import pyvista as pv  # noqa: PLW0603

    return pv


ATLAS, WM, DARK = "#4477AA", "#EE6677", "#222222"
PATH_COLOUR = {"atlas": ATLAS, "vjepa2_dino_wm": WM, "dinov2_dino_wm": "#228833",
               "vjepa2_vjepa2_ac": "#AA3377", "dinov2_vjepa2_ac": "#EE7733"}
BONE, TARGET_BONE = "#DDD3BE", "#D9B15E"
SKIN = "#E3D3C6"


def skin_mesh(skin: np.ndarray, opacity: float, fade_cells: float) -> pv.PolyData:
    """Triangulate the height-map grid, skipping quads with a missing corner.

    Per-point opacity fades to zero over ``fade_cells`` grid cells from the patch border,
    so the patch dissolves instead of ending in a hard cut.
    """
    ni, nk, _ = skin.shape
    ok = np.isfinite(skin).all(-1)
    idx = np.arange(ni * nk).reshape(ni, nk)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    quad_ok = ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]
    tri = np.concatenate([np.stack([a, b, c], -1)[quad_ok], np.stack([a, c, d], -1)[quad_ok]])
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).astype(np.int64).ravel()
    pts = np.nan_to_num(skin.reshape(-1, 3), nan=0.0)
    ii, kk = np.meshgrid(np.arange(ni), np.arange(nk), indexing="ij")
    border = np.minimum.reduce([ii, ni - 1 - ii, kk, nk - 1 - kk]).astype(float)
    t = np.clip(border / max(fade_cells, 1e-6), 0, 1)
    alpha = opacity * (t * t * (3 - 2 * t))
    mesh = pv.PolyData(pts, faces)
    rgb = np.array(pv.Color(SKIN).int_rgb, dtype=np.uint8)
    rgba = np.empty((ni * nk, 4), dtype=np.uint8)
    rgba[:, :3] = rgb
    rgba[:, 3] = np.round(255 * alpha.ravel()).astype(np.uint8)
    mesh.point_data["rgba"] = rgba
    return mesh.clean().smooth_taubin(n_iter=20, pass_band=0.05)


def polyline(pts: np.ndarray) -> pv.PolyData:
    return pv.lines_from_points(np.asarray(pts, dtype=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--azim", type=float, default=8.0, help="deg, rotation about the image-up axis from posterior")
    ap.add_argument("--elev", type=float, default=16.0, help="deg, tilt of the camera towards the image-up axis")
    ap.add_argument("--size", type=int, default=2400)
    ap.add_argument("--skin-opacity", type=float, default=0.74)
    ap.add_argument("--fade", type=float, default=14.0, help="grid cells over which the skin patch fades out")
    ap.add_argument("--up", choices=("x", "-x", "z"), default="x",
                    help="world axis that points up in the image: x or -x = patient prone, head to the left; z = upright")
    ap.add_argument("--fill", type=float, default=0.985, help="fraction of the frame the skin patch fills")
    ap.add_argument("--plane", action="store_true", help="also draw the goal pose's imaging plane")
    ap.add_argument("--rect", action="store_true", help="also draw the command rectangle")
    ap.add_argument("--sacrum", action="store_true", help="also draw the sacrum")
    ap.add_argument("--paths", default=None, help="comma-separated controller names to draw (default: all in the npz)")
    ap.add_argument("--path-radius", type=float, default=1.15)
    args = ap.parse_args()
    _pyvista()

    g = np.load(args.npz)
    W = H = args.size
    p = pv.Plotter(off_screen=True, window_size=(W, H))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    p.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)

    # bones
    anchors = {}
    for name in ("L1", "L2", "L3", "L4", "L5", "sacrum"):
        if f"v_{name}" not in g or (name == "sacrum" and not args.sacrum):
            continue
        v, f = g[f"v_{name}"], g[f"f_{name}"]
        faces = np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel()
        mesh = pv.PolyData(v, faces).clean().extract_largest().smooth_taubin(n_iter=30, pass_band=0.1)
        colour = TARGET_BONE if name == "L4" else BONE
        p.add_mesh(mesh, color=colour, smooth_shading=True, specular=0.15, specular_power=20,
                   ambient=0.35, diffuse=0.7, opacity=0.9 if name == "sacrum" else 1.0)
        anchors[name] = mesh

    # skin
    skin = skin_mesh(g["skin"], args.skin_opacity, args.fade)
    p.add_mesh(skin, scalars="rgba", rgba=True, smooth_shading=True, specular=0.05,
               ambient=0.4, diffuse=0.65, show_scalar_bar=False)

    # workspace rectangle and acquisition circle on the skin
    if args.rect:
        p.add_mesh(polyline(g["rect"]).tube(radius=0.45), color="#9A9A9A", opacity=0.9)
    p.add_mesh(polyline(g["circle"]).tube(radius=0.45), color="#6A6A6A")

    # goal pose: the probe's footprint on the skin (and optionally its imaging plane)
    T = g["goal_pose"]
    lat, elev, axial, origin = T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3]
    if args.plane:
        plane = g["plane"]
        p.add_mesh(pv.PolyData(plane, np.array([4, 0, 1, 2, 3])), color="#8fa3b8", opacity=0.35)
        p.add_mesh(polyline(np.vstack([plane, plane[:1]])).tube(radius=0.5), color="#3b4a5a")
    hw, hh = 17.0, 4.5
    foot = np.array([origin - axial * 0.8 + sx * hw * lat + sy * hh * elev
                     for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    p.add_mesh(pv.PolyData(foot, np.array([4, 0, 1, 2, 3])), color=DARK, opacity=0.8)
    p.add_mesh(polyline(np.vstack([foot, foot[:1]])).tube(radius=0.5), color=DARK)

    # paths: the atlas last so it is on top where they overlap
    available = [k[5:] for k in g.files if k.startswith("path_")]
    wanted = [] if args.paths == "none" else (args.paths.split(",") if args.paths else available)
    order = [n for n in wanted if n != "atlas"] + (["atlas"] if "atlas" in wanted else [])
    paths = {n: g[f"path_{n}"] for n in order}
    for name, pts in paths.items():
        colour = PATH_COLOUR.get(name, "#777777")
        p.add_mesh(polyline(pts).tube(radius=args.path_radius, n_sides=16), color=colour, smooth_shading=True,
                   specular=0.2, ambient=0.4)
        p.add_mesh(pv.Sphere(radius=2.4 * args.path_radius, center=pts[-1]), color=colour, smooth_shading=True,
                   ambient=0.4)
    if paths:
        start = next(iter(paths.values()))[0]
        p.add_mesh(pv.Sphere(radius=2.8 * args.path_radius, center=start), color=DARK, smooth_shading=True,
                   ambient=0.4)
    else:
        start = origin

    # beam from the goal footprint to the L4 centroid: what the goal pose images
    l4 = g["l4"]
    beam = polyline(np.array([origin, l4]))
    p.add_mesh(beam.tube(radius=0.45), color=DARK, opacity=0.55)
    p.add_mesh(pv.Sphere(radius=1.8, center=l4), color=DARK, opacity=0.7, smooth_shading=True)

    # camera: from the posterior side, with the patient's cranial axis horizontal (prone,
    # head to the left) or vertical. az rotates about the image-up axis, el tilts towards it.
    up = {"x": np.array([1.0, 0, 0]), "-x": np.array([-1.0, 0, 0]), "z": np.array([0, 0, 1.0])}[args.up]
    back = np.array([0, -1.0, 0])
    side = np.cross(up, back)
    az, el = np.deg2rad(args.azim), np.deg2rad(args.elev)
    view_dir = np.cos(el) * (np.cos(az) * back + np.sin(az) * side) + np.sin(el) * up
    sk = g["skin"][np.isfinite(g["skin"]).all(-1)]
    lo, hi = sk.min(0), sk.max(0)
    focus = (lo + hi) / 2
    focus[1] += 30.0
    p.camera.focal_point = focus
    p.camera.up = tuple(up)
    extent = hi - lo
    p.camera.position = focus + 900 * view_dir
    p.enable_parallel_projection()
    p.camera.parallel_scale = 0.5 * max(extent)

    def to_px(x):
        r = p.renderer
        r.SetWorldPoint(*np.asarray(x, dtype=float), 1.0)
        r.WorldToDisplay()
        dx, dy, _ = r.GetDisplayPoint()
        return float(dx), float(H - dy)

    p.render()
    corners = np.array([to_px(v) for v in sk[::7]])
    span = corners.max(0) - corners.min(0)
    p.camera.parallel_scale *= max(span[0] / W, span[1] / H) / args.fill
    centre = (corners.max(0) + corners.min(0)) / 2
    # recentre: shift the focal point by the pixel offset, in world units
    px_per_mm = H / (2 * p.camera.parallel_scale)
    right = np.cross(-view_dir, up); right /= np.linalg.norm(right)
    img_up = np.cross(right, -view_dir)
    shift = ((centre[0] - W / 2) * right - (centre[1] - H / 2) * img_up) / px_per_mm
    p.camera.focal_point = np.asarray(p.camera.focal_point) + shift
    p.camera.position = np.asarray(p.camera.position) + shift
    p.screenshot(args.out, transparent_background=True)

    px = {}
    for name, mesh in anchors.items():
        proj = np.array([to_px(v) for v in mesh.points[::5]])
        cx, cy = to_px(mesh.points.mean(0))
        px[name] = (cx, cy)
        px[f"{name}_left"] = (float(proj[:, 0].min()), cy)
        px[f"{name}_right"] = (float(proj[:, 0].max()), cy)
        px[f"{name}_top"] = (cx, float(proj[:, 1].min()))
        px[f"{name}_bottom"] = (cx, float(proj[:, 1].max()))
    px["start"] = to_px(start)
    for name, pts in paths.items():
        px[f"end_{name}"] = to_px(pts[-1])
    px["goal"] = to_px(origin)
    np.save(args.out.replace(".png", "_anchors.npy"), px, allow_pickle=True)
    print("rendered", args.out, {k: tuple(round(x) for x in v) for k, v in px.items() if "_" not in k})


if __name__ == "__main__":
    main()
