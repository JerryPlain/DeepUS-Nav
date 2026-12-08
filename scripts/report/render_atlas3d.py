"""Offscreen 3-D render of the atlas, probe and imaging plane (pyvista, run under xvfb-run).

    xvfb-run -a pv_env/bin/python render_atlas3d.py geometry.npz out.png [azim elev]

Writes a transparent PNG plus `<out>_anchors.npy`: pixel positions of the level labels,
the probe, the imaging plane and the start/end of the two viewing-direction arrows, so
labels can be set in matplotlib with the figures' fonts.
"""
import argparse
import sys

import numpy as np

# Positional arguments, so argparse is here only to answer `--help` without importing
# pyvista -- which is an optional dependency and lives in its own environment.
argparse.ArgumentParser(description=__doc__, usage=__doc__.splitlines()[2].strip(),
                        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(
    [a for a in sys.argv[1:] if a in ("-h", "--help")])

import pyvista as pv  # noqa: E402

geo = np.load(sys.argv[1])
out = sys.argv[2]
azim = float(sys.argv[3]) if len(sys.argv) > 3 else -140.0
elev = float(sys.argv[4]) if len(sys.argv) > 4 else 28.0
W = H = 2400

LEVEL = ["#AA3377", "#66CCEE", "#228833", "#4477AA", "#EE6677"]

p = pv.Plotter(off_screen=True, window_size=(W, H))
p.set_background("white")
p.enable_anti_aliasing("ssaa")

meshes = []
for c in range(5):
    v, f = geo[f"v{c}"], geo[f"f{c}"]
    faces = np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel()
    mesh = pv.PolyData(v, faces).clean().smooth_taubin(n_iter=40, pass_band=0.1)
    meshes.append(mesh)
    p.add_mesh(mesh, color=LEVEL[c], smooth_shading=True, specular=0.2, specular_power=15,
               ambient=0.3, diffuse=0.75)

plane = geo["plane"]
p.add_mesh(pv.PolyData(plane, np.array([4, 0, 1, 2, 3])), color="#8fa3b8", opacity=0.5)
p.add_mesh(pv.lines_from_points(np.vstack([plane, plane[:1]])), color="#1f2a36", line_width=7)

probe, d, e = geo["probe"], geo["depth_dir"], geo["lat_dir"]
up = np.cross(e, d)
block = pv.Cube(center=(0, 0, 0), x_length=1, y_length=1, z_length=1)
R = np.column_stack([e * 36, d * 14, up * 9])
block.points = block.points @ R.T + (probe - 7 * d)
p.add_mesh(block, color="#3a3a3a", smooth_shading=False, specular=0.3, ambient=0.35)

allpts = np.vstack([m.points for m in meshes] + [plane])
focus = (allpts.min(0) + allpts.max(0)) / 2
az, el = np.deg2rad(azim), np.deg2rad(elev)
view_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
p.camera.focal_point = focus
p.camera.position = focus + 800 * view_dir
p.camera.up = (0, 0, 1)
p.enable_parallel_projection()
extent = allpts.max(0) - allpts.min(0)
p.camera.parallel_scale = 0.62 * max(extent[2], 0.8 * max(extent[0], extent[1]))
p.screenshot(out, transparent_background=True)


def to_px(x):
    r = p.renderer
    r.SetWorldPoint(*np.asarray(x, dtype=float), 1.0)
    r.WorldToDisplay()
    dx, dy, _ = r.GetDisplayPoint()
    return float(dx), float(H - dy)


lo, hi = allpts.min(0), allpts.max(0)
anchors = {}
for c, m in enumerate(meshes):
    pts = m.points
    anchors[f"L{c + 1}"] = to_px([pts[:, 0].mean(), pts[:, 1].mean(), pts[:, 2].mean()])
for k, corner in enumerate(plane):
    anchors[f"plane{k}"] = to_px(corner)
anchors["probe"] = to_px(probe - 7 * d - 6 * up)
# (a) looks along the lateral axis, from the side nearer the camera; (b) looks from
# behind along anterior-posterior. Both end at the edge of the column, at L2/L3 height.
col = np.vstack([m.points for m in meshes])
mid = col.mean(0)
z = mid[2] + 0.18 * (col[:, 2].max() - col[:, 2].min())
near_x = lo[0] if np.cos(np.deg2rad(azim)) < 0 else hi[0]
sgn_x = -1.0 if near_x == lo[0] else 1.0
anchors["a_to"] = to_px([near_x + sgn_x * 12, mid[1], z])
anchors["a_from"] = to_px([near_x + sgn_x * 85, mid[1], z])
back_y = col[:, 1].min()
anchors["b_to"] = to_px([mid[0], back_y - 12, z])
anchors["b_from"] = to_px([mid[0], back_y - 85, z])
np.save(out.replace(".png", "_anchors.npy"), anchors, allow_pickle=True)
print("rendered", out, {k: tuple(round(x) for x in v) for k, v in anchors.items()})
