"""Export a recorded episode for the demo page (docs/index.html).

    <python with pyvista> scripts/report/export_web_demo.py --episodes results/episodes \\
        --patient s0940 --episode 1 --out docs/demo/data

For one (patient, episode) recorded by ``record_episode.py`` for both controllers, writes

- ``episode.json`` + ``episode.bin.gz``: the patient's skin and spine, the FR3's links, its joint
  angles at every step for either controller's probe, both probes' 81 logged poses and true errors,
  and the goal plane, all in metres in the frame of ``_robot_scene.py`` (the robot's base at the
  origin, z up, the patient prone on a couch along y);
- ``atlas.jpg`` / ``wm.jpg``: every B-mode frame each controller was given, 9 to a row.

Every probe pose, frame and error is the recording's. The arm is display only, as in the videos:
``_fr3.py`` places it by inverse kinematics so that its probe sits at each logged pose. The FR3's
meshes are MuJoCo Menagerie's (Apache-2.0), decimated.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fr3 import FR3, HOME
from _robot_scene import ADAPTER_MM, COUCH_Z, PROBE_MM, _rz, world_from_ct
from render_trailer import LUMBAR, build_scene, goal_pose, load_episode

BONES = (*LUMBAR, "T12", "T11", "S1", "sacrum")
CONTROLLERS = {"atlas": "retrieval_single_cem", "wm": "atlas_goal_image"}


class Pack:
    """Meshes and arrays in one buffer: int16 positions, int8 normals, 16- or 32-bit indices."""

    def __init__(self) -> None:
        self.chunks, self.size = [], 0

    def put(self, a: np.ndarray) -> int:
        b = np.ascontiguousarray(a).tobytes()
        b += b"\0" * (-len(b) % 4)
        self.chunks.append(b)
        self.size += len(b)
        return self.size - len(b)

    def mesh(self, m) -> dict:
        """``m``: a triangulated pyvista mesh with point normals, in metres."""
        v, n = np.asarray(m.points, float), np.asarray(m.point_data["Normals"], float)
        f = m.faces.reshape(-1, 4)[:, 1:]
        o = (v.min(0) + v.max(0)) / 2
        s = float(np.abs(v - o).max())
        wide = 2 if len(v) < 65536 else 4
        return {"n": len(v), "f": len(f), "o": o.round(6).tolist(), "s": round(s, 7), "w": wide,
                "p": self.put(np.round((v - o) / s * 32767).astype("<i2")),
                "k": self.put(np.round(n * 127).astype("i1")),
                "i": self.put(f.astype("<u2" if wide == 2 else "<u4"))}


def poly(v, f):
    import pyvista as pv
    return pv.PolyData(np.asarray(v, float), np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel())


def body_mesh(v, f, W: np.ndarray, keep: float, smooth: int):
    """A CT surface without its voxel staircase (Taubin, no shrinking), decimated, in metres."""
    m = poly(v, f).transform(W, inplace=False).smooth_taubin(n_iter=4 * smooth, pass_band=0.02)
    m = m.decimate(1 - keep).smooth_taubin(n_iter=smooth, pass_band=0.05).clean()
    m = m.scale(1e-3, inplace=False)
    return m.compute_normals(auto_orient_normals=True, split_vertices=False, consistent_normals=True)


def link_mesh(path: Path, triangles: int):
    import pyvista as pv
    m = pv.read(str(path)).extract_surface(algorithm="dataset_surface").clean().triangulate()
    m = pv.PolyData(m.points, m.faces)                     # the faces alone, without stray lines
    if m.n_cells > triangles:
        m = m.decimate(1 - triangles / m.n_cells)
    return m.compute_normals(split_vertices=True, feature_angle=32, auto_orient_normals=False)


def sprite(frames: np.ndarray, cols: int = 9) -> Image.Image:
    n, h, w = frames.shape
    sheet = np.zeros((int(np.ceil(n / cols)) * h, cols * w), np.uint8)
    hi = max(float(np.percentile(frames, 99.6)), 1.0)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = 255 * np.clip(fr.astype(float) / hi, 0, 1) ** 0.85
    return Image.fromarray(sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--fr3", type=Path, default=None,
                    help="MuJoCo Menagerie's franka_fr3 folder (default third_party/mujoco_menagerie/franka_fr3)")
    ap.add_argument("--out", type=Path, default=Path("docs/demo/data"))
    args = ap.parse_args()

    eps = {k: load_episode(args.episodes / f"{p}__{args.patient}__ep{args.episode}.npz")
           for k, p in CONTROLLERS.items()}
    if not np.allclose(eps["atlas"]["pose"][0], eps["wm"]["pose"][0], atol=1e-6):
        raise SystemExit("the two episodes do not share their start pose")
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
    gT = goal_pose(args.patient, eps["atlas"]["goal"][0])
    W = world_from_ct(scene, gT)
    pack = Pack()
    M = scene["meshes"]
    out = {"patient": args.patient, "episode": args.episode, "couch": COUCH_Z / 1000}

    skin = body_mesh(*M["skin"], W, 0.20, 30)
    out["skin"] = pack.mesh(skin)
    out["bounds"] = np.round(skin.bounds, 4).tolist()
    y0, y1 = skin.bounds[2], skin.bounds[3]
    out["bones"] = {}
    for name in BONES:
        if name not in M:
            continue
        m = body_mesh(*M[name], W, 0.30, 15)
        if y0 + 0.015 < float(np.median(m.points[:, 1])) < y1 - 0.015:
            out["bones"][name] = pack.mesh(m)

    # the arm: one mesh per link and material, the kinematics, and the joints for either probe
    tool = np.eye(4)
    tool[2, 3] = 107.0 + ADAPTER_MM + PROBE_MM
    tool = tool @ _rz(-np.pi / 4)
    arm = FR3(args.fr3, tool=tool) if args.fr3 else FR3(tool=tool)

    def metres(T):
        T = np.array(T, float)
        T[:3, 3] /= 1000
        return np.round(T, 6).ravel().tolist()

    out["arm"] = {"tool": metres(tool), "links": []}
    for ln in arm.links:
        groups = {}
        for mesh, rgba in ln.visuals:
            groups.setdefault(tuple(rgba[:3]), []).append(link_mesh(arm.mesh_files[mesh], 5200))
        parts = [{"rgb": list(rgb), **pack.mesh(ms[0].merge(ms[1:], merge_points=False) if len(ms) > 1 else ms[0])}
                 for rgb, ms in groups.items()]
        out["arm"]["links"].append({"T": metres(ln.T_parent), "joint": ln.joint is not None, "parts": parts})

    corners = np.array([[-37.5, 0, 0, 1], [37.5, 0, 0, 1], [37.5, 0, 100, 1], [-37.5, 0, 100, 1]], float)
    out["goal"] = np.round((corners @ (W @ gT).T)[:, :3] / 1000, 5).tolist()
    out["controllers"] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for key, ep in eps.items():
        poses = np.einsum("ij,njk->nik", W, ep["pose"])
        q, joints, worst = HOME.copy(), [], 0.0
        for T in poses:
            q, pe, _ = arm.ik(T, q)
            joints.append(q.copy())
            worst = max(worst, pe)
        poses[:, :3, 3] /= 1000
        out["controllers"][key] = {"policy": CONTROLLERS[key], "poses": pack.put(poses.astype("<f4")),
                                   "joints": pack.put(np.array(joints, "<f4")), "n": len(poses),
                                   "err": np.round(ep["err"], 1).tolist(), "tile": [150, 200], "cols": 9}
        sprite(ep["frame"]).save(args.out / f"{key}.jpg", quality=90)
        print(f"{key}: error {ep['err'][0]:.1f} -> {ep['err'][-1]:.1f} mm; the arm's probe within {worst:.2f} mm of every logged pose")
    (args.out / "episode.bin.gz").write_bytes(gzip.compress(b"".join(pack.chunks), 9, mtime=0))
    (args.out / "episode.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out} ({sum(p.stat().st_size for p in args.out.iterdir()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
