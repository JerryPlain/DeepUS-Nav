"""Export recorded episodes for the interactive demo page (docs/index.html).

    <python with pyvista> scripts/report/export_web_demo.py --episodes results/episodes \\
        --patient s0940 --episode 1 --out docs/demo/data

For one (patient, episode) recorded by `record_episode.py` for both controllers, writes

- ``<tag>.bin`` + ``<tag>.json``: the patient's skin, lumbar spine and pelvis as decimated
  meshes, the goal plane, and each controller's 81 logged probe poses and true errors, all in
  a display frame (millimetres, origin at the lumbar centre, +y out of the back, +z cranial);
- ``<tag>__<controller>.jpg``: every B-mode frame the controller was given, as a 9 x 9 sprite
  sheet of 150 x 200 tiles, and
- ``index.json``: the list of exported episodes.

Nothing is re-simulated: every pose, frame and error is the recording's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_trailer import LUMBAR, build_scene, goal_pose, load_episode

KEEP = {**LUMBAR, "T12": 32, "T11": 33, "S1": 26, "sacrum": 25}
CONTROLLERS = {"atlas": "retrieval_single_cem", "wm": "atlas_goal_image"}


def display_frame(goal_T: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """4x4 map from CT world mm to the display frame: +y out of the back, +z cranial."""
    up = -goal_T[:3, 2] / np.linalg.norm(goal_T[:3, 2])
    cran = np.array([0.0, 0.0, 1.0]) - up * up[2]
    cran /= np.linalg.norm(cran)
    right = np.cross(up, cran)
    R = np.stack([right, up, cran])                 # rows: display x, y, z
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ centre
    return M


def decimate(v: np.ndarray, f: np.ndarray, keep: float, smooth: int = 15):
    """Smooth away the CT's voxel staircase (Taubin: no shrinking), decimate, smooth the result."""
    import pyvista as pv
    mesh = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel())
    mesh = mesh.smooth_taubin(n_iter=4 * smooth, pass_band=0.02).decimate(1 - keep)
    mesh = mesh.smooth_taubin(n_iter=smooth, pass_band=0.05).clean()
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    return np.asarray(mesh.points, np.float32), np.asarray(faces, np.uint32)


def sprite(frames: np.ndarray) -> Image.Image:
    n, h, w = frames.shape
    cols = 9
    rows = int(np.ceil(n / cols))
    sheet = np.zeros((rows * h, cols * w), np.uint8)
    hi = max(float(np.percentile(frames, 99.5)), 1.0)
    for i, fr in enumerate(frames):
        g = np.clip(fr.astype(float) / hi, 0, 1) ** 0.8
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = (g * 255).astype(np.uint8)
    return Image.fromarray(sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--label", default=None, help="how the page names this episode")
    ap.add_argument("--out", type=Path, default=Path("docs/demo/data"))
    args = ap.parse_args()

    tag = f"{args.patient}_ep{args.episode}"
    eps = {k: load_episode(args.episodes / f"{p}__{args.patient}__ep{args.episode}.npz")
           for k, p in CONTROLLERS.items()}
    scene = build_scene(args.patient, args.episodes / f"scene_{args.patient}.npz")
    gT = goal_pose(args.patient, eps["atlas"]["goal"][0])
    M = display_frame(gT, np.asarray(scene["centre"], float))

    def to_display(p):
        return (np.asarray(p, float) @ M[:3, :3].T + M[:3, 3]).astype(np.float32)

    chunks, manifest = [], {"meshes": {}, "controllers": {}}
    offset = 0

    def put(arr: np.ndarray) -> dict:
        nonlocal offset
        b = np.ascontiguousarray(arr).tobytes()
        pad = (-len(b)) % 4
        chunks.append(b + b"\0" * pad)
        out = {"offset": offset, "length": int(arr.size), "dtype": str(arr.dtype)}
        offset += len(b) + pad
        return out

    z0, z1 = scene["crop_z"]
    for name, (v, f) in scene["meshes"].items():
        if name != "skin" and name not in KEEP:
            continue
        zc = float(np.median(v[:, 2]))
        if name != "skin" and not z0 + 20 < zc < z1 - 20:
            continue
        keep = 0.18 if name == "skin" else 0.22
        dv, df = decimate(v, f, keep, smooth=30 if name == "skin" else 15)
        manifest["meshes"][name] = {"positions": put(to_display(dv)), "index": put(df),
                                    "kind": "skin" if name == "skin" else
                                    ("target" if name == "L4" else
                                     ("spine" if name in LUMBAR or name in ("T12", "T11", "S1", "sacrum")
                                      else "context"))}
    w, d = 37.5, 100.0
    corners = np.array([[-w, 0, 0, 1], [w, 0, 0, 1], [w, 0, d, 1], [-w, 0, d, 1]], float) @ gT.T
    manifest["goal_plane"] = to_display(corners[:, :3]).round(2).tolist()
    for key, ep in eps.items():
        poses = np.einsum("ij,njk->nik", M, ep["pose"]).astype(np.float32)
        manifest["controllers"][key] = {
            "policy": CONTROLLERS[key], "poses": put(poses), "n": len(poses),
            "err": np.round(ep["err"], 2).tolist(),
            "err_xy": np.round(ep["err_xy"], 2).tolist(),
            "sprite": f"{tag}__{key}.jpg", "tile": [150, 200], "cols": 9}
        args.out.mkdir(parents=True, exist_ok=True)
        sprite(ep["frame"]).save(args.out / f"{tag}__{key}.jpg", quality=88)
    manifest.update(patient=args.patient, episode=args.episode, bin=f"{tag}.bin",
                    label=args.label or f"test patient {args.patient}, episode {args.episode}")
    (args.out / f"{tag}.bin").write_bytes(b"".join(chunks))
    (args.out / f"{tag}.json").write_text(json.dumps(manifest, separators=(",", ":")))
    index = args.out / "index.json"
    entries = json.loads(index.read_text()) if index.exists() else []
    entries = [e for e in entries if e["tag"] != tag] + [{"tag": tag, "label": manifest["label"]}]
    index.write_text(json.dumps(entries, indent=1))
    size = sum(p.stat().st_size for p in args.out.glob(f"{tag}*"))
    print(f"wrote {args.out}/{tag}.* ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
