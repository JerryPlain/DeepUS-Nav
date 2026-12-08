"""Export the 3-D scene of closed-loop episodes for `render_trajectory3d.py`.

The renderer runs in a separate pyvista environment, so everything it draws is computed
here from the project's own assets and written to one npz per episode:

- the patient's skin around the navigation rectangle, as a height-map grid in world mm
  (integer voxel heights smoothed for display only; NaN where no body);
- L1-L5 and the sacrum as isosurfaces of the patient's own label volume, in world mm;
- the probe paths of the two controllers, lifted 1.5 mm off the skin, plus the goal pose,
  its imaging plane and the 30-mm acquisition circle drawn on the skin.

Episodes are three rule-selected ones: among test
episodes that start outside 30 mm, the paired difference in final error (atlas minus world
model) closest to its 25th percentile, its median and its 75th percentile. Both controllers
start from the same pose in each episode.

    python scripts/report/export_trajectory3d.py --out <dir>                       # test, two controllers
    python scripts/report/export_trajectory3d.py --config val_family --out <dir>   # val, Atlas + four WMs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from axis_table import Spine  # noqa: E402

PICKS = [(25, "p25"), (50, "p50"), (75, "p75")]
# name -> (ledger with per-step probe positions, policy). "{pid}" is filled per patient.
# The first two entries define the selection rule: paired final error of the second minus
# the first ... i.e. Atlas minus the selected world model.
CONFIGS = {
    # the two controllers on test, from the per-axis re-run
    "test_pair": dict(
        split="test",
        traces={
            "atlas": ("results/test/axes_ledgers/axes_c0_single__test.episodes.jsonl", "retrieval_single_cem"),
            "vjepa2_dino_wm": ("results/test/axes_ledgers/axes_wm_h1__test.episodes.jsonl", "atlas_goal_image"),
        },
        originals=None,
    ),
    # world-model family: the four frozen WMs of Step 1 and Atlas on val; the positions come
    # from the three-patient re-run (`scripts/slurm/traj3d_val_submit.sh`) and the selection
    # rule and the check use the original 42-patient val ledgers
    "val_family": dict(
        split="val",
        traces={
            name: (f"results/eval/closed_loop/traj3d_val_{name}__{{pid}}.episodes.jsonl", policy)
            for name, policy in [("atlas", "retrieval_single_cem"), ("vjepa2_dino_wm", "atlas_goal_image"),
                                 ("dinov2_dino_wm", "atlas_goal_image"), ("vjepa2_vjepa2_ac", "atlas_goal_image"),
                                 ("dinov2_vjepa2_ac", "atlas_goal_image")]
        },
        originals={
            "atlas": ("results/val/ledgers/valc_c0_single__val.episodes.jsonl", "retrieval_single_cem"),
            **{name: (f"results/val/ledgers/step1_{name}_h1__val.episodes.jsonl", "atlas_goal_image")
               for name in ("vjepa2_dino_wm", "dinov2_dino_wm", "vjepa2_vjepa2_ac", "dinov2_vjepa2_ac")},
        },
    ),
}
BONES = {"L1": 31, "L2": 30, "L3": 29, "L4": 28, "L5": 27, "sacrum": 25}
LINEAR_WIDTH_MM, LINEAR_DEPTH_MM = 75.0, 100.0
ACQUIRE_MM = 30.0
LIFT_MM = 1.5


def load(path: str | Path, policy: str) -> dict[tuple, dict]:
    out = {}
    path = ROOT / path
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["policy"] == policy:
            out[(r["patient"], r["episode"])] = r["metrics"]
    return out


def pick_episodes(wm: dict, atlas: dict) -> list[tuple[str, tuple]]:
    """Among episodes starting outside 30 mm, the paired final-error difference (atlas minus
    world model) closest to its 25th, 50th and 75th percentile."""
    keys = sorted(set(wm) & set(atlas))
    start = np.array([atlas[k]["ours_pos_error_trace_mm"][0] for k in keys])
    diff = np.array([atlas[k]["ours_pos_error_trace_mm"][-1] - wm[k]["ours_pos_error_trace_mm"][-1]
                     for k in keys])
    eligible = np.flatnonzero(start > 30)
    picks = []
    for pct, tag in PICKS:
        target = np.percentile(diff[eligible], pct)
        i = eligible[np.argmin(np.abs(diff[eligible] - target))]
        picks.append((tag, keys[i]))
    return picks


def nan_gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that ignores NaNs (normalised convolution)."""
    valid = np.isfinite(a)
    num = gaussian_filter(np.where(valid, a, 0.0), sigma)
    den = gaussian_filter(valid.astype(float), sigma)
    out = np.full_like(a, np.nan, dtype=float)
    ok = den > 0.3
    out[ok] = num[ok] / den[ok]        # small holes are filled; large gaps stay NaN
    return out


def bone_mesh(labels: np.ndarray, label_id: int, affine: np.ndarray, sigma: float = 1.0):
    idx = np.argwhere(labels == label_id)
    if len(idx) == 0:
        return None
    pad = 4
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, labels.shape)
    sub = (labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == label_id).astype(float)
    sub = gaussian_filter(sub, sigma)
    verts, faces, _, _ = marching_cubes(sub, 0.5)
    verts = verts + lo
    world = verts @ affine[:3, :3].T + affine[:3, 3]
    return world.astype(np.float32), faces.astype(np.int32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="directory for <tag>.npz + picks.json")
    ap.add_argument("--margin", type=float, nargs=4, default=(18.0, 42.0, 14.0, 14.0),
                    metavar=("LAT_NEG", "LAT_POS", "CRANIAL", "CAUDAL"),
                    help="grid cells of skin kept around the content (spine, paths, circle) on each side; the +x "
                         "side is larger because the renderer's camera tilts towards +x and the deep spine "
                         "projects that way")
    ap.add_argument("--skin-sigma", type=float, default=3.0, help="display smoothing of the skin height, grid cells")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="test_pair")
    args = ap.parse_args()

    from deepusnav.anatomy.patient import PatientAsset
    from deepusnav.envs.usnav_env import ImagingConfig, NavTask

    cfg = CONFIGS[args.config]
    names = list(cfg["traces"])
    rule = cfg["originals"] or cfg["traces"]
    atlas_all = load(*rule["atlas"])
    wm_all = load(*rule["vjepa2_dino_wm"])
    picks = pick_episodes(wm_all, atlas_all)

    def traces_for(pid: str, key: tuple) -> dict[str, dict]:
        """name -> episode dict with per-step positions, for one patient (episode ``key`` present)."""
        out = {}
        for name, (path, policy) in cfg["traces"].items():
            run = load(path.format(pid=pid), policy)
            if key not in run:
                print(f"  {name}: no positions yet for {pid} ep {key[1]} ({path.format(pid=pid)})")
                continue
            if cfg["originals"]:
                orig = load(*cfg["originals"][name])
                for k in run:
                    if k in orig:
                        d = np.abs(np.asarray(run[k]["ours_pos_error_trace_mm"])
                                   - np.asarray(orig[k]["ours_pos_error_trace_mm"])).max()
                        if d > 1e-3:
                            # GPU re-runs are not always bit-exact; a path that is not the
                            # scored episode must not be drawn next to the scored numbers.
                            print(f"  {name} {k} re-run differs from the original by {d:.2f} mm; dropped")
                            run[k] = None
                run = {k: v for k, v in run.items() if v is not None}
                if key not in run:
                    continue
            out[name] = run
        return out
    spine = Spine("main")
    task, geometry = NavTask(), ImagingConfig().geometry
    args.out.mkdir(parents=True, exist_ok=True)
    meta = []
    for tag, key in picks:
        pid, ep = key
        runs = traces_for(pid, key)
        if "atlas" not in runs or "vjepa2_dino_wm" not in runs:
            print(f"{tag}: {pid} ep {ep} skipped, positions missing")
            continue
        p = PatientAsset.load(ROOT / "data/patients" / pid)
        hm, A = p.heightmap, p.affine
        Ainv = np.linalg.inv(A)

        # ---- bones ----
        labels = np.asarray(p.labels)
        bones = {}
        for bname, lid in BONES.items():
            mesh = bone_mesh(labels, lid, A)
            if mesh is not None:
                bones[bname] = mesh
        lumbar = np.vstack([bones[n][0] for n in ("L1", "L2", "L3", "L4", "L5") if n in bones])
        lum_idx = lumbar @ Ainv[:3, :3].T + Ainv[:3, 3]

        # ---- skin patch around the content: lumbar spine, both paths, the acquisition circle ----
        b = task.bounds_for(p)
        Wall = np.vstack([np.asarray(run[key]["ours_probe_world_mm_trace"], dtype=float) for run in runs.values()])
        content = np.vstack([lum_idx, Wall @ Ainv[:3, :3].T + Ainv[:3, 3]])
        g0 = task.goal_command(p, geometry)
        r = ACQUIRE_MM / hm.spacing_mm
        content = np.vstack([content, [[g0.x - r[0], 0, g0.z - r[2]], [g0.x + r[0], 0, g0.z + r[2]]]])
        cranial = float(np.sign(p.target("vertebrae_L1").centroid_mm[2] - p.target("vertebrae_L5").centroid_mm[2]))
        lat_neg, lat_pos, cr_m, ca_m = args.margin
        k_lo_m, k_hi_m = (ca_m, cr_m) if cranial > 0 else (cr_m, ca_m)
        i0, i1 = int(np.floor(content[:, 0].min() - lat_neg)), int(np.ceil(content[:, 0].max() + lat_pos))
        k0, k1 = int(np.floor(content[:, 2].min() - k_lo_m)), int(np.ceil(content[:, 2].max() + k_hi_m))
        j = hm.lowest_j.astype(float)
        j[~hm.valid_mask()] = np.nan
        js = nan_gaussian(j, args.skin_sigma)
        ii, kk = np.meshgrid(np.arange(i0, i1 + 1), np.arange(k0, k1 + 1), indexing="ij")
        jj = js[i0:i1 + 1, k0:k1 + 1]
        vox = np.stack([ii, jj, kk], -1).astype(float)
        skin = vox @ A[:3, :3].T + A[:3, 3]           # (NI, NK, 3), NaN where no body
        # outward normal of the skin = minus the inward axial the environment stores
        outward = -hm.axial[i0:i1 + 1, k0:k1 + 1]

        def on_skin(x: np.ndarray, z: np.ndarray, lift: float) -> np.ndarray:
            """World points of grid columns (x, z) on the smoothed skin, lifted outward."""
            jl = map_coordinates(np.nan_to_num(js, nan=np.nanmean(js)), [x, z], order=1)
            pts = np.stack([x, jl, z], -1) @ A[:3, :3].T + A[:3, 3]
            n = np.stack([map_coordinates(-hm.axial[..., c], [x, z], order=1) for c in range(3)], -1)
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
            return pts + lift * n

        # ---- paths ----
        paths = {}
        for name, run in runs.items():
            W = np.asarray(run[key]["ours_probe_world_mm_trace"], dtype=float)
            V = W @ Ainv[:3, :3].T + Ainv[:3, 3]
            paths[name] = on_skin(V[:, 0], V[:, 2], LIFT_MM)
        atlas, wm = runs["atlas"], runs["vjepa2_dino_wm"]
        # ---- goal pose, imaging plane, acquisition circle ----
        g = task.goal_command(p, geometry)
        T = hm.pose(g.x, g.z, g.alpha)
        goal = on_skin(np.array([g.x]), np.array([g.z]), 0.0)[0]
        # cross-check against the logged errors (exact for axis-aligned affines)
        m = atlas[key]
        est = np.asarray(m["ours_probe_world_mm_trace"][0][::2]) - np.array(
            [m["ours_pos_error_x_trace_mm"][0], m["ours_pos_error_y_trace_mm"][0]])
        if np.abs(est - T[:3, 3][[0, 2]]).max() > 1.0:
            print(f"warning: {pid} goal from task {T[:3, 3][[0, 2]]} vs from trace {est}")
        lat, elev, axial = T[:3, 0], T[:3, 1], T[:3, 2]
        l4 = p.target("vertebrae_L4").centroid_mm
        d = l4 - T[:3, 3]
        d -= lat * (d @ lat)                        # depth direction inside the image plane
        d /= np.linalg.norm(d)
        w = LINEAR_WIDTH_MM / 2
        plane = np.array([T[:3, 3] - w * lat, T[:3, 3] + w * lat,
                          T[:3, 3] + w * lat + LINEAR_DEPTH_MM * d,
                          T[:3, 3] - w * lat + LINEAR_DEPTH_MM * d])
        th = np.linspace(0, 2 * np.pi, 181)
        sp = hm.spacing_mm
        circle = on_skin(g.x + ACQUIRE_MM / sp[0] * np.cos(th), g.z + ACQUIRE_MM / sp[2] * np.sin(th), 1.0)
        rect = np.array([[b[0, 0], b[0, 1]], [b[1, 0], b[0, 1]], [b[1, 0], b[1, 1]], [b[0, 0], b[1, 1]], [b[0, 0], b[0, 1]]])
        rect_pts = []
        for a, c in zip(rect[:-1], rect[1:]):
            t = np.linspace(0, 1, 60)[:, None]
            seg = a + t * (c - a)
            rect_pts.append(on_skin(seg[:, 0], seg[:, 1], 0.8))
        rect_pts = np.vstack(rect_pts)

        out: dict[str, np.ndarray] = dict(skin=skin.astype(np.float32), skin_normal=outward.astype(np.float32),
                                          goal=goal, goal_pose=T, plane=plane.astype(np.float32),
                                          circle=circle.astype(np.float32), rect=rect_pts.astype(np.float32),
                                          l4=l4)
        for name, pts in paths.items():
            out[f"path_{name}"] = pts.astype(np.float32)
        for bname, mesh in bones.items():
            out[f"v_{bname}"], out[f"f_{bname}"] = mesh
        np.savez(args.out / f"{tag}.npz", **out)

        spacing, cranial = spine(pid)
        fa, fw = atlas[key]["ours_pos_error_trace_mm"][-1], wm[key]["ours_pos_error_trace_mm"][-1]
        meta.append(dict(tag=tag, patient=pid, episode=int(ep), split=cfg["split"], controllers=list(paths),
                         final_atlas_mm=float(fa), final_wm_mm=float(fw),
                         final_mm={n: float(r[key]["ours_pos_error_trace_mm"][-1]) for n, r in runs.items()},
                         best_mm={n: float(min(r[key]["ours_pos_error_trace_mm"])) for n, r in runs.items()},
                         start_mm=float(atlas[key]["ours_pos_error_trace_mm"][0]),
                         best_atlas_mm=float(min(atlas[key]["ours_pos_error_trace_mm"])),
                         best_wm_mm=float(min(wm[key]["ours_pos_error_trace_mm"])),
                         level_spacing_mm=float(spacing), cranial_sign=float(cranial),
                         steps=int(len(paths["atlas"]))))
        print(f"{tag}: {pid} ep {ep}  start {meta[-1]['start_mm']:.1f} mm  final "
              + "  ".join(f"{n} {v:.1f}" for n, v in meta[-1]["final_mm"].items())
              + f"  skin {skin.shape[:2]}")
    (args.out / "picks.json").write_text(json.dumps(meta, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
