"""Export the geometry `render_atlas3d.py` draws, from the project environment.

The renderer runs in a separate environment with pyvista (none of the project's own
dependencies), so everything it needs is precomputed here and written to one npz:

- L1-L5 isosurfaces of the population atlas at occupancy 0.3, in canonical millimetres.
  Each channel is upsampled x3, smoothed (sigma 1.2 voxels) and zero-padded before
  marching cubes, so surfaces cut by the grid edge (the top of L1) come out closed.
- The L4 standard-view probe pose (population mean) and the mean L4 centroid.
- The four corners of the linear-array image the main-mode dataset was rendered with
  (`sonogym_mb`, 150 x 200 px at 0.5 mm: 75 mm wide, 100 mm deep), in the plane spanned by
  the lateral axis and the probe-to-L4 direction.

Full pipeline::

    python scripts/report/export_atlas3d_geometry.py --out <dir>/atlas3d_geometry.npz
    xvfb-run -a <pyvista-env>/bin/python scripts/report/render_atlas3d.py \
        <dir>/atlas3d_geometry.npz <dir>/atlas3d.png -140 28
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[2]
LINEAR_WIDTH_MM, LINEAR_DEPTH_MM = 75.0, 100.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=ROOT / "data/out/main/atlas/spine_cpr.npz")
    ap.add_argument("--target", type=Path, default=ROOT / "results/atlas/target_spine_cpr.json")
    ap.add_argument("--iso", type=float, default=0.3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    atlas = np.load(args.atlas, allow_pickle=True)
    occ = atlas["occupancy"]
    tgt = json.loads(args.target.read_text())
    mm = np.asarray(tgt["scale_mm_per_unit"], dtype=float)
    probe = np.asarray(tgt["mu"], dtype=float) * mm
    l4 = atlas["centroids_u"][:, 3].mean(0) * mm

    out: dict[str, np.ndarray] = {}
    upsample, pad = 3, 4
    step = mm / (occ.shape[1] * upsample)
    for c in range(occ.shape[0]):
        v = np.pad(gaussian_filter(zoom(occ[c], upsample, order=1), 1.2), pad)
        verts, faces, _, _ = marching_cubes(v, args.iso, spacing=tuple(step))
        out[f"v{c}"] = (verts - pad * step).astype(np.float32)
        out[f"f{c}"] = faces.astype(np.int32)

    d = (l4 - probe) / np.linalg.norm(l4 - probe)
    e = np.array([1.0, 0.0, 0.0])
    e -= d * (e @ d)
    e /= np.linalg.norm(e)
    w = LINEAR_WIDTH_MM / 2
    out["plane"] = np.array([probe - w * e, probe + w * e,
                             probe + w * e + LINEAR_DEPTH_MM * d,
                             probe - w * e + LINEAR_DEPTH_MM * d], dtype=np.float32)
    out.update(probe=probe, l4=l4, depth_dir=d, lat_dir=e, mm=mm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"-> {args.out}: probe {probe.round(1)} mm, L4 {l4.round(1)} mm, "
          f"distance {np.linalg.norm(l4 - probe):.1f} mm")


if __name__ == "__main__":
    main()
