#!/usr/bin/env python
"""Where each controller's cost puts the target, over one test patient's back.

    PYTHONPATH=third_party/vjepa2:src:. python scripts/report/plot_cost_maps.py --patient s0940 \\
        --device cuda --cache results/analysis/cost_maps_s0940.npz --out results/figures/cost_maps

A grid of probe positions over the patient's lumbar back, every one at the goal's in-plane angle.
At each, the simulator renders the frame (fixed imaging parameters, as in
``scripts/experiments/probe_cost_landscape.py``, which measures the same quantities over 42
validation patients), the frozen V-JEPA 2 encoder embeds it, and three numbers are read off:

(a) the **true distance** from that pose to the patient's own goal, the L4 plane (the evaluator's);
(b) the **world model's goal cost** on the true frame: the mean feature distance to the five nearest
    of the 1,998 appearance exemplars (training frames near L4) -- what the world model would score
    if it predicted that frame perfectly;
(c) the **representative atlas's cost** of the frame: the expected distance to the population L4
    target over the 32 hypotheses it retrieves (the cost of staying where it is).

The two recorded episodes from the same start (``record_episode.py``) are drawn over all three, with
L4's outline under the skin and the levels of L1-L5 on the axis.
This is analysis, not a policy: the true distance is the evaluator's. ``--cache`` keeps every
computed row, so a stopped run resumes; ``--plot-only`` redraws from it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

LUMBAR = ("L1", "L2", "L3", "L4", "L5")


def compute(args) -> None:
    import torch

    from deepusnav.anatomy.patient import load_population
    from deepusnav.envs.usnav_env import NavTask, USNavEnv
    from deepusnav.models.atlas_probe import (load_metric_index, neighbour_weights, representation,
                                              retrieve_neighbours)
    from deepusnav.models.world_model_data import as_unit_interval, letterbox
    from deepusnav.modes import get_mode
    from deepusnav.probe.imaging import ImagingConfig
    from deepusnav.probe.surface_cmd import SurfaceCommand
    from deepusnav.us.reslice import LinearArrayGeometry

    target = json.loads(args.target.read_text())
    mu, scale = np.asarray(target["mu"], float), np.asarray(target["scale_mm_per_unit"], float)
    metric, bank_z, bank_u, meta = load_metric_index(args.index, args.device)
    bank_u = np.asarray(bank_u)
    if args.patient in set(meta["fitted_on"]) | set(target["subjects"]):
        raise SystemExit(f"{args.patient} was used to build the atlas")
    goals = torch.as_tensor(np.load(args.goal_feats).astype(np.float32), device=args.device)
    spec = importlib.util.spec_from_file_location("cache_latents", ROOT / "scripts/data/cache_latents.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    enc, size, patch, key = mod.load_encoder(meta["encoder"], args.device)

    @torch.no_grad()
    def embed(obs: np.ndarray) -> np.ndarray:
        unit = as_unit_interval(obs)
        z = enc.forward_features(letterbox(torch.from_numpy(unit[None]), size, patch).to(args.device))[key][0]
        return representation(z.float().cpu().numpy()[None], meta["representation"]).reshape(1, -1)

    def appearance(feat: np.ndarray) -> float:
        d = torch.cdist(torch.as_tensor(feat, dtype=torch.float32, device=args.device), goals)
        return float(d.topk(args.goal_k, dim=1, largest=False).values.mean())

    def atlas(feat: np.ndarray) -> float:
        d, i = retrieve_neighbours(bank_z, metric.embed(feat), k=args.neighbours, device=args.device)
        dist = np.linalg.norm((bank_u[i] - mu) * scale, axis=2)
        return float((neighbour_weights(d) * dist).sum(axis=1)[0])

    geometry = LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)
    task = NavTask()
    env = USNavEnv(load_population(str(get_mode("main").patients), [args.patient]), task,
                   imaging=ImagingConfig(geometry=geometry, randomize=False, device=args.device), seed=0)
    env.rng = np.random.default_rng(0)
    env.reset(patient_id=args.patient)
    p = env.patient
    hm = p.heightmap
    goal = task.goal_command(p, geometry)
    sp = float(hm.spacing_mm[0])
    lat = np.arange(-args.lateral_mm, args.lateral_mm + 1e-6, args.step_mm)
    cc = np.arange(-args.caudal_mm, args.cranial_mm + 1e-6, args.step_mm)
    shape = (len(cc), len(lat))
    rec = {k: np.full(shape, np.nan) for k in ("true", "wm", "atlas")}
    done = np.zeros(len(cc), bool)
    if args.cache.exists():
        z = np.load(args.cache)
        if z["lat"].shape == lat.shape and z["cc"].shape == cc.shape:
            rec = {k: z[k].copy() for k in rec}
            done = z["done"].copy()
    # footprints of L1-L5 on the height-map grid: the columns each vertebra occupies
    labels = np.asarray(p.labels)
    feet = {}
    for name in LUMBAR:
        cols = np.argwhere(labels == p.target(f"vertebrae_{name}").label_id)[:, [0, 2]]
        feet[name] = np.unique(cols, axis=0).astype(float)

    def save():
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.cache.with_suffix(".tmp.npz")
        np.savez(tmp, lat=lat, cc=cc, done=done, goal=np.array([goal.x, goal.z, goal.alpha]), spacing=sp,
                 **rec, **{f"foot_{n}": v for n, v in feet.items()})
        tmp.rename(args.cache)

    for r, c in enumerate(cc):
        if done[r]:
            continue
        for q, la in enumerate(lat):
            x, zz = goal.x + la / sp, goal.z + c / sp
            if not hm.is_valid(x, zz):
                continue
            obs, info = env.reset(patient_id=args.patient, command=SurfaceCommand(x, zz, goal.alpha))
            f = embed(obs)
            rec["true"][r, q] = float(info.pos_error_mm)
            rec["wm"][r, q] = appearance(f)
            rec["atlas"][r, q] = atlas(f)
        done[r] = True
        save()
        print(f"row {r + 1}/{len(cc)}", flush=True)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def plot(args) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy import ndimage

    from style.readme import C, W, apply, save

    z = np.load(args.cache)
    if not z["done"].all():
        raise SystemExit(f"{args.cache} is not complete: run without --plot-only first")
    lat, cc, sp = z["lat"], z["cc"], float(z["spacing"])
    gx, gz = float(z["goal"][0]), float(z["goal"][1])
    ep = {}
    for key, pol in (("atlas", args.atlas_policy), ("wm", args.wm_policy)):
        e = np.load(args.episodes / f"{pol}__{args.patient}__ep{args.episode}.npz")
        cmd = np.asarray(e["command"], float)
        ep[key] = np.c_[(cmd[:, 0] - gx) * sp, (cmd[:, 1] - gz) * sp]

    apply()
    from matplotlib import patheffects

    gold, ink = C["gold"], "#555555"
    ramp = ["#262A31", "#5B616B", "#A3A8AF", "#E4E6E9", "#FFFFFF"]
    cmap = LinearSegmentedColormap.from_list("near", ramp)
    halo = [patheffects.withStroke(linewidth=3.2, foreground="white")]
    ext = (lat[0] - args.step_mm / 2, lat[-1] + args.step_mm / 2, cc[0] - args.step_mm / 2,
           cc[-1] + args.step_mm / 2)
    # the vertebrae's footprints, as outlines on the same mm grid
    res = 0.5
    gxs = np.arange(ext[0], ext[1], res)
    gzs = np.arange(ext[2], ext[3], res)
    outlines, level = {}, {}
    for name in LUMBAR:
        f = z[f"foot_{name}"]
        mm = np.c_[(f[:, 0] - gx) * sp, (f[:, 1] - gz) * sp]
        occ = np.zeros((len(gzs), len(gxs)), bool)
        i = np.round((mm[:, 1] - gzs[0]) / res).astype(int)
        j = np.round((mm[:, 0] - gxs[0]) / res).astype(int)
        ok = (i >= 0) & (i < len(gzs)) & (j >= 0) & (j < len(gxs))
        occ[i[ok], j[ok]] = True
        occ = ndimage.gaussian_filter(ndimage.binary_dilation(occ, iterations=3).astype(float), 6.0)
        outlines[name] = occ
        level[name] = float(mm[:, 1].mean())

    r_wm, r_at = spearman(z["true"], z["wm"]), spearman(z["true"], z["atlas"])
    panels = (("true", "True distance to L4", "what navigation needs"),
              ("wm", "World model's score", f"agrees with the truth: {r_wm:.2f}"),
              ("atlas", "Atlas's cost", f"agrees with the truth: {r_at:.2f}"))
    fig, axes = plt.subplots(1, 3, figsize=(W, 5.3), gridspec_kw={"wspace": 0.06})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.17)
    for ax, (key, title, sub) in zip(axes, panels):
        v = z[key]
        lo, hi = np.nanpercentile(v, [2, 98])
        ax.imshow(v, origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi,
                  interpolation="bicubic", aspect="equal")
        ax.contour(gxs, gzs, outlines["L4"], levels=[0.5], colors=[gold], linewidths=[2.0])
        for k, col in (("wm", C["wm"]), ("atlas", C["atlas"])):
            path = ep[k]
            ax.plot(path[:, 0], path[:, 1], color=col, lw=2.0, zorder=4, path_effects=halo)
            ax.plot(*path[-1], "o", ms=7, color=col, mec="white", mew=1.0, zorder=5)
        ax.plot(*ep["atlas"][0], "o", ms=7, mfc="white", mec=ink, mew=1.2, zorder=5)
        ax.plot(0, 0, marker="*", ms=12, color=gold, mec="#6B5420", mew=0.6, zorder=6)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(0, 1.075, title, transform=ax.transAxes, fontsize=10.5, fontweight="semibold",
                va="bottom")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=C["muted"], va="bottom")
    handles = [plt.Line2D([], [], color=C["atlas"], lw=2.4, label="atlas episode"),
               plt.Line2D([], [], color=C["wm"], lw=2.4, label="world-model episode"),
               plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=ink,
                          label="shared start"),
               plt.Line2D([], [], ls="", marker="*", ms=11, color=gold, label="goal"),
               plt.Line2D([], [], color=gold, lw=2.0, label="L4")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.065),
               handlelength=1.8, columnspacing=1.6)
    cax = fig.add_axes([0.36, 0.03, 0.28, 0.016])
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap)
    cax.set_xticks([])
    cax.set_yticks([])
    for spine in cax.spines.values():
        spine.set_visible(False)
    cax.text(-0.02, 0.5, "closer", transform=cax.transAxes, ha="right", va="center", fontsize=9,
             color=C["muted"])
    cax.text(1.02, 0.5, "farther", transform=cax.transAxes, ha="left", va="center", fontsize=9,
             color=C["muted"])
    save(fig, args.out)
    print(f"wrote {args.out}.pdf/.png; Spearman with the true distance on this grid: "
          f"world model {r_wm:+.2f}, atlas {r_at:+.2f} ({int(np.isfinite(z['true']).sum())} positions)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="s0940")
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes"))
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--atlas-policy", default="retrieval_single_cem")
    ap.add_argument("--wm-policy", default="atlas_goal_image")
    ap.add_argument("--index", type=Path, default=Path("checkpoints/atlas/metric_index.pt"))
    ap.add_argument("--target", type=Path, default=Path("checkpoints/atlas/atlas_target.json"))
    ap.add_argument("--goal-feats", type=Path, default=Path("checkpoints/atlas/goal_feats_15mm.npy"))
    ap.add_argument("--goal-k", type=int, default=5)
    ap.add_argument("--neighbours", type=int, default=32)
    ap.add_argument("--step-mm", type=float, default=6.0)
    ap.add_argument("--lateral-mm", type=float, default=60.0)
    ap.add_argument("--caudal-mm", type=float, default=60.0)
    ap.add_argument("--cranial-mm", type=float, default=120.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", type=Path, default=Path("results/analysis/cost_maps_s0940.npz"))
    ap.add_argument("--out", type=Path, default=Path("results/figures/cost_maps"))
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if not args.plot_only:
        compute(args)
    plot(args)


if __name__ == "__main__":
    main()
