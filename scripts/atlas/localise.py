"""Task 2b-R0: single-frame localisation on unseen patients, every read-out on one bank.

The atlas route's first gate, and the one every later stage assumes. Before a belief is
propagated (R1), before a belief ranks actions (R2), before a world model imagines the
next frame (R3), one frame of an unseen patient has to say roughly where on that patient
it was taken. Ranking cannot measure this -- inside a fan the anchor's error is common to
all eight candidates and cancels (`atlas_note.md` §8.4) -- so it is measured here, on the
frames themselves, with no fan and no cost.

**What is compared, and why these.** Every row localises the *same* query frames against
the *same* bank rows, so a difference between rows is the read-out and nothing else:

``oracle_nn``      the bank row nearest the query **in canonical space**, chosen with the
                   answer in hand. Not a method: the coverage floor of this bank. A learned
                   row far above it has failed to find a neighbour that exists.
``chance/k1``      a random bank row.
``chance/k8``      the plain mean of eight random bank rows -- the floor the shipped rule
                   and the shuffled bank are read against, because averaging eight
                   positions pulls any estimate toward the centre of the bank and that
                   alone beats a single random row.
``raw/k1``         cosine nearest neighbour on the frozen encoder feature -- the raw-encoder
                   number `probe_retrieval.py` reports, on this bank.
``raw/k8``         the same, averaged over eight neighbours the way the metric row is.
``coord``          the fitted regression head (`train_position_head.py`): the read-out the
                   five frozen-representation families all used.
``metric/k<n>``    the metric head and its index (`train_metric_head.py`): nearest
                   neighbours in a space whose distance is anatomical millimetres, their
                   coordinates inverse-distance averaged. ``k8`` is the shipped rule; the
                   others are the k sweep. ``k1`` is the strict form -- exactly one training
                   frame's coordinate -- since a weighted mean of several can land where no
                   patient was.
``metric/k8/shuffled_bank``  the same neighbours with the bank's coordinates permuted. The
                   retrieval analogue of the `wrong` atlas arm: if this is not at chance,
                   the number above it is not coming from the pairing of appearance with
                   position.

**Provenance.** Localising a 2D ultrasound frame in a 3D atlas with a network trained on
aligned volumes is AdLocUI -- "Adaptive 3D Localization of 2D Freehand Ultrasound Brain
Images", MICCAI 2022, arXiv:2209.05477. Retrieving frames in an embedding trained with the
probe's own location is "Image Retrieval with Intra-Sweep Representation Learning for Neck
Ultrasound Scanning Guidance", arXiv:2412.07741, 2024, with a contrastive loss. The metric
head differs from both in regressing the distance between two frames (see its module). The
statistics and their sources are in `deepusnav.atlas.localisation`.

**The gate this feeds** (the task ladder in `docs/atlas_note.md`): the shipped rule's
median error under the ~34 mm adjacent-vertebra scale; a paired improvement over `coord`
whose patient-level interval excludes zero; neighbours that come from more than one
patient; and a shuffled bank at chance. Failing the first two says the frozen
representation carries no cross-patient position that any read-out can recover, and the
route stops here.

Usage::

    python scripts/atlas/localise.py --split val --device cuda \\
        --json results/runs/val/task2b_atlas_integration/localisation/vjepa2_vitl__grid4x4.json \\
        --md   results/runs/val/task2b_atlas_integration/localisation/vjepa2_vitl__grid4x4.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.anatomy.patient import load_population
from deepusnav.atlas.localisation import (
    RECALL_MM,
    lumbar_centroids_u,
    lumbar_level,
    neighbour_diagnostics,
    paired_difference,
    summarise,
)
from deepusnav.models.atlas_probe import (
    canonical_offset_mm,
    frame_coordinates,
    load_head,
    load_metric_index,
    neighbour_weights,
    representation,
    retrieve_neighbours,
    weighted_coordinates,
)
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.modes import MODES, get_mode
from deepusnav.ranking import iter_shards

#: The adjacent-vertebra scale the gate reads the median against (L3-L4 centre distance
#: in the atlas is ~30 mm, the working figure elsewhere in the repository is 34 mm).
ADJACENT_LEVEL_MM = 34.0
SHIPPED_K = 8
#: CT axis of each component of the error (volumes are axis-aligned, rotation median 0°).
AXES = {"lateral": 0, "cranio_caudal": 2, "depth": 1}


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", type=Path,
                    default=Path("data/out/main/latents_fans/vjepa2_vitl"),
                    help="the fan cache: each fan's anchor and successors are the queries")
    ap.add_argument("--index", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"))
    ap.add_argument("--head", type=Path,
                    default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__n250.pt"),
                    help="the regression read-out the metric rows are paired against")
    ap.add_argument("--atlas-target", type=Path,
                    default=Path("results/atlas/target_spine_cpr.json"))
    ap.add_argument("--mode", choices=tuple(MODES), default="main")
    ap.add_argument("--split", default="val")
    ap.add_argument("--only", nargs="*", default=None, metavar="PID")
    ap.add_argument("--max-fans", type=int, default=8000,
                    help="as the ranking scores use, so the queries are the fans' frames")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 4, 8, 16, 32],
                    help="the k sweep; 8 is the shipped rule and is always included")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-raw", action="store_true",
                    help="omit the raw-encoder rows (the 16k-dim bank needs a GPU)")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    return ap.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse()
    ks = sorted(set(args.k) | {SHIPPED_K})
    preset = get_mode(args.mode)
    target = json.loads(args.atlas_target.read_text())
    frame_kind = target["frame"]

    metric, bank_z, bank_u, meta = load_metric_index(args.index, args.device)
    for key in ("bank_rows", "bank_owner", "features"):
        if key not in meta:
            raise SystemExit(
                f"{args.index} does not record `{key}`; it predates the version of "
                "train_metric_head.py that writes the bank's rows and owners. Refit it -- "
                "without them the raw and oracle rows cannot use the same bank.")
    if meta["frame"] != frame_kind:
        raise SystemExit(f"the target is in {frame_kind!r} and the index in {meta['frame']!r}")
    rep = meta["representation"]
    scale = np.asarray(meta["scale_mm_per_unit"], dtype=float)
    bank_owner = np.asarray(meta["bank_owner"])
    bank_rows = np.asarray(meta["bank_rows"])

    head, head_meta = load_head(args.head, args.device)
    if head_meta["representation"] != rep or head_meta["frame"] != frame_kind:
        raise SystemExit(
            f"the head reads {head_meta['representation']!r} in {head_meta['frame']!r}, "
            f"the index {rep!r} in {frame_kind!r}; the rows would not be paired")

    subjects = list(args.only) if args.only else list(
        split_lib.load(preset.split).subjects(args.split))
    for what, names in (("target", target["subjects"]), ("index", meta["fitted_on"]),
                        ("head", head_meta["fitted_on"])):
        leak = sorted(set(subjects) & set(names))
        if leak:
            raise SystemExit(f"the {what} was fitted on {len(leak)} of these subjects")

    raw_bank = None
    if not args.skip_raw:
        # The bank's own frozen features, from the cache the index was built from, so the
        # raw-encoder rows retrieve from exactly the rows the metric rows do.
        x = np.load(str(meta["features"]) + ".x.npy", mmap_mode="r")
        raw_bank = np.asarray(x[bank_rows], dtype=np.float32)
        print(f"raw bank: {raw_bank.shape[0]} x {raw_bank.shape[1]} from {meta['features']}")
    print(f"bank: {len(bank_z)} frames from {len(np.unique(bank_owner))} patients; "
          f"queries: {args.split}, {len(subjects)} subjects, up to {args.max_fans} fans")

    rng = np.random.default_rng(args.seed)
    bank_u_shuffled = bank_u[rng.permutation(len(bank_u))]
    scaled_bank_u = bank_u * scale

    cache = CachedLatents(Path(args.latents) / args.split)
    err: dict[str, list] = {}
    offset: dict[str, list] = {}
    lvl_hat: dict[str, list] = {}
    lvl_true, owner = [], []
    neigh: dict[str, list] = {"metric": [], "raw": []}
    neigh_w: dict[str, list] = {"metric": [], "raw": []}

    def record(name: str, u_hat: np.ndarray, true_mm, patient, cents) -> None:
        d = canonical_offset_mm(u_hat, true_mm, patient, frame_kind)
        offset.setdefault(name, []).append(d)
        err.setdefault(name, []).append(np.linalg.norm(d, axis=1))
        lvl_hat.setdefault(name, []).append(lumbar_level(u_hat, cents))

    for pid, batch, fans in iter_shards(preset.root / "transitions" / args.split,
                                        only=subjects, available=cache.patients,
                                        max_fans=args.max_fans):
        patient = load_population(str(preset.patients), [pid])[0]
        wanted = np.unique(np.concatenate([f.next_index for f in fans]
                                          + [np.array([f.anchor for f in fans])]))
        raw = np.concatenate([cache.gather(pid, wanted[i:i + args.chunk]).numpy()
                              for i in range(0, len(wanted), args.chunk)])
        feats = representation(raw, rep).reshape(len(raw), -1)
        true_mm, u_true = frame_coordinates(batch, patient, frame_kind, keep=wanted)
        cents = lumbar_centroids_u(patient, frame_kind)
        lvl_true.append(lumbar_level(u_true, cents))
        owner.append(np.full(len(wanted), pid))

        # Floors and ceiling, on this bank.
        _, o = retrieve_neighbours(scaled_bank_u, u_true * scale, k=1, device=args.device)
        record("oracle_nn", bank_u[o[:, 0]], true_mm, patient, cents)
        pick = rng.integers(0, len(bank_u), (len(wanted), SHIPPED_K))
        record("chance/k1", bank_u[pick[:, 0]], true_mm, patient, cents)
        record(f"chance/k{SHIPPED_K}", bank_u[pick].mean(axis=1), true_mm, patient, cents)
        if raw_bank is not None:
            d, i = retrieve_neighbours(raw_bank, feats, k=SHIPPED_K, device=args.device,
                                       chunk=args.chunk, metric="cosine")
            record("raw/k1", bank_u[i[:, 0]], true_mm, patient, cents)
            record(f"raw/k{SHIPPED_K}", weighted_coordinates(bank_u, d, i),
                   true_mm, patient, cents)
            neigh["raw"].append(i)
            neigh_w["raw"].append(neighbour_weights(d))

        # The regression read-out, and the retrieval read-out at every k.
        record("coord", head.predict(feats), true_mm, patient, cents)
        qz = metric.embed(feats)
        d, i = retrieve_neighbours(bank_z, qz, k=max(ks), device=args.device,
                                   chunk=args.chunk)
        for k in ks:
            record(f"metric/k{k}", weighted_coordinates(bank_u, d[:, :k], i[:, :k]),
                   true_mm, patient, cents)
        record(f"metric/k{SHIPPED_K}/shuffled_bank",
               weighted_coordinates(bank_u_shuffled, d[:, :SHIPPED_K], i[:, :SHIPPED_K]),
               true_mm, patient, cents)
        neigh["metric"].append(i[:, :SHIPPED_K])
        neigh_w["metric"].append(neighbour_weights(d[:, :SHIPPED_K]))
        print(f"  {pid}: {len(fans)} fans, {len(wanted)} frames, metric/k{SHIPPED_K} median "
              f"{np.median(err[f'metric/k{SHIPPED_K}'][-1]):5.1f} mm  coord "
              f"{np.median(err['coord'][-1]):5.1f} mm", flush=True)

    owner = np.concatenate(owner)
    lvl_true = np.concatenate(lvl_true)
    shipped = f"metric/k{SHIPPED_K}"
    blob = {
        "task": "2b-R0 single-frame localisation", "split": args.split, "frame": frame_kind,
        "subjects": sorted(set(owner.tolist())), "frames": int(len(owner)),
        "bank": {"frames": int(len(bank_z)), "patients": int(len(np.unique(bank_owner))),
                 "index": str(args.index), "head": str(args.head),
                 "features": str(meta["features"])},
        "shipped": shipped, "recall_mm": list(RECALL_MM),
        "methods": {}, "paired": {}, "neighbours": {},
    }
    for name in err:
        blob["methods"][name] = summarise(
            np.concatenate(err[name]), owner, level_true=lvl_true,
            level_hat=np.concatenate(lvl_hat[name]), n_boot=args.n_boot, seed=args.seed)
    # The same error split along the patient's axes: |lateral| and |cranio-caudal| are
    # what a navigation error decomposes into, depth is set by the skin surface.
    blob["axes"] = {}
    for name, chunks in offset.items():
        d = np.concatenate(chunks)
        blob["axes"][name] = {
            axis: {k: v for k, v in summarise(np.abs(d[:, col]), owner, n_boot=args.n_boot,
                                              seed=args.seed).items()
                   if k != "by_patient_median_mm"}
            for axis, col in AXES.items()}
        blob["axes"][name]["signed_median_mm"] = {axis: float(np.median(d[:, col]))
                                                  for axis, col in AXES.items()}
    e = {name: np.concatenate(v) for name, v in err.items()}
    for other in ("coord", "raw/k1", "metric/k1", f"{shipped}/shuffled_bank"):
        if other in e:
            blob["paired"][f"{shipped} - {other}"] = paired_difference(
                e[shipped], e[other], owner, n_boot=args.n_boot, seed=args.seed)
    for name, chunks in neigh.items():
        if chunks:
            blob["neighbours"][name] = neighbour_diagnostics(
                np.concatenate(chunks), bank_owner, bank_u, scale,
                weights=np.concatenate(neigh_w[name]))

    m, p = blob["methods"], blob["paired"]
    chance_lo = m[f"chance/k{SHIPPED_K}"]["median_mm_ci"][0]
    blob["gate"] = {
        "adjacent_level_mm": ADJACENT_LEVEL_MM,
        "median_under_adjacent_level": bool(m[shipped]["median_mm_ci"][1] < ADJACENT_LEVEL_MM),
        "beats_coord_paired": bool(p[f"{shipped} - coord"]["significant"]
                                   and p[f"{shipped} - coord"]["ci"][1] < 0),
        "beats_raw_paired": bool(p.get(f"{shipped} - raw/k1", {}).get("significant", False)
                                 and p.get(f"{shipped} - raw/k1", {}).get("ci", [0, 1])[1] < 0),
        "neighbours_from_more_than_one_patient": bool(
            blob["neighbours"].get("metric", {}).get("distinct_patients_median", 0) > 1),
        "shuffled_bank_at_chance": bool(
            m[f"{shipped}/shuffled_bank"]["median_mm_ci"][1] >= chance_lo),
    }
    blob["gate"]["passed"] = all(v for k, v in blob["gate"].items()
                                 if k not in ("adjacent_level_mm", "beats_raw_paired"))

    print(markdown(blob))
    for path, text in ((args.json, json.dumps(blob, indent=2, default=float) + "\n"),
                       (args.md, markdown(blob))):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"-> {path}")


def _ci(s: dict, key: str, pct: bool = False, digits: int = 1) -> str:
    lo, hi = s[f"{key}_ci"]
    f = (lambda v: f"{100 * v:.{digits}f}") if pct else (lambda v: f"{v:.{digits}f}")
    return f"{f(s[key])} [{f(lo)}, {f(hi)}]"


def markdown(blob: dict) -> str:
    m, g = blob["methods"], blob["gate"]
    order = ["oracle_nn", "chance/k1", "chance/k8", "raw/k1", "raw/k8", "coord"]
    order += sorted((n for n in m if n.startswith("metric/") and "shuffled" not in n),
                    key=lambda n: int(n.split("k")[-1]))
    order += [n for n in m if "shuffled" in n]
    rows = []
    for name in order:
        if name not in m:
            continue
        s = m[name]
        bold = name == blob["shipped"]
        label = f"**`{name}`**" if bold else f"`{name}`"
        rows.append(f"| {label} | {_ci(s, 'median_mm')} | {s['mean_mm']:.1f} | "
                    f"{s['p90_mm']:.1f} | " + " | ".join(
                        _ci(s, f"recall@{int(r)}mm", pct=True) for r in blob["recall_mm"])
                    + f" | {_ci(s, 'level_acc', pct=True)} | {100 * s['level_within_1']:.1f} |")
    paired = "\n".join(
        f"| `{k}` | {v['mean_of_patient_median_diff_mm']:+.1f} [{v['ci'][0]:+.1f}, "
        f"{v['ci'][1]:+.1f}] | {v['patients_improved']}/{v['patients']} | "
        f"{'yes' if v['significant'] else 'no'} |" for k, v in blob["paired"].items())
    neigh = "\n".join(
        f"| `{k}` | {v['k']} | {v['distinct_patients_mean']:.2f} / "
        f"{v['distinct_patients_median']:.0f} | {100 * v['single_patient_fraction']:.1f} | "
        f"{100 * v['max_patient_share_mean']:.1f} | "
        f"{v.get('entropy_bits_mean', float('nan')):.2f} of {v.get('entropy_bits_uniform', float('nan')):.2f} | "
        f"{v['spread_mm_median']:.1f} / {v['spread_mm_p90']:.1f} |"
        for k, v in blob["neighbours"].items())
    ax = blob.get("axes", {})
    axis_rows = "\n".join(
        f"| `{name}` | " + " | ".join(
            f"{_ci(ax[name][a], 'median_mm')} | {100 * ax[name][a]['recall@10mm']:.1f}"
            for a in AXES) + " | "
        + " / ".join(f"{ax[name]['signed_median_mm'][a]:+.1f}" for a in AXES) + " |"
        for name in order if name in ax)
    conf = m[blob["shipped"]]["level_confusion"]
    conf_rows = "\n".join(f"| L{i + 1} | " + " | ".join(str(c) for c in row) + " |"
                          for i, row in enumerate(conf))
    checks = "\n".join(
        f"- {'✅' if v else '❌'} {k.replace('_', ' ')}"
        for k, v in g.items() if isinstance(v, bool) and k != "passed")
    rc = " | ".join(f"R@{int(r)} (%)" for r in blob["recall_mm"])
    return f"""# Task 2b-R0 — single-frame localisation, unseen `{blob['split']}` patients

<!-- Generated by scripts/atlas/localise.py --split {blob['split']}. Do not edit by hand. -->

{blob['frames']:,} query frames (every fan's anchor and successors) from
{len(blob['subjects'])} patients, each localised against the **same** bank of
{blob['bank']['frames']:,} training frames from {blob['bank']['patients']} patients
(`{blob['bank']['index']}`). Error is in millimetres of the query patient's own anatomy;
intervals are patient-level bootstrap 95 %. Level is the five-way L1–L5 decision by nearest
centroid along the spine; *±1* counts the adjacent vertebra as correct.

| read-out | median (mm) | mean | P90 | {rc} | level acc (%) | ±1 (%) |
|---|---|---|---|{'---|' * len(blob['recall_mm'])}---|---|
{chr(10).join(rows)}

## Error per axis

Absolute error along the query patient's CT axes (median mm [patient-bootstrap 95 %], and
the share within 10 mm); last column the signed median, guess minus truth.

| read-out | lateral (mm) | ≤10 (%) | cranio-caudal (mm) | ≤10 (%) | depth (mm) | ≤10 (%) | signed lat / cc / depth |
|---|---|---|---|---|---|---|---|
{axis_rows}

## Paired differences on identical frames

Mean over patients of the per-patient median difference; negative favours the first row.

| contrast | Δ median (mm) | patients improved | CI excludes 0 |
|---|---|---|---|
{paired}

## What the neighbours look like

| space | k | distinct patients mean / median | all from one patient (%) | dominant patient's weight (%) | entropy bits (uniform) | spread mm median / P90 |
|---|---|---|---|---|---|---|
{neigh}

## Level confusion for `{blob['shipped']}` (rows true, columns assigned)

| | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
{conf_rows}

## Gate

Adjacent-vertebra scale {g['adjacent_level_mm']:.0f} mm.

{checks}

**{'PASSED' if g['passed'] else 'FAILED'}.** `beats raw paired` is reported but not required:
the raw encoder is the number the metric head was built to beat, not the gate's criterion.
"""


if __name__ == "__main__":
    main()
