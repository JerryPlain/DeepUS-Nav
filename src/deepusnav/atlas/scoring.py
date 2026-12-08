"""Score any subset of the integrations over one set of counterfactual fans.

**One fan loop, one metric, one bootstrap.** `scripts/atlas/` has an entry point per
method so a reader can open the file named after the method they care about, and every one
of those files calls into here. If each carried its own loop instead, a difference between
two rows would stop being a difference between integrations and start being a difference
between two people's evaluation code -- which is the failure the whole comparison exists to
avoid.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .. import splits as split_lib
from ..anatomy.patient import load_population
from ..models.atlas_probe import (
    canonical_error_mm,
    frame_coordinates,
    load_head,
    load_metric_index,
    representation,
    neighbour_weights,
    retrieve_neighbours,
    weighted_coordinates,
)
from ..models.world_model_data import CachedLatents
from ..modes import get_mode
from ..ranking import Scoreboard, iter_shards, reliable
from .integrations import (
    imagine,
    load_atlas,
    load_checkpoint,
    method_costs,
    predicted_coordinates,
    rows_for,
    same_population,
)


@dataclass
class Run:
    """Everything a scoring run needs, so that every entry point declares the same things."""

    latents: Path
    head: Path | None = None
    index: Path | None = None          #: the metric head + bank, for `retrieval`
    wm: tuple = ()
    atlas: Path = Path("data/out/main/atlas/spine_cpr.npz")
    atlas_target: Path = Path("results/atlas/target_spine_cpr.json")
    mode: str = "main"
    split: str = "val"
    subjects: tuple | None = None      #: None means "every subject in the split"
    max_fans: int = 4000
    n_boot: int = 1000
    chunk: int = 512
    device: str = "cpu"
    methods: tuple = ()
    json_out: Path | None = None
    controls: tuple = ("random", "action_size")
    _: dict = field(default_factory=dict, repr=False)


def resolve_subjects(run: Run, preset) -> list[str]:
    """The subjects to score, named rather than inferred from what a cache happens to hold."""
    split = split_lib.load(preset.split)
    if run.subjects:
        return list(run.subjects)
    return list(split.subjects(run.split))


@torch.no_grad()
def score(run: Run) -> dict:
    """Run the comparison and print it. Returns the JSON blob it would write."""
    preset = get_mode(run.mode)
    target = json.loads(run.atlas_target.read_text())
    frame_kind = target["frame"]

    # Every checkpoint row needs the frozen head too: for its `@frozen` baseline row, and
    # -- for the atlas-as-input arm -- for the coordinate that goes *into* the predictor.
    needs_head = (any(m in ("coord", "maha") or m == "bayes" for m in run.methods)
                  or bool(run.wm))
    head = rep = None
    if needs_head:
        if run.head is None:
            raise SystemExit(f"{sorted(run.methods)} need a fitted position head (--head)")
        head, meta = load_head(run.head, run.device)
        rep = meta["representation"]
        if meta["frame"] != frame_kind:
            raise SystemExit(
                f"the target is in {frame_kind!r} and the head predicts {meta['frame']!r}; "
                "the same three floats name a different place in each")

    # Route B needs its own read-out and its own bank; the two live in one file precisely
    # so a head and a bank that do not belong together cannot be paired here.
    bank_meta = None
    if "retrieval" in run.methods:
        if run.index is None:
            raise SystemExit("`retrieval` needs a metric index (--index); build one with "
                             "scripts/train/train_metric_head.py")
        metric, bank_z, bank_u, bank_meta = load_metric_index(run.index, run.device)
        if bank_meta["frame"] != frame_kind:
            raise SystemExit(
                f"the target is in {frame_kind!r} and the index is in {bank_meta['frame']!r}")
        if rep is not None and bank_meta["representation"] != rep:
            raise SystemExit(
                f"the position head reads {rep!r} and the metric index reads "
                f"{bank_meta['representation']!r}; two rows of one table would then be "
                "reading different things out of the same cache")

    subjects = resolve_subjects(run, preset)
    fitted = [("target", target["subjects"])]
    if needs_head:
        fitted.append(("head", meta["fitted_on"]))
    if bank_meta is not None:
        # The bank is the method. A query patient with frames in it would be retrieving
        # its own anatomy, which is not a localisation result at all.
        fitted.append(("metric index", bank_meta["fitted_on"]))
    for what, names in fitted:
        leak = sorted(set(subjects) & set(names))
        if leak:
            raise SystemExit(f"the {what} was fitted on {len(leak)} of these subjects")

    ctx = {
        "mu": np.asarray(target["mu"], dtype=float),
        "scale": np.asarray(target["scale_mm_per_unit"], dtype=float),
    }
    if "maha" in run.methods:
        ctx["precision"] = np.linalg.inv(np.asarray(target["cov"], dtype=float))
    if "bayes" in run.methods:
        ctx["prior"] = load_atlas(run.atlas)

    ckpts, population = [], None
    for path in run.wm:
        arm, tag, model, stats, fitted_on = load_checkpoint(path, run.device, frame_kind)
        leak = sorted(set(subjects) & set(fitted_on))
        if leak:
            raise SystemExit(
                f"{path.name} was trained on {len(leak)} of these {len(subjects)} "
                f"subjects (first: {leak[:5]}); it cannot be scored on them")
        population = same_population(population, path.name, fitted_on)
        ckpts.append((arm, tag, model, stats))
        print(f"  {tag}: {len(fitted_on)} training subjects, none of them here")

    rows = rows_for(run.methods)
    cache = CachedLatents(Path(run.latents) / run.split)
    board, localisation = Scoreboard(), {}

    for pid, batch, fans in iter_shards(preset.root / "transitions" / run.split,
                                        only=subjects, available=cache.patients,
                                        max_fans=run.max_fans):
        patient = load_population(str(preset.patients), [pid])[0]
        # M3 predicts from the *anchor*, so its frames are fetched too -- in the same array,
        # so one cache lookup serves both and a split cached with `--frames anchors` fails
        # here rather than half way through.
        index = [f.next_index for f in fans]
        if ckpts:
            index.append(np.array([f.anchor for f in fans]))
        wanted = np.unique(np.concatenate(index))
        row_of = {int(f): i for i, f in enumerate(wanted)}
        raw = np.concatenate([cache.gather(pid, wanted[i:i + run.chunk]).numpy()
                              for i in range(0, len(wanted), run.chunk)])
        if needs_head:
            # The frozen head reads a *representation* of the patch grid; the predictor
            # reads the grid itself. Both come from the same rows of the same cache, so the
            # two views cannot describe different frames.
            ctx["u_pred"] = head.predict(representation(raw, rep))
        if bank_meta is not None:
            # Same rows, same representation, flattened the way the metric head was fitted.
            # The coordinate is the bank's, not this frame's: nothing here regresses.
            feats = representation(raw, bank_meta["representation"])
            qz = metric.embed(feats.reshape(len(feats), -1))
            d, i = retrieve_neighbours(bank_z, qz, k=int(bank_meta.get("k", 8)),
                                       device=run.device, chunk=run.chunk)
            # The posterior over bank rows stays a posterior: the cost is its expectation
            # (`method_costs`), and only the localisation error collapses it to a mean.
            ctx["retr_index"], ctx["retr_w"] = i, neighbour_weights(d)
            ctx["bank_u"] = bank_u
            ctx["u_retr"] = weighted_coordinates(bank_u, d, i)
        true_mm, ctx["u_true"] = frame_coordinates(batch, patient, frame_kind, keep=wanted)
        z_all = torch.from_numpy(raw).to(run.device) if ckpts else None

        for fan in fans:
            at = np.array([row_of[int(f)] for f in fan.next_index])
            # The anchor is only fetched for checkpoint rows, so it is only *in* the cache
            # rows when there are any -- looking it up unconditionally made every method
            # that takes no `--wm` die with a KeyError on the first fan.
            anchor = row_of[int(fan.anchor)] if ckpts else None
            ctx["m3_u"] = {}
            ctx["retr_pred"] = {}
            for arm, tag, model, stats in ckpts:
                u = ctx["m3_u"]
                z_anchor = z_all[anchor]
                if bank_meta is not None:
                    # R3: retrieve with the imagined successor instead of the real one.
                    # Its localisation error is measured against the real successor's
                    # position, so the row and `retrieval` differ only in the query.
                    z_hat = imagine(model, stats, z_anchor, fan.actions, run.device).cpu().numpy()
                    f = representation(z_hat, bank_meta["representation"]).reshape(len(z_hat), -1)
                    d, i = retrieve_neighbours(bank_z, metric.embed(f),
                                               k=int(bank_meta.get("k", 8)), device=run.device)
                    ctx["retr_pred"][tag] = (i, neighbour_weights(d))
                    localisation.setdefault(f"retrieval@pred/{tag}", []).append(
                        canonical_error_mm(weighted_coordinates(bank_u, d, i), true_mm[at],
                                           patient, frame_kind))
                # The ladder of proprio inputs. Only the atlas-as-input arms take one; for
                # them the deployable row feeds the localiser's coordinate for the anchor
                # and the ceiling row feeds the true one.
                feeds = ([("", None)] if model.proprio_dim == 1 else
                         [("@oracle_u", ctx["u_true"][anchor]),
                          ("@learned_u", ctx["u_pred"][anchor])])
                for suffix, proprio in feeds:
                    if model.coord_head is not None:
                        # The checkpoint's own head on its own prediction: the row the
                        # closed loop's `atlas_aux_coord` policy actually plans with.
                        u[f"{tag}{suffix}"] = predicted_coordinates(
                            model, stats, z_anchor, fan.actions, run.device,
                            proprio=proprio)
                    # The *frozen* head on this checkpoint's prediction. For the baseline
                    # and the input arm it is the only coordinate there is; for the
                    # auxiliary-loss arms it says whether the representation moved under
                    # a head that never saw it.
                    u[f"{tag}{suffix}@frozen"] = predicted_coordinates(
                        model, stats, z_anchor, fan.actions, run.device,
                        head=head, rep=rep, proprio=proprio)
                if model.coord_head is not None:
                    # The own head on the *encoded true successor*: the setting `coord`
                    # and `maha` are scored in. Without it the auxiliary-loss arm would be
                    # compared against the frozen heads across two amounts of oracle.
                    u[f"{tag}@true"] = model.coord_head.predict(
                        z_all[at][:, None]).squeeze(1).cpu().numpy()
                for name in [n for n in u if n.startswith(tag)]:
                    localisation.setdefault(name, []).append(canonical_error_mm(
                        u[name], true_mm[at], patient, frame_kind))

            # The frozen read-outs' absolute error on the same successor frames, for the
            # reason given in `report`: a row's AUC is a within-fan comparison in which
            # the anchor's error cancels, and only the millimetres say whether the
            # coordinate it ranked with was anywhere near the frame.
            for name, key in (("coord", "u_pred"), ("retrieval", "u_retr")):
                if name in rows and key in ctx:
                    localisation.setdefault(name, []).append(canonical_error_mm(
                        ctx[key][at], true_mm[at], patient, frame_kind))
            # Position-only truth. A cost built on a canonical coordinate has no rotation
            # term at all, and the task's own potential mixes the two; scoring against the
            # mixture reads a structural absence as a difference between methods.
            fan_pos = dataclasses.replace(fan, truth=batch.next_pos_error_mm[fan.edges])
            for name in (list(rows) + sorted(ctx["m3_u"])
                         + [f"retrieval@pred/{t}" for t in sorted(ctx["retr_pred"])]):
                board.add(name, fan_pos, method_costs(name, ctx, at))
            if "random" in run.controls:
                rng = np.random.default_rng(abs(hash((pid, fan.anchor))) % 2**32)
                board.add("random", fan_pos, rng.random(len(fan)))
            if "action_size" in run.controls:
                board.add("action_size", fan_pos, -np.linalg.norm(fan.actions, axis=1))

    return report(board.table(n_boot=run.n_boot), localisation, run)


def report(table: dict, localisation: dict, run: Run) -> dict:
    header = (f"{'integration':>28} {'fans':>7} {'pat':>4} {'top-1':>7} {'AUC':>7} "
              f"{'95% CI':>18} {'within-fan r':>20}")
    print(header)
    print("-" * len(header))
    for name, s in table.items():
        lo, hi = s["auc_ci"]
        rlo, rhi = s["r_within_ci"]
        mark = "?" if not reliable(s) else ("*" if rlo > 0 or rhi < 0 else " ")
        print(f"{name:>28} {s['fans']:7d} {s['patients']:4d} {100 * s['top1']:6.1f}% "
              f"{s['auc']:7.3f} [{lo:.3f}, {hi:.3f}] "
              f"{s['r_within']:+8.4f}[{rlo:+.3f},{rhi:+.3f}]{mark}")

    blob = {"ranking": table, "subjects": len(set()) or None}
    if localisation:
        # A ranking number alone cannot separate the two M3 stories. Within one fan the
        # anchor is shared, so a head that read the *action* well and the anchor badly
        # would still order the candidates -- the anchor's error is common to all eight.
        # That is the planner's own question and not cheating, but it is a different claim
        # from "the representation now carries position", and only an absolute error in
        # millimetres separates them.
        print("\nabsolute localisation, millimetres of the query patient's own anatomy "
              "(34 mm between adjacent lumbar levels):")
        blob["localisation_mm"] = {}
        for name, chunks in sorted(localisation.items()):
            e = np.concatenate(chunks)
            print(f"{name:>28}  median {np.median(e):6.1f}   mean {e.mean():6.1f}   "
                  f"90th {np.percentile(e, 90):6.1f}   n={len(e)}")
            blob["localisation_mm"][name] = {
                "median": float(np.median(e)), "mean": float(e.mean()),
                "p90": float(np.percentile(e, 90)), "n": int(len(e))}
        print("  A row that ranks well here and localises badly has learned the *action*, "
              "not the position;\n  read it next to `action_size`, which is a function of "
              "the action alone and scores below chance.")
    print("\n`bayes/<pose>_<evidence>`: which half is given and which is read from the "
          "frame.\nOnly `learned_*` rows are deployable; `oracle_*` bound what the fusion "
          "could do.\n`action_size` uses no image, no goal and no model -- read Top-1 "
          "against it, not against chance.")
    if run.json_out:
        run.json_out.parent.mkdir(parents=True, exist_ok=True)
        run.json_out.write_text(json.dumps(blob, indent=2, default=float) + "\n")
        print(f"\n-> {run.json_out}")
    return blob
