"""Can the world model pick the action whose next view resolves the atlas's level ambiguity?

    python scripts/experiments/probe_active_disambiguation.py threshold \\
        --out results/runs/val/active_disambiguation/threshold_dev.json
    python scripts/experiments/probe_active_disambiguation.py gate \\
        --threshold results/runs/val/active_disambiguation/threshold_dev.json \\
        --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \\
        --json results/runs/val/active_disambiguation/gate_val.json \\
        --md results/runs/val/active_disambiguation/gate_val.md

The gate's criteria (G1-G4 below) were fixed before it ran, and nothing here may be tuned
after `gate` has run.

**Not a policy.** The ambiguous set is chosen by the atlas's own entropy, which is
deployable, but every candidate's successor is the *true* rendered frame from the fan
cache, so the oracle arm bounds what any predictor could achieve through this entropy.

Two stages, kept apart on purpose. `threshold` fixes the entropy cut on 40 training
patients the bank was not built from -- no world model, no val -- and writes it to a file.
`gate` only reads that file and refuses one that describes a different index or K, so the
cut cannot drift toward whatever val happens to reward.

The belief is the single-frame one Val-C carried forward (C0): K=32 neighbours,
inverse-distance weights. A neighbour's level is decided by *its owner's* L1..L5
centroids along the spine, which is fixed when the bank is built; the query patient's
anatomy is read only to score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from deepusnav import splits as split_lib
from deepusnav.anatomy.patient import load_population
from deepusnav.atlas.integrations import imagine, load_checkpoint
from deepusnav.atlas.localisation import lumbar_centroids_u, lumbar_level
from deepusnav.modes import get_mode
from deepusnav.models.atlas_probe import (canonical_error_mm, frame_coordinates,
                                          load_metric_index, neighbour_weights,
                                          representation, retrieve_neighbours,
                                          weighted_coordinates)
from deepusnav.models.world_model_data import CachedLatents
from deepusnav.planner import AppearanceGoalCost
from deepusnav.ranking import iter_shards

N_LEVELS = 5
RULES = ("random", "largest", "atlas_L4", "wm_appearance", "wm_ig", "oracle_ig")


def _sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read(64 << 20))
    return h.hexdigest()[:16]


class Atlas:
    """The index, its rows' levels, and the single-frame belief read out of both."""

    def __init__(self, index: Path, target: Path, k: int, device: str, chunk: int):
        self.metric, self.bank_z, self.bank_u, self.meta = load_metric_index(index, device)
        self.target = json.loads(target.read_text())
        self.frame = self.target["frame"]
        if self.meta["frame"] != self.frame:
            raise SystemExit(f"index is in {self.meta['frame']}, target in {self.frame}")
        self.rep, self.k, self.device, self.chunk = self.meta["representation"], k, device, chunk
        self.mu = np.asarray(self.target["mu"], dtype=float)
        self.scale = np.asarray(self.target["scale_mm_per_unit"], dtype=float)
        self.index_sha = _sha16(index)
        self.level = self._bank_levels(index)

    def _bank_levels(self, index: Path) -> np.ndarray:
        cache = index.with_suffix(".levels.npz")
        if cache.exists():
            blob = np.load(cache)
            if str(blob["index_sha16"]) == self.index_sha:
                return blob["level"]
        preset = get_mode("main")
        owners = np.asarray(self.meta["owner_pids"])
        bank_owner = np.asarray(self.meta["bank_owner"])
        level = np.empty(len(self.bank_u), dtype=np.int64)
        for j in np.unique(bank_owner):
            patient = load_population(str(preset.patients), [str(owners[j])])[0]
            rows = bank_owner == j
            level[rows] = lumbar_level(self.bank_u[rows], lumbar_centroids_u(patient, self.frame))
        np.savez(cache, level=level, index_sha16=self.index_sha)
        return level

    def belief(self, latents: np.ndarray):
        """``(dist, index, weights, level_probs, entropy_bits)`` for ``(N, P, D)`` latents."""
        f = representation(np.asarray(latents, dtype=np.float32), self.rep).reshape(len(latents), -1)
        d, i = retrieve_neighbours(self.bank_z, self.metric.embed(f), k=self.k,
                                   device=self.device, chunk=self.chunk)
        w = neighbour_weights(d)
        p = np.zeros((len(i), N_LEVELS))
        np.add.at(p, (np.repeat(np.arange(len(i)), i.shape[1]), self.level[i].ravel()), w.ravel())
        h = -(p * np.log2(np.clip(p, 1e-12, 1.0))).sum(axis=1)
        return d, i, w, p, h


def _check_no_leak(subjects, **fitted) -> None:
    for what, names in fitted.items():
        leak = sorted(set(subjects) & set(names))
        if leak:
            raise SystemExit(f"the {what} was fitted on {len(leak)} of these subjects: {leak[:5]}")


# ------------------------------------------------------------------ threshold ----

def run_threshold(args) -> None:
    atlas = Atlas(args.index, args.atlas_target, args.k, args.device, args.chunk)
    preset = get_mode("main")
    train = split_lib.load(preset.split).subjects("train")
    dev = sorted(set(train) - set(atlas.meta["fitted_on"]))
    owners = set(np.asarray(atlas.meta["owner_pids"])[np.unique(atlas.meta["bank_owner"])].tolist())
    if set(dev) & owners:
        raise SystemExit("a dev patient owns bank rows; its queries would retrieve itself")
    _check_no_leak(dev, **{"metric index": atlas.meta["fitted_on"],
                           "atlas target": atlas.target["subjects"]})
    cache = CachedLatents(args.dev_latents)
    rng = np.random.default_rng(args.seed)
    ent, per_patient = [], {}
    for pid, _batch, fans in iter_shards(preset.root / "transitions" / "train", only=dev,
                                         available=cache.patients, max_fans=0):
        anchors = np.unique([f.anchor for f in fans])
        take = np.sort(rng.choice(anchors, size=min(args.dev_anchors, len(anchors)), replace=False))
        lat = np.concatenate([cache.gather(pid, take[s:s + args.chunk]).numpy()
                              for s in range(0, len(take), args.chunk)])
        h = atlas.belief(lat)[4]
        ent.append(h)
        per_patient[pid] = float(np.median(h))
        print(f"  {pid}: {len(take)} anchors, median H {np.median(h):.3f} bits", flush=True)
    if len(per_patient) != len(dev):
        raise SystemExit(f"{len(dev) - len(per_patient)} dev patients have no cached anchors")
    ent = np.concatenate(ent)
    tau = float(np.percentile(ent, args.quantile * 100))
    out = {
        "stage": "threshold", "tau_bits": tau, "quantile": args.quantile,
        "k": args.k, "index": str(args.index), "index_sha16": atlas.index_sha,
        "n_patients": len(per_patient), "n_anchors": int(len(ent)),
        "anchors_per_patient": args.dev_anchors, "seed": args.seed,
        "entropy_percentiles_bits": {str(q): float(np.percentile(ent, q)) for q in (10, 25, 50, 70, 90)},
        "dev_patients": sorted(per_patient), "latents": str(args.dev_latents),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"tau = {tau:.4f} bits (P{args.quantile * 100:.0f} of {len(ent)} dev anchors "
          f"from {len(per_patient)} patients) -> {args.out}")


# ----------------------------------------------------------------------- gate ----

def _fan_auc(score: np.ndarray, truth: np.ndarray) -> float:
    s = score[:, None] - score[None, :]
    t = truth[:, None] - truth[None, :]
    m = np.abs(t) > 1e-9
    if not m.any():
        return float("nan")
    agree = (np.sign(s) == np.sign(t)) & (s != 0)
    return float((agree[m] + 0.5 * (s[m] == 0)).sum() / m.sum())


def _patient_ci(values: np.ndarray, owner: np.ndarray, n_boot: int, seed: int) -> dict:
    ok = np.isfinite(values)
    values, owner = values[ok], owner[ok]
    pats = np.unique(owner)
    if len(pats) == 0:
        return {"mean": float("nan"), "ci": [float("nan"), float("nan")], "patients": 0, "fans": 0}
    per = np.array([values[owner == p].mean() for p in pats])
    rng = np.random.default_rng(seed)
    boots = per[rng.integers(0, len(pats), (n_boot, len(pats)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(per.mean()), "ci": [float(lo), float(hi)],
            "patients": int(len(pats)), "fans": int(len(values))}


def run_gate(args) -> None:
    thr = json.loads(args.threshold.read_text())
    atlas = Atlas(args.index, args.atlas_target, args.k, args.device, args.chunk)
    if thr["index_sha16"] != atlas.index_sha or thr["k"] != args.k:
        raise SystemExit(f"{args.threshold} was fixed for index {thr['index_sha16']} K={thr['k']}, "
                         f"not {atlas.index_sha} K={args.k}; re-run `threshold`, do not edit it")
    tau = float(thr["tau_bits"])
    preset = get_mode("main")
    subjects = split_lib.load(preset.split).subjects(args.split)
    _, tag, model, stats, wm_fitted = load_checkpoint(args.checkpoint, args.device, atlas.frame)
    model.eval()
    _check_no_leak(subjects, **{"metric index": atlas.meta["fitted_on"],
                                "atlas target": atlas.target["subjects"],
                                "world model": wm_fitted})
    if set(subjects) & set(thr["dev_patients"]):
        raise SystemExit("the threshold was fixed on patients that are also being scored")

    A = np.asarray(json.loads(args.population_frame.read_text())["A"], dtype=float)
    x = np.load(str(atlas.meta["features"]) + ".x.npy", mmap_mode="r")
    near = np.linalg.norm((atlas.bank_u - atlas.mu) * atlas.scale, axis=1) <= args.goal_radius_mm
    goal = AppearanceGoalCost(goals=np.asarray(x[np.sort(np.asarray(atlas.meta["bank_rows"])[near])],
                                               dtype=np.float32),
                              representation=atlas.rep, k=args.goal_k, device=args.device)

    cache = CachedLatents(Path(args.latents) / args.split)
    rec = {key: [] for key in ("patient", "H0", "ambiguous", "auc", "max_ig_true")}
    for r in RULES:
        for q in ("ig_true", "level_ok", "loc_mm"):
            rec[f"{r}/{q}"] = []

    for pid, batch, fans in iter_shards(preset.root / "transitions" / args.split, only=subjects,
                                        available=cache.patients, max_fans=args.max_fans):
        patient = load_population(str(preset.patients), [pid])[0]
        wanted = np.unique(np.concatenate([f.next_index for f in fans] + [np.array([f.anchor for f in fans])]))
        row = {int(f): n for n, f in enumerate(wanted)}
        raw = np.concatenate([cache.gather(pid, wanted[s:s + args.chunk]).numpy()
                              for s in range(0, len(wanted), args.chunk)])
        world, u_true = frame_coordinates(batch, patient, atlas.frame, keep=wanted)
        true_level = lumbar_level(u_true, lumbar_centroids_u(patient, atlas.frame))
        d_all, i_all, _w_all, p_all, h_all = atlas.belief(raw)
        loc_all = canonical_error_mm(weighted_coordinates(atlas.bank_u, d_all, i_all),
                                     world, patient, atlas.frame)
        level_ok_all = p_all.argmax(axis=1) == true_level
        z_all = torch.from_numpy(raw).to(args.device)
        pid_num = int("".join(ch for ch in pid if ch.isdigit()) or 0)

        for fan in fans:
            a0 = row[int(fan.anchor)]
            succ = np.array([row[int(f)] for f in fan.next_index])
            h0 = float(h_all[a0])
            ig_true = h0 - h_all[succ]
            with torch.no_grad():
                z_hat = imagine(model, stats, z_all[a0], fan.actions, args.device).float().cpu().numpy()
            ig_wm = h0 - atlas.belief(z_hat)[4]

            du = (A @ (world[succ] - world[a0]).T).T
            moved = atlas.bank_u[i_all[a0]][None, :, :] + du[:, None, :]
            c_geo = (np.linalg.norm((moved - atlas.mu) * atlas.scale, axis=2) * _w_all[a0][None, :]).sum(axis=1)
            pick = {
                "random": int(np.random.default_rng([args.seed, pid_num, int(fan.anchor)]).integers(len(succ))),
                "largest": int(np.linalg.norm(fan.actions[:, :2], axis=1).argmax()),
                "atlas_L4": int(c_geo.argmin()),
                "wm_appearance": int(np.asarray(goal(z_hat)).argmin()),
                "wm_ig": int(ig_wm.argmax()),
                "oracle_ig": int(ig_true.argmax()),
            }
            rec["patient"].append(pid)
            rec["H0"].append(h0)
            rec["ambiguous"].append(h0 >= tau)
            rec["auc"].append(_fan_auc(ig_wm, ig_true))
            rec["max_ig_true"].append(float(ig_true.max()))
            for r, j in pick.items():
                rec[f"{r}/ig_true"].append(float(ig_true[j]))
                rec[f"{r}/level_ok"].append(float(level_ok_all[succ[j]]))
                rec[f"{r}/loc_mm"].append(float(loc_all[succ[j]]))
        print(f"  {pid}: {len(fans)} fans, {int(np.sum(np.array(rec['ambiguous'])[-len(fans):]))} ambiguous",
              flush=True)

    owner = np.asarray(rec["patient"])
    amb = np.asarray(rec["ambiguous"], dtype=bool)
    arr = {k: np.asarray(v, dtype=float) for k, v in rec.items() if k not in ("patient", "ambiguous")}

    def summarise(mask: np.ndarray) -> dict:
        ci = lambda v: _patient_ci(v[mask], owner[mask], args.n_boot, args.seed)
        out = {"auc": ci(arr["auc"]), "max_ig_true_selection_biased": ci(arr["max_ig_true"]),
               "H0_bits": ci(arr["H0"])}
        for r in RULES:
            out[r] = {q: ci(arr[f"{r}/{q}"]) for q in ("ig_true", "level_ok", "loc_mm")}
            if r != "random":
                out[r]["minus_random"] = {q: ci(arr[f"{r}/{q}"] - arr[f"random/{q}"])
                                          for q in ("ig_true", "level_ok", "loc_mm")}
        return out

    ambiguous, everything = summarise(amb), summarise(np.ones_like(amb))
    g = ambiguous
    gate = {
        "G1_oracle_disambiguates": g["oracle_ig"]["minus_random"]["level_ok"]["ci"][0] > 0,
        "G2_wm_ranks_information": g["auc"]["ci"][0] > 0.5,
        "G3_wm_choice_more_informative": g["wm_ig"]["minus_random"]["ig_true"]["ci"][0] > 0,
        "G4_reflected_in_localisation": (g["wm_ig"]["minus_random"]["level_ok"]["ci"][0] > 0
                                         or g["wm_ig"]["minus_random"]["loc_mm"]["ci"][1] < 0),
    }
    gate["passed"] = all(gate.values())
    blob = {"stage": "gate", "split": args.split, "checkpoint": str(args.checkpoint), "wm_tag": tag,
            "threshold": thr, "k": args.k, "fans": int(len(amb)), "ambiguous_fans": int(amb.sum()),
            "patients": int(len(np.unique(owner))), "gate": gate,
            "ambiguous": ambiguous, "all": everything,
            "spec": "criteria G1-G4, fixed before the run"}
    for path, text in ((args.json, json.dumps(blob, indent=2) + "\n"), (args.md, markdown(blob))):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    print(markdown(blob))


def _fmt(s: dict, pct: bool = False, digits: int = 3) -> str:
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:+.{digits}f}")
    return f"{f(s['mean'])} [{f(s['ci'][0])}, {f(s['ci'][1])}]"


def markdown(b: dict) -> str:
    g, a = b["gate"], b["ambiguous"]
    rows = []
    for r in RULES:
        m = a[r]
        rows.append(f"| `{r}` | {_fmt(m['ig_true'])} | {_fmt(m['level_ok'], pct=True)} | "
                    f"{m['loc_mm']['mean']:.1f} [{m['loc_mm']['ci'][0]:.1f}, {m['loc_mm']['ci'][1]:.1f}] |")
    diffs = []
    for r in RULES[1:]:
        m = a[r]["minus_random"]
        diffs.append(f"| `{r}` − `random` | {_fmt(m['ig_true'])} | {_fmt(m['level_ok'], pct=True)} | "
                     f"{m['loc_mm']['mean']:+.1f} [{m['loc_mm']['ci'][0]:+.1f}, {m['loc_mm']['ci'][1]:+.1f}] |")
    mark = lambda ok: "✅" if ok else "❌"
    return f"""# WM active disambiguation — offline gate (`{b['split']}`)

<!-- Generated by scripts/experiments/probe_active_disambiguation.py. Spec: {b['spec']}. -->

{b['fans']:,} fans from {b['patients']} patients; **{b['ambiguous_fans']:,} ambiguous**
(single-frame level entropy ≥ τ = {b['threshold']['tau_bits']:.4f} bits, fixed on
{b['threshold']['n_patients']} dev patients the bank was not built from). K = {b['k']}.
World model: `{b['wm_tag']}`. Intervals are patient-level bootstrap 95 %.

## Ambiguous fans: the action each rule picks, scored on its true successor

| rule | IG_true (bits) | successor level acc (%) | successor loc error (mm) |
|---|---|---|---|
{chr(10).join(rows)}

| paired vs random | Δ IG_true | Δ level acc (pp) | Δ loc error (mm) |
|---|---|---|---|
{chr(10).join(diffs)}

WM information-gain ranking AUC (within fan): **{_fmt(a['auc'])}** (chance 0.500).
Mean of max IG_true over a fan's 8 actions: {_fmt(a['max_ig_true_selection_biased'])} — selection-biased upward, not a criterion.

## Gate

- {mark(g['G1_oracle_disambiguates'])} G1 true successors disambiguate: `oracle_ig` level acc − `random` lower bound > 0
- {mark(g['G2_wm_ranks_information'])} G2 the WM ranks information: AUC lower bound > 0.5
- {mark(g['G3_wm_choice_more_informative'])} G3 the WM's pick is more informative: `wm_ig` IG_true − `random` lower bound > 0
- {mark(g['G4_reflected_in_localisation'])} G4 it shows in localisation: level acc lower bound > 0 or loc error upper bound < 0

**{'PASSED' if g['passed'] else 'NOT PASSED'}.** The criteria were fixed before the run.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("threshold", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--index", type=Path, default=Path("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt"))
        p.add_argument("--atlas-target", type=Path, default=Path("results/atlas/target_spine_cpr.json"))
        p.add_argument("--k", type=int, default=32)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--chunk", type=int, default=256)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t = sub.choices["threshold"]
    t.add_argument("--dev-latents", type=Path, default=Path("data/out/main/latents_wm/vjepa2_vitl/train"))
    t.add_argument("--dev-anchors", type=int, default=500)
    t.add_argument("--quantile", type=float, default=0.70)
    t.add_argument("--out", type=Path, required=True)
    q = sub.choices["gate"]
    q.add_argument("--threshold", type=Path, required=True)
    q.add_argument("--checkpoint", type=Path, required=True)
    q.add_argument("--split", default="val")
    q.add_argument("--latents", type=Path, default=Path("data/out/main/latents_fans/vjepa2_vitl"))
    q.add_argument("--population-frame", type=Path, default=Path("results/atlas/population_frame_spine_cpr.json"))
    q.add_argument("--goal-radius-mm", type=float, default=15.0)
    q.add_argument("--goal-k", type=int, default=5)
    q.add_argument("--max-fans", type=int, default=8000)
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--json", type=Path, default=None)
    q.add_argument("--md", type=Path, default=None)
    args = ap.parse_args()
    (run_threshold if args.stage == "threshold" else run_gate)(args)


if __name__ == "__main__":
    main()
