"""Encode every frame of a split once, so the frozen encoder never runs twice.

Both encoders are frozen, so a frame's features are a constant. Recomputing them each
epoch is the single largest waste available: for DINOv2-S on the debug split it is 2 016
forward passes an epoch to obtain numbers that were already correct the first time.

Caching also makes the two baselines comparable in the only way that matters here. Their
encoders differ by 14x in parameter count, so a wall-clock comparison of end-to-end
training would measure the encoders. With latents cached, what is timed is the predictor,
which is the part we train.

The cache records the encoder's identity and its checksum. A cache built from different
weights is not a cache, it is a silent change of experiment, so loading refuses to mix.

Usage::

    XFORMERS_DISABLED=1 python scripts/data/cache_latents.py --mode debug --subjects train
    python scripts/data/cache_latents.py --mode debug --subjects train --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

from deepusnav.envs import TransitionBatch
from deepusnav.models.world_model_data import letterbox
from deepusnav.modes import MODES, get_mode

ENCODERS = {
    # name -> (builder key, input size, patch size, feature key)
    "dinov2_vits14": ("dinov2_vits14", 224, 14, "x_norm_patchtokens"),
    "dinov2_vitb14": ("dinov2_vitb14", 224, 14, "x_norm_patchtokens"),
    # V-JEPA 2's own weights, its own architecture, and the input its action-conditioned
    # post-training uses: **one frame at a time**, duplicated to fill a tubelet of two
    # (`app/vjepa_droid/train.py:410`). It is a video encoder being used on stills on
    # purpose -- our consecutive frames are not video, they are the probe jumping to a new
    # pose and re-imaging, and upstream's AC recipe treats DROID the same way.
    "vjepa2_vitl": ("vit_large", 256, 16, None),
    "vjepa2_vitg": ("vit_giant_xformers", 256, 16, None),
}
#: `checkpoints/vjepa2/<file>.pt`, as `scripts/data/fetch_encoders.py` places them.
VJEPA_WEIGHTS = {"vjepa2_vitl": "vitl.pt", "vjepa2_vitg": "vitg.pt"}


class _VJepaFrames(torch.nn.Module):
    """Wrap V-JEPA 2 so it answers the same call `forward_features` as DINOv2.

    The tubelet duplication happens here rather than at the call site, so a caller sees
    one interface and the two encoders stay swappable -- which is the whole point of
    caching them into the same layout.
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.num_features = backbone.embed_dim

    def forward_features(self, x: torch.Tensor) -> dict:
        tokens = self.backbone(x.unsqueeze(2).repeat(1, 1, 2, 1, 1))
        return {None: tokens}


def load_encoder(name: str, device: str):
    entry, size, patch, key = ENCODERS[name]
    if name.startswith("vjepa2"):
        sys.path.insert(0, str(Path("third_party/vjepa2").resolve()))
        sys.path.insert(0, str(Path("vendor/pylibs").resolve()))
        import src.models.vision_transformer as video_vit

        backbone = video_vit.__dict__[entry](
            img_size=size, patch_size=patch, num_frames=2, tubelet_size=2,
            uniform_power=True, use_sdpa=True, use_rope=True)
        blob = torch.load(Path("checkpoints/vjepa2") / VJEPA_WEIGHTS[name],
                          map_location="cpu", weights_only=False)
        # `target_encoder` is what upstream's own AC config loads (`target_encoder_key`),
        # not `encoder`: the EMA teacher is the representation the JEPA loss was defined
        # against, so it is the one the released numbers describe.
        weights = {k.replace("module.", "").replace("backbone.", ""): v
                   for k, v in blob["target_encoder"].items()}
        report = backbone.load_state_dict(weights, strict=False)
        if report.missing_keys or report.unexpected_keys:
            raise SystemExit(
                f"{name}: checkpoint does not fit the architecture -- "
                f"{len(report.missing_keys)} missing, {len(report.unexpected_keys)} "
                "unexpected. Loading it partially would cache features from a model that "
                "is only partly the released one.")
        model = _VJepaFrames(backbone).to(device).eval()
    else:
        torch.hub._validate_not_a_forked_repo = lambda *_: True    # as DINO-WM does
        model = torch.hub.load("facebookresearch/dinov2", entry).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, size, patch, key


def select_frames(b, how: str, max_frames: int, seed: int) -> np.ndarray | None:
    """Which of a shard's frames to encode. ``None`` means all of them.

    Three appetites, and caching for the largest one costs 27x what the smallest needs:

    ``all``
        Every frame. Predictor training slides windows over rollouts *and* reads both
        ends of every branch edge, so nothing can be left out. 12 GB a patient for V-JEPA.

    ``anchors``
        The distinct branch anchors only -- 2 000 of a patient's 23 100. This is exactly
        what `rank_actions.py` reads: it predicts each candidate's successor and compares
        against the goal, so the true successors are never encoded. 0.5 GB a patient, and
        it is a *complete* cache for ranking rather than a lossy one.

    ``random``
        ``--max-frames`` of them, uniformly. What a position probe wants: many patients,
        few frames each.
    """
    if how == "all":
        return None
    if how == "anchors":
        return np.unique(b.anchor_index[b.is_branch]).astype(np.int64)
    if how == "fans":
        # Anchors *and* their successors, for the first `max_frames` fans -- which is what
        # a one-step ranking actually reads. `all` costs 12.1 GB a patient because it
        # stores 23 100 frames; two hundred fans need 1 800, and the scoring caps at the
        # same prefix, so the extra 26x buys rows nothing asks for. A run that later scores
        # more fans than were cached fails loudly in `CachedLatents.rows`, which is the
        # behaviour to want: the alternative is a silently smaller evaluation.
        groups = b.groups()[:max_frames or None]
        if not groups:
            raise ValueError("no candidate fans in this shard")
        return np.unique(np.concatenate(
            [np.concatenate([[b.anchor_index[e[0]]], b.next_index[e]]) for e in groups])
        ).astype(np.int64)
    index = np.arange(len(b.images))
    if max_frames and max_frames < len(index):
        index = np.sort(np.random.default_rng(seed).choice(
            len(index), max_frames, replace=False))
    return index.astype(np.int64)


def encode_shard(path: Path, model, size: int, patch: int, key: str, *,
                 device: str, batch: int, destination: Path, frames: str = "random",
                 max_frames: int = 0, seed: int = 0) -> int:
    """Encode one patient's frames **straight to disk**, and say how many.

    The obvious version -- append every batch to a list and ``np.concatenate`` at the end
    -- is what killed an early caching job. A patient is 23 100 frames of 256 x 1024, so the list
    alone is 24 GB in float32 and the concatenate needs a second copy: 50 GB of host RAM
    to produce a 12 GB file. Writing into a memmap instead holds one batch at a time and
    is what makes a full-frame cache possible at all.

    The file is built under ``.part`` and renamed only once complete, so an interrupted
    job leaves no half-written cache that a later run would mistake for a finished one.
    """
    b = TransitionBatch.load(path, with_images=True)
    index = select_frames(b, frames, max_frames, seed)
    rows = len(b.images) if index is None else len(index)

    final = destination / f"{path.stem}.npy"
    # The scratch name carries this process's id. Two array tasks that disagree about who
    # owns a patient -- an overlapping resubmission, say -- would otherwise write the same
    # `.part` byte range from two GPUs and rename the interleaving into place as if it
    # were a cache. With distinct names the loser's file is simply garbage nobody reads.
    part = destination / f"{path.stem}.npy.{os.getpid()}.part"
    out = None
    try:
        for start in range(0, rows, batch):
            take = (np.arange(start, min(start + batch, rows)) if index is None
                    else index[start:start + batch])
            images = b.images[take].astype(np.float32) / 255.0
            x = letterbox(torch.from_numpy(images), size, patch).to(device)
            with torch.no_grad():
                z = model.forward_features(x)[key].float().cpu().numpy()
            if out is None:
                out = np.lib.format.open_memmap(
                    part, mode="w+", dtype=np.float16, shape=(rows, *z.shape[1:]))
            out[start:start + len(z)] = z.astype(np.float16)
        if out is None:
            raise ValueError(f"{path.stem}: no frames selected")
        out.flush()
    finally:
        del out
    part.replace(final)
    # The index is written *after* the latents and removed when complete, so the pair can
    # never disagree about which frame a row holds. A cache of every frame needs none:
    # there, the row number is the frame number.
    side = destination / f"{path.stem}.index.npy"
    if index is None:
        side.unlink(missing_ok=True)
    else:
        np.save(side, index.astype(np.int32))
    return rows


def is_cached(destination: Path, stem: str, expect_rows: int | None = None) -> bool:
    """Has this patient already been encoded, completely?

    Resume is not a convenience here. A full-frame split is 3.5 TB and tens of GPU-hours;
    without it, one timeout throws away every patient the job had finished.
    """
    final = destination / f"{stem}.npy"
    if not final.exists():
        return False
    try:
        shape = np.lib.format.open_memmap(final, mode="r").shape
    except (ValueError, OSError):
        return False
    return expect_rows is None or shape[0] == expect_rows


def encode_goals(shards, model, size: int, patch: int, key, destination: Path, *,
                 device: str, target: str, seed: int = 0) -> None:
    """One frame per patient: the pose whose imaging plane actually cuts the target.

    This is the `z_goal` an image-goal cost needs, and it is **oracle information** -- it
    is solved from the patient's own segmentation, which on a held-out patient is exactly
    what is not available. Cached anyway, because the published baselines have no other
    way to specify a goal and their number has to be reported as the upper bound it is.

    Rendered without appearance randomisation. The training frames each carry an episode's
    own appearance draw, so no single goal image can match them; that mismatch is a real
    property of image-goal planning rather than an artefact of this cache, and it is part
    of why a goal defined in anatomy rather than in pixels is worth trying.
    """
    from deepusnav.anatomy.patient import load_population
    from deepusnav.envs import NavTask
    from deepusnav.probe.imaging import ImagingConfig, render_view
    from deepusnav.us.reslice import LinearArrayGeometry

    cfg = ImagingConfig(geometry=LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200),
                        randomize=False, device=device)
    task = NavTask(target=target)
    # `randomize=False` freezes the *appearance parameters*, not the speckle: the
    # model-based renderer redraws that per frame from an unseeded generator unless it is
    # handed one. Without this the goal image -- the single frame every image-goal cost is
    # measured against -- differs between runs, and EXP 08's Top-1 moves with it (measured
    # at 32.5 % against 35.0 % on debug val, from nothing but a re-render). A goal that is
    # oracle information must at least be the *same* oracle twice.
    #
    # Seeded per patient, from the id rather than from the loop counter: this job resumes
    # and runs as an array, so a counter would give a patient a different goal depending
    # on which task cached it and how many others it had already skipped.
    out = destination / "goals"
    out.mkdir(parents=True, exist_ok=True)
    for path in shards:
        if (out / f"{path.stem}.npy").exists():
            continue
        rng = np.random.default_rng([seed, zlib.crc32(path.stem.encode())])
        patient = load_population("data/patients", [path.stem])[0]
        goal = task.goal_command(patient, cfg.geometry)
        image, _ = render_view(patient, goal.pose(patient.heightmap), cfg,
                               with_labels=False, rng=rng)
        x = letterbox(torch.from_numpy(image[None]), size, patch).to(device)
        with torch.no_grad():
            z = model.forward_features(x)[key][0].float().cpu().numpy()
        np.save(out / f"{path.stem}.npy", z.astype(np.float16))
    print(f"  goals: {len(list(out.glob('*.npy')))} cached -> {out}", flush=True)


def write_manifest(destination: Path, *, encoder: str, sha: str | None, size: int,
                   patch: int, key, source: Path, device: str, frames: str,
                   max_frames: int) -> dict:
    """Describe what is *on disk*, not what this task was asked to do.

    Array tasks each cache a slice of the patients, so no single task knows the split's
    totals and the last one to finish must not overwrite them with its own. Rebuilding
    the manifest by scanning the directory makes every task's write idempotent and the
    file true whenever it is read -- including part-way through, where a partial cache
    describes itself as partial instead of claiming the whole split.
    """
    shards = sorted(q for q in destination.glob("*.npy")
                    if not q.name.endswith(".index.npy"))
    total, shape = 0, None
    for q in shards:
        head = np.lib.format.open_memmap(q, mode="r")
        total += head.shape[0]
        shape = list(head.shape[1:])
        del head
    manifest = {
        "encoder": encoder, "sha256": sha, "input_size": size, "patch": patch,
        "feature_key": key, "n_frames": total, "shape": shape, "dtype": "float16",
        "source": str(source), "device": device, "frames": frames,
        "goals": (destination / "goals").is_dir(),
        "n_goals": len(list((destination / "goals").glob("*.npy")))
        if (destination / "goals").is_dir() else 0,
        "max_frames": max_frames, "patients": len(shards),
    }
    tmp = destination / f"cache.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(destination / "cache.json")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--subjects", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--encoder", default="dinov2_vits14", choices=sorted(ENCODERS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--goals", action="store_true",
                    help="also encode each patient's goal frame, for image-goal costs")
    ap.add_argument("--target", default="vertebrae_L4")
    ap.add_argument("--frames", choices=("all", "anchors", "random", "fans"), default="random",
                    help="all: every frame, what predictor training needs. anchors: the "
                         "branch anchors only, a complete cache for rank_actions at a "
                         "27th of the disk. random: --max-frames of them, for probes.")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="with --frames random, frames per patient; with --frames fans, "
                         "candidate sets per patient; 0 means every one")
    ap.add_argument("--patients", type=int, default=0,
                    help="cache only the first N patients of each split, in sorted order")
    ap.add_argument("--only", nargs="*", default=None, metavar="PID",
                    help="cache exactly these patient ids. `--patients N` can only take a "
                         "prefix, and the sets an experiment actually names are rarely "
                         "prefixes -- the position probe's held-out patients are the last "
                         "forty of `train`. Naming them makes which-forty a recorded "
                         "argument rather than an ordering convention two scripts have to "
                         "agree on. An id not in the split is an error, not a silent skip.")
    ap.add_argument("--task-id", type=int, default=None,
                    help="this task's slice of the patients (Slurm array index)")
    ap.add_argument("--n-tasks", type=int, default=None,
                    help="how many slices the patients are cut into")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-encode patients that are already cached")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    preset = get_mode(args.mode)
    root = args.root or preset.root / "transitions"
    out_root = args.out or preset.root / "latents" / args.encoder

    checksums = {}
    record = Path("checkpoints/encoders.json")
    if record.exists():
        checksums = {k: v.get("sha256") for k, v in json.loads(record.read_text()).items()}

    model, size, patch, key = load_encoder(args.encoder, args.device)
    print(f"{args.encoder}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M "
          f"parameters, {model.num_features}-d, input {size}, patch {patch}, "
          f"device {args.device}", flush=True)

    for split in args.subjects:
        shards = sorted((root / split).glob("*.npz"))
        if not shards:
            print(f"{split}: nothing under {root / split}")
            continue
        if args.only is not None:
            wanted = set(args.only)
            shards = [q for q in shards if q.stem in wanted]
            missing = wanted - {q.stem for q in shards}
            if missing:
                raise SystemExit(
                    f"{split}: --only names {len(missing)} patients this split does not "
                    f"have: {' '.join(sorted(missing))}")
        if args.patients:
            shards = shards[:args.patients]
        mine = shards
        if args.n_tasks:
            # Strided, not blocked: patients differ in frame count, and a contiguous
            # block would hand one task a run of the large ones.
            mine = shards[args.task_id::args.n_tasks]
        destination = out_root / split
        destination.mkdir(parents=True, exist_ok=True)

        done = skipped = 0
        for i, path in enumerate(mine, 1):
            if not args.overwrite and is_cached(destination, path.stem):
                skipped += 1
                continue
            rows = encode_shard(path, model, size, patch, key, device=args.device,
                                batch=args.batch, destination=destination,
                                frames=args.frames, max_frames=args.max_frames,
                                seed=args.seed)
            done += 1
            # Refreshed per patient, not once at the end: sixteen array tasks share this
            # directory and any of them may be killed, and a consumer that finds latents
            # but no manifest cannot tell a part-built cache from a broken one. The scan
            # reads `.npy` headers only, so it costs about a second against the ~440 s
            # the patient itself took.
            write_manifest(destination, encoder=args.encoder,
                           sha=checksums.get(args.encoder), size=size, patch=patch,
                           key=key, source=root / split, device=args.device,
                           frames=args.frames, max_frames=args.max_frames)
            print(f"  [{i}/{len(mine)}] {path.stem}: {rows} frames", flush=True)
        if args.goals:
            encode_goals(mine, model, size, patch, key, destination,
                         device=args.device, target=args.target, seed=args.seed)
        manifest = write_manifest(
            destination, encoder=args.encoder, sha=checksums.get(args.encoder),
            size=size, patch=patch, key=key, source=root / split, device=args.device,
            frames=args.frames, max_frames=args.max_frames)
        print(f"{split}: encoded {done}, already cached {skipped}; "
              f"directory now holds {manifest['patients']} patients, "
              f"{manifest['n_frames']} frames -> {destination}", flush=True)


if __name__ == "__main__":
    main()
