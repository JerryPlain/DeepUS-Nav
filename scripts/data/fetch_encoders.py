"""Download and verify the frozen visual encoders the world-model baselines sit on.

Only the *visual* encoder is reused from upstream. Both baselines' released predictors
were trained on other robots with other action spaces -- DINO-WM's on PushT/PointMaze in
2-D, V-JEPA 2-AC's on DROID's 7-D end-effector deltas -- so neither can consume a 3-DoF
probe command, and both are retrained here. The encoders are the part worth keeping:
21 M parameters trained on LVD-142M, and 300 M on internet video, against a predictor
we can fit in hours.

Run this on a **login node**: on many clusters compute nodes have no outbound network.
Weights land under `checkpoints/` (gitignored) and a checksum for each is recorded in
`checkpoints/encoders.json`, so a later run can say whether it loaded the same bytes.

One gotcha worth knowing before it costs an afternoon: if xFormers is installed, DINOv2
routes attention through it, and xFormers has **no CPU kernel**. A smoke test on a login
node then dies inside `memory_efficient_attention` with a dispatch error that says nothing
about CPUs. Set ``XFORMERS_DISABLED=1`` for CPU runs; on a GPU leave it alone.

Usage::

    python scripts/data/fetch_encoders.py                 # dinov2-s and vjepa2 vit-l
    python scripts/data/fetch_encoders.py --which vjepa2_vitg
    python scripts/data/fetch_encoders.py --verify        # re-check what is already there
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

# Direct downloads. DINOv2 is fetched through torch.hub instead, because that is how
# DINO-WM loads it (`torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")`) and a
# hand-placed file would not be found by the same call.
DIRECT = {
    "vjepa2_vitl": ("https://dl.fbaipublicfiles.com/vjepa2/vitl.pt", "vjepa2/vitl.pt"),
    "vjepa2_vitg": ("https://dl.fbaipublicfiles.com/vjepa2/vitg.pt", "vjepa2/vitg.pt"),
    # The action-conditioned checkpoint. Not a baseline predictor for us -- its action and
    # state projections are 7-D -- but the reference for a predictor-transfer ablation.
    "vjepa2_ac": ("https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt",
                  "vjepa2/vjepa2-ac-vitg.pt"),
}
HUB = {"dinov2_vits14": "dinov2_vits14", "dinov2_vitb14": "dinov2_vitb14"}
DEFAULT = ("dinov2_vits14", "vjepa2_vitl")


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Download to a sibling first: a run killed mid-transfer must not leave a truncated
    # file that looks complete to the next one.
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"  {url}\n  -> {dest}")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r     {100 * done / total:5.1f}%  "
                      f"{done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    partial.rename(dest)


def fetch_hub(name: str, root: Path) -> Path:
    """Let torch.hub place DINOv2 in its own cache, rooted inside `checkpoints/`."""
    os.environ["TORCH_HOME"] = str(root / "torch")
    import torch

    torch.hub._validate_not_a_forked_repo = lambda *_: True   # as DINO-WM does
    model = torch.hub.load("facebookresearch/dinov2", name)
    print(f"  {name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M "
          f"parameters, {model.num_features}-d features, patch {model.patch_size}")
    cached = sorted((root / "torch" / "hub" / "checkpoints").glob(f"{name}*.pth"))
    if not cached:
        raise SystemExit(f"{name}: torch.hub reported success but cached no file")
    return cached[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("checkpoints"))
    ap.add_argument("--which", nargs="*", default=list(DEFAULT),
                    choices=sorted(set(DIRECT) | set(HUB)))
    ap.add_argument("--verify", action="store_true",
                    help="re-checksum what is present; download nothing")
    args = ap.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    record_path = args.root / "encoders.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}

    for name in args.which:
        print(f"\n{name}")
        if name in HUB:
            path = fetch_hub(HUB[name], args.root) if not args.verify else Path(
                record.get(name, {}).get("path", ""))
        else:
            url, relative = DIRECT[name]
            path = args.root / relative
            if args.verify:
                print(f"  verifying {path}")
            elif path.exists():
                print(f"  already at {path}")
            else:
                download(url, path)
        if not path or not path.exists():
            print("  MISSING")
            continue

        digest = sha256(path)
        previous = record.get(name, {}).get("sha256")
        if previous and previous != digest:
            raise SystemExit(
                f"{name}: checksum changed since it was recorded "
                f"({previous[:12]} -> {digest[:12]}). Anything trained on the old bytes "
                "is not comparable with anything trained on the new ones."
            )
        record[name] = {"path": str(path), "bytes": path.stat().st_size,
                        "sha256": digest,
                        "source": DIRECT.get(name, ("torch.hub facebookresearch/dinov2",))[0]}
        print(f"  {path.stat().st_size / 1e6:.1f} MB   sha256 {digest[:16]}...")

    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"\nrecorded in {record_path}")


if __name__ == "__main__":
    main()
