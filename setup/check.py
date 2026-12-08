"""Verify a deepusnav environment, end to end, and say what is wrong when it is not.

Every failure this checks for is one that is **silent**. A teammate with numpy 1.26 gets
a working `import numpy` and a crash five hours into a caching job; a stray `timm` in
site-packages quietly drags in a second torch and the encoder loads weights against a
slightly different architecture. So the check is not "does it import" but "is it the one
the results were produced with".

    python setup/check.py            # check
    python setup/check.py --strict   # non-zero exit on any warning too
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

#: What the reported results were produced with. A different version is not
#: automatically wrong, but it is not the same experiment either, so it is reported.
PINNED = {
    "numpy": "2.4.4",
    "scipy": "1.17.1",
    "torch": "2.9.0",
    "timm": "1.0.28",
    "einops": "0.8.2",
}
OPTIONAL = {
    "matplotlib": "figures (scripts/figure_*.py, renderer_report.py)",
    "nibabel": "patient preparation (scripts/data/prepare_patients.py)",
    "SimpleITK": "patient preparation",
    "skimage": "skin-surface meshing (anatomy/surface.py)",
    "pyarrow": "LeRobot export and renderer benchmarks",
    "sklearn": "retrieval probes",
    "huggingface_hub": "scripts/upload_hf.py",
    "monai": "the legacy label-based renderer only (us/sonogym_lb.py)",
}

OK, WARN, BAD = "  ok  ", " warn ", " FAIL "
_status = {"fail": 0, "warn": 0}


def report(level: str, name: str, detail: str = "") -> None:
    if level is BAD:
        _status["fail"] += 1
    elif level is WARN:
        _status["warn"] += 1
    print(f"[{level}] {name:24s} {detail}")


def version_of(module) -> str:
    return getattr(module, "__version__", "?")


def check_python() -> None:
    v = sys.version_info
    detail = f"{v.major}.{v.minor}.{v.micro}  ({sys.executable})"
    if (3, 10) <= (v.major, v.minor) < (3, 13):
        report(OK, "python", detail)
    else:
        report(BAD, "python", detail + "  -- pyproject requires >=3.10,<3.13")


def check_pinned() -> None:
    for name, want in PINNED.items():
        try:
            mod = importlib.import_module(name)
        except Exception as exc:                            # noqa: BLE001
            # Not just ImportError: a half-written torch raises OSError from a missing
            # shared object, and that is exactly the case worth reporting clearly.
            report(BAD, name, f"{type(exc).__name__}: {exc}")
            continue
        got = version_of(mod).split("+")[0]
        where = getattr(mod, "__file__", "") or ""
        if got == want:
            report(OK, name, got)
        else:
            report(WARN, name, f"{got}, results were produced with {want}   [{where}]")


def check_optional() -> None:
    for name, why in OPTIONAL.items():
        try:
            mod = importlib.import_module(name)
            report(OK, name, f"{version_of(mod)}")
        except Exception:                                   # noqa: BLE001
            report(WARN, name, f"missing -- needed for {why}")


def check_torch_gpu() -> None:
    try:
        import torch
    except Exception:                                       # noqa: BLE001
        return
    if not torch.cuda.is_available():
        # Expected on a login node. Not a failure: it is where you *prepare* runs.
        report(WARN, "cuda", "no GPU visible -- normal on a login node, fatal in a job")
        return
    names = {torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())}
    report(OK, "cuda", f"{torch.version.cuda}, {torch.cuda.device_count()}x {', '.join(names)}")


def check_package() -> None:
    try:
        import deepusnav
        report(OK, "deepusnav", str(Path(deepusnav.__file__).parent))
    except Exception as exc:                                # noqa: BLE001
        report(BAD, "deepusnav", f"not importable -- {exc}; run `pip install -e .`")


def check_vjepa_repo() -> None:
    """V-JEPA 2 is a source checkout on PYTHONPATH, not a package."""
    repo = Path("third_party/vjepa2")
    if not (repo / "src" / "models" / "vision_transformer.py").exists():
        report(BAD, "vjepa2 repo", f"{repo} missing -- see setup/README.md")
        return
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(repo.resolve()))
        # A stale `src` on the path shadows it; import the file, not just the name.
        import src.models.vision_transformer as vit
        entry = "vit_large" in vit.__dict__
        report(OK if entry else BAD, "vjepa2 repo",
               str(repo) + ("" if entry else "  -- vit_large not found"))
    except Exception as exc:                                # noqa: BLE001
        report(BAD, "vjepa2 repo", f"{repo} present but not importable -- {exc}")
    finally:
        sys.path[:] = saved


def check_checkpoints() -> None:
    record = Path("checkpoints/encoders.json")
    if not record.exists():
        report(WARN, "encoders.json", "missing -- run scripts/data/fetch_encoders.py on a LOGIN node")
        return
    entries = json.loads(record.read_text())
    for name, meta in entries.items():
        path = Path(meta["path"]) if "path" in meta else Path("checkpoints/vjepa2/vitl.pt")
        if not path.exists():
            report(WARN, name, f"{path} not downloaded (compute nodes have no network)")
        else:
            report(OK, name, f"{path} ({path.stat().st_size / 1e9:.1f} GB)")


def check_data() -> None:
    from deepusnav.modes import MODES
    for mode, preset in MODES.items():
        shards = sorted((preset.root / "transitions").glob("*/*.npz"))
        level = OK if shards else WARN
        report(level, f"data:{mode}", f"{len(shards)} shards under {preset.root}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true", help="exit non-zero on warnings too")
    args = ap.parse_args()

    print(f"deepusnav environment check\ncwd {Path.cwd()}\n")
    check_python()
    check_pinned()
    check_torch_gpu()
    check_package()
    check_vjepa_repo()
    print()
    check_optional()
    print()
    check_checkpoints()
    try:
        check_data()
    except Exception as exc:                                # noqa: BLE001
        report(WARN, "data", f"could not be listed -- {exc}")

    print(f"\n{_status['fail']} failures, {_status['warn']} warnings")
    if os.environ.get("PYTHONPATH"):
        print(f"PYTHONPATH={os.environ['PYTHONPATH']}")
    raise SystemExit(bool(_status["fail"]) or (args.strict and bool(_status["warn"])))


if __name__ == "__main__":
    main()
