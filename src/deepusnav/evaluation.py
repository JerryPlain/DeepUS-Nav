"""Recording evaluation results so a number can be traced back to what produced it.

Every eval in ``scripts/`` writes one JSON record per run through :func:`record`. The
record carries the metrics *and* the provenance needed to reproduce them: the git commit,
whether the tree was dirty, the full argument namespace, the seeds, and the versions of the
libraries that can change a number.

**The contract between the three stages.** They are separate directories and the arrows
only go one way:

    data/        <- generated once, read by everything
    results/     <- TRAINING writes here (checkpoints, curves, logs). Eval only reads.
    results/eval/<- EVALUATION writes here. Nothing reads it except the report scripts.

Training never writes into ``results/eval/`` and evaluation never writes into ``results/``.
That is what makes "re-run the eval" a safe operation and stops a metric from being
silently overwritten by a training job that happened to share a name.

**Why the commit is recorded and not just the timestamp.** Most of the numbers in this
project moved when a bug was fixed -- the frozen-speckle bug alone changed a noise floor
from exactly zero to 0.02, and the CT-window finding flipped a default. A metric with no
commit attached cannot be told apart from one measured before the fix.

Records are append-only: one file per run, named by timestamp and commit, never
overwritten. Disk is cheap and a lost baseline is not.
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EVAL_ROOT = Path("results/eval")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True,
                             check=False, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):        # pragma: no cover - no git
        return ""


def provenance() -> dict[str, Any]:
    """Everything needed to know which code produced a number."""
    commit = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    versions = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "torch"):
        try:
            versions[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return {
        "commit": commit or "unknown",
        # A number measured on a dirty tree cannot be reproduced from the commit alone.
        # Recorded rather than refused, because refusing would stop exploratory runs.
        "dirty": dirty,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "versions": versions,
    }


CSV_COLUMNS = ["eval", "commit", "dirty", "created", "group", "metric", "value"]


def _rows(name: str, metrics: dict[str, Any], prov: dict[str, Any]):
    """Flatten metrics into tidy (group, metric, value) rows.

    Long format rather than wide, because the four evals measure different things and a
    wide table would be mostly empty. One row per number makes concatenating them a
    ``cat``, and pivoting to the shape a results table wants is one line in pandas.

    A two-level dict is read as ``{group: {metric: value}}`` -- the natural shape when an
    eval compares methods. Anything deeper is flattened with dotted keys rather than
    dropped, so a nested number is still recoverable even if it reads awkwardly.
    """
    def walk(prefix: str, obj: Any):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(obj, (list, tuple)):
            pass                       # sequences are context, not measurements
        else:
            group, _, metric = prefix.rpartition(".")
            yield_rows.append({
                "eval": name, "commit": prov["commit"], "dirty": prov["dirty"],
                "created": prov["created"], "group": group, "metric": metric,
                "value": obj,
            })

    yield_rows: list[dict[str, Any]] = []
    walk("", metrics)
    return yield_rows


def record(name: str, metrics: dict[str, Any], *, args: Any = None,
           notes: str = "", root: Path | None = None) -> Path:
    """Write one evaluation record (JSON + CSV) and return the JSON path.

    ``name`` groups runs of the same eval; ``metrics`` is whatever the eval measured, and
    should be plain JSON-able values, not arrays. ``args`` is usually the argparse
    namespace, stored verbatim so the run can be repeated.

    Both formats are written from the same call so they cannot disagree: the JSON is the
    complete record including provenance, the CSV is the same numbers in the tidy shape
    that ``scripts/report/collect_results.py`` concatenates across evals.
    """
    root = (root or EVAL_ROOT) / name
    root.mkdir(parents=True, exist_ok=True)
    prov = provenance()
    stamp = prov["created"].replace(":", "-").replace("+00-00", "Z")
    payload = {
        "eval": name,
        "metrics": metrics,
        "args": {k: str(v) for k, v in vars(args).items()} if args is not None else {},
        "notes": notes,
        **prov,
    }
    stem = f"{stamp}_{prov['commit']}{'-dirty' if prov['dirty'] else ''}"
    path = root / f"{stem}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")

    with (root / f"{stem}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(_rows(name, metrics, prov))
    return path


def load_latest(name: str, root: Path | None = None) -> dict[str, Any] | None:
    """The most recent record for an eval, or None if it has never been run."""
    d = (root or EVAL_ROOT) / name
    files = sorted(d.glob("*.json")) if d.exists() else []
    return json.loads(files[-1].read_text()) if files else None
