"""Step 1 — TotalSegmentator cases -> prepared patients. CPU only, no GPU, no Genesis.

    python scripts/data/prepare_patients.py \
        --cases data_raw/totalsegmentator_v201 \
        --out   data/patients --organ-set spine --workers 32

Writes one directory per accepted patient plus ``prepare_report.json`` listing every
rejection with its reason.  Read that report: on clinical-routine CT the accept rate
is the number that decides how many patients the population can actually reach, and a
wrong organ set or a too-strict truncation threshold shows up there first.

A case costs ~20 s (117 structures resampled to the CT grid), so the full 1228 is about
seven core-hours; ``--workers`` turns that into minutes.  Cases are independent — each
writes only its own directory — so the only shared state is the report, assembled here.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from deepusnav.anatomy.organs import ORGAN_SETS
from deepusnav.anatomy.totalseg import prepare_case


def _one(case: Path, out: Path, organ_set: str, spacing_mm: float,
         surface_spacing_mm: float, write_stl: bool) -> dict:
    """Prepare one case in a worker process. Returns a report row, never raises."""
    try:
        asset = prepare_case(case, out / case.name, organ_set,
                             spacing_mm=spacing_mm,
                             surface_spacing_mm=surface_spacing_mm,
                             write_stl=write_stl)
    except Exception as exc:  # noqa: BLE001 - a corrupt case must not take the other 1227
                              # with it; the reason lands in the report either way
        return {"pid": case.name, "ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    if asset is None:
        qc = json.loads((out / case.name / "qc.json").read_text())
        return {"pid": case.name, "ok": False, "reason": qc.get("reason")}
    return {"pid": asset.pid, "ok": True, "targets": sorted(asset.targets),
            "n_surface_points": len(asset.surface),
            "heightmap_valid_fraction": asset.qc.get("heightmap_valid_fraction"),
            "n_structures": asset.qc.get("n_structures"),
            "fov_truncation": asset.qc.get("fov_truncation")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, required=True,
                    help="directory holding sNNNN/ case folders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--organ-set", default="abdomen", choices=sorted(ORGAN_SETS))
    ap.add_argument("--spacing-mm", type=float, default=1.5)
    ap.add_argument("--surface-spacing-mm", type=float, default=1.8,
                    help="skin sampling density; must stay well below the "
                         "smallest probe action or steps become no-ops")
    ap.add_argument("--limit", type=int, default=None, help="only look at the first N cases")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stl", action="store_true",
                    help="also write body.stl (only the Genesis contact pass needs it)")
    args = ap.parse_args()

    cases = sorted(p for p in args.cases.iterdir()
                   if p.is_dir() and (p / "ct.nii.gz").exists())
    if not cases:
        raise SystemExit(f"no cases with ct.nii.gz under {args.cases}")
    if args.limit:
        cases = cases[:args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    # Each worker is already a whole core's worth of resampling; letting BLAS thread on
    # top of that oversubscribes the node and makes the sweep slower, not faster.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"{len(cases)} cases, {args.workers} workers, organ set {args.organ_set!r}")

    rows: list[dict] = []
    fixed = (args.out, args.organ_set, args.spacing_mm, args.surface_spacing_mm, args.stl)
    if args.workers <= 1:
        for c in cases:
            rows.append(_one(c, *fixed))
            _log(rows[-1], len(rows), len(cases))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(_one, c, *fixed): c for c in cases}
            for f in as_completed(futures):
                rows.append(f.result())
                _log(rows[-1], len(rows), len(cases))

    rows.sort(key=lambda r: r["pid"])
    accepted = [r for r in rows if r["ok"]]
    rejected = [{"pid": r["pid"], "reason": r["reason"]} for r in rows if not r["ok"]]
    reasons: dict[str, int] = {}
    for r in rejected:
        key = str(r["reason"]).split("(")[0].strip()
        reasons[key] = reasons.get(key, 0) + 1

    report = {"cases_dir": str(args.cases), "organ_set": args.organ_set,
              "spacing_mm": args.spacing_mm, "n_cases": len(cases),
              "n_accepted": len(accepted), "n_rejected": len(rejected),
              "rejection_reasons": reasons, "accepted": accepted, "rejected": rejected}
    (args.out / "prepare_report.json").write_text(json.dumps(report, indent=2))

    print(f"\naccepted {len(accepted)} / {len(cases)} "
          f"({len(accepted) / len(cases):.1%}) -> {args.out}")
    for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {reason}")
    if len(accepted) < 20:
        print("NOTE: fewer than 20 patients. Cross-patient claims need a held-out "
              "set with real spread — pull the full dataset or relax the filter.")


def _log(row: dict, i: int, n: int) -> None:
    if row["ok"]:
        print(f"[{i}/{n}] accept {row['pid']}: {len(row['targets'])} targets, "
              f"surface={row['n_surface_points']}", flush=True)
    else:
        print(f"[{i}/{n}] reject {row['pid']}: {row['reason']}", flush=True)


if __name__ == "__main__":
    main()
