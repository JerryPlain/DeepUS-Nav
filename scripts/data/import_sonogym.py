"""Step 1 — SonoGym anatomy assets -> prepared patients. CPU only, no IsaacSim.

    python scripts/data/import_sonogym.py --raw data_raw --out data/patients --organ-set spine

Reads ``assets/data/HumanModels`` from the extracted ``assets.tar.gz`` and writes one
``PatientAsset`` directory per subject. These are the same subjects SonoGym's baselines
were built on, and unlike its expert dataset they carry subject identity — which is what
makes a cross-patient split possible at all.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepusnav.anatomy.organs import ORGAN_SETS
from deepusnav.sonogym.assets import import_all, list_subjects


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data_raw"),
                    help="directory holding the extracted assets/ tree")
    ap.add_argument("--out", type=Path, default=Path("data/patients"))
    ap.add_argument("--organ-set", default="spine", choices=sorted(ORGAN_SETS),
                    help="spine matches SonoGym's task (target vertebra); "
                         "abdomen is the alternative domain")
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--surface-spacing-mm", type=float, default=1.8,
                    help="skin sampling density; must stay well below the "
                         "smallest probe action or steps become no-ops")
    args = ap.parse_args()

    available = list_subjects(args.raw)
    print(f"{len(available)} subjects with CT + label map: {' '.join(available)}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    result = import_all(args.raw, args.out, args.organ_set,
                        subjects=args.subjects, surface_spacing_mm=args.surface_spacing_mm)

    ok = [s for s, r in result.items() if r == "ok"]
    (args.out / "import_report.json").write_text(json.dumps(
        {"organ_set": args.organ_set, "n_ok": len(ok), "result": result}, indent=2))
    print(f"\n{len(ok)}/{len(result)} imported -> {args.out}")
    if len(ok) < 6:
        print("NOTE: a cross-patient split needs enough subjects for a held-out set "
              "with real spread. Below ~6 the held-out score is one anatomy's worth "
              "of evidence.")


if __name__ == "__main__":
    main()
