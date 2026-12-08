"""Score every recorded run with the closed-loop metrics and write the ledger.

    python evaluate.py                 # all runs in recordings/ -> results.csv, results.md
    python evaluate.py --run <csv>     # one run, printed

Truth-based numbers (final/best/initial error, success tiers, hit and retention at 30 mm,
level) need the run to carry robot poses and a planted target (tools/mark_target.py);
runs without them get the belief's own numbers only, marked as such.  auto_cli.py calls
this when a run ends, so the ledger is normally already current.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402

from rus_wm import run_metrics  # noqa: E402


def one_line(row: dict) -> str:
    """The run's numbers in the reported layout, one line."""
    if row.get("has_target"):
        truth = (f"planar best {row['ours_best_pos_error_mm']:5.1f} "
                 f"final {row['sonogym_final_pos_error_mm']:5.1f} mm "
                 f"succ@10 {'✓' if row['ours_success'] else '✗'}")
        if "cranio_ours_best_pos_error_mm" in row:
            truth += (f"  |  along spine best {row['cranio_ours_best_pos_error_mm']:5.1f} "
                      f"final {row['cranio_sonogym_final_pos_error_mm']:5.1f} mm "
                      f"succ@10 {'✓' if row['cranio_ours_success'] else '✗'} "
                      f"hit@30 {'✓' if row['cranio_ours_hit@30mm'] else '✗'}")
    else:
        truth = "no planted target -- truth metrics unavailable (tools/mark_target.py)"
    if "belief_initial_mm" in row:
        belief = (f"belief {row['belief_initial_mm']:.0f}→{row['belief_final_mm']:.0f} mm "
                  f"(best {row['belief_best_mm']:.0f})")
    elif "wm_cost_initial" in row:
        belief = (f"world-model cost {row['wm_cost_initial']:.2f}→{row['wm_cost_final']:.2f} "
                  f"(best {row['wm_cost_best']:.2f}, unitless)")
    else:
        belief = "no belief trace"
    return (f"{row['run'][:32]}  {row.get('profile')}/{row.get('planner')}"
            f"{' rect' if row.get('rectified') else ''}  {row['steps']} steps {row['travel_mm']:.0f} mm  |  "
            f"{truth}  |  {belief}")


def evaluate_all(out_dir: Path) -> list[dict]:
    rows = []
    for csv_path in sorted(out_dir.glob("*__run*.csv")):
        try:
            rows.append(run_metrics.evaluate_run(csv_path))
        except Exception as exc:                       # one bad file must not hide the rest
            print(f"  ✗ {csv_path.name}: {exc}")
    if rows:
        run_metrics.write_results(rows, out_dir)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=None, help="score one run's csv and print it")
    ap.add_argument("--dir", type=Path, default=record_ui.VIDEOS)
    args = ap.parse_args()
    if args.run is not None:
        print(one_line(run_metrics.evaluate_run(args.run)))
        return 0
    rows = evaluate_all(args.dir)
    for row in rows:
        print("  " + one_line(row))
    print(f"\n  {len(rows)} runs → {args.dir / 'results.csv'}  and  {args.dir / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
