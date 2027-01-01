# `results/`

Every number in the top-level README comes from a file in this directory, and every table
here is **recomputed from per-episode ledgers by a script**, never typed in by hand.

```
results/
├── test/                 83 test patients, run once after everything was fixed on val
│   ├── ledgers/          one JSON line per closed-loop episode (the evidence)
│   ├── axes_ledgers/     the same runs re-logged with per-axis errors and probe positions
│   ├── main_table.md     every controller, every metric, patient-bootstrap intervals
│   ├── secondary_pairs.md, exploratory_pairs.md, exploratory_addenda.md
│   ├── axis_table.md     lateral vs cranio-caudal error, final vertebra
│   └── offline_localisation.{md,json}
├── val/                  42 validation patients: model selection and every design choice
│   ├── ledgers/ ...
│   └── step1_4wm_selection_table.md   the four world models, and the one selected
├── tables/               the cross-split tables
│   ├── comparison.{md,tex,json}       world model vs representative atlas (README table)
│   ├── full_results.{md,json}         every method x every metric
│   └── fine_metrics_tables.md         secondary metrics and post-hoc contrasts
├── runs/                 per-task outputs (offline probes, rankings, localisation)
├── episodes/             frame-by-frame recordings for the trailer (local, not tracked)
└── val_test_consistency.md            whether val predicted test
```

## Regenerate the tables

No GPU is needed for the tables; the ledgers are enough. The per-axis table and the
target-level column also read the patients' vertebra spacing from `data/patients/`.

```bash
python scripts/report/comparison_table.py  --out results/tables/comparison
python scripts/report/full_results.py      --out results/tables/full_results
python scripts/report/fine_metrics.py      --out results/tables/fine_metrics_tables.md
python scripts/report/split_consistency.py --out results/val_test_consistency.md
python scripts/report/metrics_def.py       # what each metric means
```

`scripts/report/axis_table.py` documents the command for `test/axis_table.md` in its
header. The results figure of the README is drawn by `scripts/paper_figures/draw.py`.
`scripts/report/plot_results.py` computes its distance curves, and `plot_cost_maps.py` computes its cost maps.

## How the numbers are counted

- The unit is the **patient**: episodes are pooled within a patient first (mean of flags,
  median of errors), then averaged across patients. Intervals are a 2,000-resample patient
  cluster bootstrap; paired differences resample the same patients for both controllers.
- Each patient gets three episodes of 80 actions from three start poses, the same starts
  for every controller.
- `dwell@30` (at least five consecutive states within 30 mm of the goal) is the primary
  metric. The model selection on `val` and the primary `test` contrast were fixed before
  the `test` run.
- The controllers are not bit-reproducible across GPUs: CEM's elite selection amplifies
  floating-point differences. `test/axis_table.md` compares a full re-run with the scored
  run episode by episode; the aggregate metrics agree within their intervals.

## Names in the ledgers

| in a file | in the README |
|---|---|
| `retrieval_single_cem`, `C0` | representative atlas, single frame (the headline controller) |
| `retrieval_belief_cem`, `C1` | representative atlas with a three-frame belief |
| `atlas_goal_image`, `WM` | world model (V-JEPA 2 encoder, DINO-WM predictor) with the population L4 appearance goal |
| `atlas_two_stage`, `C3` | representative atlas until 20 mm, then the world model |
| `atlas_goal_image_fused`, `C2` | both costs summed in one CEM |
| `atlas_two_stage_stop`, `STOP` | representative atlas until 20 mm, then stand still |
| `oracle_geometry`, `random`, `no_op` | reference policies |
