# Step 1: the four frozen world models, population L4 goal, H=1

Produced by
`scripts/slurm/step1_submit.sh <split>` then `closed_loop_merge.sh`; the merged
`<name>.json` and `<name>.episodes.jsonl` are copied here unchanged.

```
step1_<encoder>_<predictor>_h1__<split>.{json,episodes.jsonl}   one per checkpoint (W1-W4)
step1_reach80__<split>.json                                     oracle_geometry / random / no_op at 80 steps
step1_<primary>_h3__<split>.*                                   table 2, primary only
step1_<primary>_image_goal_h1__<split>.*                        image-goal reference, selected model only
table.md                                                        generated
```

Sustained Success@20, Final-5 median and occupancy@20 are computed by the report script
from `ours_pos_error_trace_mm` in the ledger; `ours_wall_s_per_step` is recorded per
episode. `test/` is written once, after the primary is chosen on `val`.
