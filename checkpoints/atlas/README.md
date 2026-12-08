# The representative atlas

Everything the atlas controllers need, in one folder: pass it with `--atlas-dir` and
nothing else has to be located. The JSON files are tracked; `metric_index.pt` and
`goal_feats_15mm.npy` are in the
[`weights-v1.0` release](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0).

| file | what it is |
|---|---|
| `metric_index.pt` | the metric head (16,384 → 512 → 512 → 32) and its bank: 90,800 rows of 32-d embedding (`bank_z`), canonical coordinate (`bank_u`), owning patient (`bank_owner`) and source row (`bank_rows`). The frames come from 227 patients of the 252-patient development pool; the other 25 are held out, and their median localisation error, 26.0 mm, ships in the file. sha256 `716d8f3207a356dfbfb638dee50754eaff36d9684af1309b8fe00f6dd020a2cf` |
| `atlas_target.json` | the population L4 target `mu` and `scale_mm_per_unit`, the canonical frame's millimetres per unit, over the 252 patients |
| `population_frame.json` | `A`, the population mean of the world-to-canonical linear map (`Δu = A Δworld`) |
| `goal_feats_15mm.npy` | the world model's appearance goal set: the pooled V-JEPA 2 features of the 1,998 atlas frames within 15 mm of `mu`, from 170 patients (`scripts/atlas/export_goal_set.py`) |

```bash
python scripts/experiments/run_closed_loop.py --protocol step1-test \
    --atlas-dir checkpoints/atlas --goal-feats checkpoints/atlas/goal_feats_15mm.npy \
    --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
    --policies retrieval_single_cem atlas_goal_image --json out.json
```

The atlas controllers load no world model: the encoder is taken from the index's own
record of which one built the bank, so a query can never be embedded by a different one.

Two notes for anyone reading the numbers:

- `mu`, `scale` and `A` are averages over 252 training patients' anatomy; a machine without
  the training set cannot recompute them, which is why they ship.
- `metric_index.pt` also carries a `scale_mm_per_unit`; it differs from the target's on the
  cranio-caudal axis by 0.13 % (164.75 vs 164.97 mm per unit). `run_closed_loop.py` uses the
  target's, which every archived result was produced with.
