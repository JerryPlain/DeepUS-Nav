# Checkpoints for the real-robot inference node

The layout the `rus_wm` inference node (`deepusnav_inference`) reads under
`$DEEPUSNAV_ROOT/checkpoints/robot/`. The weights are not in git; they are the same files
as the [`weights-v1.0` release](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)
used for the simulated results, so after downloading the release into
`checkpoints/world_models/` and `checkpoints/atlas/`, link them here:

```bash
cd checkpoints/robot && mkdir -p atlas
ln -sf ../world_models/vjepa2_dino_wm_main.pt ../world_models/dinov2_dino_wm_main.pt .
ln -sf ../../atlas/metric_index.pt        atlas/vjepa2_vitl__grid4x4__metric.pt
ln -sf ../../atlas/atlas_target.json      atlas/target_spine_cpr.json
ln -sf ../../atlas/population_frame.json  atlas/population_frame.json
ln -sf ../../atlas/goal_feats_15mm.npy    atlas/goal_feats_15mm.npy
```

| file | what it is | profile |
|---|---|---|
| `vjepa2_dino_wm_main.pt` | DINO-WM predictor on frozen V-JEPA 2 ViT-L features (1024-d tokens, 4-frame history, 3-d action), with `config`, `state_dict`, `encoder`, `recipe` and the training-set `action_stats` | `model:=vjepa` |
| `dinov2_dino_wm_main.pt` | the same recipe on frozen DINOv2 ViT-S/14 features (384-d) | `model:=dino` |
| `atlas/vjepa2_vitl__grid4x4__metric.pt` | the representative atlas: metric head (16,384 → 512 → 512 → 32) and the 90,800-frame bank from 227 patients, `spine_cpr` frame | `model:=atlas`, `vjepa_atlas`, `dino_atlas` |
| `atlas/target_spine_cpr.json` | the population L4 target `mu` and `scale_mm_per_unit` | same |
| `atlas/population_frame.json` | the population motion map `A` for the belief | same |
| `atlas/goal_feats_15mm.npy` | the world model's appearance goal set (1,998 × 16,384) | `model:=vjepa` |

`SHA256SUMS` records the checksums of the files the rig loaded on 2026-09-21. The two
world-model weights are tensor-for-tensor identical to the release; the release files
additionally record which patients they were fitted on, so their checksums differ. The
rig's atlas index was not kept beside this repository and was not compared byte for byte.

The frozen encoders are not here: DINOv2 comes from `checkpoints/torch/hub/`, V-JEPA 2 from
`checkpoints/vjepa2/vitl.pt` plus the source checkout `third_party/vjepa2/` (both fetched by
`scripts/data/fetch_encoders.py` and `setup/setup.sh`).
