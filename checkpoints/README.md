# Checkpoints

The trained weights are a release asset, not repository files:
[`weights-v1.0`](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0). Download
them into this layout and check them with `sha256sum -c SHA256SUMS` from this folder.

```
checkpoints/
├── world_models/   the four predictors (+ the tracked .json of each: arguments, history, gates)
│   ├── vjepa2_dino_wm_main.pt     210 MB   selected on validation; the world model in every table
│   ├── dinov2_dino_wm_main.pt      81 MB
│   ├── dinov2_vjepa2_ac_main.pt   481 MB
│   └── vjepa2_vjepa2_ac_main.pt  1.24 GB
├── atlas/          the representative atlas (README inside)
│   ├── metric_index.pt             55 MB   metric head + 90,800-frame bank
│   ├── goal_feats_15mm.npy        131 MB   the world model's appearance goal set
│   ├── atlas_target.json                   tracked
│   └── population_frame.json               tracked
└── robot/          the layout the ROS 2 node reads (README inside)
```

```bash
base=https://github.com/JerryPlain/DeepUS-Nav/releases/download/weights-v1.0
for f in vjepa2_dino_wm_main dinov2_dino_wm_main dinov2_vjepa2_ac_main vjepa2_vjepa2_ac_main; do
  curl -L -o checkpoints/world_models/$f.pt $base/$f.pt; done
curl -L -o checkpoints/atlas/metric_index.pt     $base/metric_index.pt
curl -L -o checkpoints/atlas/goal_feats_15mm.npy $base/goal_feats_15mm.npy
(cd checkpoints && sha256sum -c SHA256SUMS)
```

The frozen encoders (DINOv2 ViT-S/14, V-JEPA 2 ViT-L) come from their own releases:
`python scripts/data/fetch_encoders.py` puts them in `checkpoints/torch/` and
`checkpoints/vjepa2/` and records their checksums in `checkpoints/encoders.json`.
