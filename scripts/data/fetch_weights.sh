#!/usr/bin/env bash
# Download the trained weights (release weights-v1.0) into checkpoints/ and verify them.
#
#   bash scripts/data/fetch_weights.sh          # the four world models and the atlas (2.2 GB)
#   bash scripts/data/fetch_weights.sh --main   # only what the main results use (0.4 GB)
#
# The frozen encoders come from their own releases: setup/setup.sh fetches them.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=https://github.com/JerryPlain/DeepUS-Nav/releases/download/weights-v1.0
models="vjepa2_dino_wm_main dinov2_dino_wm_main dinov2_vjepa2_ac_main vjepa2_vjepa2_ac_main"
if [ "${1:-}" = "--main" ]; then models="vjepa2_dino_wm_main"; fi
mkdir -p checkpoints/world_models checkpoints/atlas
for m in $models; do
  curl -fL --retry 3 -o "checkpoints/world_models/$m.pt" "$base/$m.pt"
done
curl -fL --retry 3 -o checkpoints/atlas/metric_index.pt     "$base/metric_index.pt"
curl -fL --retry 3 -o checkpoints/atlas/goal_feats_15mm.npy "$base/goal_feats_15mm.npy"
(cd checkpoints && sha256sum -c --ignore-missing SHA256SUMS)
