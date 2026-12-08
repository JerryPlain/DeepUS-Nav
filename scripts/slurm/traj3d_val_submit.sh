#!/usr/bin/env bash
# Re-run three val patients with all five controllers, logging the probe's world position
# at every step, for the 3-D trajectory renders (`scripts/report/render_trajectory3d.py`).
#
#   bash scripts/slurm/traj3d_val_submit.sh
#
# The patients are the rule-selected episodes of `export_trajectory3d.py --config val_family`
# (paired final error Atlas minus selected WM on val, 25th / 50th / 75th percentile:
# s1395 ep1, s0034 ep2, s0011 ep2). Arguments are copied from each original val run's
# `__run__` (results/runs/val/step1_frozen_wm/*.json, results/eval/closed_loop/valc_c0_single__val__p0.json),
# so every episode is bit-for-bit the original; the original distance traces are checked by
# the exporter. One job per (controller, patient); the V-JEPA 2-AC predictor costs 36 s/step,
# i.e. ~2.4 GPU-hours per patient.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/slurm/eval

PATIENTS=(s1395 s0034 s0011)
COMMON="--atlas-target results/atlas/target_spine_cpr.json \
--population-frame results/atlas/population_frame_spine_cpr.json \
--head results/atlas/heads/vjepa2_vitl__grid4x4__n250.pt \
--samples 300 --opt-steps 10 --topk 30 --taken 1 --window 3 --neighbours 32 --h-mm 10 \
--goal-radius-mm 15 --goal-k 5 --candidates 8 --momentum 0.0 --chunk 100 \
--split val --episodes 3 --steps 80 --horizon 1 --seed 0 --device cuda"
SB="sbatch --parsable --partition=a40,a100 --time=05:00:00"

submit() {  # name policy checkpoint index
  local name=$1 policy=$2 ckpt=$3 index=$4
  for pid in "${PATIENTS[@]}"; do
    echo "$name $pid $($SB --job-name="t3d-$name-$pid" scripts/slurm/probe.sbatch run_closed_loop -- \
      --policies "$policy" --checkpoint "$ckpt" --index "$index" --patients "$pid" $COMMON \
      --json "results/eval/closed_loop/traj3d_val_${name}__${pid}.json")"
  done
}
VJ=results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt
DI=results/atlas/heads/dinov2_vits14__grid4x4__metric.pt
submit atlas             retrieval_single_cem checkpoints/world_models/vjepa2_dino_wm_main.pt   $VJ
submit vjepa2_dino_wm    atlas_goal_image     checkpoints/world_models/vjepa2_dino_wm_main.pt   $VJ
submit dinov2_dino_wm    atlas_goal_image     checkpoints/world_models/dinov2_dino_wm_main.pt   $DI
submit vjepa2_vjepa2_ac  atlas_goal_image     checkpoints/world_models/vjepa2_vjepa2_ac_main.pt $VJ
submit dinov2_vjepa2_ac  atlas_goal_image     checkpoints/world_models/dinov2_vjepa2_ac_main.pt $DI
