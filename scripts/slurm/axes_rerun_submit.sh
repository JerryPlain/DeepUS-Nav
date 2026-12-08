#!/usr/bin/env bash
# Per-axis (lateral / cranio-caudal) errors and the vertebra the probe ends over.
#
#   bash scripts/slurm/axes_rerun_submit.sh
#
# The ledgers written before this stored only the planar distance, so the test rows of the
# main table are re-run with the same arguments (copied from each original run's
# `__run__`) and the new `ours_pos_error_{x,y}_trace_mm` / `ours_probe_world_mm_trace`
# keys. Outputs carry an `axes_` prefix and overwrite nothing. The headline numbers stay
# the original ledgers'; these runs supply the per-axis columns, and their distance traces
# are checked against the originals episode by episode.
#
# GPU-hours, from the original runs' s/step: WM 36, C0 8, C1 8, C3 24, floors < 1,
# localisation 2 x 0.4.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/slurm/eval

COMMON="--index results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt \
--atlas-target results/atlas/target_spine_cpr.json \
--population-frame results/atlas/population_frame_spine_cpr.json \
--head results/atlas/heads/vjepa2_vitl__grid4x4__n250.pt \
--samples 300 --opt-steps 10 --topk 30 --taken 1 --window 3 --neighbours 32 --h-mm 10 \
--goal-radius-mm 15 --goal-k 5 --candidates 8 --momentum 0.0 --chunk 100"
CK=checkpoints/world_models/vjepa2_dino_wm_main.pt
SB="sbatch --parsable --partition=a40,a100 --time=04:00:00"
LOC=task2b_atlas_integration/localisation

echo "loc_test $($SB --job-name=ax-loc-test scripts/slurm/probe.sbatch localise -- \
  --split test --k 1 4 8 16 32 \
  --json results/runs/test/$LOC/vjepa2_vitl__grid4x4__axes.json \
  --md results/runs/test/$LOC/vjepa2_vitl__grid4x4__axes.md)"
echo "loc_val $($SB --job-name=ax-loc-val scripts/slurm/probe.sbatch localise -- \
  --split val --k 1 4 8 16 32 \
  --json results/runs/val/$LOC/vjepa2_vitl__grid4x4__axes.json \
  --md results/runs/val/$LOC/vjepa2_vitl__grid4x4__axes.md)"
echo "floors $($SB --job-name=ax-floors scripts/slurm/probe.sbatch run_closed_loop -- \
  --policies oracle_geometry random no_op --checkpoint $CK --split test --n-patients 83 \
  --episodes 3 --steps 80 --horizon 5 --taken 5 --seed 0 --device cuda \
  --json results/eval/closed_loop/axes_floors__test.json)"

run() {  # name policy shards [extra flags]
  NAME="$1" POLICY="$2" CKPT=$CK SPLIT=test NPAT=83 EPISODES=3 HORIZON=1 STEPS=80 SEED=0 \
    EXTRA="$COMMON ${4:-}" $SB --job-name="ax-${1%%__*}" --array=0-$(($3 - 1)) \
    scripts/slurm/closed_loop.sbatch
}
echo "wm_h1 $(run axes_wm_h1__test atlas_goal_image 21)"
echo "c0 $(run axes_c0_single__test retrieval_single_cem 6)"
echo "c1 $(run axes_c1_belief__test retrieval_belief_cem 6)"
echo "c3 $(run axes_c3_twostage_s20__test atlas_two_stage 14 '--switch-mm 20')"
