#!/usr/bin/env bash
# Step 1 driver, stage B: after every test array ends, merge the six test runs, archive
# them under results/runs/test/step1_frozen_wm and build both tables.
#SBATCH --job-name=s1-finish
#SBATCH --partition=a40,a100
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/eval/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh
PRIMARY="${PRIMARY:?}"
TEST=results/runs/test/step1_frozen_wm; mkdir -p "$TEST"
extra_for() { case "$1" in dinov2_*) enc=dinov2_vits14;; *) enc=vjepa2_vitl;; esac
  echo "--index results/atlas/heads/${enc}__grid4x4__metric.pt --atlas-target results/atlas/target_spine_cpr.json --goal-radius-mm 15 --goal-k 5 --samples 300 --opt-steps 10 --topk 30 --taken 1"; }
merge() { # NAME POLICY MODEL HORIZON
  echo "### merging $1"
  SPLIT=test NPAT=83 EPISODES=3 STEPS=80 HORIZON="$4" SEED=0 EXTRA="$(extra_for $3)" \
    scripts/slurm/closed_loop_merge.sh "$1" "$2" "checkpoints/world_models/$3_main.pt"
  cp "results/eval/closed_loop/$1.json" "results/eval/closed_loop/$1.episodes.jsonl" "$TEST/"
}
# Only the primary is evaluated on `test`. The four-way comparison is a model-selection
# question and it is answered on `val`, where all four ran on 42 patients; repeating it on
# `test` would decide nothing and cost the majority of the budget.
merge "step1_${PRIMARY}_h1__test" atlas_goal_image "$PRIMARY" 1
merge "step1_${PRIMARY}_h3__test" atlas_goal_image "$PRIMARY" 3
merge "step1_${PRIMARY}_image_goal_h1__test" image_goal "$PRIMARY" 1
cp results/runs/val/step1_frozen_wm/primary.json "$TEST/"
"$PY" scripts/report/episodes.py "$TEST" --out "$TEST/table.md" \
    --alias H1="step1_${PRIMARY}_h1__test:atlas_goal_image" H3="step1_${PRIMARY}_h3__test:atlas_goal_image" \
            IMG="step1_${PRIMARY}_image_goal_h1__test:image_goal" \
    --pairs H3:H1 IMG:H1
echo "### step 1 complete: $TEST/table.md"
