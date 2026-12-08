#!/usr/bin/env bash
# Step 1 driver, stage A: after the four val arrays end, merge them, choose the primary by
# the pre-declared rule, and submit the primary's H=3 and image_goal test arrays plus the
# stage-B finish job. Runs on a GPU because the merge loads the checkpoint (and re-runs
# any episode a failed shard left behind).
#
#   sbatch --dependency=afterany:<val arrays> scripts/slurm/step1_pipeline.sbatch
#
#SBATCH --job-name=s1-select
#SBATCH --partition=a40,a100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/eval/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh
VAL=results/runs/val/step1_frozen_wm; mkdir -p "$VAL"
TEST_ARRAYS="${TEST_ARRAYS:?comma-separated ids of the primary H=1 test array}"

extra_for() { case "$1" in dinov2_*) enc=dinov2_vits14;; *) enc=vjepa2_vitl;; esac
  echo "--index results/atlas/heads/${enc}__grid4x4__metric.pt --atlas-target results/atlas/target_spine_cpr.json --goal-radius-mm 15 --goal-k 5 --samples 300 --opt-steps 10 --topk 30 --taken 1"; }

for m in dinov2_dino_wm dinov2_vjepa2_ac vjepa2_dino_wm vjepa2_vjepa2_ac; do
  NAME="step1_${m}_h1__val"
  echo "### merging $NAME"
  SPLIT=val NPAT=42 EPISODES=3 STEPS=80 HORIZON=1 SEED=0 EXTRA="$(extra_for $m)" \
    scripts/slurm/closed_loop_merge.sh "$NAME" atlas_goal_image "checkpoints/world_models/${m}_main.pt"
  cp "results/eval/closed_loop/$NAME.json" "results/eval/closed_loop/$NAME.episodes.jsonl" "$VAL/"
done
"$PY" scripts/report/episodes.py "$VAL" --out "$VAL/table.md"
PRIMARY=$("$PY" scripts/report/select_world_model.py "$VAL")
echo "### primary: $PRIMARY"

A=$(MODELS="${PRIMARY}_main" HORIZON=3 SHARDS=83 scripts/slurm/step1_submit.sh test | tee /dev/stderr | awk '{print $3}')
B=$(NAME="step1_${PRIMARY}_image_goal_h1__test" POLICY=image_goal CKPT="checkpoints/world_models/${PRIMARY}_main.pt" \
    SPLIT=test NPAT=83 EPISODES=3 STEPS=80 HORIZON=1 SEED=0 EXTRA="$(extra_for $PRIMARY)" \
    sbatch --parsable --array=0-41 --partition=a40,a100 --job-name="s1-${PRIMARY}-imgoal" \
    scripts/slurm/closed_loop.sbatch)
echo "### submitted h3 array $A, image_goal array $B"
F=$(PRIMARY="$PRIMARY" sbatch --parsable --dependency="afterany:${TEST_ARRAYS},${A},${B}" scripts/slurm/step1_finish.sbatch)
echo "### finish job $F waits on ${TEST_ARRAYS},${A},${B}"
