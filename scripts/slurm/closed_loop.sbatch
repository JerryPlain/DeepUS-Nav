#!/usr/bin/env bash
# One closed-loop policy on one checkpoint, sharded over patients.
#
#   NAME=cem_h5_image_goal POLICY=image_goal CKPT=checkpoints/world_models/vjepa2_dino_wm_main.pt \
#       sbatch scripts/slurm/closed_loop.sbatch
#   scripts/slurm/closed_loop_merge.sh cem_h5_image_goal
#
# H=5 is DINO-WM's own horizon and costs about twenty GPU-hours over sixty episodes, which
# does not fit the queue's twenty-four-hour limit with any margin. Sharding is safe here
# and not an approximation: `run_episode` reseeds the environment from (patient, seed)
# before every episode, so an episode scored in a shard of five patients is bit-for-bit the
# episode it would have been in a run of twenty. Each shard keeps its own ledger; the merge
# script concatenates them and runs the aggregate, which touches no GPU because every
# episode is already on disk.
#SBATCH --job-name=cl
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/slurm/eval/slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh

NAME="${NAME:?set NAME, the stem of the result file}"
POLICY="${POLICY:?set POLICY}"
CKPT="${CKPT:?set CKPT}"
SPLIT="${SPLIT:-val}"; NPAT="${NPAT:-20}"; EPISODES="${EPISODES:-3}"
HORIZON="${HORIZON:-5}"; STEPS="${STEPS:-60}"; SEED="${SEED:-0}"
# EXTRA: further run_closed_loop.py flags, word-split -- e.g.
#   EXTRA="--index results/atlas/heads/dinov2_vits14__grid4x4__metric.pt --taken 1"
# SHARDS can be given explicitly so a partial array (`--array=2-3`) still divides the
# cohort the way the original four-way array did.
SHARDS="${SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"; SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OUT="results/eval/closed_loop"; mkdir -p "$OUT"

readarray -t MINE < <("$PY" - "$SPLIT" "$NPAT" "$SHARDS" "$SHARD" <<'PYEOF'
import sys
from deepusnav import splits as split_lib
from deepusnav.modes import get_mode
name, n, shards, shard = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
subjects = split_lib.load(get_mode("main").split).subjects(name)[:n]
# Stride, not blocks: a shard that died leaves a gap spread over the cohort rather than
# one contiguous fifth of it, so a partial sweep is still readable across patients.
print("\n".join(subjects[shard::shards]))
PYEOF
)
echo "### $NAME shard $SHARD/$SHARDS: ${MINE[*]}"

"$PY" scripts/experiments/run_closed_loop.py \
    --policies "$POLICY" --checkpoint "$CKPT" \
    --split "$SPLIT" --patients "${MINE[@]}" --episodes "$EPISODES" \
    --steps "$STEPS" --horizon "$HORIZON" --seed "$SEED" --device cuda \
    ${EXTRA:-} \
    --json "$OUT/${NAME}__p${SHARD}.json"
