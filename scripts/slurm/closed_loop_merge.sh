#!/usr/bin/env bash
# Aggregate the shards of one `closed_loop.sbatch` run into the file the report scripts read.
#
#   srun --partition=a40 --gres=gpu:1 --time=00:20:00 \
#       scripts/slurm/closed_loop_merge.sh cem_h5_image_goal image_goal \
#       checkpoints/world_models/vjepa2_dino_wm_main.pt
#
# It needs a GPU only because the checkpoint is loaded before the episode loop is found to
# be empty; nothing is planned.
#
# The shards' per-episode ledgers are concatenated into the merged run's ledger, and
# `run_closed_loop.py` is then asked for the full patient list: it finds every episode
# already there, runs none of them, and writes the aggregate. So the merged file is
# produced by the same code path as an uninterrupted run, from the same episodes.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/slurm/_env.sh
NAME="${1:?usage: closed_loop_merge.sh NAME POLICY CKPT}"
POLICY="${2:?}"; CKPT="${3:?}"
SPLIT="${SPLIT:-val}"; NPAT="${NPAT:-20}"; EPISODES="${EPISODES:-3}"
HORIZON="${HORIZON:-5}"; STEPS="${STEPS:-60}"; SEED="${SEED:-0}"
# EXTRA: further run_closed_loop.py flags, word-split -- e.g.
#   EXTRA="--index results/atlas/heads/dinov2_vits14__grid4x4__metric.pt --taken 1"
OUT="results/eval/closed_loop"

shards=("$OUT/${NAME}__p"*.episodes.jsonl)
if [ ! -e "${shards[0]}" ]; then echo "no shard ledgers for $NAME" >&2; exit 2; fi
cat "${shards[@]}" > "$OUT/${NAME}.episodes.jsonl"
echo "merged $(wc -l < "$OUT/${NAME}.episodes.jsonl") episodes from ${#shards[@]} shards"

"$PY" scripts/experiments/run_closed_loop.py \
    --policies "$POLICY" --checkpoint "$CKPT" \
    --split "$SPLIT" --n-patients "$NPAT" --episodes "$EPISODES" \
    --steps "$STEPS" --horizon "$HORIZON" --seed "$SEED" --device cuda \
    ${EXTRA:-} \
    --json "$OUT/${NAME}.json"
