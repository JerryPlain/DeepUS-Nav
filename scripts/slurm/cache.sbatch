#!/usr/bin/env bash
# Encode a split's frames with the frozen encoders, once.
#
#   sbatch scripts/slurm/cache.sbatch
#   ENCODERS="vjepa2_vitl" sbatch scripts/slurm/cache.sbatch -- --max-frames 200 --goals
#
# `--max-frames N` keeps N frames a patient. Caching every frame of the full split costs
# 1.8 TB for DINOv2 and 4.8 TB for V-JEPA; a probe that asks whether position is decodable
# wants many *patients*, not many frames from each, so a couple of hundred is a thousandth
# of the storage and the same experiment. Predictor training wants them all.
#SBATCH --job-name=deepusnav-cache
# `#SBATCH` lines are comments, not shell -- no variable expands here. Override the
# partition on the command line instead, which takes precedence:
#   sbatch --partition=a100 scripts/slurm/generate.sbatch
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/cache/slurm-%x-%j.out
set -euo pipefail
# Slurm copies the batch script to a spool directory on the compute node, so "$0" points
# there and not into the repository -- `dirname "$0"` finds no _env.sh and every array task
# dies in four seconds. SLURM_SUBMIT_DIR is where sbatch was called from, which is the
# repo; the fallback keeps the script runnable outside Slurm.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh
# The documented call form is `sbatch this.sbatch -- --flag value`, where the `--` stops
# *sbatch* from claiming the flags. Slurm passes it through to the script, and argparse
# then reads a bare `--` as "everything after this is positional" -- which is what made
# a job die with `unrecognized arguments: -- --goals`. Drop it here, once.
if [ "${1:-}" = "--" ]; then shift; fi

# In an array, each task takes a strided slice of the patients; outside one, it takes
# them all. `cache_latents.py` skips whatever is already on disk, so a task that times
# out costs only the patient it was in the middle of -- resubmit and it resumes.
slice_args=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  slice_args=(--task-id "$SLURM_ARRAY_TASK_ID" --n-tasks "${SLURM_ARRAY_TASK_COUNT:-1}")
fi

for enc in ${ENCODERS:-dinov2_vits14 vjepa2_vitl}; do
  echo "### $enc"
  "$PY" scripts/data/cache_latents.py --mode "${MODE:-main}" --encoder "$enc" \
      --subjects ${SUBJECTS:-train} --device cuda --batch "${BATCH:-32}" \
      "${slice_args[@]}" "$@"
done
