#!/usr/bin/env bash
# Generate transitions, one array task per shard.
#
#   sbatch scripts/slurm/generate.sbatch                    # train, 16 shards
#   sbatch --array=0 scripts/slurm/generate.sbatch          # resubmit one shard
#   sbatch --export=ALL,SUBJECTS=val scripts/slurm/generate.sbatch   # a different split
#
# Pass SUBJECTS through --export, not as a shell prefix. `SUBJECTS=val sbatch ...` relies
# on sbatch inheriting the caller's environment, and if that does not happen the job
# silently falls back to `train` and spends eight hours regenerating a split that is
# already on disk -- with no error anywhere to say so.
#
# Only `train` by default, and deliberately: val and test are generated once, with every
# renderer and schema decision frozen, and are never read while those decisions are still
# being made. Shards are per-patient files, so a failed task is resubmitted alone and
# whatever has landed is already usable.
#
# CPU, not GPU: see scripts/slurm/README.md.
#SBATCH --job-name=deepusnav-gen
# `#SBATCH` lines are comments, not shell -- no variable expands here. Override the
# partition on the command line instead, which takes precedence:
#   sbatch --partition=a100 scripts/slurm/generate.sbatch
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --array=0-15
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/generate/slurm-%x-%A_%a.out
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

# The shard *count* is fixed by SHARDS, never inferred from the array. Resubmitting one
# task as `--array=0` sets SLURM_ARRAY_TASK_COUNT=1, which silently turns `--shard 0/16`
# into `--shard 0/1` -- one task generating all 292 patients instead of its own eighteen.
# That cost eight hours and corrupted a file that a later job died on.
N=${SHARDS:-16}
K=${SLURM_ARRAY_TASK_ID:-0}
[[ "$K" -lt "$N" ]] || { echo "shard $K out of range for $N shards" >&2; exit 1; }
echo "shard $K/$N on $(hostname), $(nproc) cores"

"$PY" scripts/data/generate_transitions.py --mode "${MODE:-main}" \
    --subjects "${SUBJECTS:-train}" --shard "$K/$N" --device cpu "$@"
