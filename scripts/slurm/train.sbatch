#!/usr/bin/env bash
# Train one action-conditioned predictor. Everything that varies is a flag.
#
#   sbatch scripts/slurm/train.sbatch -- --encoder vjepa2_vitl --recipe dino_wm \
#       --branches --branch-gate --save results/grid/vjepa_dinowm.pt
#   sbatch scripts/slurm/train.sbatch -- --overfit 16 --dropout 0 --epochs 600
#
# Two runs are worth knowing about before reading any number this produces: an overfit
# run (`--overfit 16 --dropout 0`) proves the code can learn at all, and `--branch-gate`
# proves the predictor conditions on its action rather than copying the last frame.
#SBATCH --job-name=deepusnav-train
# `#SBATCH` lines are comments, not shell -- no variable expands here. Override the
# partition on the command line instead, which takes precedence:
#   sbatch --partition=a100 scripts/slurm/generate.sbatch
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/train/slurm-%x-%j.out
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
mkdir -p results/gates results/grid

"$PY" scripts/train/train_world_model.py --device cuda "$@"
