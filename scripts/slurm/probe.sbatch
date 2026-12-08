#!/usr/bin/env bash
# Run one evaluation script on the cluster. Which one is the first argument.
#
#   sbatch scripts/slurm/probe.sbatch probe_position -- --mode main --holdout 40 \
#       --n-patients 8 25 50 100 250
#   sbatch scripts/slurm/probe.sbatch rank_actions -- results/grid/*.pt --splits val
#   sbatch scripts/slurm/probe.sbatch probe_retrieval -- --frame spine_cpr
#SBATCH --job-name=deepusnav-probe
# `#SBATCH` lines are comments, not shell -- no variable expands here. Override the
# partition on the command line instead, which takes precedence:
#   sbatch --partition=a100 scripts/slurm/generate.sbatch
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/eval/slurm-%x-%j.out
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
mkdir -p results/atlas results/rank

# This wrapper takes the script name *first*, so its documented form puts the `--` in
# second place: `probe.sbatch rank_actions -- --mode main`. The guard above only strips a
# leading one, so drop it again after the name is consumed -- otherwise argparse reads the
# `--` as "the rest is positional" and every flag after it becomes a filename. A job
# died this way, on `FileNotFoundError: '--mode'`, after both predictors had trained.
script="$1"; shift
if [ "${1:-}" = "--" ]; then shift; fi
# `scripts/` is grouped by role now -- data, train, experiments, renderer, report -- so
# the name is resolved rather than concatenated. Jobs are submitted by the script's name
# ("rank_actions"), not by where it currently lives, so moving one between groups does not
# break a queued job or a command in a document.
found=$(find scripts -mindepth 2 -maxdepth 2 -name "${script}.py" -print -quit)
if [ -z "$found" ]; then
  echo "no scripts/*/${script}.py -- these exist:" >&2
  find scripts -mindepth 2 -maxdepth 2 -name '*.py' | sed 's|.*/||;s|\.py$||' | sort | sed 's/^/  /' >&2
  exit 2
fi
"$PY" "$found" "$@"
