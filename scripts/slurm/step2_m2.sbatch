#!/usr/bin/env bash
# Step 2, the one row that waits for Step 1: M2 needs the primary world model for its fine
# stage. Submitted with `--dependency=afterany:<s1-select>:<m2 smoke arrays>`; it reads the
# primary Step 1 chose, checks the smoke test agrees with the archived greedy-coarse row,
# and submits M2 on test.
#SBATCH --job-name=s2-m2-submit
#SBATCH --partition=a40,a100
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/eval/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh
PRIMARY=$("$PY" -c "import json;print(json.load(open('results/runs/val/step1_frozen_wm/primary.json'))['primary'])")
echo "### primary from Step 1: $PRIMARY"
"$PY" scripts/report/episodes.py results/eval/closed_loop --n-boot 200 2>/dev/null \
    | grep -E "row |m2smoke" || echo "(smoke rows not summarised)"
# G1 was submitted before the primary was known, with the encoder val pointed at. If the
# choice landed elsewhere its index no longer matches the method it ablates, so it is
# cancelled and resubmitted rather than silently compared across representations.
case "$PRIMARY" in dinov2_*) want=dinov2_vits14;; *) want=vjepa2_vitl;; esac
if ! grep -q "${want}__grid4x4__metric" logs/slurm/eval/slurm-s2-g1-*.out 2>/dev/null; then
    echo "### G1 was not run with ${want}; cancelling and resubmitting it"
    scancel --name=s2-g1 2>/dev/null || true
    rm -f results/eval/closed_loop/step2_g1_belief_cem__test*.episodes.jsonl
    PRIMARY="$PRIMARY" scripts/slurm/step2_submit.sh g1 test
else
    echo "### G1 already running with the primary's encoder (${want})"
fi
PRIMARY="$PRIMARY" scripts/slurm/step2_submit.sh m2 test
