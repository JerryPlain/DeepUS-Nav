#!/usr/bin/env bash
# Task 1 on every M3 arm: does the arm's predictor still use the action?
#
#   sbatch scripts/slurm/m3_gate.sbatch
#
# The auxiliary coordinate loss competes with the latent prediction loss for the same
# predictor, so an arm can win the ranking table while its predictor has stopped answering
# to the action at all. That failure is invisible in `m3_compare.sbatch` -- within one fan
# the anchor is shared, so a head that reads the anchor and ignores the candidate still
# produces eight numbers -- and it is exactly what this gate is for. An arm at chance here
# does not go to the closed loop, whatever its AUC.
#SBATCH --job-name=m3_gate
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/eval/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh

# The table goes in `results/runs/`, the transcript of the run in `logs/`.
OUT="results/runs/${SPLIT:-val}/task2b_atlas_integration"
LOG="logs/task2b_atlas_integration"
mkdir -p "$OUT" "$LOG"

CKPTS="${CKPTS:-$(ls results/atlas_arms/*/*.pt 2>/dev/null | tr '\n' ' ')}"
if [ -z "$CKPTS" ]; then echo "no checkpoints under results/atlas_arms" >&2; exit 2; fi

# The encoder is the directory now, not the tag. Arms used to be `vjepa2_m3_l0.3.pt` in
# one flat folder; they are `<encoder>__<recipe>/<arm>_l<lambda>.pt`, so a tag is `m3_l0.3`
# and matching `vjepa2_*` against it fails on every checkpoint. Two encoders also share
# every arm name, so keying the output by tag alone had dinov2's `m3_l0.3` overwrite
# V-JEPA2's -- silently, with a file that names neither.
for ck in $CKPTS; do
  arm=$(basename "$ck" .pt)
  pair=$(basename "$(dirname "$ck")")          # <encoder>__<recipe>
  ENC="${pair%%__*}"
  case "$ENC" in
    vjepa2_vitl|dinov2_vits14) ;;
    *) echo "cannot tell the encoder from $ck (dir '$pair')" >&2; exit 2 ;;
  esac
  tag="${pair}__${arm}"
  echo "### $tag"
  "$PY" scripts/experiments/score_action_matching.py "$ck" \
      --mode main --splits "${SPLIT:-val}" \
      --latents "data/out/main/latents_fans/$ENC" \
      --max-fans "${FANS:-8000}" --device cuda \
      --json "$OUT/task1_$tag.json" 2>&1 | tee "$LOG/task1_$tag.log"
done
