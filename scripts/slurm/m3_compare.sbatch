#!/usr/bin/env bash
# Score the M3 arms against every other atlas integration, on one set of fans.
#
#   sbatch scripts/slurm/m3_compare.sbatch
#
# Scored on **val**, which the released checkpoint and every arm here trained without.
# The head, the atlas target and each checkpoint carry the subjects they were fitted on,
# and the script refuses to score a subject that appears in any of them -- asserted rather
# than trusted, because the failure produces numbers instead of an error.
#SBATCH --job-name=m3cmp
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/train/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh

# One encoder per run: the head, the fan cache and the checkpoints all have to agree.
ENCODER="${ENCODER:-vjepa2_vitl}"
case "$ENCODER" in
  vjepa2_vitl)   PREFIX=vjepa2 ;;
  dinov2_vits14) PREFIX=dinov2 ;;
  *) echo "unknown encoder $ENCODER" >&2; exit 2 ;;
esac
HEAD="${HEAD:-results/atlas/heads/${ENCODER}__grid4x4__n250.pt}"
LATENTS="${LATENTS:-data/out/main/latents_fans/$ENCODER}"
CKPTS="${CKPTS:-$(ls results/atlas_arms/${PREFIX}*/*.pt 2>/dev/null | tr '\n' ' ')}"
if [ -z "$CKPTS" ]; then echo "no arms under results/atlas_arms/${PREFIX}*" >&2; exit 2; fi
echo "### encoder=$ENCODER head=$HEAD"; echo "### scoring: $CKPTS"

# The table goes in `results/runs/`; the transcript of the run that produced it goes in
# `logs/`. Only reported numbers belong under `results/runs/`, so that a directory
# listing there is the list of results and nothing else.
OUT="results/runs/${SPLIT:-val}/task2b_atlas_integration"
LOG="logs/task2b_atlas_integration"
mkdir -p "$OUT" "$LOG"
"$PY" scripts/atlas/compare.py \
    --methods oracle_coord coord maha bayes aux_coord \
    --wm $CKPTS \
    --head "$HEAD" --latents "$LATENTS" \
    --split "${SPLIT:-val}" --max-fans "${FANS:-8000}" --device cuda \
    --json "$OUT/${PREFIX}_dino_wm.json" \
    2>&1 | tee "$LOG/${PREFIX}_dino_wm.log"
