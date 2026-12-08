#!/usr/bin/env bash
# M3 and its control: the atlas coordinate as an auxiliary loss inside the predictor.
#
#   ARM=m3      sbatch scripts/slurm/m3.sbatch      # atlas in the loss: gradient reaches the predictor
#   ARM=m3 ENCODER=dinov2_vits14 RECIPE=vjepa2_ac sbatch scripts/slurm/m3.sbatch
#   ARM=control sbatch scripts/slurm/m3.sbatch      # same head, gradient cut
#   ARM=wrong   sbatch scripts/slurm/m3.sbatch      # same head and lambda, permuted targets
#   ARM=input   sbatch scripts/slurm/m3.sbatch      # atlas as an input to the predictor
#   MODE=debug LAMBDA=1.0 EPOCHS=40 sbatch scripts/slurm/m3.sbatch
#
# The two arms must differ in exactly one thing, so everything else is written once here
# rather than typed twice on a command line. Seed, window budget, batch size and recipe
# are the ones the released `vjepa2_dino_wm_main.pt` was trained with, so that M3 can be
# read against that checkpoint as well as against its own control.
#SBATCH --job-name=m3
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/train/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source scripts/slurm/_env.sh

ARM="${ARM:-m3}"
MODE="${MODE:-main}"
# **From scratch, under the released checkpoint's own configuration.** Continuing from
# that checkpoint was tried and dropped: it makes M3 a fine-tune competing against a
# from-scratch baseline, and no amount of explaining fixes how that reads. Instead every
# arm here is trained the way `vjepa2_dino_wm_main.pt` was -- same recipe, same encoder,
# same 5 000 windows x 60 epochs, same batch, same learning rate, same seed, same subjects
# -- and the *only* difference between the arms is the auxiliary loss. The control arm is
# then also a from-scratch reproduction of the released recipe, which says whether this
# pipeline lands where the released run did.
INIT="${INIT:-}"
LAMBDA="${LAMBDA:-1.0}"
ENCODER="${ENCODER:-vjepa2_vitl}"
# `vjepa2_dino_wm_main.json`, verbatim: 60 x 5 000 windows, batch 8, lr 5e-4, no warmup,
# seed 0. Not "roughly the same" -- read off the released run's own recorded arguments.
EPOCHS="${EPOCHS:-60}"
WINDOWS="${WINDOWS:-5000}"
BATCH="${BATCH:-8}"
LR="${LR:-5e-4}"
WARMUP="${WARMUP:-0.0}"
# `latents_wm` is the only cache with every frame of every training patient, which is what
# rollout windows and both ends of a branch edge need. The default `latents` tree holds
# 200 random frames a patient -- one usable branch edge in twenty-one thousand.
LATENTS="${LATENTS:-data/out/main/latents_wm/$ENCODER}"
MIN_PATIENTS="${MIN_PATIENTS:-292}"
# The subject list, pinned by name rather than by count. The full-frame cache was being
# built while these arms were being submitted, so "whatever the cache holds" would have
# handed a later job a larger population, silently. Written once by
# `scripts/slurm/m3_pin.sh`; every arm reads the same file.
PATIENTS="${PATIENTS:-results/atlas_arms/population.txt}"
# Empty by default. The released checkpoint was trained on all 292 `train` subjects, so
# `dev_holdout` is not held out from it and cannot be a clean selection set for anything
# the predictor touches. Selection happens on **val**, which is the protocol this project
# already runs under: freeze everything on val, read test once.
HOLDOUT="${HOLDOUT:-}"
# The arm is named by what varies; the directory is `<encoder>__<recipe>`, the same pair
# `results/grid/` is keyed by. Both halves matter -- there are two encoders and two
# predictor recipes, and `vjepa2` alone does not say which of the four a checkpoint is.
RECIPE="${RECIPE:-dino_wm}"
TAG="${TAG:-${ARM}_l${LAMBDA}}"
OUTDIR="results/atlas_arms/${ENCODER}__${RECIPE}"

case "$ARM" in
  m3)       extra=(--aux-coord "$LAMBDA") ;;                       # atlas in the loss
  control)  extra=(--aux-coord "$LAMBDA" --aux-coord-detach) ;;    # same head, gradient cut
  input)    extra=(--input-coord) ;;                               # atlas as an input
  both)     extra=(--input-coord --aux-coord "$LAMBDA") ;;         # input and loss together
  none)     extra=() ;;                                            # the recipe, bare
  # The wrong-atlas control: same head, same lambda, same budget, permuted targets. It
  # separates "the atlas helped" from "a second head helped", which `control` cannot --
  # `control` removes the gradient, this one removes only the anatomy.
  wrong)    extra=(--aux-coord "$LAMBDA" --shuffle-coords) ;;
  *) echo "ARM must be m3, control, wrong, input, both or none (got '$ARM')" >&2; exit 2 ;;
esac

mkdir -p "$OUTDIR"
args=(--mode "$MODE" --encoder "$ENCODER" --recipe "$RECIPE" --branches --branch-gate
      --gate-fans 400 --epochs "$EPOCHS" --windows-per-epoch "$WINDOWS"
      --batch-size "$BATCH" --seed 0 --device cuda
      --min-patients "$MIN_PATIENTS" --lr "$LR" --warmup "$WARMUP" $HOLDOUT
      --patients-file "$PATIENTS")
if [ -n "$INIT" ]; then args+=(--init "$INIT"); fi
args+=(
      --save "$OUTDIR/${TAG}.pt" --out "$OUTDIR/${TAG}.json")
if [ "$MODE" = "main" ]; then args+=(--latents "$LATENTS"); fi

echo "### arm=$ARM tag=$TAG lambda=$LAMBDA encoder=$ENCODER recipe=$RECIPE -> $OUTDIR"
"$PY" scripts/train/train_world_model.py "${args[@]}" "${extra[@]}"
