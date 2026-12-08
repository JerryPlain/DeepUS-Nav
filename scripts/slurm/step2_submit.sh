#!/usr/bin/env bash
# Stage 2 of the protocol: the atlas controllers.
# Everything here except M2 is independent of which world model Step 1 picks.
#
#   scripts/slurm/step2_submit.sh baselines test   # B0 B1 B2, one cheap job
#   PRIMARY=vjepa2_dino_wm scripts/slurm/step2_submit.sh g1 test   # G1, primary's encoder
#   scripts/slurm/step2_submit.sh m2smoke          # M2, CEM vs greedy coarse, on val
#   PRIMARY=vjepa2_dino_wm scripts/slurm/step2_submit.sh m2 test
set -euo pipefail
cd "$(dirname "$0")/../.."
WHAT="${1:?baselines|g1|m2smoke|m2}"; SPLIT="${2:-test}"
case "$SPLIT" in val) NPAT=42;; test) NPAT=83;; *) echo "split?" >&2; exit 2;; esac
IDX_FOR() { case "$1" in dinov2_*) echo dinov2_vits14;; *) echo vjepa2_vitl;; esac; }
BELIEF="--window 3 --neighbours 32 --h-mm 10"
GOAL="--goal-radius-mm 15 --goal-k 5"
CEM="--samples 300 --opt-steps 10 --topk 30 --taken 1 --horizon 1"
TARGET="--atlas-target results/atlas/target_spine_cpr.json"

case "$WHAT" in
baselines)
  # No encoder, no index: ~0.01 s/step, so one job rather than an array.
  sbatch --parsable --job-name=s2-baselines --time=02:00:00 \
      --partition=a40,a100 scripts/slurm/probe.sbatch run_closed_loop -- \
      --policies no_op random oracle_geometry $TARGET \
      --split "$SPLIT" --n-patients "$NPAT" --episodes 3 --steps 80 --seed 0 --device cuda \
      --json "results/eval/closed_loop/step2_baselines__${SPLIT}.json"
  ;;
g1)
  # The index must be built by the *primary* checkpoint's encoder. G1 is the ablation of
  # the method with the world model removed, so if it embedded frames with another
  # encoder the contrast would differ in the representation as well, and C3 would stop
  # being single-variable. `run_closed_loop.py` enforces the same rule whenever a
  # checkpoint and an index are both loaded; here there is no checkpoint to check against.
  P="${PRIMARY:?set PRIMARY, e.g. vjepa2_dino_wm -- G1 must use its encoder}"
  NAME="step2_g1_belief_cem__${SPLIT}"
  NAME="$NAME" POLICY=retrieval_belief_cem CKPT="checkpoints/world_models/${P}_main.pt" \
    SPLIT="$SPLIT" NPAT="$NPAT" EPISODES=3 STEPS=80 HORIZON=1 SEED=0 \
    EXTRA="--index results/atlas/heads/$(IDX_FOR $P)__grid4x4__metric.pt $TARGET $BELIEF $CEM" \
    sbatch --parsable --array="0-${SHARDS:-11}" --partition=a40,a100 \
      --job-name=s2-g1 scripts/slurm/closed_loop.sbatch
  ;;
m2smoke)
  # The protocol's one code change, checked before it is used: the CEM coarse stage beside
  # the archived greedy one, on the same 20 val patients, seeds and steps as the 09-10 run.
  for pol in atlas_two_stage atlas_two_stage_greedy_coarse; do
    NAME="step2_m2smoke_${pol}__val" POLICY="$pol" CKPT=checkpoints/world_models/vjepa2_dino_wm_main.pt \
      SPLIT=val NPAT=20 EPISODES=3 STEPS=60 HORIZON=1 SEED=0 \
      EXTRA="--index results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt $TARGET $BELIEF $GOAL $CEM --switch-mm 30" \
      sbatch --parsable --array="0-9" --partition=a40,a100 \
        --job-name="s2-${pol#atlas_two_stage}" scripts/slurm/closed_loop.sbatch
  done
  ;;
m2)
  P="${PRIMARY:?set PRIMARY, e.g. vjepa2_dino_wm}"
  NAME="step2_m2_two_stage__${SPLIT}"
  NAME="$NAME" POLICY=atlas_two_stage CKPT="checkpoints/world_models/${P}_main.pt" \
    SPLIT="$SPLIT" NPAT="$NPAT" EPISODES=3 STEPS=80 HORIZON=1 SEED=0 \
    EXTRA="--index results/atlas/heads/$(IDX_FOR $P)__grid4x4__metric.pt $TARGET $BELIEF $GOAL $CEM --switch-mm 30" \
    sbatch --parsable --array="0-${SHARDS:-19}" --partition=a40,a100 \
      --job-name=s2-m2 scripts/slurm/closed_loop.sbatch
  ;;
*) echo "unknown: $WHAT" >&2; exit 2;;
esac
