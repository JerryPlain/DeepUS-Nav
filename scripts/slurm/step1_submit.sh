#!/usr/bin/env bash
# Stage 1 of the protocol:
# the four frozen world models under the population L4 goal, H=1, sharded over patients.
#
#   scripts/slurm/step1_submit.sh val            # 42 patients, 8 shards per model
#   scripts/slurm/step1_submit.sh test           # 83 patients, 12 shards per model
#   MODELS="vjepa2_vjepa2_ac_main" scripts/slurm/step1_submit.sh val   # a subset
#
# SHARDS and PARTITION (default a40,a100) may be overridden; one patient per shard
# (42 on val, 83 on test) is the finest useful grain.
# Every flag the protocol fixes is passed explicitly, because the script's defaults
# (horizon 5, taken 5, steps 60) are not the protocol's. Merge afterwards with
# closed_loop_merge.sh using the same NAME/SPLIT/NPAT/STEPS/HORIZON/EXTRA, then copy the
# merged .json and .episodes.jsonl to results/runs/<split>/step1_frozen_wm/.
set -euo pipefail
cd "$(dirname "$0")/../.."
SPLIT="${1:?val or test}"
case "$SPLIT" in
  val)  NPAT=42; SHARDS="${SHARDS:-12}";;
  test) NPAT=83; SHARDS="${SHARDS:-20}";;
  *) echo "split must be val or test" >&2; exit 2;;
esac
HORIZON="${HORIZON:-1}"
MODELS="${MODELS:-dinov2_dino_wm_main dinov2_vjepa2_ac_main vjepa2_dino_wm_main vjepa2_vjepa2_ac_main}"
for m in $MODELS; do
  case "$m" in dinov2_*) enc=dinov2_vits14;; vjepa2_*) enc=vjepa2_vitl;; *) echo "unknown model $m" >&2; exit 2;; esac
  NAME="step1_${m%_main}_h${HORIZON}__${SPLIT}"
  EXTRA="--index results/atlas/heads/${enc}__grid4x4__metric.pt \
         --atlas-target results/atlas/target_spine_cpr.json \
         --goal-radius-mm 15 --goal-k 5 --samples 300 --opt-steps 10 --topk 30 --taken 1"
  jid=$(NAME="$NAME" POLICY=atlas_goal_image CKPT="checkpoints/world_models/${m}.pt" \
        SPLIT="$SPLIT" NPAT="$NPAT" EPISODES=3 STEPS=80 HORIZON="$HORIZON" SEED=0 EXTRA="$EXTRA" \
        sbatch --parsable --array="0-$((SHARDS-1))" --partition="${PARTITION:-a40,a100}" \
        --job-name="s1-${m%_main}" \
        scripts/slurm/closed_loop.sbatch)
  echo "$NAME  array $jid  shards $SHARDS  ckpt $(sha256sum checkpoints/world_models/${m}.pt | cut -c1-12)"
done
