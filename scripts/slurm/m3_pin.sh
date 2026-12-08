#!/usr/bin/env bash
# Freeze the subject list every M3 arm trains on, once, before any arm is submitted.
#
#   scripts/slurm/m3_pin.sh                    # whatever the cache holds now
#   REQUIRE=292 scripts/slurm/m3_pin.sh        # refuse unless the cache is complete
#
# A controlled comparison needs the arms to differ in one thing. "Train on whatever the
# latent cache holds" is not one thing while the cache is still being built: a job started
# ten minutes later trains on more patients, and nothing in either run's output says so.
# This writes the set down; `train_world_model.py --patients-file` then fails loudly for
# any arm that cannot have it, instead of quietly training on a subset.
set -euo pipefail
cd "$(dirname "$0")/../.."
CACHE="${CACHE:-data/out/main/latents_wm/vjepa2_vitl/train}"
OUT="${OUT:-results/atlas_arms/population.txt}"
mkdir -p "$(dirname "$OUT")"

mapfile -t pids < <(find "$CACHE" -maxdepth 1 -name '*.npy' ! -name '*.index.npy' \
                      -printf '%f\n' | sed 's/\.npy$//' | sort)
if [ -n "${REQUIRE:-}" ] && [ "${#pids[@]}" -ne "$REQUIRE" ]; then
  echo "$CACHE holds ${#pids[@]} patients, not the $REQUIRE this run asked for" >&2
  exit 1
fi
{ echo "# ${#pids[@]} subjects, pinned $(date -Iseconds) from $CACHE"
  printf '%s\n' "${pids[@]}"; } > "$OUT"
echo "${#pids[@]} subjects -> $OUT"
