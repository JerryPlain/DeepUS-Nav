#!/usr/bin/env bash
# Fetch the data. Run from the repo root on a *frontend* node — compute nodes on
# many clusters have no outbound network. Everything here is CC-BY-4.0.
#
#   bash scripts/data/fetch_data.sh assets    # 720 MB  anatomy: 12 subjects, CT + labels
#   bash scripts/data/fetch_data.sh expert    # 9.1 GB  872 expert episodes, 5 subjects
#   bash scripts/data/fetch_data.sh models    # 755 MB  their US simulation models (optional)
#   bash scripts/data/fetch_data.sh totalseg  # 23.6 GB only if 12 subjects is not enough
#
# `assets` is the one to run first: it unblocks the whole pipeline and is the only
# source that carries subject identity, which is what a cross-patient split needs.
set -euo pipefail

DEST="${DEEPUSNAV_DATA:-$(pwd)/data_raw}"
mkdir -p "$DEST"

SG_ASSETS=https://huggingface.co/datasets/yunkao/SonoGym_assets_models/resolve/main
SG_LEROBOT=https://huggingface.co/datasets/yunkao/SonoGym_lerobot_dataset/resolve/main
EXPERT_SUBSET="${EXPERT_SUBSET:-Isaac-robot-US-guidance-5-models-v0}"
N_EPISODES="${N_EPISODES:-872}"
TS_SMALL=https://zenodo.org/records/8367169/files/Totalsegmentator_dataset_small_v201.zip?download=1
TS_FULL=https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip?download=1

get() { echo "==> $2"; curl -L -C - --retry 5 --retry-delay 10 -o "$DEST/$2" "$1"; }

case "${1:-assets}" in
  assets)
    # Anatomy. Despite the name, this is not just meshes:
    #   selected_dataset/<sid>/ct.nii.gz                     CT, int16, 1.5 mm isotropic
    #   selected_dataset_stl/<sid>/combined_label_map.nii.gz TotalSegmentator ids, same grid
    #   selected_dataset_stl/<sid>/*.stl                     per-structure meshes
    #   selected_dataset_stl/<sid>/body_surface_normal_array.pt
    # 12 subjects carry CT + label map (the SonoGym publication describes 10). Reading it needs no
    # IsaacSim, and the subject id is the directory name -- which the expert dataset
    # does not record.
    get "$SG_ASSETS/assets.tar.gz" sonogym_assets.tar.gz
    tar xzf "$DEST/sonogym_assets.tar.gz" -C "$DEST" assets/data/HumanModels
    echo "subjects: $(ls "$DEST"/assets/data/HumanModels/selected_dataset | tr '\n' ' ')"
    ;;

  expert)
    # The demonstrations ACT and DP are trained on: (ultrasound image, expert action)
    # at 872 episodes x 419 frames. The expert is a proportional controller on the TRUE
    # probe-to-goal pose, so `action / rho` is the goal offset -- which makes
    # "regress the action from one frame" exactly the reactive-policy ceiling.
    # No patient id is recorded in this dataset; see src/deepusnav/sonogym/lerobot.py.
    root="$DEST/sonogym_lerobot/$EXPERT_SUBSET"
    mkdir -p "$root/meta" "$root/data/chunk-000"
    for f in info.json episodes.jsonl tasks.jsonl episodes_stats.jsonl; do
      curl -sL --retry 3 -o "$root/meta/$f" "$SG_LEROBOT/$EXPERT_SUBSET/meta/$f"
    done
    n=0
    for i in $(seq 0 $((N_EPISODES - 1))); do
      e=$(printf "%06d" "$i"); o="$root/data/chunk-000/episode_$e.parquet"
      [ -s "$o" ] || curl -sL --retry 3 -o "$o" \
        "$SG_LEROBOT/$EXPERT_SUBSET/data/chunk-000/episode_$e.parquet"
      [ -s "$o" ] && n=$((n + 1))
      [ $((i % 50)) -eq 0 ] && echo "  $i / $N_EPISODES"
    done
    echo "$n / $N_EPISODES episodes -> $root"
    ;;

  models)
    # SonoGym's own ultrasound simulation models, including the pix2pix (learning-based)
    # renderer. Not needed to train anything -- useful as a second rendering arm, to show
    # a result is not an artefact of our own renderer.
    get "$SG_ASSETS/models.tar.gz" sonogym_models.tar.gz
    tar tzf "$DEST/sonogym_models.tar.gz" | head -20
    ;;

  totalseg)
    # Only if 12 subjects is not enough. SonoGym's anatomy is drawn from here, so this
    # extends the same population rather than introducing a different one.
    get "$TS_SMALL" totalsegmentator_small.zip
    unzip -q -o "$DEST/totalsegmentator_small.zip" -d "$DEST/totalsegmentator_small"
    ;;

  totalseg-full)
    get "$TS_FULL" totalsegmentator_full.zip   # 23.6 GB; run under nohup/tmux
    ;;

  *)
    echo "usage: $0 {assets|expert|models|totalseg|totalseg-full}" >&2
    exit 2
    ;;
esac

echo "done -> $DEST"
