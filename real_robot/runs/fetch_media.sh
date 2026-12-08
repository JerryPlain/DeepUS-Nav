#!/usr/bin/env bash
# The phone videos of the two runs (the arm and the scanner, filmed from the side), 25 MB
# together, video only. They are a release asset rather than repository files.
#
#   real_robot/runs/fetch_media.sh           # fetch what is missing
#   real_robot/runs/fetch_media.sh --force   # fetch again
set -euo pipefail
cd "$(dirname "$0")"

# Where the four files live: the repository's `real-robot-media` release. Override with
# DEEPUSNAV_MEDIA_BASE to fetch from a mirror.
BASE=${DEEPUSNAV_MEDIA_BASE:-https://github.com/JerryPlain/DeepUS-Nav/releases/download/real-robot-media}
FORCE=${1:-}


get() {  # get <destination> <url>
  local dest=$1 url=$2
  if [ -s "$dest" ] && [ "$FORCE" != "--force" ]; then
    echo "have   $dest"
    return
  fi
  mkdir -p "$(dirname "$dest")"
  echo "fetch  $dest"
  curl -fL --progress-bar -o "$dest" "$url" || { rm -f "$dest"; echo "FAILED $dest"; return 1; }
}

get camera/real_deployment_atlas.mp4 "$BASE/real_deployment_atlas.mp4"
get camera/real_deployment_vjepa_dino.mp4 "$BASE/real_deployment_vjepa_dino.mp4"

echo "done"
