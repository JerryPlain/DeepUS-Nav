#!/usr/bin/env bash
# Build the deepusnav environment and everything around it.
#
#   bash setup/setup.sh                      # default prefix, see below
#   bash setup/setup.sh /path/to/envs/deepusnav
#
# Run this on a LOGIN node. Compute nodes have no outbound network, so neither conda nor
# the encoder weights can be fetched from one.
#
# The environment is only one of five things the code needs at runtime, which is why this
# is a script and not just `conda env create`:
#
#   1. the conda env            third-party packages, from environment.yml
#   2. deepusnav itself         `pip install -e .`, so `import deepusnav` works anywhere
#   3. third_party/vjepa2  V-JEPA 2's source checkout, imported off PYTHONPATH
#   4. checkpoints/             the 5.1 GB encoder weights, plus their sha256 record
#   5. data/                    patients and transitions, generated or copied separately
set -euo pipefail
cd "$(dirname "$0")/.."      # repo root
REPO="$PWD"

# Home directories on a shared cluster are usually small or near their quota, and a conda
# env is ~100 000 files. The project workspace has the room, and it is where the data already
# lives, so the env sits beside it.
DEFAULT_PREFIX="$(dirname "$REPO")/envs/deepusnav"
PREFIX="${1:-$DEFAULT_PREFIX}"

CONDA="${CONDA_EXE:-}"
for candidate in "$CONDA" /apps/python/3.12-miniforge/bin/mamba \
                 /apps/python/3.12-miniforge/bin/conda "$(command -v mamba || true)" \
                 "$(command -v conda || true)"; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then CONDA="$candidate"; break; fi
done
if [ -z "$CONDA" ]; then
  echo "no conda or mamba found: load your site's conda/mamba module or set CONDA_EXE" >&2
  exit 1
fi
echo "== using $CONDA"

# Keep the package cache off the (usually small) home filesystem too.
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$(dirname "$REPO")/conda-pkgs}"
mkdir -p "$CONDA_PKGS_DIRS"

if [ -x "$PREFIX/bin/python" ]; then
  echo "== $PREFIX exists, updating"
  "$CONDA" env update -f setup/environment.yml -p "$PREFIX"
else
  echo "== creating $PREFIX"
  "$CONDA" env create -f setup/environment.yml -p "$PREFIX" -y
fi
PY="$PREFIX/bin/python"

echo "== installing deepusnav (editable)"
"$PY" -m pip install -e . --no-deps -q

# V-JEPA 2 is used as a *source checkout*: `cache_latents.py` puts it on sys.path and
# imports `src.models.vision_transformer` to build the architecture the released weights
# fit. There is no PyPI package that does this.
if [ ! -f third_party/vjepa2/src/models/vision_transformer.py ]; then
  echo "== cloning V-JEPA 2"
  mkdir -p third_party
  git clone --depth 1 https://github.com/facebookresearch/vjepa2.git third_party/vjepa2
else
  echo "== V-JEPA 2 checkout present"
fi

if [ ! -f checkpoints/vjepa2/vitl.pt ]; then
  echo "== fetching encoder weights (5.1 GB; login node only)"
  PYTHONPATH="third_party/vjepa2:src:.:${PYTHONPATH:-}" "$PY" scripts/data/fetch_encoders.py
else
  echo "== encoder weights present"
fi

cat > "$REPO/activate.sh" <<ACT
# source this, do not execute it:   source activate.sh
export DEEPUSNAV_ENV="$PREFIX"
export PATH="$PREFIX/bin:\$PATH"
# vjepa2 is a source checkout, not a package; src and . keep the repo importable even
# without the editable install.
export PYTHONPATH="third_party/vjepa2:src:.:\${PYTHONPATH:-}"
export TORCH_HOME=checkpoints/torch
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
ACT
echo "== wrote activate.sh"

echo
echo "== checking"
PYTHONPATH="third_party/vjepa2:src:.:${PYTHONPATH:-}" TORCH_HOME=checkpoints/torch \
  "$PY" setup/check.py || true
echo
echo "Done. From the repo root:    source activate.sh"
