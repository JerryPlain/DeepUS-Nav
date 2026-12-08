# Shared environment for every job. Sourced, not executed.
#
# The interpreter, in order of preference: whatever `DEEPUSNAV_PY` names, then the
# project's own environment, which `setup/setup.sh` builds beside the repo. Set
# DEEPUSNAV_PY on a cluster that keeps its environments somewhere else.
_project_py="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/../envs/deepusnav/bin/python"
if [ -n "${DEEPUSNAV_PY:-}" ]; then PY="$DEEPUSNAV_PY"
elif [ -x "$_project_py" ]; then PY="$_project_py"
else
  echo "no interpreter: set DEEPUSNAV_PY, or run setup/setup.sh to build the environment" >&2
  return 1 2>/dev/null || exit 1
fi
# `vendor/pylibs` holds timm (V-JEPA's own dependency) and matplotlib, installed with
# --no-deps so they cannot shadow the environment's torch or numpy.
# V-JEPA 2's checkout ships its own top-level `src` AND `tests` packages, so putting it
# first here makes `import tests` resolve to *upstream's* tests and turns `src` into a
# namespace package spanning both trees. Ours must come first. `cache_latents.py` inserts
# the vjepa2 path at position 0 itself, at the moment it needs it and no earlier, so the
# encoder still builds.
export PYTHONPATH="src:.:vendor/pylibs:${PYTHONPATH:-}"
export TORCH_HOME=checkpoints/torch
# Unbuffered, so a run measured in hours can be watched rather than only autopsied.
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
# XFORMERS_DISABLED belongs on a login node, where DINOv2 routes attention through
# xFormers and xFormers has no CPU kernel. It is deliberately not set here.
