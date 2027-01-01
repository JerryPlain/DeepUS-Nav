"""Every script starts, and its self-relative paths point where it thinks they do.

Scripts are the part of this repository that no other test touches: they are entry points,
not imports, so a broken one fails at job start, on a compute node, hours after the
change that broke it. Regrouping `scripts/` into role directories moved nine files one
level deeper and silently invalidated every `parents[1]` in them -- eight `sys.path`
inserts that stopped pointing at `src/`, and one loader that stopped finding
`cache_latents.py`. Only one of the nine failed loudly; the rest kept working purely
because `PYTHONPATH` already carried `src`, and would have failed for anyone without it.

So the check is deliberately crude and covers all of them: run `--help` in a subprocess
with `PYTHONPATH` *unset*, which is the condition those inserts exist to handle.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(p for p in ROOT.glob("scripts/*/*.py") if not p.name.startswith("_"))

#: Grouping is the point of the directory layout, so an ungrouped script is a bug in the
#: layout rather than in the script.
GROUPS = {"atlas", "data", "train", "experiments", "paper_figures", "renderer", "report"}


def test_there_are_scripts_to_check():
    assert len(SCRIPTS) > 20, "the glob stopped matching -- did the layout change?"


def test_every_script_is_in_a_named_group():
    loose = sorted(p.name for p in ROOT.glob("scripts/*.py"))
    assert not loose, f"ungrouped scripts in scripts/: {loose}"
    wrong = sorted(str(p.relative_to(ROOT)) for p in SCRIPTS if p.parent.name not in GROUPS)
    assert not wrong, f"scripts outside the known groups: {wrong}"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_script_starts_without_pythonpath(script: Path):
    """`--help` has to reach argparse, which means every import above it resolved."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["XFORMERS_DISABLED"] = "1"
    out = subprocess.run([sys.executable, str(script), "--help"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, (
        f"{script.relative_to(ROOT)} --help exited {out.returncode}\n"
        f"{out.stderr[-1500:]}")
    assert "usage:" in out.stdout, f"{script.relative_to(ROOT)} printed no usage line"
