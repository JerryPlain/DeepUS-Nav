#!/usr/bin/env python
"""Typeset the pipeline figure and the results figure of the README -> docs/assets/pipeline and results (PDF and PNG).

    python scripts/paper_figures/draw.py

This needs lualatex with TikZ, unicode-math and the STIX Two fonts (on CTAN: stix2-otf), and PyMuPDF.
The pictures, positions, costs and distances are recorded ones and come from the logs in results/ and from the scripts in scripts/report.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets"


def draw(name: str) -> None:
    import pymupdf

    with tempfile.TemporaryDirectory() as folder:
        command = ["lualatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        run = subprocess.run([*command, f"{name}.tex"], cwd=HERE, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(run.stdout[run.stdout.find("\n!") :][:1500])
        pdf = (Path(folder) / f"{name}.pdf").read_bytes()
    (ASSETS / f"{name}.pdf").write_bytes(pdf)
    pymupdf.open(stream=pdf)[0].get_pixmap(dpi=330).save(ASSETS / f"{name}.png")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    draw("pipeline")
    draw("results")
