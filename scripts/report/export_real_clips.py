"""Short clips of the two real-robot runs for the demo page: the arm and its live B-mode.

    python scripts/report/export_real_clips.py --out docs/assets

For each run, the phone video (left) beside the scanner's live B-mode cropped from the
operator console's screen recording of the same run (right; only the image, none of the
console's text), both sped up the same and without audio. The two recordings were started
separately, so they are shown side by side, not claimed frame-synchronous.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_trailer import CONSOLE_US

RUNS = {
    "atlas": ("real_robot/runs/camera/real_deployment_atlas.mp4",
              "real_robot/runs/atlas/20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.mp4"),
    "wm": ("real_robot/runs/camera/real_deployment_vjepa_dino.mp4",
           "real_robot/runs/world_model/20260921_1856__vjepa__wm-greedy-atlas_appearance__step4.5mm_int1.0s__run01.mp4"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/assets"))
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    x0, y0, x1, y1 = CONSOLE_US
    h = args.height
    for key, (phone, console) in RUNS.items():
        out = args.out / f"real_{key}.mp4"
        graph = (f"[0:v]setpts=PTS/{args.speed},fps=30,crop=iw:iw*4/3:0:(ih-iw*4/3)/2,scale=-2:{h}[a];"
                 f"[1:v]setpts=PTS/{args.speed},fps=30,crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale=-2:{h}[b];"
                 f"[a][b]hstack=inputs=2:shortest=0,format=yuv420p[v]")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(ROOT / phone), "-i", str(ROOT / console),
                        "-filter_complex", graph, "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "24",
                        "-preset", "slow", "-movflags", "+faststart", str(out)], check=True)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
