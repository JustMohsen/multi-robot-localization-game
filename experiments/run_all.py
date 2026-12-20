"""Regenerate every figure and video of the paper, then optionally the README GIF and the PDF.

    uv run python experiments/run_all.py                  # every figure and video
    uv run python experiments/run_all.py --figures-only   # skip the videos
    uv run python experiments/run_all.py --gif --paper    # also docs/v1_patrol.gif and the PDF

Figures go to paper/figures, videos to runs/videos; t1 to t7 print numbers for the text. Every script seeds its own generators, so a
rerun reproduces the committed figures.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments"
FIGURES = (
    "f1_scene_maps",
    "f2_crossover",
    "f3_curvature_bound",
    "f4_swap_window",
    "f5_learning",
    "f6_feedback",
    "f7_patrol",
    "f8_design",
    "f9_estimator",
    "f10_moving",
    "f11_pose",
)
NUMBERS = (
    "t1_baselines",
    "t2_beliefs",
    "t3_layouts",
    "t4_range",
    "t5_wander",
    "t6_linearization",
    "t7_temperature",
)

VIDEOS = ("v1_patrol_video", "v2_swap_clip", "v3_moving_video", "v4_large_patrol")
VIDEO = ROOT / "runs" / "videos" / "v1_patrol.mp4"
GIF = ROOT / "docs" / "v1_patrol.gif"


def run(script: str) -> None:
    start = time.perf_counter()
    print(f"-- {script}", flush=True)
    subprocess.run([sys.executable, str(HERE / f"{script}.py")], cwd=ROOT, check=True)
    print(f"   {time.perf_counter() - start:.0f} s", flush=True)


def make_gif(width: int = 720, fps: int = 6, colors: int = 48) -> None:
    """Convert the V1 video to a GIF under the 1000 KB commit limit, with a palette fitted to it."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg is needed for the GIF")
    if not VIDEO.exists():
        sys.exit(f"{VIDEO.relative_to(ROOT)} is missing: run without --figures-only first")
    GIF.parent.mkdir(exist_ok=True)
    graph = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
        f"[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", str(VIDEO), "-vf", graph, "-loop", "0", str(GIF)],
        check=True,
    )
    print(f"wrote {GIF.relative_to(ROOT)} ({GIF.stat().st_size / 1024:.0f} KB)")


def build_paper() -> None:
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        sys.exit("tectonic is needed for the PDF: https://tectonic-typesetting.github.io/")
    paper = ROOT / "paper"
    subprocess.run(
        [tectonic, "-X", "compile", "main.tex", "--outdir", "build"], cwd=paper, check=True
    )
    print("wrote paper/build/main.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip the videos")
    parser.add_argument("--gif", action="store_true", help="convert V1 to docs/v1_patrol.gif")
    parser.add_argument("--paper", action="store_true", help="build paper/build/main.pdf")
    args = parser.parse_args()

    start = time.perf_counter()
    for script in FIGURES + NUMBERS + (() if args.figures_only else VIDEOS):
        run(script)
    if args.gif:
        make_gif()
    if args.paper:
        build_paper()
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
