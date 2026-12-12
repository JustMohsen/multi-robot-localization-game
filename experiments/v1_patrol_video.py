"""V1: the herding patrol of F7, exact feedback against own-only feedback, for EPOCHS epochs.

Both teams start from the naive assignment, every robot on its own best target, and negotiate
each epoch exactly as in F7. The left map runs exact feedback, the right map own-only feedback.
Ellipses are 95% and drawn MAGNIFY times their size. Underneath, each team's information
since t = 0 is divided by the myopic reference's, which commits every epoch game's optimum.

    uv run python experiments/v1_patrol_video.py            # runs/videos/v1_patrol.mp4
    uv run python experiments/v1_patrol_video.py --preview  # a few frames as PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from looktogether import render, style
from looktogether.feedback import Feedback
from looktogether.patrol import Negotiation, epoch_optimum, herding_patrol, own_best, run_patrol

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261213
EPOCHS = 8
ROUNDS, WINDOW = 150, 50
FPS = 20
MAGNIFY = 4.0
TEAMS = {
    Feedback.EXACT: ("exact feedback", style.BLUE),
    Feedback.OWN_ONLY: ("own-only feedback", style.AQUA),
}
NAMES = ("heavy, w = 3", "north, w = 1", "south, w = 1")
XLIM, YLIM = (-14.0, 62.0), (-40.0, 40.0)
PREVIEW = (10, 40, 70, 100, 140, 280, 520)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true", help="write a few PNG frames only")
    args = parser.parse_args()

    patrol = herding_patrol()
    naive = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start=naive)
    runs = {
        f: run_patrol(
            patrol,
            Negotiation(feedback=f, rounds=ROUNDS, window=WINDOW),
            EPOCHS,
            np.random.default_rng([SEED, 0]),
            start=naive,
        )
        for f in TEAMS
    }

    style.apply()
    fig = style.plt.figure(figsize=(12.8, 7.2), dpi=100)
    grid = fig.add_gridspec(
        2, 2, height_ratios=(4.4, 1), left=0.06, right=0.97, top=0.86, bottom=0.08, hspace=0.1
    )
    panels = []
    for col, (f, (name, color)) in enumerate(TEAMS.items()):
        ax = fig.add_subplot(grid[0, col])
        render.map_axes(ax, XLIM, YLIM)
        ax.set_title(name, fontsize=13, color=style.INK, loc="left")
        panels.append(render.PatrolPanel(ax, patrol, runs[f], color, NAMES, MAGNIFY, fontsize=10))
    render.scale_bar(ax, XLIM[1] - 22, YLIM[0] + 3, 10.0, fontsize=10)

    trace = fig.add_subplot(grid[1, :])
    t = np.linspace(0.0, EPOCHS * patrol.epoch, 30 * EPOCHS + 1)[1:]
    reference_info = np.array([render.team_information_at(reference, x) for x in t])
    style.reference_line(trace, y=1.0, linewidth=1.2, label="myopic optimum")
    curves = {}
    for f, (name, color) in TEAMS.items():
        info = np.array([render.team_information_at(runs[f], x) for x in t]) / reference_info
        curves[f] = (info, trace.plot([], [], color=color, linewidth=2.0, label=name)[0])
    cursor = trace.axvline(0.0, color=style.INK, linewidth=0.8)
    trace.set_xlim(0.0, t[-1])
    trace.set_ylim(0.7, 1.03)
    trace.set_xticks(np.arange(EPOCHS + 1) * patrol.epoch)
    trace.set_xlabel("time (s)", fontsize=10)
    trace.set_ylabel("information /\nmyopic optimum", fontsize=10)
    trace.tick_params(labelsize=9)
    trace.legend(loc="lower right", fontsize=10, ncols=3)

    fig.text(
        0.05,
        0.965,
        "Five robots, three targets: who looks where",
        fontsize=15,
        color=style.INK,
        va="center",
    )
    clock = fig.text(0.97, 0.965, "", fontsize=12, color=style.INK, ha="right", va="center")
    fig.text(
        0.05,
        0.93,
        f"95% ellipses drawn {MAGNIFY:g}x size  ·  dashed: negotiating, solid: committed",
        fontsize=10,
        color=style.INK_SECONDARY,
        va="center",
    )

    frames = render.patrol_frames(EPOCHS, patrol.epoch, ROUNDS)

    def draw(i: int) -> None:
        frame = frames[i]
        for panel in panels:
            panel.update(frame)
        for info, line in curves.values():
            shown = t <= frame.time + 1e-9
            line.set_data(t[shown], info[shown])
        cursor.set_xdata([frame.time, frame.time])
        phase = (
            f"negotiating, round {frame.round} of {ROUNDS}"
            if frame.round is not None
            else f"observing, t = {frame.time:4.1f} s"
        )
        clock.set_text(f"epoch {frame.epoch + 1} of {EPOCHS}  ·  {phase}")

    if args.preview:
        out = ROOT / "runs" / "videos" / "v1_preview"
        out.mkdir(parents=True, exist_ok=True)
        for i in PREVIEW:
            draw(i)
            fig.savefig(out / f"frame_{i:04d}.png", dpi=100, bbox_inches=None)
        print(f"wrote {len(PREVIEW)} frames to {out}")
        return
    path = render.write_frames(
        fig, draw, len(frames), ROOT / "runs" / "videos" / "v1_patrol.mp4", FPS
    )
    print(f"wrote {path} ({len(frames)} frames, {len(frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
