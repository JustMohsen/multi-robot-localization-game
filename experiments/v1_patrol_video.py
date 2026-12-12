"""V1: the herding patrol of F7, exact feedback against own-only feedback, for EPOCHS epochs.

Both teams drive the same paths from the same naive assignment, every robot on its own best
target, and negotiate each epoch exactly as in F7. One map carries both: lines of sight and
posterior ellipses take the team's color, and the lines are offset so the two teams' lines to
one target stay apart. Ellipses are 95% and drawn MAGNIFY times their size. Beside the map,
each team's information over the myopic reference's at the end of every epoch, and how many of
its robots watch the heavy target.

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
OFFSET = 0.5
SWEEPER = 3
TEAMS = {
    Feedback.EXACT: ("exact", style.BLUE),
    Feedback.OWN_ONLY: ("own-only", style.AQUA),
}
NAMES = ("heavy, w = 3", "northwest, w = 1", "southwest, w = 1")
XLIM, YLIM = (-44.0, 30.0), (-31.0, 33.0)
PREVIEW = (10, 40, 100, 200, 250, 300, 420, 520)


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
        2,
        2,
        width_ratios=(1.25, 1),
        left=0.01,
        right=0.97,
        top=0.86,
        bottom=0.08,
        wspace=0.08,
        hspace=0.35,
    )
    ax = fig.add_subplot(grid[:, 0])
    render.map_axes(ax, XLIM, YLIM)
    scene = render.PatrolMap(ax, patrol, NAMES, MAGNIFY, fontsize=10, tags={SWEEPER: "sweeper"})
    layers = [
        render.TeamLayer(scene, runs[f], color, name, row=row, offset=OFFSET * (1 - 2 * row))
        for row, (f, (name, color)) in enumerate(TEAMS.items())
    ]
    render.scale_bar(ax, XLIM[1] - 14, YLIM[0] + 2, 10.0, fontsize=10)

    trace = fig.add_subplot(grid[0, 1])
    style.reference_line(trace, y=1.0, linewidth=1.2, label="myopic optimum")
    herd = fig.add_subplot(grid[1, 1])
    epochs = np.arange(EPOCHS + 1) * patrol.epoch
    herd.stairs(
        (reference.assignment == 0).sum(axis=1),
        epochs,
        color=style.INK_SECONDARY,
        linestyle=(0, (4, 3)),
        linewidth=1.2,
        baseline=None,
    )
    curves = []
    for f, (name, color) in TEAMS.items():
        info = runs[f].team_information[1:] / reference.team_information[1:]
        on_heavy = (runs[f].assignment == 0).sum(axis=1)
        curves.append(
            (
                info,
                trace.plot(
                    [], [], color=color, linewidth=2.0, marker="o", label=f"{name} feedback"
                )[0],
                on_heavy,
                herd.plot([], [], color=color, linewidth=2.0, drawstyle="steps-post")[0],
            )
        )
    cursors = [a.axvline(0.0, color=style.INK, linewidth=0.8) for a in (trace, herd)]
    for a in (trace, herd):
        a.set_xlim(0.0, EPOCHS * patrol.epoch)
        a.set_xticks(epochs)
        a.tick_params(labelsize=9)
    trace.set_ylim(0.7, 1.03)
    trace.set_ylabel("information /\nmyopic optimum", fontsize=10)
    trace.legend(loc="lower right", fontsize=10)
    herd.set_ylim(-0.2, 5.4)
    herd.set_yticks(range(6))
    herd.set_xlabel("time (s)", fontsize=10)
    herd.set_ylabel("robots on the\nheavy target", fontsize=10)

    fig.text(
        0.02,
        0.965,
        "Five robots, three targets: who looks where",
        fontsize=15,
        color=style.INK,
        va="center",
    )
    fig.text(
        0.02,
        0.925,
        f"Blue: exact feedback. Aqua: own-only feedback. Dashed lines: negotiating; solid: "
        f"committed. 95% ellipses drawn {MAGNIFY:g}x size.",
        fontsize=10,
        color=style.INK_SECONDARY,
        va="center",
    )
    clock = fig.text(0.97, 0.965, "", fontsize=12, color=style.INK, ha="right", va="center")

    frames = render.patrol_frames(EPOCHS, patrol.epoch, ROUNDS)

    def draw(i: int) -> None:
        frame = frames[i]
        position = scene.update(frame.time)
        for layer in layers:
            layer.update(frame, position)
        done = int(np.floor(frame.time / patrol.epoch + 1e-9))
        observing = frame.epoch + (frame.round is None)
        for info, line, on_heavy, steps in curves:
            line.set_data(epochs[1 : done + 1], info[:done])
            steps.set_data(
                np.append(epochs[:observing], frame.time),
                np.append(on_heavy[:observing], on_heavy[max(observing - 1, 0)]),
            )
            steps.set_visible(observing > 0)
        for cursor in cursors:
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
        for old in out.glob("frame_*.png"):
            old.unlink()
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
