"""V3: the herding patrol of F10, targets wandering, exact against own-only feedback, 25 epochs.

The cut of V1 for moving targets. Every target random-walks WANDER m per epoch about its start,
as in F10(a)-(c). Both teams negotiate exactly as in F7 and track the same true targets with
the iterated EKF of the estimator check, each on its own simulated ranges. The crosses are the
true targets, drawn through their positions at each epoch's midpoint. The ellipses are each
team's 95% ellipses about its estimates: while a team negotiates they show the prior of the
epoch's game, and while it observes they shrink to the epoch's posterior. Near each target,
positions and ellipses are drawn LOCAL times their offset from its start, so an estimate's error
and its ellipse are magnified alike. Beside the map, each team's trajectory information over the
myopic reference's at the end of every epoch, and how many of its robots watch the heavy target.

    uv run python experiments/v3_moving_video.py            # runs/videos/v3_moving.mp4
    uv run python experiments/v3_moving_video.py --preview  # a few frames as PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import numpy.typing as npt

from looktogether import render, style
from looktogether.estimator import Tracking, track
from looktogether.feedback import Feedback
from looktogether.patrol import (
    Negotiation,
    Patrol,
    PatrolRun,
    epoch_optimum,
    herding_patrol,
    own_best,
    run_patrol,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261213
EPOCHS = 25
WANDER = 0.5
ROUNDS, WINDOW = 150, 50
NEGOTIATE, OBSERVE = 12, 28
FPS = 20
LOCAL = 2.0
OFFSET = 0.5
SWEEPER = 3
TEAMS = {
    Feedback.EXACT: ("exact", style.BLUE),
    Feedback.OWN_ONLY: ("own-only", style.AQUA),
}
NAMES = ("heavy, w = 3", "northwest, w = 1", "southwest, w = 1")
XLIM, YLIM = (-46.0, 30.0), (-33.0, 35.0)
PREVIEW = (10, 45, 200, 420, 620, 840, 1059)


def magnified(patrol: Patrol, time: float, x: npt.ArrayLike) -> np.ndarray:
    """(M, 2) points near each target, drawn LOCAL times their offset from its nominal path."""
    anchor = patrol.nominal_positions(time)
    return np.asarray(anchor + LOCAL * (np.asarray(x, dtype=float) - anchor))


class EstimateLayer(render.TeamLayer):
    """A team whose ellipses sit on its own estimates, from one trial of `track`."""

    def __init__(
        self,
        scene: render.PatrolMap,
        run: PatrolRun,
        tracking: Tracking,
        color: str,
        name: str,
        row: int,
        offset: float,
    ) -> None:
        super().__init__(scene, run, color, name, row=row, offset=offset)
        self.mean = tracking.mean[:, 0]
        self.information = tracking.information[:, 0]

    def belief(self, frame: render.Frame) -> tuple[np.ndarray, np.ndarray]:
        patrol, k = self.scene.patrol, frame.epoch
        info = patrol.propagate(self.information[k], k)
        mean = self.mean[k] + patrol.velocity * patrol.step(k)
        if frame.round is None:
            f = float(np.clip(frame.time / patrol.epoch - k, 0.0, 1.0))
            info = (1.0 - f) * info + f * self.information[k + 1]
            mean = (1.0 - f) * mean + f * self.mean[k + 1]
        return magnified(patrol, frame.time, mean), np.asarray(np.linalg.inv(info))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true", help="write a few PNG frames only")
    args = parser.parse_args()

    epoch = herding_patrol().epoch
    patrol = herding_patrol(diffusion=WANDER**2 / epoch)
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
    with np.errstate(divide="ignore", invalid="ignore"):  # one trial: no error covariance
        tracks = {
            f: track(
                patrol,
                runs[f],
                1,
                np.random.default_rng([SEED, 1, i]),
                targets=np.random.default_rng([SEED, 2]),
            )
            for i, f in enumerate(TEAMS)
        }
    truth = tracks[Feedback.EXACT].truth[:, 0]
    assert np.array_equal(truth, tracks[Feedback.OWN_ONLY].truth[:, 0])
    state_times = np.array([0.0] + [patrol.state_time(k) for k in range(EPOCHS)])

    def truth_at(time: float) -> np.ndarray:
        return np.stack(
            [
                np.stack([np.interp(time, state_times, truth[:, j, d]) for d in range(2)])
                for j in range(patrol.n_targets)
            ]
        )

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
    scene = render.PatrolMap(
        ax, patrol, NAMES, LOCAL, fontsize=10, tags={SWEEPER: "sweeper"}, prior=False
    )
    layers = [
        EstimateLayer(
            scene, runs[f], tracks[f], color, name, row=row, offset=OFFSET * (1 - 2 * row)
        )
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
        info = runs[f].trajectory_information[1:] / reference.trajectory_information[1:]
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
        a.set_xticks(epochs[::5])
        a.tick_params(labelsize=9)
    trace.set_ylim(0.7, 1.03)
    trace.set_ylabel("trajectory information /\nmyopic optimum", fontsize=10)
    trace.legend(loc="lower right", fontsize=10)
    herd.set_ylim(-0.2, 5.4)
    herd.set_yticks(range(6))
    herd.set_xlabel("time (s)", fontsize=10)
    herd.set_ylabel("robots on the\nheavy target", fontsize=10)

    fig.text(
        0.02,
        0.965,
        "Five robots, three wandering targets: who looks where",
        fontsize=15,
        color=style.INK,
        va="center",
    )
    fig.text(
        0.02,
        0.925,
        f"Blue: exact feedback. Aqua: own-only. Crosses: true targets, wandering {WANDER:g} m "
        f"per epoch. Ellipses: each team's estimates, 95%. Near each target, offsets and "
        f"ellipses are drawn {LOCAL:g}x.",
        fontsize=10,
        color=style.INK_SECONDARY,
        va="center",
    )
    clock = fig.text(0.97, 0.965, "", fontsize=12, color=style.INK, ha="right", va="center")

    frames = render.patrol_frames(
        EPOCHS, patrol.epoch, ROUNDS, negotiate=NEGOTIATE, observe=OBSERVE
    )

    def draw(i: int) -> None:
        frame = frames[i]
        scene.place_targets(magnified(patrol, frame.time, truth_at(frame.time)))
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
            else f"observing, t = {frame.time:5.1f} s"
        )
        clock.set_text(f"epoch {frame.epoch + 1} of {EPOCHS}  ·  {phase}")

    if args.preview:
        out = ROOT / "runs" / "videos" / "v3_preview"
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("frame_*.png"):
            old.unlink()
        for i in PREVIEW:
            draw(i)
            fig.savefig(out / f"frame_{i:04d}.png", dpi=100, bbox_inches=None)
        print(f"wrote {len(PREVIEW)} frames to {out}")
        return
    path = render.write_frames(
        fig, draw, len(frames), ROOT / "runs" / "videos" / "v3_moving.mp4", FPS
    )
    print(f"wrote {path} ({len(frames)} frames, {len(frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
