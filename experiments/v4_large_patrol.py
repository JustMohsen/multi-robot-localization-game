"""V4: a dozen robots and a dozen targets on a 200 m by 145 m map, exact against count-only
feedback, 40 epochs.

Twelve robots drive smooth closed loops, figure-eights and serpentines: cubic splines through
jittered control points, at 1.2 to 2 m/s, each with its own range noise. Six targets stand
still. Six drive spline routes of their own at 0.5 to 0.9 m/s, known to the robots, and
random-walk WANDER m per epoch about them. The layout is drawn so that every robot stays 5 m
from every target and everything stays on the map; LAYOUT picks one of the first five such
draws for its even spread, and the feedback gap is alike on all five.

Each epoch is a game of 12^12 assignments, so the teams negotiate with rewards computed as they
are needed, by log-linear learning with the paper's temperature and exploration rate and ROUNDS
rounds. Both teams track the same true targets with the iterated EKF of the estimator check,
each on its own simulated ranges. The markers are the true targets; each ellipse is a team's
95% ellipse about its estimate, and the error and the ellipse are both drawn LOCAL times their
size. Below the maps, each team's trajectory information over the myopic reference, the best
assignment local search finds each epoch, and each epoch's committed share of that best.

    uv run python experiments/v4_large_patrol.py            # runs/videos/v4_large.mp4
    uv run python experiments/v4_large_patrol.py --preview  # a few frames as PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path as FilePath
from typing import Any

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from looktogether import render, style
from looktogether.estimator import Tracking, track
from looktogether.feedback import Feedback
from looktogether.patrol import (
    Motion,
    Negotiation,
    Path,
    Patrol,
    PatrolRobot,
    PatrolRun,
    epoch_optimum,
    own_best,
    run_patrol,
)
from looktogether.scene import RangeSensor, Target

ROOT = FilePath(__file__).resolve().parents[1]
SEED = 20261214
LAYOUT = 3
WIDTH, HEIGHT = 200.0, 145.0
EPOCH, EPOCHS = 6.0, 40
WANDER = 0.3
CLEARANCE = 5.0
ROUNDS, WINDOW = 1000, 300
NEGOTIATE, OBSERVE = 12, 28
FPS = 20
LOCAL = 3.0
TEAMS = {
    Feedback.EXACT: ("exact feedback", style.BLUE),
    Feedback.COUNT_ONLY: ("count-only feedback", style.ORANGE),
}
PREVIEW = (10, 200, 500, 800, 1100, 1400, 1659)
FloatArray = npt.NDArray[np.float64]


# The scene. The draws below run in a fixed order, so LAYOUT always gives the same map.


def _rotate(points: FloatArray, angle: float) -> FloatArray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points @ np.array([[c, s], [-s, c]]))


def _blob(rng: np.random.Generator, center: FloatArray, radius: float) -> FloatArray:
    """Control points of a wobbly loop: 5-8 points at jittered angles and radii, squashed and
    turned, in either direction."""
    k = int(rng.integers(5, 9))
    base = np.linspace(0, 2 * np.pi, k, endpoint=False)
    angle = base + rng.uniform(-0.25, 0.25, k) * 2 * np.pi / k
    r = radius * rng.uniform(0.6, 1.3, k)
    points = np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)
    points[:, 1] *= rng.uniform(0.55, 1.0)
    points = _rotate(points, rng.uniform(0, np.pi))
    if rng.random() < 0.5:
        points = points[::-1]
    return np.asarray(center + points)


def _figure_eight(rng: np.random.Generator, center: FloatArray, radius: float) -> FloatArray:
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    points = np.stack([radius * np.sin(t), 0.55 * radius * np.sin(2 * t)], axis=1)
    points += rng.uniform(-0.12, 0.12, points.shape) * radius
    return np.asarray(center + _rotate(points, rng.uniform(0, np.pi)))


def _serpentine(
    rng: np.random.Generator, start: FloatArray, end: FloatArray, wiggle: float, k: int = 6
) -> FloatArray:
    s = np.linspace(0, 1, k)
    line = start + s[:, None] * (end - start)
    normal = np.array([-(end - start)[1], (end - start)[0]]) / np.linalg.norm(end - start)
    amplitude = wiggle * np.sin(np.pi * s * rng.uniform(1.5, 3.0) + rng.uniform(0, np.pi))
    amplitude[0] = amplitude[-1] = 0.0
    return np.asarray(line + amplitude[:, None] * normal)


def _inside(points: FloatArray, margin: float) -> bool:
    return bool(
        points.min() >= margin
        and (points[..., 0] <= WIDTH - margin).all()
        and (points[..., 1] <= HEIGHT - margin).all()
    )


def _robots(rng: np.random.Generator) -> list[PatrolRobot]:
    """One robot per cell of a 4 x 3 grid: eight loops, two figure-eights, two serpentines."""
    kinds = ["loop"] * 8 + ["eight"] * 2 + ["serpentine"] * 2
    rng.shuffle(kinds)
    robots = []
    cells = [(x, y) for y in range(3) for x in range(4)]
    for (cx, cy), kind in zip(cells, kinds, strict=True):
        for _ in range(200):
            center = np.array([(cx + 0.5) * WIDTH / 4, (cy + 0.5) * HEIGHT / 3])
            center = center + rng.uniform(-8, 8, 2)
            speed = float(rng.uniform(1.2, 2.0))
            if kind == "loop":
                path = Path.spline(_blob(rng, center, rng.uniform(14, 22)), speed=speed)
            elif kind == "eight":
                path = Path.spline(_figure_eight(rng, center, rng.uniform(18, 24)), speed=speed)
            else:
                angle = rng.uniform(0, np.pi)
                half = rng.uniform(28, 38) * np.array([np.cos(angle), np.sin(angle)])
                points = _serpentine(rng, center - half, center + half, rng.uniform(6, 10))
                path = Path.spline(points, closed=False, speed=speed)
            if _inside(np.asarray(path.waypoints), 4.0):
                break
        else:
            raise RuntimeError("no robot path fits its cell")
        path = path.model_copy(update={"offset": float(rng.uniform(0, path.length))})
        sigma = float(np.exp(rng.uniform(np.log(0.2), np.log(0.45))))
        sensor = RangeSensor(sigma_ref=sigma, range_ref=10.0)
        robots.append(PatrolRobot(path=path, sensor=sensor, slew_rate=1.0))
    return robots


def sprawl(layout: int = LAYOUT) -> Patrol:
    """The V4 scene: twelve robots, six still targets and six on routes, weights 3, 2, 2, 1,
    1, 1 for each kind, every prior a 1 m isotropic Gaussian."""
    rng = np.random.default_rng(layout)
    robots = _robots(rng)
    weights = np.array([3, 2, 2, 1, 1, 1], dtype=float)
    prior = ((1.0, 0.0), (0.0, 1.0))
    times = np.arange(0, EPOCHS * EPOCH, 0.25)
    robot_xy = np.stack([r.path.position(times) for r in robots], axis=1)
    path_points = np.vstack([np.asarray(r.path.waypoints) for r in robots])
    targets, motions = [], []
    still: list[FloatArray] = []
    for w in rng.permutation(weights):
        for _ in range(500):
            xy = rng.uniform([10, 10], [WIDTH - 10, HEIGHT - 10])
            if np.linalg.norm(path_points - xy, axis=1).min() > 8 and all(
                np.linalg.norm(xy - q) > 20 for q in still
            ):
                break
        else:
            raise RuntimeError("no room for a still target")
        still.append(xy)
        targets.append(Target(position=(float(xy[0]), float(xy[1])), prior_cov=prior, weight=w))
        motions.append(Motion())
    tracks: list[FloatArray] = []
    for w in rng.permutation(weights):
        for _ in range(400):
            center = rng.uniform([35, 35], [WIDTH - 35, HEIGHT - 35])
            speed = float(rng.uniform(0.5, 0.9))
            if rng.random() < 0.6:
                route = Path.spline(_blob(rng, center, rng.uniform(20, 30)), speed=speed)
            else:
                angle = rng.uniform(0, np.pi)
                half = rng.uniform(35, 50) * np.array([np.cos(angle), np.sin(angle)])
                points = _serpentine(rng, center - half, center + half, rng.uniform(8, 14))
                route = Path.spline(points, closed=False, speed=speed)
            route = route.model_copy(update={"offset": float(rng.uniform(0, route.length))})
            xy = route.position(times)
            if (
                _inside(xy, 5.0)
                and np.linalg.norm(robot_xy - xy[:, None], axis=-1).min() >= CLEARANCE
                and all(np.linalg.norm(xy - q, axis=-1).min() >= 8 for q in still)
                and all(np.linalg.norm(xy - q, axis=-1).min() >= 6 for q in tracks)
            ):
                break
        else:
            raise RuntimeError("no route keeps clear of the robots")
        tracks.append(xy)
        start = route.position(0.0)
        targets.append(
            Target(position=(float(start[0]), float(start[1])), prior_cov=prior, weight=w)
        )
        motions.append(Motion(route=route, diffusion=WANDER**2 / EPOCH))
    return Patrol(robots=tuple(robots), targets=tuple(targets), epoch=EPOCH, motion=tuple(motions))


# Drawing.


def _closed(vertices: npt.ArrayLike, closed: bool) -> FloatArray:
    v = np.asarray(vertices, dtype=float)
    return np.vstack([v, v[:1]]) if closed else v


class TeamMap:
    """One team on its own copy of the map: paths, routes, true targets, the robots, the
    team's lines of sight and its estimate ellipses."""

    def __init__(
        self,
        ax: Axes,
        patrol: Patrol,
        run: PatrolRun,
        tracking: Tracking,
        reference: PatrolRun,
        color: str,
        name: str,
    ) -> None:
        self.ax, self.patrol, self.run = ax, patrol, run
        self.mean = tracking.mean[:, 0]
        self.information = tracking.information[:, 0]
        render.map_axes(ax, (0.0, WIDTH), (0.0, HEIGHT))
        for robot in patrol.robots:
            path = _closed(robot.path.waypoints, robot.path.closed)
            ax.plot(*path.T, color=style.AXIS, linewidth=1.0, zorder=1)
        self.moving = np.zeros(patrol.n_targets, dtype=bool)
        for j, motion in enumerate(patrol.motion or ()):
            if motion.route is not None:
                self.moving[j] = True
                route = _closed(motion.route.waypoints, motion.route.closed)
                ax.plot(*route.T, color=style.INK_SECONDARY, linewidth=0.9, linestyle=(0, (1, 2.5)))
        size = 30.0 + 45.0 * (patrol.weight - 1.0)
        common: dict[str, Any] = {"color": style.INK, "zorder": 7, "linewidths": 0}
        start = patrol.target_positions
        self.still = ax.scatter(
            *start[~self.moving].T, marker="X", s=size[~self.moving] * 1.3, **common
        )
        self.drivers = ax.scatter(*start[self.moving].T, marker="o", s=size[self.moving], **common)
        self.robots = ax.plot([], [], zorder=8, **render.ROBOT_MARKER)[0]
        self.sight = LineCollection([], colors=color, linewidths=1.7, zorder=5)
        ax.add_collection(self.sight)
        self.ellipses = [
            render.ellipse_patch(
                ax,
                np.eye(2),
                (0.0, 0.0),
                facecolor=color,
                edgecolor=color,
                alpha=0.22,
                linewidth=1.3,
                zorder=3,
            )
            for _ in range(patrol.n_targets)
        ]
        render.scale_bar(ax, WIDTH - 26.0, 4.0, 20.0, fontsize=10)
        ax.text(0.0, 1.015, name, transform=ax.transAxes, color=color, fontsize=15, va="bottom")
        self.share = run.trajectory_information[1:] / reference.trajectory_information[1:]
        self.readout = ax.text(
            1.0,
            1.015,
            "",
            transform=ax.transAxes,
            color=style.INK_SECONDARY,
            fontsize=12,
            ha="right",
            va="bottom",
        )

    def belief(self, frame: render.Frame) -> tuple[FloatArray, FloatArray]:
        """(M, 2) the team's estimated offset of each target from its nominal path, and (M, 2, 2)
        its covariance, at `frame`: the epoch game's prior while negotiating, then moving to the
        epoch's posterior while observing."""
        patrol, k = self.patrol, frame.epoch
        info = patrol.propagate(self.information[k], k)
        mean = self.mean[k] + patrol.displacement(k)
        if frame.round is None:
            f = float(np.clip(frame.time / patrol.epoch - k, 0.0, 1.0))
            info = (1.0 - f) * info + f * self.information[k + 1]
            mean = (1.0 - f) * mean + f * self.mean[k + 1]
        offset = mean - patrol.nominal_positions(patrol.state_time(k))
        return np.asarray(offset), np.asarray(np.linalg.inv(info))

    def update(self, frame: render.Frame, truth: FloatArray, deviation: FloatArray) -> None:
        """Draw the team at `frame`, the true targets at `truth` (M, 2), `deviation` (M, 2)
        off their nominal paths."""
        patrol, t = self.patrol, frame.time
        robots = patrol.positions(t)
        self.robots.set_data(robots[:, 0], robots[:, 1])
        self.still.set_offsets(truth[~self.moving])
        self.drivers.set_offsets(truth[self.moving])
        offset, covariance = self.belief(frame)
        centers = truth + LOCAL * (offset - deviation)
        for patch, cov, center in zip(self.ellipses, covariance, centers, strict=True):
            patch.set_xy(render.ellipse_points(cov, center, LOCAL))
        if frame.round is None:
            assignment, dash = self.run.assignment[frame.epoch], "solid"
        else:
            assignment, dash = self.run.negotiation[frame.epoch][frame.round], "dashed"
        self.sight.set_segments(
            [np.stack([robots[i], centers[a]]) for i, a in enumerate(assignment)]
        )
        self.sight.set_linestyle(dash)
        done = int(np.floor(t / patrol.epoch + 1e-9))
        if done > 0:
            self.readout.set_text(
                f"trajectory information: {self.share[done - 1]:.0%} of the reference"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true", help="write a few PNG frames only")
    args = parser.parse_args()

    patrol = sprawl()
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
    assert np.array_equal(truth, tracks[Feedback.COUNT_ONLY].truth[:, 0])
    state_times = np.array([0.0] + [patrol.state_time(k) for k in range(EPOCHS)])
    deviation = truth - np.stack([patrol.nominal_positions(t) for t in state_times])
    for f, (name, _) in TEAMS.items():
        share = runs[f].gain / runs[f].optimum
        final = runs[f].trajectory_information[-1] / reference.trajectory_information[-1]
        print(f"{name}: final {final:.3f}, per epoch mean {share.mean():.3f} min {share.min():.3f}")

    def deviation_at(time: float) -> FloatArray:
        return np.stack(
            [
                np.stack([np.interp(time, state_times, deviation[:, j, d]) for d in range(2)])
                for j in range(patrol.n_targets)
            ]
        )

    style.apply()
    fig = style.plt.figure(figsize=(19.2, 10.8), dpi=100)
    maps = [
        TeamMap(
            fig.add_axes((0.008 + 0.497 * col, 0.245, 0.487, 0.62)),
            patrol,
            runs[f],
            tracks[f],
            reference,
            color,
            name,
        )
        for col, (f, (name, color)) in enumerate(TEAMS.items())
    ]

    trace = fig.add_axes((0.05, 0.065, 0.41, 0.15))
    share = fig.add_axes((0.56, 0.065, 0.41, 0.15))
    ends = np.arange(1, EPOCHS + 1) * EPOCH
    edges = np.arange(EPOCHS + 1) * EPOCH
    curves = []
    for f, (_, color) in TEAMS.items():
        info = runs[f].trajectory_information[1:] / reference.trajectory_information[1:]
        per_epoch = runs[f].gain / runs[f].optimum
        curves.append(
            (
                info,
                trace.plot([], [], color=color, linewidth=2.0, marker="o", markersize=4)[0],
                per_epoch,
                share.plot([], [], color=color, linewidth=2.0, drawstyle="steps-post")[0],
            )
        )
    for ax in (trace, share):
        style.reference_line(ax, y=1.0, linewidth=1.2)
        ax.set_xlim(0.0, EPOCHS * EPOCH)
        ax.set_xticks(edges[::5])
        ax.tick_params(labelsize=10)
        ax.set_xlabel("time (s)", fontsize=11)
    trace.set_ylim(0.6, 1.04)
    trace.set_ylabel("trajectory information /\nmyopic reference", fontsize=11)
    share.set_ylim(0.3, 1.04)
    share.set_ylabel("each epoch's share of\nthe best assignment found", fontsize=11)
    legend = [
        Line2D([], [], color=color, linewidth=2.0, label=name) for name, color in TEAMS.values()
    ]
    trace.legend(handles=legend, loc="lower right", fontsize=10)
    cursors = [a.axvline(0.0, color=style.INK, linewidth=0.8) for a in (trace, share)]

    fig.text(
        0.008,
        0.96,
        "A dozen robots, a dozen targets: who looks where",
        fontsize=20,
        color=style.INK,
        va="center",
    )
    fig.text(
        0.008,
        0.925,
        "Crosses: still targets. Dots: targets on known routes (dotted), wandering "
        f"{WANDER:g} m per epoch. Size: weight 1 to 3. Ellipses: each team's 95% estimates, "
        f"errors and ellipses drawn {LOCAL:g}x. Dashed lines: still negotiating.",
        fontsize=12,
        color=style.INK_SECONDARY,
        va="center",
    )
    clock = fig.text(0.992, 0.96, "", fontsize=14, color=style.INK, ha="right", va="center")

    frames = render.patrol_frames(EPOCHS, EPOCH, ROUNDS, negotiate=NEGOTIATE, observe=OBSERVE)

    def draw(i: int) -> None:
        frame = frames[i]
        off = deviation_at(frame.time)
        truth_now = patrol.nominal_positions(frame.time) + off
        for team in maps:
            team.update(frame, truth_now, off)
        done = int(np.floor(frame.time / EPOCH + 1e-9))
        observing = frame.epoch + (frame.round is None)
        for info, line, per_epoch, steps in curves:
            line.set_data(ends[:done], info[:done])
            steps.set_data(
                np.append(edges[:observing], frame.time),
                np.append(per_epoch[:observing], per_epoch[max(observing - 1, 0)]),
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
        out = ROOT / "runs" / "videos" / "v4_preview"
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("frame_*.png"):
            old.unlink()
        for i in PREVIEW:
            draw(i)
            fig.savefig(out / f"frame_{i:04d}.png", dpi=100, bbox_inches=None)
        print(f"wrote {len(PREVIEW)} frames to {out}")
        return
    path = render.write_frames(
        fig, draw, len(frames), ROOT / "runs" / "videos" / "v4_large.mp4", FPS
    )
    print(f"wrote {path} ({len(frames)} frames, {len(frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
