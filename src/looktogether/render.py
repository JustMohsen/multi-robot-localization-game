"""Scene maps and animations: the drawing behind F1, V1 and V2.

Uncertainty is drawn as each target's 95% ellipse about its prior mean, x' P^-1 x <= chi2_2(0.95).
A map may magnify every ellipse by one fixed factor and must then say so.

Animations are written as MP4 through ffmpeg, or as GIF when ffmpeg is missing. A patrol video
alternates two phases per epoch. While the robots negotiate the clock stands still and the
lines of sight follow the learner's rounds. While they observe the robots drive, the lines of
sight hold the committed assignment, and the ellipses shrink.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from matplotlib import animation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.typing import LineStyleType

from looktogether import style
from looktogether.objective import logdet2
from looktogether.patrol import CHI2_95, Patrol, PatrolRun

FloatArray = npt.NDArray[np.float64]

ROBOT_MARKER: dict[str, Any] = {
    "marker": "^",
    "markersize": 7,
    "color": style.INK,
    "linestyle": "none",
}
TARGET_MARKER: dict[str, Any] = {
    "marker": "X",
    "markersize": 7,
    "color": style.INK,
    "linestyle": "none",
}
PRIOR_EDGE: dict[str, Any] = {
    "edgecolor": style.INK_SECONDARY,
    "linestyle": (0, (3, 2)),
    "linewidth": 0.8,
}


def ellipse_points(
    cov: npt.ArrayLike, center: npt.ArrayLike, magnify: float = 1.0, n: int = 73
) -> FloatArray:
    """(n, 2) closed boundary of the 95% ellipse of covariance `cov` (2, 2) about `center`."""
    values, vectors = np.linalg.eigh(np.asarray(cov, dtype=float))
    angle = np.linspace(0.0, 2.0 * np.pi, n)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    radii = magnify * np.sqrt(CHI2_95 * np.clip(values, 0.0, None))
    return np.asarray(np.asarray(center, dtype=float) + (vectors @ (radii[:, None] * circle)).T)


def arc_points(x0: float, x1: float, height: float, n: int = 41) -> FloatArray:
    """(n, 2) parabolic arc from (x0, 0) to (x1, 0) with apex `height`; negative bows below.

    Draws lines of sight between points on one line, where straight segments would overlap."""
    s = np.linspace(0.0, 1.0, n)
    return np.stack([x0 + (x1 - x0) * s, 4.0 * height * s * (1.0 - s)], axis=-1)


def map_axes(ax: Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    """A map in metres: equal aspect, no axes chrome. Pair it with a scale bar."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_axis_off()


def scale_bar(ax: Axes, x: float, y: float, length: float, fontsize: float = 7) -> None:
    """A horizontal bar of `length` metres starting at (x, y), labelled underneath."""
    ax.plot([x, x + length], [y, y], color=style.INK, linewidth=1.2, solid_capstyle="butt")
    ax.text(
        x + length / 2,
        y,
        f"{length:g} m",
        ha="center",
        va="top",
        fontsize=fontsize,
        color=style.INK_SECONDARY,
    )


def ellipse_patch(
    ax: Axes, cov: npt.ArrayLike, center: npt.ArrayLike, magnify: float = 1.0, **kwargs: Any
) -> Polygon:
    """Add a 95% ellipse to `ax` as a polygon; `set_xy(ellipse_points(...))` moves it."""
    patch = Polygon(ellipse_points(cov, center, magnify), closed=True, **kwargs)
    ax.add_patch(patch)
    return patch


def write_frames(
    fig: Figure, draw: Callable[[int], object], n_frames: int, path: Path, fps: int = 20
) -> Path:
    """Call draw(i) for every frame and write the figure each time.

    Writes an H.264 MP4 if `path` ends in .mp4 and ffmpeg is on the PATH, otherwise a GIF next
    to it. Returns the path written.
    """
    writer: animation.AbstractMovieWriter
    if path.suffix == ".mp4" and animation.writers.is_available("ffmpeg"):
        writer = animation.FFMpegWriter(
            fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"]
        )
    else:
        path = path.with_suffix(".gif")
        writer = animation.PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=fig.dpi):
        for i in range(n_frames):
            draw(i)
            writer.grab_frame()
    return path


# Patrol videos.


def information_at(run: PatrolRun, t: float) -> FloatArray:
    """(M, 2, 2) posterior information at time t, for display: each epoch's observations
    accrue linearly across it."""
    x = float(np.clip(t / run.epoch, 0.0, run.n_epochs))
    k = min(int(x), run.n_epochs - 1)
    frac = x - k
    return np.asarray((1.0 - frac) * run.information[k] + frac * run.information[k + 1])


def team_information_at(run: PatrolRun, t: float) -> float:
    """Total weighted log-det gain since t = 0 at time t, nats, accrued as in `information_at`."""
    gain = logdet2(information_at(run, t)) - logdet2(run.information[0])
    return float((gain * run.weight).sum())


@dataclass(frozen=True)
class Frame:
    """One video frame of a patrol: the epoch, the simulation clock, and the negotiation round
    shown, or None while the robots observe."""

    epoch: int
    time: float
    round: int | None


def patrol_frames(
    n_epochs: int,
    epoch: float,
    rounds: int,
    negotiate: int = 20,
    observe: int = 40,
    lead: int = 20,
    hold: int = 40,
) -> list[Frame]:
    """The frame sequence of a patrol video.

    `lead` frames show the starting assignment. Each epoch then spends `negotiate` frames on
    evenly spaced rounds of its negotiation with the clock stopped, and `observe` frames on the
    epoch's T seconds. `hold` frames rest on the end of the run.
    """
    frames = [Frame(0, 0.0, 0)] * lead
    shown = np.unique(np.linspace(0, rounds, negotiate).round().astype(int))
    for k in range(n_epochs):
        frames += [Frame(k, k * epoch, int(r)) for r in shown]
        frames += [Frame(k, (k + (f + 1) / observe) * epoch, None) for f in range(observe)]
    frames += [Frame(n_epochs - 1, n_epochs * epoch, None)] * hold
    return frames


class PatrolMap:
    """The scene every team shares: paths, targets with their prior ellipses, and the robots.

    `names` labels the targets; `tags` labels robots by index, and the tags follow them. Without
    `prior` the prior ellipses are left out; `place_targets` moves the targets and their names.
    """

    def __init__(
        self,
        ax: Axes,
        patrol: Patrol,
        names: Sequence[str],
        magnify: float = 1.0,
        fontsize: float = 10,
        tags: dict[int, str] | None = None,
        prior: bool = True,
    ) -> None:
        self.ax, self.patrol, self.magnify, self.fontsize = ax, patrol, magnify, fontsize
        self.targets = patrol.target_positions
        for robot in patrol.robots:
            vertices = np.asarray(robot.path.waypoints, dtype=float)
            if robot.path.closed:
                vertices = np.vstack([vertices, vertices[:1]])
            ax.plot(*vertices.T, color=style.AXIS, linewidth=1.0, zorder=1)
        if prior:
            cov = np.linalg.inv(patrol.prior_information)
            for j, center in enumerate(self.targets):
                ellipse_patch(ax, cov[j], center, magnify, fill=False, zorder=2, **PRIOR_EDGE)
        self.marker = ax.plot(*self.targets.T, zorder=6, **TARGET_MARKER)[0]
        self.robots = ax.plot([], [], zorder=7, **ROBOT_MARKER)[0]
        self.names = [
            ax.annotate(
                name,
                (x, y),
                xytext=(10, 6),
                textcoords="offset points",
                fontsize=fontsize,
                color=style.INK,
                zorder=8,
            )
            for (x, y), name in zip(self.targets, names, strict=True)
        ]
        self.tags = {
            i: ax.annotate(
                text,
                (0.0, 0.0),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=fontsize - 1,
                color=style.INK_SECONDARY,
                zorder=8,
            )
            for i, text in (tags or {}).items()
        }

    def place_targets(self, positions: npt.ArrayLike) -> None:
        """Draw the targets, and their names, at `positions` (M, 2)."""
        self.targets = np.asarray(positions, dtype=float)
        self.marker.set_data(self.targets[:, 0], self.targets[:, 1])
        for name, (x, y) in zip(self.names, self.targets, strict=True):
            name.xy = (float(x), float(y))

    def update(self, time: float) -> FloatArray:
        """Move the robots to `time`; returns their (N, 2) positions."""
        position = self.patrol.positions(time)
        self.robots.set_data(position[:, 0], position[:, 1])
        for i, tag in self.tags.items():
            tag.xy = (float(position[i, 0]), float(position[i, 1]))
        return position


class TeamLayer:
    """One team on a PatrolMap: its lines of sight, its posterior ellipses, and how many of its
    robots look at each target.

    Lines of sight are dashed while the team negotiates and solid once it commits. `offset`
    shifts them sideways, in metres, so two teams' lines to one target stay apart. `row` places
    the team's counts under each target's name.
    """

    def __init__(
        self,
        scene: PatrolMap,
        run: PatrolRun,
        color: str,
        name: str,
        row: int = 0,
        offset: float = 0.0,
    ) -> None:
        self.scene, self.run, self.name, self.offset = scene, run, name, offset
        ax, targets = scene.ax, scene.targets
        prior = np.linalg.inv(scene.patrol.prior_information)
        self.ellipses = [
            ellipse_patch(
                ax,
                prior[j],
                center,
                scene.magnify,
                facecolor=color,
                edgecolor=color,
                alpha=0.22,
                linewidth=1.4,
                zorder=3,
            )
            for j, center in enumerate(targets)
        ]
        self.sight = [
            ax.plot([], [], color=color, linewidth=1.6, zorder=4)[0] for _ in scene.patrol.robots
        ]
        self.counts = [
            ax.annotate(
                "",
                (x, y),
                xytext=(10, -6 - 1.25 * scene.fontsize * row),
                textcoords="offset points",
                fontsize=scene.fontsize,
                color=style.INK,
                zorder=8,
            )
            for x, y in targets
        ]

    def belief(self, frame: Frame) -> tuple[FloatArray, FloatArray]:
        """(M, 2) where the team draws each target and (M, 2, 2) its covariance at `frame`."""
        return self.scene.targets, np.asarray(np.linalg.inv(information_at(self.run, frame.time)))

    def update(self, frame: Frame, position: FloatArray) -> None:
        """Draw the team at `frame`, with the robots at `position` (N, 2)."""
        dash: LineStyleType
        if frame.round is None:
            assignment, dash = self.run.assignment[frame.epoch], "-"
        else:
            assignment, dash = self.run.negotiation[frame.epoch][frame.round], (0, (3, 2))
        centers, covariance = self.belief(frame)
        for line, start, target in zip(self.sight, position, assignment, strict=True):
            end = centers[target]
            along = (end - start) / np.linalg.norm(end - start)
            shift = self.offset * np.array([-along[1], along[0]])
            line.set_data(
                [start[0] + shift[0], end[0] + shift[0]], [start[1] + shift[1], end[1] + shift[1]]
            )
            line.set_linestyle(dash)
        for patch, cov, center in zip(self.ellipses, covariance, centers, strict=True):
            patch.set_xy(ellipse_points(cov, center, self.scene.magnify))
        count = np.bincount(assignment, minlength=self.scene.patrol.n_targets)
        for text, n, (x, y) in zip(self.counts, count, self.scene.targets, strict=True):
            text.set_text(f"{self.name}: {n} robot{'s' if n != 1 else ''}")
            text.xy = (float(x), float(y))
