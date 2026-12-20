"""Random patrol layouts: smooth paths and whole scenarios."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from looktogether.patrol import Motion, Path, Patrol, PatrolRobot
from looktogether.scene import RangeSensor, Target

FloatArray = npt.NDArray[np.float64]


def _rotate(points: FloatArray, angle: float) -> FloatArray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points @ np.array([[c, s], [-s, c]]))


def wobbly_loop(rng: np.random.Generator, center: FloatArray, radius: float) -> FloatArray:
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


def figure_eight(rng: np.random.Generator, center: FloatArray, radius: float) -> FloatArray:
    """Control points of a jittered figure-eight."""
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    points = np.stack([radius * np.sin(t), 0.55 * radius * np.sin(2 * t)], axis=1)
    points += rng.uniform(-0.12, 0.12, points.shape) * radius
    return np.asarray(center + _rotate(points, rng.uniform(0, np.pi)))


def serpentine(
    rng: np.random.Generator, start: FloatArray, end: FloatArray, wiggle: float, k: int = 6
) -> FloatArray:
    """Control points of a line from `start` to `end` that swings `wiggle` m to either side."""
    s = np.linspace(0, 1, k)
    line = start + s[:, None] * (end - start)
    normal = np.array([-(end - start)[1], (end - start)[0]]) / np.linalg.norm(end - start)
    amplitude = wiggle * np.sin(np.pi * s * rng.uniform(1.5, 3.0) + rng.uniform(0, np.pi))
    amplitude[0] = amplitude[-1] = 0.0
    return np.asarray(line + amplitude[:, None] * normal)


def random_path(rng: np.random.Generator, center: FloatArray) -> Path:
    """A wobbly loop, a figure-eight or a serpentine about `center`, equally likely, driven at
    1 to 2 m/s from a random point of it."""
    speed = float(rng.uniform(1.0, 2.0))
    kind = rng.integers(3)
    if kind == 0:
        path = Path.spline(wobbly_loop(rng, center, rng.uniform(6, 14)), speed=speed)
    elif kind == 1:
        path = Path.spline(figure_eight(rng, center, rng.uniform(8, 16)), speed=speed)
    else:
        angle = rng.uniform(0, np.pi)
        half = rng.uniform(10, 20) * np.array([np.cos(angle), np.sin(angle)])
        points = serpentine(rng, center - half, center + half, rng.uniform(2, 5))
        path = Path.spline(points, closed=False, speed=speed)
    return path.model_copy(update={"offset": float(rng.uniform(0, path.length))})


def random_patrol(
    rng: np.random.Generator,
    n_robots: int,
    n_targets: int,
    *,
    arena: float = 50.0,
    clearance: float = 5.0,
    diffusion: float = 0.0,
    max_range: float | None = None,
) -> Patrol:
    """A random patrol on an `arena` m square, with the epoch and slew rate of the showcase.

    Targets are uniform, with weights in [0.5, 2] and elliptical priors of 0.3 to 1 m as in
    `scene.random_scene`. Each robot gets its own noise, 0.15 to 0.6 m at 10 m, and a random
    path, redrawn until it stays `clearance` m from every target. Nothing else is filtered.
    `diffusion` and `max_range` draw nothing, so the same generator state gives the same layout
    with still or wandering targets and any sensing range.
    """
    xy = rng.uniform(0.0, arena, size=(n_targets, 2))
    targets = []
    for x, y in xy:
        std = rng.uniform(0.3, 1.0, size=2)
        c, s = np.cos(phi := rng.uniform(0.0, np.pi)), np.sin(phi)
        xx, yy = (c * std[0]) ** 2 + (s * std[1]) ** 2, (s * std[0]) ** 2 + (c * std[1]) ** 2
        cross = c * s * (std[0] ** 2 - std[1] ** 2)
        targets.append(
            Target(
                position=(float(x), float(y)),
                prior_cov=((float(xx), float(cross)), (float(cross), float(yy))),
                weight=float(rng.uniform(0.5, 2.0)),
            )
        )
    robots: list[PatrolRobot] = []
    while len(robots) < n_robots:
        path = random_path(rng, rng.uniform(0.0, arena, size=2))
        gap = np.linalg.norm(np.asarray(path.waypoints)[:, None] - xy, axis=-1).min()
        if gap >= clearance:
            sigma = float(np.exp(rng.uniform(np.log(0.15), np.log(0.6))))
            sensor = RangeSensor(sigma_ref=sigma, range_ref=10.0, max_range=max_range)
            robots.append(PatrolRobot(path=path, sensor=sensor, slew_rate=1.0))
    motion = (Motion(diffusion=diffusion),) * n_targets if diffusion > 0 else None
    return Patrol(robots=tuple(robots), targets=tuple(targets), epoch=6.0, motion=motion)
