"""Scenes, and the sensing game each one induces.

A `Scene` places robots and targets in the plane. Its `SensingGame` is the array form the other
modules work with: for each robot-target pair, the information strength s_ij = 1 / sigma_ij^2 and
the unit line of sight u_ij; for each target, its prior information matrix and weight.

Units are metres and radians throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, field_validator

FloatArray = npt.NDArray[np.float64]

Vec2 = tuple[float, float]
Mat2 = tuple[tuple[float, float], tuple[float, float]]


class RangeSensor(BaseModel):
    """Range sensor whose noise grows with distance: sigma(d) = sigma_ref * (d / range_ref)**exponent."""

    model_config = ConfigDict(frozen=True)

    sigma_ref: float = Field(gt=0, description="Noise standard deviation at range_ref, m.")
    range_ref: float = Field(default=1.0, gt=0, description="Reference range, m.")
    exponent: float = Field(default=1.0, ge=0, description="1 makes the variance grow as d^2.")
    max_range: float | None = Field(default=None, gt=0, description="No view beyond it, m.")

    def sees(self, distance: float) -> bool:
        return self.max_range is None or distance <= self.max_range

    def strength(self, distance: float) -> float:
        """Information strength 1 / sigma^2 at the given range, 1/m^2; zero out of range."""
        if not self.sees(distance):
            return 0.0
        sigma = self.sigma_ref * (distance / self.range_ref) ** self.exponent
        return float(1.0 / sigma**2)


class Robot(BaseModel):
    model_config = ConfigDict(frozen=True)

    position: Vec2 = Field(description="Position, m.")
    sensor: RangeSensor


class Target(BaseModel):
    model_config = ConfigDict(frozen=True)

    position: Vec2 = Field(description="Prior mean of the target position, m.")
    prior_cov: Mat2 = Field(description="Prior covariance of the target position, m^2.")
    weight: float = Field(default=1.0, gt=0, description="Importance w_j in the team objective.")

    @field_validator("prior_cov")
    @classmethod
    def _positive_definite(cls, value: Mat2) -> Mat2:
        P = np.asarray(value, dtype=float)
        if not np.allclose(P, P.T) or np.linalg.eigvalsh(P).min() <= 0:
            raise ValueError("prior_cov must be symmetric positive definite")
        return value


class Scene(BaseModel):
    model_config = ConfigDict(frozen=True)

    robots: tuple[Robot, ...] = Field(min_length=1)
    targets: tuple[Target, ...] = Field(min_length=1)

    def game(self) -> SensingGame:
        """Linearize every range measurement at the prior mean of its target."""
        n_robots, n_targets = len(self.robots), len(self.targets)
        strength = np.empty((n_robots, n_targets))
        direction = np.empty((n_robots, n_targets, 2))
        for i, robot in enumerate(self.robots):
            for j, target in enumerate(self.targets):
                offset = np.subtract(target.position, robot.position)
                distance = float(np.hypot(offset[0], offset[1]))
                if distance == 0.0:
                    raise ValueError(f"robot {i} sits on the prior mean of target {j}")
                strength[i, j] = robot.sensor.strength(distance)
                direction[i, j] = offset / distance
        prior_cov = np.array([t.prior_cov for t in self.targets], dtype=float)
        weight = np.array([t.weight for t in self.targets], dtype=float)
        return SensingGame(strength, direction, np.linalg.inv(prior_cov), weight)


@dataclass(frozen=True, eq=False)
class SensingGame:
    """Array form of the sensing decision, with N robots and M targets.

    Attributes:
        strength: (N, M) information strength s_ij = 1 / sigma_ij^2, 1/m^2; zero for a target the
            robot can't see, whose view is an observation worth nothing.
        direction: (N, M, 2) unit line of sight u_ij.
        prior_info: (M, 2, 2) prior information matrix Lambda_0j, 1/m^2.
        weight: (M,) target weights w_j.
    """

    strength: FloatArray
    direction: FloatArray
    prior_info: FloatArray
    weight: FloatArray

    def __post_init__(self) -> None:
        n_robots, n_targets = self.strength.shape
        if self.direction.shape != (n_robots, n_targets, 2):
            raise ValueError("direction must have shape (N, M, 2)")
        if self.prior_info.shape != (n_targets, 2, 2) or self.weight.shape != (n_targets,):
            raise ValueError("prior_info must be (M, 2, 2) and weight (M,)")
        if np.any(self.strength < 0) or np.any(self.weight <= 0):
            raise ValueError("strengths must be nonnegative and weights positive")
        if not np.allclose(np.linalg.norm(self.direction, axis=-1), 1.0):
            raise ValueError("directions must be unit vectors")
        if np.linalg.eigvalsh(self.prior_info).min() <= 0:
            raise ValueError("prior information matrices must be positive definite")

    @property
    def n_robots(self) -> int:
        return int(self.strength.shape[0])

    @property
    def n_targets(self) -> int:
        return int(self.strength.shape[1])

    @cached_property
    def sees(self) -> npt.NDArray[np.bool_]:
        """(N, M) whether robot i can see target j."""
        return np.asarray(self.strength > 0)

    @cached_property
    def information(self) -> FloatArray:
        """(N, M, 2, 2) information I_ij = s_ij u_ij u_ij^T that robot i adds at target j."""
        u = self.direction
        return self.strength[..., None, None] * u[..., :, None] * u[..., None, :]

    @cached_property
    def prior_cov(self) -> FloatArray:
        """(M, 2, 2) prior covariance P_0j, m^2."""
        return np.linalg.inv(self.prior_info)

    @cached_property
    def alpha(self) -> FloatArray:
        """(N, M) alpha_ij = s_ij u_ij^T P_0j u_ij; robot i alone at target j adds ln(1 + alpha_ij)."""
        u = self.direction
        return np.asarray(self.strength * np.einsum("ijk,jkl,ijl->ij", u, self.prior_cov, u))

    @classmethod
    def from_angles(
        cls,
        strength: npt.ArrayLike,
        angle: npt.ArrayLike,
        prior_info: npt.ArrayLike | None = None,
        weight: npt.ArrayLike | None = None,
    ) -> SensingGame:
        """Build a game from strengths and line-of-sight angles, both (N, M).

        The prior defaults to the identity information matrix and the weights to one.
        """
        s = np.asarray(strength, dtype=float)
        theta = np.asarray(angle, dtype=float)
        n_targets = s.shape[1]
        direction = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        info = (
            np.tile(np.eye(2), (n_targets, 1, 1))
            if prior_info is None
            else np.asarray(prior_info, dtype=float)
        )
        w = np.ones(n_targets) if weight is None else np.asarray(weight, dtype=float)
        return cls(s, direction, info, w)


# Canonical scenes from the paper.


def two_robot_example(
    angle_at_target1: float, strength: float = 9.0, weight_ratio: float = 2.0
) -> SensingGame:
    """Two identical robots, two targets with identity priors and weights (weight_ratio, 1).

    Robot 0 views both targets at angle 0. Robot 1 views target 2 at angle 0 and target 1 at
    `angle_at_target1`, so that angle is the angle between the two views at target 1.
    """
    return SensingGame.from_angles(
        strength=np.full((2, 2), strength),
        angle=[[0.0, 0.0], [angle_at_target1, 0.0]],
        weight=[weight_ratio, 1.0],
    )


def swapped_scene(
    strong: float = 19.0, weak: float = 4.0, misalignment: float = 0.0
) -> SensingGame:
    """Two robots, two equally weighted targets, identity priors.

    Robot A adds `strong` at target 1 and `weak` at target 2; robot B the reverse. B's lines of
    sight are rotated by `misalignment` relative to A's at both targets.
    """
    return SensingGame.from_angles(
        strength=[[strong, weak], [weak, strong]],
        angle=[[0.0, 0.0], [misalignment, misalignment]],
    )


def line_scene(
    near: float = 10.0, prior_std: float = 0.5, strong: float = 19.0, weak: float = 4.0
) -> Scene:
    """Physical realization of `swapped_scene(strong, weak)`: T1, A, B, T2 on one line.

    Noise variance grows with squared range, so the strength ratio strong / weak is the squared
    ratio of far to near ranges. The sensor is calibrated so a robot at `near` metres from a
    target adds `strong` times the prior information. With the defaults the prior standard
    deviation (0.5 m) is small next to every range (10 m or more), so the linearization holds.
    """
    far = near * np.sqrt(strong / weak)
    sensor = RangeSensor(sigma_ref=prior_std / np.sqrt(strong), range_ref=near)
    prior = ((prior_std**2, 0.0), (0.0, prior_std**2))
    return Scene(
        robots=(
            Robot(position=(near, 0.0), sensor=sensor),
            Robot(position=(far, 0.0), sensor=sensor),
        ),
        targets=(
            Target(position=(0.0, 0.0), prior_cov=prior),
            Target(position=(near + far, 0.0), prior_cov=prior),
        ),
    )


def random_scene(
    rng: np.random.Generator,
    n_robots: int,
    n_targets: int,
    *,
    arena: float = 30.0,
    min_range: float = 5.0,
    prior_std: tuple[float, float] = (0.3, 1.0),
    sensor: RangeSensor | None = None,
    weight_range: tuple[float, float] = (0.5, 2.0),
    noise_spread: float = 1.0,
) -> Scene:
    """Random scene in a square arena of side `arena` metres.

    Targets are placed uniformly. Each robot is placed uniformly at least `min_range` metres from
    every target, which keeps the linearization valid. Each prior is an ellipse with standard
    deviations drawn from `prior_std` and a uniform orientation. The default sensor has 0.2 m
    noise at 10 m. With `noise_spread` k > 1, each robot's noise is scaled by a log-uniform
    factor in [1/k, k], so robots differ in quality as well as position.
    """
    sensor = sensor or RangeSensor(sigma_ref=0.2, range_ref=10.0)
    target_xy = rng.uniform(0.0, arena, size=(n_targets, 2))
    targets: list[Target] = []
    for xy in target_xy:
        stds = rng.uniform(*prior_std, size=2)
        phi = rng.uniform(0.0, np.pi)
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        P = R @ np.diag(stds**2) @ R.T
        P = 0.5 * (P + P.T)
        targets.append(
            Target(
                position=(float(xy[0]), float(xy[1])),
                prior_cov=((P[0, 0], P[0, 1]), (P[1, 0], P[1, 1])),
                weight=float(rng.uniform(*weight_range)),
            )
        )
    robots: list[Robot] = []
    while len(robots) < n_robots:
        xy = rng.uniform(0.0, arena, size=2)
        if np.min(np.linalg.norm(target_xy - xy, axis=1)) >= min_range:
            own = sensor
            if noise_spread > 1.0:
                scale = float(np.exp(rng.uniform(-1.0, 1.0) * np.log(noise_spread)))
                own = sensor.model_copy(update={"sigma_ref": sensor.sigma_ref * scale})
            robots.append(Robot(position=(float(xy[0]), float(xy[1])), sensor=own))
    return Scene(robots=tuple(robots), targets=tuple(targets))
