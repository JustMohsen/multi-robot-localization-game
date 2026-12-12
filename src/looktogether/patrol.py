"""Patrol: robots drive fixed paths and replay the sensing game at every decision epoch.

Each epoch of length T is the static game of `scene`, rebuilt from the current state:

- geometry: each robot's range and line of sight to each target at the epoch midpoint;
- dwell: a robot whose sensor must pan through angle phi to reach a target loses phi / slew_rate
  seconds, so it observes for a fraction f = 1 - phi / (slew_rate T) of the epoch;
- strength: s_ij = rate T f_ij / sigma(d_ij)^2, every measurement of the dwell pooled;
- prior: the posterior information left by every earlier epoch.

The robots negotiate on those predicted rewards, commit to an assignment, and the committed
observations are added to the posterior. A sensor tracks its target through the dwell, so it
starts the next epoch pointed at it, and staying costs no slew. Targets are static and only
information is simulated, so the linearization point stays at each prior mean.

Every epoch is therefore a static potential game, and each per-epoch bound applies to it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from looktogether.equilibria import all_profiles, nash_mask
from looktogether.feedback import Feedback
from looktogether.learners import GameTable, Learner, LogLinear, committed, learn
from looktogether.objective import logdet2, marginal_contributions, one_hot, team_gain
from looktogether.scene import RangeSensor, SensingGame, Target, Vec2

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

CHI2_95 = 5.991464547107979
"""95% quantile of chi-squared with 2 degrees of freedom: the 95% ellipse is x' P^-1 x <= this."""


class Path(BaseModel):
    """A polyline driven at constant speed: a loop if `closed`, else back and forth."""

    model_config = ConfigDict(frozen=True)

    waypoints: tuple[Vec2, ...] = Field(min_length=1, description="Vertices, m.")
    closed: bool = True
    speed: float = Field(default=1.0, ge=0, description="m/s.")
    offset: float = Field(default=0.0, ge=0, description="Arc length covered at t = 0, m.")

    @classmethod
    def arc(
        cls,
        center: Vec2,
        radius: float,
        start: float,
        end: float,
        speed: float = 1.0,
        offset: float = 0.0,
        resolution: float = np.pi / 90,
    ) -> Path:
        """Back and forth along a circular arc from angle `start` to `end`, rad, counterclockwise
        if end > start. The arc is a polyline with vertices at most `resolution` rad apart."""
        n = max(2, int(np.ceil(abs(end - start) / resolution)) + 1)
        angle = np.linspace(start, end, n)
        waypoints = tuple(
            (float(center[0] + radius * np.cos(a)), float(center[1] + radius * np.sin(a)))
            for a in angle
        )
        return cls(waypoints=waypoints, closed=False, speed=speed, offset=offset)

    @property
    def length(self) -> float:
        """Length of one lap of a loop, or of one pass of a line, m."""
        return float(self._cumulative()[-1])

    def _vertices(self) -> FloatArray:
        w = np.asarray(self.waypoints, dtype=float)
        return np.vstack([w, w[:1]]) if self.closed and len(w) > 1 else w

    def _cumulative(self) -> FloatArray:
        steps = np.linalg.norm(np.diff(self._vertices(), axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)])

    def position(self, t: npt.ArrayLike) -> FloatArray:
        """(..., 2) position at time(s) t, s."""
        time = np.asarray(t, dtype=float)
        vertices, cumulative = self._vertices(), self._cumulative()
        total = cumulative[-1]
        if total == 0.0:
            return np.broadcast_to(vertices[0], (*time.shape, 2)).copy()
        s = self.offset + self.speed * time
        if self.closed:
            s = np.mod(s, total)
        else:
            s = np.mod(s, 2 * total)
            s = np.where(s > total, 2 * total - s, s)
        x = np.interp(s, cumulative, vertices[:, 0])
        y = np.interp(s, cumulative, vertices[:, 1])
        return np.stack([x, y], axis=-1)


class PatrolRobot(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: Path
    sensor: RangeSensor
    slew_rate: float | None = Field(default=None, gt=0, description="rad/s; None pans instantly.")


class Patrol(BaseModel):
    """A patrol scenario: robots on paths, static targets, and the epoch clock."""

    model_config = ConfigDict(frozen=True)

    robots: tuple[PatrolRobot, ...] = Field(min_length=1)
    targets: tuple[Target, ...] = Field(min_length=1)
    epoch: float = Field(gt=0, description="Decision epoch T, s.")
    rate: float = Field(default=1.0, gt=0, description="Range measurements per second.")

    @model_validator(mode="after")
    def _dwell_stays_positive(self) -> Patrol:
        for i, robot in enumerate(self.robots):
            if robot.slew_rate is not None and np.pi / robot.slew_rate >= self.epoch:
                raise ValueError(f"robot {i} cannot pan half a turn within one epoch")
        return self

    @property
    def n_robots(self) -> int:
        return len(self.robots)

    @property
    def n_targets(self) -> int:
        return len(self.targets)

    @property
    def target_positions(self) -> FloatArray:
        return np.array([t.position for t in self.targets], dtype=float)

    @property
    def prior_information(self) -> FloatArray:
        """(M, 2, 2) prior information matrices."""
        return np.linalg.inv(np.array([t.prior_cov for t in self.targets], dtype=float))

    @property
    def weight(self) -> FloatArray:
        return np.array([t.weight for t in self.targets], dtype=float)

    def positions(self, t: npt.ArrayLike) -> FloatArray:
        """(..., N, 2) robot positions at time(s) t."""
        return np.stack([r.path.position(t) for r in self.robots], axis=-2)

    def bearings(self, t: float) -> FloatArray:
        """(N, M) bearing from each robot to each target at time t, rad."""
        offset = self.target_positions[None] - self.positions(t)[:, None]
        return np.arctan2(offset[..., 1], offset[..., 0])

    def dwell(self, k: int, heading: npt.ArrayLike | None) -> FloatArray:
        """(N, M) fraction of epoch k each robot observes each target, given where its sensor
        points at the epoch start; None means every sensor starts free."""
        if heading is None:
            return np.ones((self.n_robots, self.n_targets))
        turn = self.bearings(k * self.epoch) - np.asarray(heading, dtype=float)[:, None]
        angle = np.abs(np.angle(np.exp(1j * turn)))
        rate = np.array([np.inf if r.slew_rate is None else r.slew_rate for r in self.robots])
        return np.asarray(1.0 - angle / (rate[:, None] * self.epoch))

    def epoch_game(
        self,
        k: int,
        information: npt.ArrayLike,
        heading: npt.ArrayLike | None,
        targets: npt.ArrayLike | None = None,
    ) -> SensingGame:
        """The static game of epoch k, from the posterior `information` (M, 2, 2), linearized at
        `targets` (M, 2), by default the prior means."""
        at = self.target_positions if targets is None else np.asarray(targets, dtype=float)
        offset = at[None] - self.positions((k + 0.5) * self.epoch)[:, None]
        distance = np.linalg.norm(offset, axis=-1)
        if np.any(distance == 0.0):
            raise ValueError("a robot's path crosses the prior mean of a target")
        per_measurement = np.array(
            [
                [r.sensor.strength(float(d)) for d in row]
                for r, row in zip(self.robots, distance, strict=True)
            ]
        )
        strength = self.rate * self.epoch * self.dwell(k, heading) * per_measurement
        info = np.asarray(information, dtype=float)
        return SensingGame(strength, offset / distance[..., None], info, self.weight)

    def heading_after(self, k: int, assignment: npt.ArrayLike) -> FloatArray:
        """(N,) where each sensor points at the end of epoch k: at its committed target."""
        a = np.asarray(assignment, dtype=np.int64)
        return np.asarray(self.bearings((k + 1) * self.epoch)[np.arange(self.n_robots), a])


Decide = Callable[[SensingGame, IntArray | None, np.random.Generator], tuple[IntArray, IntArray]]
"""(epoch game, previous assignment or None, rng) -> (negotiation history (R+1, N), committed)."""


class Negotiation(BaseModel):
    """How the robots agree on an assignment: a learner, its round budget, and the commit rule."""

    model_config = ConfigDict(frozen=True)

    feedback: Feedback
    learner: Learner = LogLinear(temperature=0.01, exploration=0.05)
    rounds: int = Field(default=40, ge=1)
    window: int = Field(default=20, ge=1, description="Commit to the most played of these.")

    def __call__(
        self, game: SensingGame, previous: IntArray | None, rng: np.random.Generator
    ) -> tuple[IntArray, IntArray]:
        table = GameTable.build([game], self.feedback)
        history = learn(table, self.learner, self.rounds, 1, rng, start=previous)
        choice = committed(table, history, min(self.window, self.rounds))
        return table.profiles(history[:, 0, 0]), table.profiles(choice[0, 0])


def epoch_optimum(
    game: SensingGame, previous: IntArray | None, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """Commit the epoch game's optimum, with no negotiation: the myopic reference."""
    profiles = all_profiles(game.n_robots, game.n_targets)
    best = profiles[int(np.argmax(team_gain(game, profiles)))]
    return best[None], best


def worst_equilibrium(
    game: SensingGame, previous: IntArray | None, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """Commit the epoch game's worst pure equilibrium under exact feedback: the adversary."""
    profiles = all_profiles(game.n_robots, game.n_targets)
    nash = nash_mask(marginal_contributions(game, profiles), game.n_targets)
    candidates = profiles[nash]
    worst = candidates[int(np.argmin(team_gain(game, candidates)))]
    return worst[None], worst


@dataclass(frozen=True, eq=False)
class PatrolRun:
    """Everything a patrol produced, epoch by epoch, for figures and animation.

    negotiation: (K,) per-epoch histories, each (R+1, N); assignment, dwell: (K, N);
    information: (K+1, M, 2, 2), the posterior at each epoch boundary; gain, optimum: (K,), the
    committed assignment's and the best assignment's value in each epoch game.
    """

    epoch: float
    weight: FloatArray
    negotiation: tuple[IntArray, ...]
    assignment: IntArray
    dwell: FloatArray
    information: FloatArray
    gain: FloatArray
    optimum: FloatArray

    @property
    def n_epochs(self) -> int:
        return int(self.assignment.shape[0])

    @property
    def times(self) -> FloatArray:
        """(K+1,) epoch boundaries, s."""
        return np.arange(self.n_epochs + 1, dtype=float) * self.epoch

    @property
    def team_information(self) -> FloatArray:
        """(K+1,) total weighted log-det gain since t = 0, nats."""
        L = logdet2(self.information)
        return np.asarray(((L - L[0]) * self.weight).sum(axis=-1))

    @property
    def covariance(self) -> FloatArray:
        return np.asarray(np.linalg.inv(self.information))

    def ellipse_area(self) -> FloatArray:
        """(K+1, M) area of each target's 95% uncertainty ellipse, m^2."""
        return np.asarray(np.pi * CHI2_95 * np.sqrt(np.linalg.det(self.covariance)))


def run_patrol(
    patrol: Patrol,
    decide: Decide,
    epochs: int,
    rng: np.random.Generator,
    start: npt.ArrayLike | None = None,
) -> PatrolRun:
    """Negotiate, commit and observe for `epochs` epochs.

    `start` is the assignment negotiation warm-starts from in the first epoch; None starts each
    robot at a random target. Sensors start free to point anywhere.
    """
    info = patrol.prior_information
    previous = None if start is None else np.asarray(start, dtype=np.int64)
    heading: FloatArray | None = None
    histories, assignments, dwells, infos = [], [], [], [info]
    gains, optima = [], []
    for k in range(epochs):
        game = patrol.epoch_game(k, info, heading)
        history, assignment = decide(game, previous, rng)
        mask = one_hot(assignment, patrol.n_targets)
        info = info + np.einsum("ij,ijkl->jkl", mask, game.information)
        profiles = all_profiles(game.n_robots, game.n_targets)
        histories.append(history)
        assignments.append(assignment)
        dwells.append(patrol.dwell(k, heading)[np.arange(patrol.n_robots), assignment])
        infos.append(info)
        gains.append(float(team_gain(game, assignment)))
        optima.append(float(team_gain(game, profiles).max()))
        heading = patrol.heading_after(k, assignment)
        previous = assignment
    return PatrolRun(
        epoch=patrol.epoch,
        weight=patrol.weight,
        negotiation=tuple(histories),
        assignment=np.array(assignments),
        dwell=np.array(dwells),
        information=np.array(infos),
        gain=np.array(gains),
        optimum=np.array(optima),
    )


def plan_information(patrol: Patrol, plan: npt.ArrayLike) -> float:
    """Total weighted log-det gain of a fixed (K, N) plan, slew included: what a clairvoyant
    planner choosing every epoch's assignment in advance would score."""
    a = np.asarray(plan, dtype=np.int64)
    info = patrol.prior_information
    heading: FloatArray | None = None
    for k, assignment in enumerate(a):
        game = patrol.epoch_game(k, info, heading)
        info = info + np.einsum(
            "ij,ijkl->jkl", one_hot(assignment, patrol.n_targets), game.information
        )
        heading = patrol.heading_after(k, assignment)
    gain = logdet2(info) - logdet2(patrol.prior_information)
    return float((gain * patrol.weight).sum())


def herding_patrol(
    sigma_at_10m: float = 0.3,
    heavy_weight: float = 3.0,
    slew_rate: float = 1.0,
    epoch: float = 6.0,
    speed: float = 1.5,
) -> Patrol:
    """The showcase: a herd that sees the heavy target H along one line, and a sweeper whose
    view of H turns across it.

    H sits at the origin with two light targets 35 m to its west-northwest and west-southwest.
    Every robot drives back and forth along an arc centred on H, so its range to H never
    changes. Robots 0-2, the herd, patrol short arcs 16-18 m west of H. Robot 4 patrols a short
    arc 22 m east of H, where its view is aligned with the herd's modulo pi. Robot 3, the
    sweeper, starts among the herd 26 m out and sweeps 95 degrees to due north of H and back,
    so its view of H turns from along the herd's line to across it. Every prior is a 1 m
    isotropic Gaussian.
    """
    sensor = RangeSensor(sigma_ref=sigma_at_10m, range_ref=10.0)
    arcs = ((160, 180, 16), (180, 200, 16), (170, 190, 18), (185, 90, 26), (350, 370, 22))
    robots = tuple(
        PatrolRobot(
            path=Path.arc((0.0, 0.0), radius, np.radians(start), np.radians(end), speed=speed),
            sensor=sensor,
            slew_rate=slew_rate,
        )
        for start, end, radius in arcs
    )
    prior = ((1.0, 0.0), (0.0, 1.0))
    targets = (
        Target(position=(0.0, 0.0), prior_cov=prior, weight=heavy_weight),
        Target(position=(-30.0, 18.0), prior_cov=prior),
        Target(position=(-30.0, -18.0), prior_cov=prior),
    )
    return Patrol(robots=robots, targets=targets, epoch=epoch)


def own_best(game: SensingGame) -> IntArray:
    """(N,) each robot's best target if it were alone: the own-only dominant assignment."""
    return np.asarray(np.argmax(game.weight * np.log1p(game.alpha), axis=1))
