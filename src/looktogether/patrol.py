"""Patrol: robots drive fixed paths and replay the sensing game at every decision epoch.

Each epoch of length T is the static game of `scene`, rebuilt from the current state:

- geometry: each robot's range and line of sight to each target at the epoch midpoint;
- dwell: a robot whose sensor must pan through angle phi to reach a target loses phi / slew_rate
  seconds, so it observes for a fraction f = 1 - phi / (slew_rate T) of the epoch;
- strength: s_ij = rate T f_ij / sigma(d_ij)^2, every measurement of the dwell pooled;
- prior: the posterior information left by every earlier epoch, carried to this epoch.

The robots negotiate on those predicted rewards, commit to an assignment, and the committed
observations are added to the posterior. A sensor tracks its target through the dwell, so it
starts the next epoch pointed at it, and staying costs no slew.

Targets may move: each follows a known nominal path, a constant velocity or a route driven at
constant speed, plus a random walk of diffusion q. The state of epoch k is a target's position at the epoch midpoint, where the geometry is taken, and
the prior describes t = 0. Between states the mean moves along the nominal path and the
covariance grows by q dt I: by q T / 2 into the first epoch and by q T across each later one.
Only information is simulated, so the linearization point stays on the nominal path.

Every epoch is therefore a static potential game, and each per-epoch bound applies to it. Games
with at most ENUMERATION_LIMIT assignments are solved and negotiated on full reward tables;
larger ones are negotiated by computing rewards as they are needed, against the best assignment
local search finds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import CubicSpline

from looktogether.equilibria import all_profiles, nash_mask
from looktogether.feedback import Feedback
from looktogether.learners import (
    GameTable,
    Learner,
    LogLinear,
    committed,
    learn,
    learn_online,
    most_played,
)
from looktogether.objective import (
    logdet2,
    marginal_contributions,
    one_hot,
    target_information,
    team_gain,
)
from looktogether.scene import RangeSensor, SensingGame, Target, Vec2

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

CHI2_95 = 5.991464547107979
"""95% quantile of chi-squared with 2 degrees of freedom: the 95% ellipse is x' P^-1 x <= this."""

ENUMERATION_LIMIT = 1 << 18
"""Epoch games with at most this many assignments are enumerated; larger ones are not."""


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

    @classmethod
    def spline(
        cls,
        points: npt.ArrayLike,
        closed: bool = True,
        speed: float = 1.0,
        offset: float = 0.0,
        spacing: float = 0.5,
    ) -> Path:
        """A smooth curve through `points` (K, 2): a periodic cubic spline if `closed`, else a
        natural one driven back and forth. The spline is parameterized by chord length and
        sampled into a polyline with vertices about `spacing` m apart, so it is driven at
        constant speed like any other path."""
        p = np.asarray(points, dtype=float)
        if len(p) < (3 if closed else 2):
            raise ValueError(f"a {'closed' if closed else 'open'} spline needs more points")
        if closed:
            p = np.vstack([p, p[:1]])
        chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        curve = CubicSpline(chord, p, bc_type="periodic" if closed else "natural")
        n = max(2, int(np.ceil(chord[-1] / spacing)) + 1)
        samples = curve(np.linspace(0.0, chord[-1], n))
        if closed:
            samples = samples[:-1]
        waypoints = tuple((float(x), float(y)) for x, y in samples)
        return cls(waypoints=waypoints, closed=closed, speed=speed, offset=offset)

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


class Motion(BaseModel):
    """A target's known nominal path, a constant velocity or a route, and the random walk
    around it."""

    model_config = ConfigDict(frozen=True)

    velocity: Vec2 = (0.0, 0.0)
    route: Path | None = Field(default=None, description="Known route; excludes a velocity.")
    diffusion: float = Field(default=0.0, ge=0, description="q: covariance grows by q t I, m^2/s.")

    @model_validator(mode="after")
    def _route_or_velocity(self) -> Motion:
        if self.route is not None and any(self.velocity):
            raise ValueError("a target follows a route or a velocity, not both")
        return self


class Patrol(BaseModel):
    """A patrol scenario: robots on paths, targets, and the epoch clock."""

    model_config = ConfigDict(frozen=True)

    robots: tuple[PatrolRobot, ...] = Field(min_length=1)
    targets: tuple[Target, ...] = Field(min_length=1)
    epoch: float = Field(gt=0, description="Decision epoch T, s.")
    rate: float = Field(default=1.0, gt=0, description="Range measurements per second.")
    motion: tuple[Motion, ...] | None = Field(
        default=None, description="One per target; None keeps every target static."
    )

    @model_validator(mode="after")
    def _dwell_stays_positive(self) -> Patrol:
        for i, robot in enumerate(self.robots):
            if robot.slew_rate is not None and np.pi / robot.slew_rate >= self.epoch:
                raise ValueError(f"robot {i} cannot pan half a turn within one epoch")
        return self

    @model_validator(mode="after")
    def _one_motion_per_target(self) -> Patrol:
        if self.motion is not None and len(self.motion) != len(self.targets):
            raise ValueError(f"{len(self.motion)} motions for {len(self.targets)} targets")
        for j, route in self._routes():
            if not np.allclose(route.position(0.0), self.targets[j].position, atol=1e-6):
                raise ValueError(f"target {j}'s prior mean is not where its route starts")
        return self

    def _routes(self) -> list[tuple[int, Path]]:
        """(index, route) of every target that follows a route."""
        if self.motion is None:
            return []
        return [(j, m.route) for j, m in enumerate(self.motion) if m.route is not None]

    @property
    def n_robots(self) -> int:
        return len(self.robots)

    @property
    def n_targets(self) -> int:
        return len(self.targets)

    @property
    def target_positions(self) -> FloatArray:
        """(M, 2) prior means at t = 0."""
        return np.array([t.position for t in self.targets], dtype=float)

    @property
    def velocity(self) -> FloatArray:
        """(M, 2) nominal velocities, m/s; zero for targets on routes."""
        if self.motion is None:
            return np.zeros((self.n_targets, 2))
        return np.array([m.velocity for m in self.motion], dtype=float)

    @property
    def diffusion(self) -> FloatArray:
        """(M,) random-walk diffusion q, m^2/s."""
        if self.motion is None:
            return np.zeros(self.n_targets)
        return np.array([m.diffusion for m in self.motion], dtype=float)

    @property
    def moving(self) -> bool:
        return bool(self.velocity.any() or self.diffusion.any() or self._routes())

    def nominal_positions(self, t: float) -> FloatArray:
        """(M, 2) where each target's nominal path is at time t."""
        at = np.asarray(self.target_positions + self.velocity * t)
        for j, route in self._routes():
            at[j] = route.position(t)
        return at

    def displacement(self, k: int) -> FloatArray:
        """(M, 2) how far each target's nominal path carries it from the previous state to
        epoch k's: from t = 0 for the first epoch."""
        shift = np.asarray(self.velocity * self.step(k))
        before = self.state_time(k) - self.step(k)
        for j, route in self._routes():
            shift[j] = route.position(self.state_time(k)) - route.position(before)
        return shift

    def state_time(self, k: int) -> float:
        """The time epoch k's state refers to: the epoch midpoint."""
        return (k + 0.5) * self.epoch

    def step(self, k: int) -> float:
        """Time from the previous state to epoch k's: from t = 0 for the first epoch."""
        return self.state_time(0) if k == 0 else self.epoch

    def propagate(self, information: npt.ArrayLike, k: int) -> FloatArray:
        """(..., M, 2, 2) information carried from the previous state to epoch k's: the
        covariance grows by q dt I. Unchanged where targets do not diffuse."""
        info = np.asarray(information, dtype=float)
        if not self.diffusion.any():
            return info
        growth = (self.diffusion * self.step(k))[:, None, None] * np.eye(2)
        return np.asarray(np.linalg.inv(np.linalg.inv(info) + growth))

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
        """(N, M) bearing from each robot to each target's nominal position at time t, rad."""
        offset = self.nominal_positions(t)[None] - self.positions(t)[:, None]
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
        """The static game of epoch k, from the prior `information` (M, 2, 2) of epoch k's state,
        linearized at `targets` (M, 2), by default the nominal positions."""
        t = self.state_time(k)
        at = self.nominal_positions(t) if targets is None else np.asarray(targets, dtype=float)
        offset = at[None] - self.positions(t)[:, None]
        distance = np.linalg.norm(offset, axis=-1)
        if np.any(distance == 0.0):
            raise ValueError("a robot's path crosses a target's linearization point")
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
    normalize: bool = Field(
        default=True,
        description="Divide rewards by the epoch's optimum, which real robots don't know.",
    )

    def __call__(
        self, game: SensingGame, previous: IntArray | None, rng: np.random.Generator
    ) -> tuple[IntArray, IntArray]:
        window = min(self.window, self.rounds)
        if enumerable(game):
            table = GameTable.build([game], self.feedback, self.normalize)
            history = learn(table, self.learner, self.rounds, 1, rng, start=previous)
            choice = committed(table, history, window)
            return table.profiles(history[:, 0, 0]), table.profiles(choice[0, 0])
        if not isinstance(self.learner, LogLinear):
            raise ValueError("games too large to enumerate are negotiated by log-linear learning")
        scale = float(team_gain(game, best_assignment(game))) if self.normalize else 1.0
        played = learn_online(
            game, self.feedback, self.learner, self.rounds, rng, scale, start=previous
        )
        return played, most_played(played[-window:])


def enumerable(game: SensingGame) -> bool:
    """Whether the game has at most ENUMERATION_LIMIT assignments."""
    return bool(game.n_targets**game.n_robots <= ENUMERATION_LIMIT)


def coordinate_ascent(game: SensingGame, start: npt.ArrayLike) -> IntArray:
    """(N,) robots in turn move to the target that raises G most, until none can: best replies
    under exact feedback, so the result is a pure equilibrium of the game."""
    a = np.array(start, dtype=np.int64)
    choices = np.arange(game.n_targets)
    improved = True
    while improved:
        improved = False
        for i in range(game.n_robots):
            trial = np.repeat(a[None], game.n_targets, axis=0)
            trial[:, i] = choices
            gain = team_gain(game, trial)
            best = int(np.argmax(gain))
            if gain[best] > gain[a[i]] + 1e-12:
                a[i] = best
                improved = True
    return a


def greedy_assignment(game: SensingGame) -> IntArray:
    """(N,) the greedy assignment: repeatedly add the robot-target pair that raises G most."""
    a = np.full(game.n_robots, -1, dtype=np.int64)
    mask = np.zeros((game.n_robots, game.n_targets))
    for _ in range(game.n_robots):
        L = target_information(game, mask)
        add = logdet2(L[None] + game.information) - logdet2(L)[None]
        value = np.where((a < 0)[:, None], game.weight * add, -np.inf)
        i, j = np.unravel_index(int(np.argmax(value)), value.shape)
        a[i] = j
        mask[i, j] = 1.0
    return a


def best_assignment(game: SensingGame, starts: int = 8) -> IntArray:
    """(N,) the epoch game's optimum if it is enumerable. Otherwise the best of coordinate
    ascent from the greedy assignment and from `starts` random assignments, drawn from a fixed
    seed: each a pure equilibrium, so it earns at least 1/(1+c) of the optimum."""
    if enumerable(game):
        profiles = all_profiles(game.n_robots, game.n_targets)
        return np.asarray(profiles[int(np.argmax(team_gain(game, profiles)))])
    rng = np.random.default_rng(0)
    candidates = [coordinate_ascent(game, greedy_assignment(game))]
    for _ in range(starts):
        candidates.append(coordinate_ascent(game, rng.integers(0, game.n_targets, game.n_robots)))
    found = np.array(candidates)
    return np.asarray(found[int(np.argmax(team_gain(game, found)))])


def epoch_optimum(
    game: SensingGame, previous: IntArray | None, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """Commit the epoch game's optimum, with no negotiation: the myopic reference. For games
    too large to enumerate, the best assignment local search finds."""
    best = best_assignment(game)
    return best[None], best


def blind_robots_sit_out(decide: Decide) -> Decide:
    """The same decision, made only by the robots that see some target. The others can't change
    anything this epoch, so they keep their last target and their sensors stay on it."""

    def wrapped(
        game: SensingGame, previous: IntArray | None, rng: np.random.Generator
    ) -> tuple[IntArray, IntArray]:
        active = game.sees.any(axis=1)
        if active.all():
            return decide(game, previous, rng)
        held = np.zeros(game.n_robots, dtype=np.int64) if previous is None else previous
        if not active.any():
            return held[None].copy(), held.copy()
        part = SensingGame(
            game.strength[active], game.direction[active], game.prior_info, game.weight
        )
        history, choice = decide(part, None if previous is None else previous[active], rng)
        full = np.repeat(held[None], len(history), axis=0)
        full[:, active] = history
        assignment = held.copy()
        assignment[active] = choice
        return full, assignment

    return wrapped


def worst_equilibrium(
    game: SensingGame, previous: IntArray | None, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """Commit the epoch game's worst pure equilibrium under exact feedback: the adversary."""
    if not enumerable(game):
        raise ValueError("the worst equilibrium needs an enumerable game")
    profiles = all_profiles(game.n_robots, game.n_targets)
    nash = nash_mask(marginal_contributions(game, profiles), game.n_targets)
    candidates = profiles[nash]
    worst = candidates[int(np.argmin(team_gain(game, candidates)))]
    return worst[None], worst


@dataclass(frozen=True, eq=False)
class PatrolRun:
    """Everything a patrol produced, epoch by epoch, for figures and animation.

    negotiation: (K,) per-epoch histories, each (R+1, N); assignment, dwell: (K, N);
    information: (K+1, M, 2, 2), the prior at t = 0 and then each epoch's posterior; prior:
    (K, M, 2, 2), each epoch game's prior, the last posterior carried to the epoch (the same
    for static targets); gain, optimum: (K,), the committed assignment's and the best
    assignment's value in each epoch game, the best found for games too large to enumerate.
    """

    epoch: float
    weight: FloatArray
    negotiation: tuple[IntArray, ...]
    assignment: IntArray
    dwell: FloatArray
    information: FloatArray
    prior: FloatArray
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
        """(K+1,) weighted log-det of each posterior over the prior's, nats. With moving targets
        it is the information about the current positions, which process noise erodes."""
        L = logdet2(self.information)
        return np.asarray(((L - L[0]) * self.weight).sum(axis=-1))

    @property
    def trajectory_information(self) -> FloatArray:
        """(K+1,) weighted information about the targets' trajectories, nats: the sum of the
        epoch gains, since epoch k's gain about its state is its increment in trajectory
        information. Equal to `team_information` for static targets."""
        return np.concatenate([[0.0], np.cumsum(self.gain)])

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
    histories, assignments, dwells, infos, priors = [], [], [], [info], []
    gains, optima = [], []
    for k in range(epochs):
        prior = patrol.propagate(info, k)
        game = patrol.epoch_game(k, prior, heading)
        history, assignment = decide(game, previous, rng)
        mask = one_hot(assignment, patrol.n_targets)
        info = prior + np.einsum("ij,ijkl->jkl", mask, game.information)
        histories.append(history)
        assignments.append(assignment)
        dwells.append(patrol.dwell(k, heading)[np.arange(patrol.n_robots), assignment])
        infos.append(info)
        priors.append(prior)
        gains.append(float(team_gain(game, assignment)))
        if enumerable(game):
            profiles = all_profiles(game.n_robots, game.n_targets)
            optima.append(float(team_gain(game, profiles).max()))
        else:
            optima.append(float(team_gain(game, best_assignment(game))))
        heading = patrol.heading_after(k, assignment)
        previous = assignment
    return PatrolRun(
        epoch=patrol.epoch,
        weight=patrol.weight,
        negotiation=tuple(histories),
        assignment=np.array(assignments),
        dwell=np.array(dwells),
        information=np.array(infos),
        prior=np.array(priors),
        gain=np.array(gains),
        optimum=np.array(optima),
    )


def plan_information(patrol: Patrol, plan: npt.ArrayLike) -> float:
    """Weighted trajectory information of a fixed (K, N) plan, slew included: what a
    clairvoyant planner choosing every epoch's assignment in advance would score. For static
    targets it is the total log-det gain."""
    a = np.asarray(plan, dtype=np.int64)
    info = patrol.prior_information
    heading: FloatArray | None = None
    gain = np.zeros(patrol.n_targets)
    for k, assignment in enumerate(a):
        prior = patrol.propagate(info, k)
        game = patrol.epoch_game(k, prior, heading)
        info = prior + np.einsum(
            "ij,ijkl->jkl", one_hot(assignment, patrol.n_targets), game.information
        )
        gain += logdet2(info) - logdet2(prior)
        heading = patrol.heading_after(k, assignment)
    return float((gain * patrol.weight).sum())


def herding_patrol(
    sigma_at_10m: float = 0.3,
    heavy_weight: float = 3.0,
    slew_rate: float = 1.0,
    epoch: float = 6.0,
    speed: float = 1.5,
    diffusion: float = 0.0,
) -> Patrol:
    """The showcase: a herd that sees the heavy target H along one line, and a sweeper whose
    view of H turns across it.

    H sits at the origin with two light targets 35 m to its west-northwest and west-southwest.
    Every robot drives back and forth along an arc centred on H, so its range to H never
    changes. Robots 0-2, the herd, patrol short arcs 16-18 m west of H. Robot 4 patrols a short
    arc 22 m east of H, where its view is aligned with the herd's modulo pi. Robot 3, the
    sweeper, starts among the herd 26 m out and sweeps 95 degrees to due north of H and back,
    so its view of H turns from along the herd's line to across it. Every prior is a 1 m
    isotropic Gaussian. With `diffusion` q > 0 every target random-walks about its start.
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
    motion = (Motion(diffusion=diffusion),) * len(targets) if diffusion > 0 else None
    return Patrol(robots=robots, targets=targets, epoch=epoch, motion=motion)


def own_best(game: SensingGame) -> IntArray:
    """(N,) each robot's best target if it were alone: the own-only dominant assignment."""
    return np.asarray(np.argmax(game.weight * np.log1p(game.alpha), axis=1))
