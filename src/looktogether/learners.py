"""Payoff-based learners: each robot sees only its own action and the reward it received.

Both learners run on reward tables, vectorized over a batch of S games of the same shape and R
independent runs of each. A profile is stored as its index in `itertools.product` order (see
`equilibria`), so one round costs a gather, not a recomputation of G.

Rewards are divided by each game's optimal team gain G(a*) before learning, so the optimum is 1:
the normalization Marden and Shamma assume, and what makes one temperature comparable across
scenes. Robots don't know G(a*), so `GameTable.build(..., normalize=False)` leaves rewards in nats,
and the temperature is then in nats too. Learning curves are scored by the true G, as a share of
the optimum.

Payoff-based log-linear learning (Marden and Shamma 2012, Sec. 6). State [a(t-1), a(t), x(t)],
where x_i(t) = 1 if robot i experimented at t. At t + 1 each robot, simultaneously:

    if x_i(t) = 0:
        with probability omega: a_i(t+1) ~ uniform(A_i), x_i(t+1) = 1        (experiment)
        otherwise:              a_i(t+1) = a_i(t),       x_i(t+1) = 0
    if x_i(t) = 1:
        a_i(t+1) = a_i(t-1) with probability
                   exp(U_i(a(t-1))/tau) / [exp(U_i(a(t-1))/tau) + exp(U_i(a(t))/tau)],
                   a_i(t) otherwise;                       x_i(t+1) = 0

Their Theorem 6.1 couples omega = exp(-m/tau) and takes m large, which makes simultaneous
experiments rarer than any single uphill step; then only potential maximizers are stochastically
stable. Here omega and tau are set independently, and `log_linear_hitting_time` gives the exact
expected time to reach a target set, simultaneous experiments included.

Sample experimentation dynamics (Marden, Young, Arslan and Shamma 2009, Sec. 3.3.1). Each robot
keeps a baseline action b_i and repeats, every phase of L rounds:

    each round: a_i = b_i with probability 1 - eps, else uniform(A_i minus b_i)
    after L rounds: V_i(k) = mean reward over the rounds robot i played k (U_min if never)
                    A*_i = {k : V_i(k) >= V_i(b_i) + delta}
                    if A*_i is nonempty: keep b_i with probability omega (inertia),
                                         else b_i ~ uniform(A*_i)

Their Theorem 3.3: with delta below the smallest payoff gap, eps small enough that another
robot's experiment rarely contaminates an assessment, and L large, the baseline reaches a pure
Nash equilibrium of the game the rewards define and stays there with high probability.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from looktogether.equilibria import all_profiles
from looktogether.feedback import Feedback, rewards
from looktogether.objective import team_gain
from looktogether.scene import SensingGame

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


class LogLinear(BaseModel):
    """Payoff-based log-linear learning."""

    model_config = ConfigDict(frozen=True)

    temperature: float = Field(
        gt=0, description="tau, in the rewards' units: the optimal gain, or nats if not normalized."
    )
    exploration: float = Field(gt=0, le=1, description="omega, per robot per round.")


class SampleExperimentation(BaseModel):
    """Sample experimentation dynamics."""

    model_config = ConfigDict(frozen=True)

    exploration: float = Field(gt=0, lt=1, description="eps, per robot per round.")
    phase_length: int = Field(ge=1, description="L, rounds per exploration phase.")
    tolerance: float = Field(ge=0, description="delta, in units of the optimal team gain.")
    inertia: float = Field(ge=0, lt=1, description="omega, chance to keep a beaten baseline.")


Learner = LogLinear | SampleExperimentation


@dataclass(frozen=True, eq=False)
class GameTable:
    """Normalized rewards and true shares over every profile of S games of one shape.

    reward: (S, P, N), each robot's reward under the feedback model, divided by G(a*)
    unless built with `normalize=False`.
    share: (S, P), the true team gain G(a) / G(a*).
    """

    reward: FloatArray
    share: FloatArray
    n_targets: int

    @classmethod
    def build(
        cls, games: Sequence[SensingGame], feedback: Feedback, normalize: bool = True
    ) -> GameTable:
        n_robots, n_targets = games[0].n_robots, games[0].n_targets
        if any((g.n_robots, g.n_targets) != (n_robots, n_targets) for g in games):
            raise ValueError("every game in a table must have the same shape")
        profiles = all_profiles(n_robots, n_targets)
        gain = np.stack([team_gain(g, profiles) for g in games])
        optimum = gain.max(axis=1, keepdims=True)
        optimum = np.where(optimum > 0, optimum, 1.0)  # a team that sees nothing gains nothing
        reward = np.stack([rewards(g, profiles, feedback) for g in games])
        if normalize:
            reward = reward / optimum[:, :, None]
        return cls(reward, gain / optimum, n_targets)

    @property
    def n_games(self) -> int:
        return int(self.reward.shape[0])

    @property
    def n_robots(self) -> int:
        return int(self.reward.shape[2])

    def index(self, profiles: npt.ArrayLike) -> IntArray:
        """(..., N) profiles -> (...) indices in `itertools.product` order."""
        stride = self.n_targets ** np.arange(self.n_robots - 1, -1, -1)
        return np.asarray(np.asarray(profiles, dtype=np.int64) @ stride)

    def profiles(self, index: npt.ArrayLike) -> IntArray:
        """(...) indices -> (..., N) profiles."""
        stride = self.n_targets ** np.arange(self.n_robots - 1, -1, -1)
        return np.asarray((np.asarray(index, dtype=np.int64)[..., None] // stride) % self.n_targets)

    def rewards_at(self, index: IntArray) -> FloatArray:
        """(S, R) profile indices -> (S, R, N) rewards, game s read from its own table."""
        return np.asarray(self.reward[np.arange(self.n_games)[:, None], index])

    def shares_at(self, index: IntArray) -> FloatArray:
        """(..., S, R) profile indices -> (..., S, R) true shares of the optimum."""
        return np.asarray(self.share[np.arange(self.n_games)[:, None], index])


def learn(
    table: GameTable,
    learner: Learner,
    rounds: int,
    runs: int,
    rng: np.random.Generator,
    start: npt.ArrayLike | None = None,
) -> IntArray:
    """(rounds + 1, S, R) played profile indices; row 0 is the start.

    `start` is one (N,) profile for every run, or (S, R, N); None draws each robot's first
    action uniformly.
    """
    shape = (table.n_games, runs, table.n_robots)
    if start is None:
        a0 = rng.integers(0, table.n_targets, size=shape)
    else:
        a0 = np.broadcast_to(np.asarray(start, dtype=np.int64), shape).copy()
    match learner:
        case LogLinear():
            return _log_linear(table, learner, rounds, rng, a0)
        case SampleExperimentation():
            return _sample_experimentation(table, learner, rounds, rng, a0)


def _log_linear(
    table: GameTable, p: LogLinear, rounds: int, rng: np.random.Generator, a0: IntArray
) -> IntArray:
    history = np.empty((rounds + 1, *a0.shape[:2]), dtype=np.int64)
    current, previous = a0, a0.copy()
    history[0] = table.index(current)
    u_current = table.rewards_at(history[0])
    u_previous = u_current.copy()
    experimented = np.zeros(a0.shape, dtype=bool)
    for t in range(1, rounds + 1):
        explore = ~experimented & (rng.random(a0.shape) < p.exploration)
        draw = rng.integers(0, table.n_targets, size=a0.shape)
        # Stable logistic: P(return to a_i(t-1)) = sigmoid((U(t-1) - U(t)) / tau).
        p_back = 0.5 * (1.0 + np.tanh((u_previous - u_current) / (2.0 * p.temperature)))
        back = experimented & (rng.random(a0.shape) < p_back)
        action = np.where(explore, draw, np.where(back, previous, current))
        history[t] = table.index(action)
        previous, current = current, action
        u_previous, u_current = u_current, table.rewards_at(history[t])
        experimented = explore
    return history


def learn_online(
    game: SensingGame,
    feedback: Feedback,
    learner: LogLinear,
    rounds: int,
    rng: np.random.Generator,
    scale: float,
    start: npt.ArrayLike | None = None,
) -> IntArray:
    """(rounds + 1, N) profiles played by one run of log-linear learning on `game`, row 0 the
    start, with each round's rewards computed as they are needed rather than read from a table:
    for games too large to tabulate. Rewards are divided by `scale`, the optimum's value or the
    best known. With scale = G(a*) and the same generator, it plays exactly what `learn` plays
    on the game's table.
    """
    shape = (1, 1, game.n_robots)
    if start is None:
        a0 = rng.integers(0, game.n_targets, size=shape)
    else:
        a0 = np.broadcast_to(np.asarray(start, dtype=np.int64), shape).copy()

    def reward(profile: IntArray) -> FloatArray:
        return np.asarray(rewards(game, profile, feedback) / scale)

    history = np.empty((rounds + 1, game.n_robots), dtype=np.int64)
    current, previous = a0, a0.copy()
    history[0] = current[0, 0]
    u_current = reward(current)
    u_previous = u_current.copy()
    experimented = np.zeros(shape, dtype=bool)
    for t in range(1, rounds + 1):
        explore = ~experimented & (rng.random(shape) < learner.exploration)
        draw = rng.integers(0, game.n_targets, size=shape)
        p_back = 0.5 * (1.0 + np.tanh((u_previous - u_current) / (2.0 * learner.temperature)))
        back = experimented & (rng.random(shape) < p_back)
        action = np.where(explore, draw, np.where(back, previous, current))
        history[t] = action[0, 0]
        previous, current = current, action
        u_previous, u_current = u_current, reward(action)
        experimented = explore
    return history


def most_played(profiles: npt.ArrayLike) -> IntArray:
    """(N,) the profile played most often among `profiles` (R, N); ties go to the profile that
    comes first in `itertools.product` order, as in `committed`."""
    unique, counts = np.unique(np.asarray(profiles, dtype=np.int64), axis=0, return_counts=True)
    return np.asarray(unique[int(np.argmax(counts))])


def _sample_experimentation(
    table: GameTable,
    p: SampleExperimentation,
    rounds: int,
    rng: np.random.Generator,
    a0: IntArray,
) -> IntArray:
    m = table.n_targets
    history = np.empty((rounds + 1, *a0.shape[:2]), dtype=np.int64)
    history[0] = table.index(a0)
    baseline = a0
    total = np.zeros((*a0.shape, m))
    count = np.zeros((*a0.shape, m))
    for t in range(1, rounds + 1):
        explore = rng.random(a0.shape) < p.exploration
        other = (baseline + rng.integers(1, m, size=a0.shape)) % m if m > 1 else baseline
        action = np.where(explore, other, baseline)
        history[t] = table.index(action)
        played = np.arange(m) == action[..., None]
        total += played * table.rewards_at(history[t])[..., None]
        count += played
        if t % p.phase_length == 0:
            baseline = _update_baseline(baseline, total, count, p, rng)
            total[:] = 0.0
            count[:] = 0.0
    return history


def _update_baseline(
    baseline: IntArray,
    total: FloatArray,
    count: FloatArray,
    p: SampleExperimentation,
    rng: np.random.Generator,
) -> IntArray:
    with np.errstate(invalid="ignore", divide="ignore"):
        value = np.where(count > 0, total / count, -np.inf)
    v_base = np.take_along_axis(value, baseline[..., None], axis=-1)
    better = value >= v_base + p.tolerance
    better &= np.arange(value.shape[-1]) != baseline[..., None]
    keys = np.where(better, rng.random(value.shape), -1.0)
    switch = better.any(axis=-1) & (rng.random(baseline.shape) >= p.inertia)
    return np.asarray(np.where(switch, keys.argmax(axis=-1), baseline))


def committed(table: GameTable, history: IntArray, window: int) -> IntArray:
    """(S, R) the profile the team commits to: the one it played most in the last `window`
    rounds of `history`, as a profile index.

    For sample experimentation with `window` equal to the phase length this recovers the
    baseline, which the team plays whenever no robot experiments.
    """
    last = history[-window:]
    n_profiles = table.share.shape[1]
    counts = (last[..., None] == np.arange(n_profiles)).sum(axis=0)
    return np.asarray(counts.argmax(axis=-1))


def first_hit(history: IntArray, target: BoolArray) -> FloatArray:
    """(S, R) first round whose profile is in `target` (S, P); inf if never."""
    hit = target[np.arange(target.shape[0])[:, None], history]
    first = np.argmax(hit, axis=0).astype(float)
    first[~hit.any(axis=0)] = np.inf
    return first


def log_linear_hitting_time(
    reward: npt.ArrayLike,
    n_targets: int,
    learner: LogLinear,
    start: int,
    target: npt.ArrayLike,
) -> float:
    """Exact expected rounds for log-linear learning to first play a profile in `target`.

    reward: (P, N) normalized rewards of one game; start: profile index, entered with no robot
    experimenting; target: (P,) bool. The chain lives on [a(t-1), a(t), x(t)], P^2 2^N states,
    so this is for small games.
    """
    R = np.asarray(reward, dtype=float)
    hit = np.asarray(target, dtype=bool)
    n_profiles, n_robots = int(R.shape[0]), int(R.shape[1])
    profiles = all_profiles(n_robots, n_targets)
    stride = n_targets ** np.arange(n_robots - 1, -1, -1)
    flags = 1 << n_robots
    n_states = n_profiles * n_profiles * flags

    def state(prev: int, cur: int, x: int) -> int:
        return (prev * n_profiles + cur) * flags + x

    omega, tau = learner.exploration, learner.temperature
    P = np.zeros((n_states, n_states))
    for prev, cur in itertools.product(range(n_profiles), repeat=2):
        for x in range(flags):
            options = []
            for i in range(n_robots):
                if x >> (n_robots - 1 - i) & 1:
                    p_back = 1.0 / (1.0 + np.exp((R[cur, i] - R[prev, i]) / tau))
                    options.append(
                        [(profiles[prev, i], 0, p_back), (profiles[cur, i], 0, 1.0 - p_back)]
                    )
                else:
                    stay = [(profiles[cur, i], 0, 1.0 - omega)]
                    options.append(stay + [(k, 1, omega / n_targets) for k in range(n_targets)])
            for combo in itertools.product(*options):
                action = int(
                    sum(int(k) * int(s) for (k, _, _), s in zip(combo, stride, strict=True))
                )
                new_x = int(sum(f << (n_robots - 1 - i) for i, (_, f, _) in enumerate(combo)))
                prob = float(np.prod([q for _, _, q in combo]))
                P[state(prev, cur, x), state(cur, action, new_x)] += prob

    transient = np.array([not hit[(s // flags) % n_profiles] for s in range(n_states)])
    Q = P[np.ix_(transient, transient)]
    times = np.linalg.solve(np.eye(Q.shape[0]) - Q, np.ones(Q.shape[0]))
    position = np.cumsum(transient) - 1
    return float(times[position[state(start, start, 0)]])
