"""Exhaustive enumeration of small games: the optimum and every pure Nash equilibrium.

Profiles are enumerated in `itertools.product` order, so profile a has index
sum_i a_i M^(N-1-i), and robot i switching from a_i to k moves the index by (k - a_i) M^(N-1-i).
That makes the equilibrium check a gather over a (P, N) reward table, with P = M^N.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from looktogether.feedback import Feedback, rewards
from looktogether.objective import team_gain
from looktogether.scene import SensingGame

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

DEFAULT_TOL = 1e-9
"""Absolute tolerance in the equilibrium check, so ties count as equilibria (weak inequality)."""


def all_profiles(n_robots: int, n_targets: int) -> IntArray:
    """(M^N, N) every assignment, in itertools.product order."""
    grids = np.indices((n_targets,) * n_robots).reshape(n_robots, -1)
    return np.asarray(grids.T, dtype=np.int64)


def nash_mask(reward_table: npt.ArrayLike, n_targets: int, tol: float = DEFAULT_TOL) -> BoolArray:
    """(P, N) rewards over all profiles -> (P,) whether each profile is a pure Nash equilibrium."""
    R = np.asarray(reward_table, dtype=float)
    n_profiles, n_robots = R.shape
    profiles = all_profiles(n_robots, n_targets)
    stride = n_targets ** np.arange(n_robots - 1, -1, -1)
    index = np.arange(n_profiles)[:, None, None] + (
        (np.arange(n_targets)[None, None, :] - profiles[:, :, None]) * stride[None, :, None]
    )
    deviation = R[index, np.arange(n_robots)[None, :, None]]
    slack = R - deviation.max(axis=-1)
    return np.asarray(np.all(slack >= -tol, axis=-1))


@dataclass(frozen=True, eq=False)
class Enumeration:
    """Every profile of a game, its team gain, and which profiles are equilibria."""

    profiles: IntArray
    gain: FloatArray
    is_nash: BoolArray

    @property
    def optimal_gain(self) -> float:
        return float(self.gain.max())

    @property
    def optimum(self) -> IntArray:
        return np.asarray(self.profiles[int(np.argmax(self.gain))])

    @property
    def nash_profiles(self) -> IntArray:
        return np.asarray(self.profiles[self.is_nash])

    @property
    def nash_gains(self) -> FloatArray:
        return np.asarray(self.gain[self.is_nash])

    @property
    def worst_nash_gain(self) -> float:
        return float(self.nash_gains.min())

    @property
    def worst_nash_ratio(self) -> float:
        """Worst equilibrium's share of the optimum (the price of anarchy, inverted)."""
        return self.worst_nash_gain / self.optimal_gain

    @property
    def best_nash_ratio(self) -> float:
        return float(self.nash_gains.max()) / self.optimal_gain


def enumerate_game(
    game: SensingGame, feedback: Feedback = Feedback.EXACT, tol: float = DEFAULT_TOL
) -> Enumeration:
    """Equilibria of the game the robots play under `feedback`, all scored by the true G."""
    profiles = all_profiles(game.n_robots, game.n_targets)
    table = rewards(game, profiles, feedback)
    return Enumeration(profiles, team_gain(game, profiles), nash_mask(table, game.n_targets, tol))
