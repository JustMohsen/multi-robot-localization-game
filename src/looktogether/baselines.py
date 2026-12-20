"""Simple ways to pick an assignment, to judge the learners against.

Best replies: robots take turns, each moving to the target that pays it most given the others.
Unlike the learners of `learners`, a robot must be able to price targets it isn't watching, and
the turns need an order. Sequential greedy: robots choose once, in order, each seeing only the
choices before it. That is one round of best replies from an empty assignment. The greedy
assignment, which needs every robot-target pair in one place, is `patrol.greedy_assignment`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from looktogether.learners import GameTable
from looktogether.objective import logdet2, target_information
from looktogether.scene import SensingGame

IntArray = npt.NDArray[np.int64]


def solo_best(game: SensingGame) -> IntArray:
    """(N,) each robot's best target if it were alone: the own-only equilibrium."""
    return np.asarray(np.argmax(game.weight * np.log1p(game.alpha), axis=1), dtype=np.int64)


def best_replies(table: GameTable, start: npt.ArrayLike, rounds: int) -> IntArray:
    """(rounds + 1, S, R) profile indices after each round of best replies; row 0 is the start.

    `start` is (S, R, N). In a round every robot moves once, in index order, and only if that
    raises its reward by more than 1e-12. Under feedback without a potential, play may cycle.
    """
    a = np.array(start, dtype=np.int64)
    stride = table.n_targets ** np.arange(table.n_robots - 1, -1, -1)
    games = np.arange(table.n_games)[:, None, None]
    index = table.index(a)
    out = np.empty((rounds + 1, *index.shape), dtype=np.int64)
    out[0] = index
    for t in range(1, rounds + 1):
        for i in range(table.n_robots):
            options = index[..., None] + (np.arange(table.n_targets) - a[..., i, None]) * stride[i]
            reward = table.reward[games, options, i]
            best = reward.argmax(axis=-1)
            now = np.take_along_axis(reward, a[..., i, None], axis=-1)[..., 0]
            move = np.where(reward.max(axis=-1) > now + 1e-12, best, a[..., i])
            index = index + (move - a[..., i]) * stride[i]
            a[..., i] = move
        out[t] = index
    return out


def sequential_greedy(game: SensingGame) -> IntArray:
    """(N,) robots choose in index order, each adding the most to what is already chosen."""
    mask = np.zeros((game.n_robots, game.n_targets))
    a = np.empty(game.n_robots, dtype=np.int64)
    for i in range(game.n_robots):
        L = target_information(game, mask)
        a[i] = int(np.argmax(game.weight * (logdet2(L + game.information[i]) - logdet2(L))))
        mask[i, a[i]] = 1.0
    return a
