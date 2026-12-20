"""What each robot scores: four feedback models.

The three cheap models score a robot as if every view of its target were aligned with its own,
and differ only in the strengths they assume for its co-observers. With aligned views, n robots
of strengths alpha_1..alpha_n at a target of weight w add w ln(1 + sum_k alpha_k), so a robot
of strength alpha whose co-observers sum to A earns w ln[(1 + A + alpha) / (1 + A)].

- EXACT: the true marginal contribution G(a) - G(a_-i). Needs the co-observers' directions too.
- COUNT_ONLY: A = (n_j - 1) alpha_ij, as if each co-observer duplicated the robot's own view.
- OWN_ONLY: A = 0, as if the robot were alone.
- STRENGTH_SUM: A = the co-observers' true summed alpha. One number per target, like the count,
  and the reward is the exact marginal contribution of the aligned surrogate `aligned_gain`.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import numpy.typing as npt

from looktogether.objective import marginal_contributions, one_hot
from looktogether.scene import SensingGame

FloatArray = npt.NDArray[np.float64]


class Feedback(StrEnum):
    EXACT = "exact"
    COUNT_ONLY = "count_only"
    OWN_ONLY = "own_only"
    STRENGTH_SUM = "strength_sum"


def rewards(game: SensingGame, profiles: npt.ArrayLike, feedback: Feedback) -> FloatArray:
    """(..., N) assignments -> (..., N) rewards under the given feedback model."""
    a = np.asarray(profiles, dtype=np.int64)
    match feedback:
        case Feedback.EXACT:
            return marginal_contributions(game, a)
        case Feedback.COUNT_ONLY:
            return count_only_rewards(game, a)
        case Feedback.OWN_ONLY:
            return own_only_rewards(game, a)
        case Feedback.STRENGTH_SUM:
            return strength_sum_rewards(game, a)


def watchers(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """(..., N) assignments -> (..., N) how many robots at each robot's target can see it, at
    least 1 so that a robot out of range still has a valid count."""
    a = np.asarray(profiles, dtype=np.int64)
    counts = (one_hot(a, game.n_targets) * game.sees).sum(axis=-2)
    return np.asarray(np.maximum(np.take_along_axis(counts, a, axis=-1), 1.0))


def count_only_rewards(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """Each robot assumes its co-observers duplicate its own measurement. Only robots that can
    see the target are counted."""
    a = np.asarray(profiles, dtype=np.int64)
    n = watchers(game, a)
    alpha = game.alpha[np.arange(game.n_robots), a]
    return np.asarray(game.weight[a] * (np.log1p(n * alpha) - np.log1p((n - 1) * alpha)))


def own_only_rewards(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """Each robot scores its own observation as if it were alone at its target."""
    a = np.asarray(profiles, dtype=np.int64)
    alpha = game.alpha[np.arange(game.n_robots), a]
    return np.asarray(game.weight[a] * np.log1p(alpha))


def strength_totals(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """(..., N) assignments -> (..., M) summed alpha of the robots at each target."""
    a = np.asarray(profiles, dtype=np.int64)
    return np.asarray(np.einsum("...ij,ij->...j", one_hot(a, game.n_targets), game.alpha))


def strength_sum_rewards(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """Each robot knows its co-observers' summed alpha and assumes their views align with its own.

    Robot i at target j earns w_j ln[1 + alpha_ij / (1 + A_-i)], with A_-i the co-observers'
    summed alpha: its marginal contribution to `aligned_gain`.
    """
    a = np.asarray(profiles, dtype=np.int64)
    total = np.take_along_axis(strength_totals(game, a), a, axis=-1)
    alpha = game.alpha[np.arange(game.n_robots), a]
    others = np.maximum(total - alpha, 0.0)
    return np.asarray(game.weight[a] * np.log1p(alpha / (1.0 + others)))


def aligned_gain(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """(..., N) assignments -> (...) the aligned surrogate G^(a) = sum_j w_j ln(1 + A_j).

    The team gain if every target's views were aligned. det(I + M) >= 1 + tr M for positive
    semidefinite M, so G^ never exceeds G, with equality when each target's views are aligned.
    """
    total = strength_totals(game, profiles)
    return np.asarray((game.weight * np.log1p(total)).sum(axis=-1))


def aligned_curvature(game: SensingGame) -> float:
    """Total curvature of G^: 1 - min_ij ln[(1 + A_j) / (1 + A_j - alpha_ij)] / ln(1 + alpha_ij).

    A_j sums alpha over every robot, the last-added marginal of (i, j) in the full set.
    """
    full = game.alpha.sum(axis=0)
    last = np.log1p(game.alpha / (1.0 + full - game.alpha))
    if not game.sees.any():
        return 0.0
    return float(1.0 - np.min(last[game.sees] / np.log1p(game.alpha[game.sees])))
