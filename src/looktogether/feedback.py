"""What each robot scores: three feedback models.

They differ only in what a robot assumes about the views of the robots that share its target:
their directions and their strengths.

- EXACT: the true marginal contribution G(a) - G(a_-i).
- COUNT_ONLY: the robot's gain if each of the n_j - 1 co-observers duplicated its own view,
  w_j ln[(1 + n_j alpha_ij) / (1 + (n_j - 1) alpha_ij)]. Full overlap.
- OWN_ONLY: w_j ln(1 + alpha_ij), as if the robot were alone. No overlap.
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


def count_only_rewards(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """Each robot assumes its co-observers duplicate its own measurement."""
    a = np.asarray(profiles, dtype=np.int64)
    counts = one_hot(a, game.n_targets).sum(axis=-2)
    n = np.take_along_axis(counts, a, axis=-1)
    alpha = game.alpha[np.arange(game.n_robots), a]
    return np.asarray(game.weight[a] * (np.log1p(n * alpha) - np.log1p((n - 1) * alpha)))


def own_only_rewards(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """Each robot scores its own observation as if it were alone at its target."""
    a = np.asarray(profiles, dtype=np.int64)
    alpha = game.alpha[np.arange(game.n_robots), a]
    return np.asarray(game.weight[a] * np.log1p(alpha))
