"""Robots with a wrong picture of their teammates.

A belief says what robot i thinks teammate k's range to target j would add: an information matrix
B[i, k, j]. Robot i then prices a target as if that were true,

    U^_i(a) = w_j ln(1 + s_ij u_ij' L^-1 u_ij),   L = Lambda_0j + sum_{k != i, a_k = j} B[i, k, j],

with its own range and the prior known. Every feedback model of `feedback` is one such belief.

Guarantee. Let kappa_i be the largest ratio U^_i / U_i over assignments divided by the smallest,
and kappa the largest kappa_i. A coarse correlated equilibrium of the believed game then has
E U_i(a) >= E U_i(a*_i, a_-i) / kappa under the true rewards: it is an approximate equilibrium.
Summing over robots and using the smoothness inequality of the curvature bound,
E G(a) >= [G(a*) - c E G(a)] / kappa, so E G(a) >= G(a*) / (kappa + c).

Believed strengths within [1/k, k] of the true ones give U^_i / U_i in [1/k, k], since L then lies
between Lambda / k and k Lambda and ln(1 + k x) <= k ln(1 + x). So kappa <= k^2, or k if every
error goes the same way.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from looktogether.feedback import Feedback
from looktogether.objective import logdet2, one_hot
from looktogether.scene import SensingGame

FloatArray = npt.NDArray[np.float64]


def true_belief(game: SensingGame) -> FloatArray:
    """(N, N, M, 2, 2) every robot knows every teammate's information."""
    shape = (game.n_robots, *game.information.shape)
    return np.broadcast_to(game.information, shape).copy()


def misjudged_strengths(game: SensingGame, factor: npt.ArrayLike) -> FloatArray:
    """Right directions, strengths off by `factor` (N, N, M): robot i's error about k at j."""
    f = np.asarray(factor, dtype=float)
    return np.asarray(true_belief(game) * f[..., None, None])


def misjudged_directions(game: SensingGame, angle: npt.ArrayLike) -> FloatArray:
    """Right strengths, lines of sight turned by `angle` (N, N, M), rad."""
    t = np.asarray(angle, dtype=float)
    u = game.direction
    turned = np.stack(
        [
            np.cos(t) * u[..., 0] - np.sin(t) * u[..., 1],
            np.sin(t) * u[..., 0] + np.cos(t) * u[..., 1],
        ],
        axis=-1,
    )
    return np.asarray(game.strength[..., None, None] * turned[..., None] * turned[..., None, :])


def feedback_belief(game: SensingGame, feedback: Feedback) -> FloatArray:
    """The belief behind each feedback model."""
    if feedback is Feedback.EXACT:
        return true_belief(game)
    own = np.broadcast_to(game.information[:, None], true_belief(game).shape)
    match feedback:
        case Feedback.COUNT_ONLY:
            return np.asarray(own * game.sees[None, :, :, None, None])
        case Feedback.OWN_ONLY:
            return np.zeros_like(own)
        case Feedback.STRENGTH_SUM:
            mine = np.where(game.sees, game.alpha, 1.0)[:, None]
            scale = game.alpha[None] / mine
            return np.asarray(own * scale[..., None, None])


def believed_rewards(
    game: SensingGame, profiles: npt.ArrayLike, belief: npt.ArrayLike
) -> FloatArray:
    """(P, N) assignments -> (P, N) rewards as each robot sees them under its belief."""
    a = np.asarray(profiles, dtype=np.int64)
    B = np.asarray(belief, dtype=float)
    chosen = one_hot(a, game.n_targets)
    out = np.empty(a.shape)
    rows = np.arange(len(a))
    for i in range(game.n_robots):
        others = chosen.copy()
        others[:, i] = 0.0
        j = a[:, i]
        L = (game.prior_info + np.einsum("pkj,kjab->pjab", others, B[i]))[rows, j]
        out[:, i] = game.weight[j] * (logdet2(L + game.information[i, j]) - logdet2(L))
    return out


def distortion(believed: npt.ArrayLike, true: npt.ArrayLike) -> float:
    """kappa from two (P, N) reward tables over every assignment. Rewards that are zero in truth,
    from targets out of range, are zero under any belief and don't count."""
    seen, real = np.asarray(believed, dtype=float), np.asarray(true, dtype=float)
    useful = real > 0
    ratio = np.divide(seen, real, out=np.ones_like(real), where=useful)
    high = np.where(useful, ratio, -np.inf).max(axis=0)
    low = np.where(useful, ratio, np.inf).min(axis=0)
    some = useful.any(axis=0)
    return float((high[some] / low[some]).max()) if some.any() else 1.0
