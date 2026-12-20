"""The team objective G and the quantities derived from it.

G is a set function on robot-target observations. A selection is a 0/1 mask of shape (N, M); an
assignment (profile) is an int array of shape (N,) giving each robot's target, which corresponds
to a mask with exactly one 1 per row. Every function accepts leading batch dimensions, so whole
batches of profiles are evaluated at once.

    G(mask) = sum_j w_j [log det(Lambda_0j + sum_i mask_ij I_ij) - log det Lambda_0j]
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from looktogether.scene import SensingGame

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def logdet2(L: npt.ArrayLike) -> FloatArray:
    """Log-determinant of positive definite 2x2 matrices, shape (..., 2, 2) -> (...)."""
    A = np.asarray(L, dtype=float)
    return np.asarray(np.log(A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]))


def one_hot(profiles: npt.ArrayLike, n_targets: int) -> FloatArray:
    """(..., N) assignments -> (..., N, M) selection masks."""
    a = np.asarray(profiles, dtype=np.int64)
    return np.asarray(a[..., None] == np.arange(n_targets), dtype=float)


def target_information(game: SensingGame, mask: npt.ArrayLike) -> FloatArray:
    """(..., N, M) selection -> (..., M, 2, 2) posterior information Lambda_j."""
    m = np.asarray(mask, dtype=float)
    return np.asarray(game.prior_info + np.einsum("...ij,ijkl->...jkl", m, game.information))


def target_gains(game: SensingGame, mask: npt.ArrayLike) -> FloatArray:
    """(..., N, M) selection -> (..., M) weighted gain at each target."""
    gain = logdet2(target_information(game, mask)) - logdet2(game.prior_info)
    return np.asarray(game.weight * gain)


def set_gain(game: SensingGame, mask: npt.ArrayLike) -> FloatArray:
    """(..., N, M) selection -> (...) team gain G."""
    return np.asarray(target_gains(game, mask).sum(axis=-1))


def team_gain(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """(..., N) assignments -> (...) team gain G(a)."""
    return set_gain(game, one_hot(profiles, game.n_targets))


def marginal_contributions(game: SensingGame, profiles: npt.ArrayLike) -> FloatArray:
    """(..., N) assignments -> (..., N) marginal contributions U_i(a) = G(a) - G(a_-i).

    Only robot i's own target changes when it leaves, so U_i is the weighted log-det drop there.
    """
    a = np.asarray(profiles, dtype=np.int64)
    L = target_information(game, one_hot(a, game.n_targets))
    index = np.broadcast_to(a[..., None, None], (*a.shape, 2, 2))
    L_own = np.take_along_axis(L, index, axis=-3)
    I_own = game.information[np.arange(game.n_robots), a]
    return np.asarray(game.weight[a] * (logdet2(L_own) - logdet2(L_own - I_own)))


def curvature(game: SensingGame) -> float:
    """Total curvature c = 1 - min_e G(e | V minus e) / G({e}) over all N*M observations.

    G is separable across targets, so the last-added marginal of (i, j) only involves the other
    robots' observations of target j, and the weights cancel. Views out of range are worth zero
    either way and don't count; with no view at all c = 0.
    """
    if not game.sees.any():
        return 0.0
    full = target_information(game, np.ones((game.n_robots, game.n_targets)))
    last = logdet2(full) - logdet2(full - game.information)
    alone = np.log1p(game.alpha)
    return float(1.0 - np.min(last[game.sees] / alone[game.sees]))


def pair_curvature(game: SensingGame) -> float:
    """Total curvature restricted to one co-observer: 1 - min G((i,j) | {(k,j)}) / G({(i,j)}).

    The most a single other view of the same target can take from a view's value. It never
    exceeds the total curvature, and for two robots the two coincide.
    """
    if game.n_robots < 2:
        return 0.0
    info = game.information
    base = game.prior_info[None] + info
    gain = logdet2(base[:, None] + info[None]) - logdet2(base)[:, None]
    if not game.sees.any():
        return 0.0
    alone = np.where(game.sees, np.log1p(game.alpha), 1.0)
    ratio = np.where(game.sees, gain / alone, 1.0)
    others = ~np.eye(game.n_robots, dtype=bool)
    return float(1.0 - ratio[others].min())
