"""Closed forms for range sensing at one target.

A range measurement is scalar, so its information is rank one: I = s u u^T. At a target with
prior covariance P0, observer k alone adds ln(1 + alpha_k) with alpha_k = s_k u_k^T P0 u_k. Two
observers a and b overlap through gamma = sqrt(s_a s_b) u_a^T P0 u_b, and together add
ln[(1 + alpha_a)(1 + alpha_b) - gamma^2] (Sylvester's determinant identity).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def alpha(strength: float, direction: npt.ArrayLike, prior_cov: npt.ArrayLike) -> float:
    """alpha = s u^T P0 u: the information gain of one observer alone is ln(1 + alpha)."""
    u = np.asarray(direction, dtype=float)
    return float(strength * u @ np.asarray(prior_cov, dtype=float) @ u)


def overlap(
    strength_a: float,
    direction_a: npt.ArrayLike,
    strength_b: float,
    direction_b: npt.ArrayLike,
    prior_cov: npt.ArrayLike,
) -> float:
    """gamma = sqrt(s_a s_b) u_a^T P0 u_b: zero iff the views are orthogonal in the prior's metric."""
    ua = np.asarray(direction_a, dtype=float)
    ub = np.asarray(direction_b, dtype=float)
    return float(np.sqrt(strength_a * strength_b) * ua @ np.asarray(prior_cov, dtype=float) @ ub)


def pair_gain(alpha_a: float, alpha_b: float, gamma: float) -> float:
    """Log-det gain of two observers at one target: ln[(1 + alpha_a)(1 + alpha_b) - gamma^2]."""
    return float(np.log((1.0 + alpha_a) * (1.0 + alpha_b) - gamma**2))


def pair_shortfall(alpha_a: float, alpha_b: float, gamma: float) -> float:
    """How far the pair falls short of the sum of its parts; zero iff gamma = 0."""
    return float(-np.log1p(-(gamma**2) / ((1.0 + alpha_a) * (1.0 + alpha_b))))
