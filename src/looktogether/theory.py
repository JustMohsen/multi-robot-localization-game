"""Closed forms stated in the paper. Tests check each one against enumeration.

All scenes here use isotropic unit priors, so alpha = s and gamma^2 = s_a s_b cos^2(theta).
Angles are in radians. Functions are vectorized over numpy inputs; where a quantity does not
exist they return nan.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def curvature_bound(c: npt.ArrayLike) -> FloatArray:
    """Every coarse correlated equilibrium earns at least this share of the optimum: 1 / (1 + c)."""
    return np.asarray(1.0 / (1.0 + np.asarray(c, dtype=float)))


def aligned_pair_curvature(strength: npt.ArrayLike) -> FloatArray:
    """Curvature of two equal, aligned views at one target: 1 - ln[(1+2s)/(1+s)] / ln(1+s)."""
    s = np.asarray(strength, dtype=float)
    return np.asarray(1.0 - np.log((1 + 2 * s) / (1 + s)) / np.log1p(s))


def crossover_cos2(strength: npt.ArrayLike, weight_ratio: npt.ArrayLike) -> FloatArray:
    """Threshold on cos^2(theta) below which the second robot belongs at the heavier target.

    Two identical robots of strength s, targets weighted rho = w1 / w2, one robot already at
    target 1. The second joins it iff cos^2(theta) <= ((1+s)^2 / s^2) [1 - (1+s)^(-(rho-1)/rho)].
    """
    s = np.asarray(strength, dtype=float)
    rho = np.asarray(weight_ratio, dtype=float)
    return np.asarray((1 + s) ** 2 / s**2 * (1 - (1 + s) ** (-(rho - 1) / rho)))


def crossover_angle(strength: npt.ArrayLike, weight_ratio: npt.ArrayLike) -> FloatArray:
    """Angle theta* in [0, pi/2] beyond which the second robot joins: 0 if always, nan if never."""
    k = crossover_cos2(strength, weight_ratio)
    with np.errstate(invalid="ignore"):
        theta = np.arccos(np.sqrt(np.clip(k, 0.0, 1.0)))
    return np.asarray(np.where(k < 0, np.nan, theta))


def swap_threshold_cos2(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """The swap is an equilibrium iff cos^2(theta) >= (1 + W)(S - W) / (S W)."""
    S = np.asarray(strong, dtype=float)
    W = np.asarray(weak, dtype=float)
    return np.asarray((1 + W) * (S - W) / (S * W))


def swap_window(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """Largest misalignment at which the swapped assignment is still an equilibrium.

    nan when the swap is never an equilibrium, that is when S > W^2 + W.
    """
    k = swap_threshold_cos2(strong, weak)
    with np.errstate(invalid="ignore"):
        theta = np.arccos(np.sqrt(np.clip(k, 0.0, 1.0)))
    return np.asarray(np.where(k > 1, np.nan, theta))


def swap_ratio(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """The swapped equilibrium's share of the optimum: ln(1 + W) / ln(1 + S)."""
    return np.asarray(np.log1p(np.asarray(weak, dtype=float)) / np.log1p(strong))


def swap_curvature(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """Total curvature of the aligned swapped scene: 1 - ln[(1+S+W)/(1+S)] / ln(1+W).

    The minimum ratio is the weak view added last, which holds whenever S >= W.
    """
    S = np.asarray(strong, dtype=float)
    W = np.asarray(weak, dtype=float)
    return np.asarray(1.0 - np.log((1 + S + W) / (1 + S)) / np.log1p(W))


def tight_strong(weak: npt.ArrayLike) -> FloatArray:
    """S = W^2 + W: the boundary at which the aligned swap is a weak equilibrium."""
    W = np.asarray(weak, dtype=float)
    return np.asarray(W**2 + W)


def tight_curvature(weak: npt.ArrayLike) -> FloatArray:
    """Curvature of the boundary scene, c = ln(1 + W + W^2) / ln(1 + W) - 1.

    It increases from 0 to 1 as W goes from 0 to infinity, and the swap there earns exactly
    1 / (1 + c) of the optimum.
    """
    W = np.asarray(weak, dtype=float)
    return np.asarray(np.log1p(W + W**2) / np.log1p(W) - 1.0)


def own_only_ratio(n_robots: npt.ArrayLike, strength: npt.ArrayLike) -> FloatArray:
    """Limit share of the optimum when N aligned robots all chase the heaviest target.

    ln(1 + N s) / (N ln(1 + s)), reached as the heaviest target's extra weight goes to zero.
    """
    N = np.asarray(n_robots, dtype=float)
    s = np.asarray(strength, dtype=float)
    return np.asarray(np.log1p(N * s) / (N * np.log1p(s)))


def crowding_curvature_bound(n_robots: npt.ArrayLike, alpha_min: npt.ArrayLike) -> FloatArray:
    """Lower bound on total curvature with N >= 3 robots: 1 - ln(1 + 2/(N-2)) / ln(1 + alpha_min).

    In the plane the leverages of all observers of one target sum to at most 2, so some
    observation added last is worth at most ln(1 + 2/(N-2)), whatever the geometry.
    """
    N = np.asarray(n_robots, dtype=float)
    return np.asarray(1.0 - np.log1p(2.0 / (N - 2.0)) / np.log1p(alpha_min))


def pair_curvature(strength: npt.ArrayLike, angle: npt.ArrayLike) -> FloatArray:
    """Curvature of two equal views of strength s at one target, meeting at `angle`.

    The fraction of the second view lost to overlap: 2 - ln[(1+s)^2 - s^2 cos^2] / ln(1+s).
    """
    s = np.asarray(strength, dtype=float)
    cos2 = np.cos(np.asarray(angle, dtype=float)) ** 2
    return np.asarray(2.0 - np.log((1 + s) ** 2 - s**2 * cos2) / np.log1p(s))


def crossover_weight_ratio(strength: npt.ArrayLike, angle: npt.ArrayLike) -> FloatArray:
    """Weight ratio rho above which the second robot joins the first: 1 / (1 - c_theta).

    Equivalent to the crossover angle: the second robot doubles up iff rho (1 - c_theta) >= 1,
    with c_theta the curvature of the pair at that angle.
    """
    return np.asarray(1.0 / (1.0 - pair_curvature(strength, angle)))


def count_only_blocking_share(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """Share of the optimum when a weak robot blocks a target under count-only feedback.

    Two equally weighted targets, identity priors. Robot S adds `strong` at target 1 and 1 at
    target 2; robot W adds `weak` at both. W at target 1 and S at target 2 is a strict
    equilibrium of the count-only game, earning (ln 2 + ln(1+eps)) / (ln(1+A) + ln(1+eps)).
    """
    A = np.asarray(strong, dtype=float)
    eps = np.asarray(weak, dtype=float)
    return np.asarray((np.log(2.0) + np.log1p(eps)) / (np.log1p(A) + np.log1p(eps)))


def swap_barrier(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """Potential a robot gives up to leave the aligned swap: 2 ln(1 + W) - ln(1 + S + W).

    Under exact feedback a robot's reward changes by exactly the change in G, and the cheapest
    exit sends one robot to join the other. Zero at S = W^2 + W, where the swap is tight.
    """
    S = np.asarray(strong, dtype=float)
    W = np.asarray(weak, dtype=float)
    return np.asarray(2.0 * np.log1p(W) - np.log1p(S + W))


def swap_barrier_count_only(strong: npt.ArrayLike, weak: npt.ArrayLike) -> FloatArray:
    """The same exit under count-only feedback: ln(1 + W) - ln[(1 + 2S) / (1 + S)].

    The robot that moves to its strong target assumes the weak robot already there duplicates
    its own view, so it undervalues the move.
    """
    S = np.asarray(strong, dtype=float)
    W = np.asarray(weak, dtype=float)
    return np.asarray(np.log1p(W) - np.log((1.0 + 2.0 * S) / (1.0 + S)))
