"""Utility design for count-based welfare (Paccagnan, Chandan and Marden 2020, Part I).

A resource of value v shared by j agents is worth v w(j), and a distribution rule f pays each of
them v f(j). Over every game with at most n agents and arbitrary action sets, the price of
anarchy of pure equilibria is 1 / W*, from a linear program (their Thm. 2):

    W* = max_theta  sum w(b+x) theta(a,x,b)
         s.t.       sum [a f(a+x) - b f(a+x+1)] theta(a,x,b) >= 0
                    sum w(a+x) theta(a,x,b) = 1,  theta >= 0,

over the triples I = {(a,x,b) >= 0 : 1 <= a+x+b <= n}, with f(0) = w(0) = f(n+1) = w(n+1) = 0.
Its dual needs only the triples I_R with a x b = 0 or a+x+b = n (their Thm. 3):

    W* = min_{lam >= 0, mu} mu  s.t.  w(b+x) - mu w(a+x) + lam [a f(a+x) - b f(a+x+1)] <= 0,

and fixing lam = 1 with f free gives the optimal rule (their Thm. 4):

    min_{f, f(1) >= 1, mu} mu  s.t.  w(b+x) - mu w(a+x) + a f(a+x) - b f(a+x+1) <= 0,

whose price of anarchy is 1 / mu. Arrays here hold w(1..n) and f(1..n); index j-1 is j agents.

For range sensing, n identical robots with aligned views at a target of weight v add
v ln(1 + j s), so w(j) = ln(1 + j s) and marginal contribution is f(j) = w(j) - w(j-1).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from looktogether.equilibria import DEFAULT_TOL, Enumeration, all_profiles, nash_mask
from looktogether.objective import one_hot, team_gain
from looktogether.scene import SensingGame

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def triples(n: int, reduced: bool = True) -> IntArray:
    """(K, 3) triples (a, x, b): all of I, or the reduced set I_R of size 2 n^2 + 1."""
    grid = np.indices((n + 1, n + 1, n + 1)).reshape(3, -1).T
    total = grid.sum(axis=1)
    keep = (total >= 1) & (total <= n)
    if reduced:
        keep &= (grid.prod(axis=1) == 0) | (total == n)
    return np.asarray(grid[keep], dtype=np.int64)


def _solve(name: str, **program: Any) -> tuple[FloatArray, float]:
    """Run one linear program with HiGHS; return its solution and value, or fail loudly."""
    result = linprog(method="highs", **program)
    if result.status != 0 or result.x is None or result.fun is None:
        raise RuntimeError(f"{name} program failed: {result.message}")
    return np.asarray(result.x, dtype=float), float(result.fun)


def _padded(values: npt.ArrayLike) -> FloatArray:
    """w(1..n) -> w(0..n+1), zero at both ends."""
    v = np.asarray(values, dtype=float)
    return np.concatenate([[0.0], v, [0.0]])


def _coefficients(
    f: npt.ArrayLike, w: npt.ArrayLike, reduced: bool
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per triple: w(b+x), w(a+x) and a f(a+x) - b f(a+x+1)."""
    fp, wp = _padded(f), _padded(w)
    n = len(wp) - 2
    a, x, b = triples(n, reduced).T
    return wp[b + x], wp[a + x], a * fp[a + x] - b * fp[a + x + 1]


def price_of_anarchy(f: npt.ArrayLike, w: npt.ArrayLike) -> float:
    """Exact price of anarchy of rule f for welfare basis w, from the reduced dual program."""
    f_arr = np.asarray(f, dtype=float)
    if f_arr[0] <= 0:
        return 0.0
    gain, base, slack = _coefficients(f_arr, w, reduced=True)
    # variables (lam, mu): minimize mu s.t. lam * slack - mu * base <= -gain
    _, mu = _solve(
        "price-of-anarchy",
        c=[0.0, 1.0],
        A_ub=np.column_stack([slack, -base]),
        b_ub=-gain,
        bounds=[(0, None), (None, None)],
    )
    return 1.0 / mu


def price_of_anarchy_primal(f: npt.ArrayLike, w: npt.ArrayLike) -> float:
    """The same value from the primal program over every triple; slower, used as a check."""
    f_arr = np.asarray(f, dtype=float)
    if f_arr[0] <= 0:
        return 0.0
    gain, base, slack = _coefficients(f_arr, w, reduced=False)
    _, value = _solve(
        "primal",
        c=-gain,
        A_ub=-slack[None, :],
        b_ub=[0.0],
        A_eq=base[None, :],
        b_eq=[1.0],
        bounds=(0, None),
    )
    return 1.0 / -value


@dataclass(frozen=True)
class Design:
    """An optimal rule, scaled so that f(1) = w(1), and its price of anarchy."""

    rule: FloatArray
    price_of_anarchy: float


def optimal_rule(w: npt.ArrayLike) -> Design:
    """The rule with the best price of anarchy for welfare basis w (their Thm. 4).

    Their program bounds f(1) >= 1 for a basis with w(1) = 1, so w is first scaled to that;
    the triple (0, 0, 1) then forces f(1) >= w(1) anyway. The price of anarchy does not depend
    on the scale of w or f, and the optimum is returned scaled so that a lone agent earns w(1).
    """
    w_arr = np.asarray(w, dtype=float)
    n = len(w_arr)
    wp = _padded(w_arr / w_arr[0])
    a, x, b = triples(n).T
    # variables f(1..n), mu; row k: a f(a+x) - b f(a+x+1) - mu w(a+x) <= -w(b+x)
    rows = np.zeros((len(a), n + 1))
    k = np.arange(len(a))
    own, nxt = a + x, a + x + 1
    has_own = (own >= 1) & (own <= n)
    has_next = nxt <= n
    np.add.at(rows, (k[has_own], own[has_own] - 1), a[has_own])
    np.add.at(rows, (k[has_next], nxt[has_next] - 1), -b[has_next])
    rows[:, n] = -wp[a + x]
    bounds = [(1.0, None)] + [(None, None)] * (n - 1) + [(None, None)]
    cost = np.zeros(n + 1)
    cost[n] = 1.0
    solution, mu = _solve("design", c=cost, A_ub=rows, b_ub=-wp[b + x], bounds=bounds)
    f = solution[:n]
    return Design(rule=np.asarray(f * w_arr[0] / f[0]), price_of_anarchy=1.0 / mu)


def log_welfare(strength: float, n: int) -> FloatArray:
    """w(j) = ln(1 + j s), j = 1..n: j aligned views of strength s at one target."""
    return np.asarray(np.log1p(strength * np.arange(1, n + 1)))


def marginal_rule(w: npt.ArrayLike) -> FloatArray:
    """f(j) = w(j) - w(j-1): each agent is paid what it adds when it arrives last."""
    w_arr = np.asarray(w, dtype=float)
    return np.asarray(np.diff(w_arr, prepend=0.0))


def equal_share_rule(w: npt.ArrayLike) -> FloatArray:
    """f(j) = w(j) / j: the agents split the resource's value evenly."""
    w_arr = np.asarray(w, dtype=float)
    return np.asarray(w_arr / np.arange(1, len(w_arr) + 1))


def total_curvature(w: npt.ArrayLike) -> float:
    """Total curvature of count-based welfare with up to n agents: 1 - [w(n) - w(n-1)] / w(1)."""
    w_arr = np.asarray(w, dtype=float)
    last = w_arr[-1] - (w_arr[-2] if len(w_arr) > 1 else 0.0)
    return float(1.0 - last / w_arr[0])


# Count-only feedback under a designed rule. A count-only robot believes its target is worth
# w_j ln(1 + n alpha_ij) with n robots on it; the rule decides how much of that it is paid.


class CountRule(StrEnum):
    MARGINAL = "marginal"
    EQUAL_SHARE = "equal_share"
    OPTIMAL = "optimal"


OPTIMAL_GRID = np.geomspace(1e-4, 1e5, 451)
"""Strengths at which the optimal rule is solved; between them it is interpolated in log alpha."""


@cache
def _optimal_ratios(n: int) -> FloatArray:
    """(len(OPTIMAL_GRID), n) the optimal rule for w(j) = ln(1 + j alpha), divided by w(1)."""
    rows = []
    for alpha in OPTIMAL_GRID:
        w = log_welfare(float(alpha), n)
        rows.append(optimal_rule(w).rule / w[0])
    return np.asarray(rows)


def count_rule_shares(alpha: npt.ArrayLike, n: int, rule: CountRule) -> FloatArray:
    """(..., n) payments f(1..n) for w(j) = ln(1 + j alpha), one row per strength.

    The optimal rule depends on the team size n, the largest count it must price.
    """
    a = np.asarray(alpha, dtype=float)[..., None]
    j = np.arange(1, n + 1)
    welfare = np.log1p(j * a)
    match rule:
        case CountRule.MARGINAL:
            return np.asarray(np.diff(welfare, axis=-1, prepend=0.0))
        case CountRule.EQUAL_SHARE:
            return np.asarray(welfare / j)
        case CountRule.OPTIMAL:
            table = _optimal_ratios(n)
            x = np.log(np.clip(a[..., 0], OPTIMAL_GRID[0], OPTIMAL_GRID[-1]))
            grid = np.log(OPTIMAL_GRID)
            ratio = np.stack([np.interp(x, grid, table[:, k]) for k in range(n)], axis=-1)
            return np.asarray(welfare[..., :1] * ratio)


def count_rule_rewards(game: SensingGame, profiles: npt.ArrayLike, rule: CountRule) -> FloatArray:
    """(..., N) assignments -> (..., N) rewards w_j f_ij(n_j) under count-only beliefs.

    MARGINAL reproduces count-only feedback; the other rules redistribute the same belief.
    """
    a = np.asarray(profiles, dtype=np.int64)
    n_robots = game.n_robots
    counts = np.take_along_axis(one_hot(a, game.n_targets).sum(axis=-2), a, axis=-1)
    shares = count_rule_shares(game.alpha, n_robots, rule)  # (N, M, n)
    paid = shares[np.arange(n_robots), a, counts.astype(np.int64) - 1]
    return np.asarray(game.weight[a] * paid)


def enumerate_count_rule(
    game: SensingGame, rule: CountRule, tol: float = DEFAULT_TOL
) -> Enumeration:
    """Equilibria of the count-only game paid by `rule`, all scored by the true G."""
    profiles = all_profiles(game.n_robots, game.n_targets)
    table = count_rule_rewards(game, profiles, rule)
    return Enumeration(profiles, team_gain(game, profiles), nash_mask(table, game.n_targets, tol))
