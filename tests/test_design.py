"""Utility design: the price-of-anarchy programs, their published values, and designed rewards."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from looktogether.design import (
    CountRule,
    count_rule_rewards,
    count_rule_shares,
    enumerate_count_rule,
    equal_share_rule,
    log_welfare,
    marginal_rule,
    optimal_rule,
    price_of_anarchy,
    price_of_anarchy_primal,
    total_curvature,
    triples,
)
from looktogether.equilibria import all_profiles, enumerate_game, nash_mask
from looktogether.feedback import Feedback, rewards
from looktogether.objective import curvature, pair_curvature, team_gain
from looktogether.scene import SensingGame, two_robot_example

ALIGNED, PERPENDICULAR = 0.0, np.pi / 2


# The programs, checked against each other and against published set-covering values.


@pytest.mark.parametrize("n", range(1, 9))
def test_reduced_triples_number_two_n_squared_plus_one(n: int) -> None:
    assert len(triples(n)) == 2 * n * n + 1


def test_reduced_dual_matches_the_primal() -> None:
    """Their Thm. 3 keeps only the triples I_R; the value must not change."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(2, 7))
        w = np.cumsum(rng.uniform(0.1, 1.0, n)) if rng.random() < 0.5 else rng.uniform(0.1, 2, n)
        f = rng.uniform(0.05, 1.0, n)
        assert price_of_anarchy(f, w) == pytest.approx(price_of_anarchy_primal(f, w), abs=1e-9)


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_set_covering_values(n: int) -> None:
    """W(j) = 1: marginal contribution earns 1/2 and equal shares n / (2n - 1)."""
    w = np.ones(n)
    assert price_of_anarchy(np.r_[1.0, np.zeros(n - 1)], w) == pytest.approx(0.5)
    assert price_of_anarchy(equal_share_rule(w), w) == pytest.approx(n / (2 * n - 1))


def test_optimal_set_covering_rule_tends_to_gairing() -> None:
    """The optimal rule's price of anarchy falls to 1 - 1/e, with f(2) -> (e - 2) / (e - 1)."""
    assert optimal_rule(np.ones(2)).price_of_anarchy == pytest.approx(2 / 3)
    design = optimal_rule(np.ones(12))
    assert design.price_of_anarchy == pytest.approx(1 - 1 / np.e, abs=1e-6)
    assert design.rule[1] == pytest.approx((np.e - 2) / (np.e - 1), abs=1e-4)


# Range sensing: w(j) = ln(1 + j s).


@pytest.mark.parametrize("strength", [0.1, 1.0, 9.0, 100.0])
@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_marginal_contribution_is_set_by_the_pair(strength: float, n: int) -> None:
    """Exactly 1 / (1 + c_2) at every team size, above the bound 1 / (1 + c) of the whole team."""
    w = log_welfare(strength, n)
    pair = total_curvature(w[:2])
    value = price_of_anarchy(marginal_rule(w), w)
    assert value == pytest.approx(1 / (1 + pair), abs=1e-9)
    assert value >= 1 / (1 + total_curvature(w)) - 1e-12


@pytest.mark.parametrize("strength", [0.1, 1.0, 9.0, 100.0])
@pytest.mark.parametrize("n", [2, 3, 6])
def test_optimal_rule_beats_the_standard_rules(strength: float, n: int) -> None:
    w = log_welfare(strength, n)
    design = optimal_rule(w)
    assert price_of_anarchy(design.rule, w) == pytest.approx(design.price_of_anarchy, abs=1e-7)
    assert design.rule[0] == pytest.approx(w[0])
    for rule in (marginal_rule(w), equal_share_rule(w)):
        assert design.price_of_anarchy >= price_of_anarchy(rule, w) - 1e-9


@pytest.mark.parametrize("n", range(2, 7))
def test_optimal_rule_never_pays_more_for_company(n: int) -> None:
    """Non-increasing in the count, so designed count-only rewards keep Milchtaich's guarantee."""
    shares = count_rule_shares(np.geomspace(1e-3, 1e4, 60), n, CountRule.OPTIMAL)
    assert np.all(np.diff(shares, axis=-1) <= 1e-9)


@pytest.mark.parametrize(
    ("strength", "n", "marginal", "equal", "optimal"),
    [
        (9.0, 2, 0.581, 0.735, 0.760),
        (9.0, 6, 0.581, 0.701, 0.722),
        (9.0, 20, 0.581, 0.669, 0.722),
        (0.1, 20, 0.920, 0.881, 0.948),
    ],
)
def test_program_values_quoted_in_the_paper(
    strength: float, n: int, marginal: float, equal: float, optimal: float
) -> None:
    w = log_welfare(strength, n)
    assert round(price_of_anarchy(marginal_rule(w), w), 3) == marginal
    assert round(price_of_anarchy(equal_share_rule(w), w), 3) == equal
    assert round(optimal_rule(w).price_of_anarchy, 3) == optimal


def test_interpolated_optimal_rule_is_accurate() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        alpha, n = float(np.exp(rng.uniform(np.log(1e-3), np.log(1e4)))), int(rng.integers(2, 7))
        exact = optimal_rule(log_welfare(alpha, n)).rule
        assert count_rule_shares(alpha, n, CountRule.OPTIMAL) == pytest.approx(exact, rel=1e-4)


def _single_target_ratio(
    values: np.ndarray, access: list[list[int]], w: np.ndarray, f: np.ndarray
) -> float:
    """Worst pure equilibrium over the optimum, each agent choosing one resource it can reach."""
    best, worst = -np.inf, np.inf
    for profile in itertools.product(*access):
        counts = np.bincount(profile, minlength=len(values))
        welfare = sum(v * w[c - 1] for v, c in zip(values, counts, strict=True) if c > 0)
        best = max(best, welfare)
        stable = all(
            values[r] * f[counts[r] - 1] >= values[q] * f[counts[q]] - 1e-12
            for i, r in enumerate(profile)
            for q in access[i]
            if q != r
        )
        if stable:
            worst = min(worst, welfare)
    return float(worst / best)


def test_programs_bound_single_target_games() -> None:
    """Our robots each pick one target, a special case of the programs' action sets."""
    rng = np.random.default_rng(5)
    for strength, n in [(1.0, 2), (9.0, 2), (9.0, 3)]:
        w = log_welfare(strength, n + 1)
        for f in (marginal_rule(w), equal_share_rule(w), np.r_[optimal_rule(w[:n]).rule, 0.0]):
            bound = price_of_anarchy(f[:n], w[:n])
            for _ in range(300):
                m = int(rng.integers(2, 5))
                values = rng.uniform(0.05, 1.0, m) ** 2
                access = [
                    sorted(rng.choice(m, size=int(rng.integers(1, m + 1)), replace=False).tolist())
                    for _ in range(n)
                ]
                assert _single_target_ratio(values, access, w, f) >= bound - 1e-9


# Designed count-only rewards on geometric scenes.


def test_marginal_rule_is_count_only_feedback(games: list[SensingGame]) -> None:
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        assert np.allclose(
            count_rule_rewards(game, profiles, CountRule.MARGINAL),
            rewards(game, profiles, Feedback.COUNT_ONLY),
        )


@pytest.mark.parametrize("rule", [CountRule.EQUAL_SHARE, CountRule.OPTIMAL])
def test_designed_count_only_always_has_an_equilibrium(
    games: list[SensingGame], rule: CountRule
) -> None:
    for game in games:
        table = count_rule_rewards(game, all_profiles(game.n_robots, game.n_targets), rule)
        assert nash_mask(table, game.n_targets).any()


def _designed_shares(game: SensingGame, rule: CountRule) -> np.ndarray:
    profiles = all_profiles(game.n_robots, game.n_targets)
    gain = team_gain(game, profiles)
    nash = nash_mask(count_rule_rewards(game, profiles, rule), game.n_targets)
    return np.asarray(gain[nash] / gain.max())


@pytest.mark.parametrize("rule", [CountRule.EQUAL_SHARE, CountRule.OPTIMAL])
def test_designed_rules_lift_blocking_and_double_up(rule: CountRule) -> None:
    """Paying more for company undoes blocking, and doubles up as own-only feedback does."""
    for strong in (3.0, 99.0):
        game = SensingGame.from_angles([[strong, 1.0], [0.01, 0.01]], [[0, 0], [0.7, 0.7]])
        assert _designed_shares(game, rule).min() == pytest.approx(1.0)
    aligned = _designed_shares(two_robot_example(ALIGNED), rule)
    assert aligned.min() == pytest.approx(2 * np.log(19) / (3 * np.log(10)))
    assert _designed_shares(two_robot_example(PERPENDICULAR), rule).min() == pytest.approx(1.0)


def test_identical_aligned_robots_have_only_optimal_equilibria() -> None:
    """Separable concave welfare: no single move improves, so the counts are optimal."""
    rng = np.random.default_rng(8)
    for n_robots, n_targets in [(2, 2), (3, 3), (4, 2), (5, 3)]:
        for _ in range(20):
            alpha = np.exp(rng.uniform(-2, 5, n_targets))
            game = SensingGame.from_angles(
                np.tile(alpha, (n_robots, 1)),
                np.zeros((n_robots, n_targets)),
                weight=np.exp(rng.uniform(-1.5, 1.5, n_targets)),
            )
            for feedback in (Feedback.EXACT, Feedback.COUNT_ONLY, Feedback.STRENGTH_SUM):
                assert enumerate_game(game, feedback).worst_nash_ratio == pytest.approx(1.0)


def test_equal_shares_overcrowd_identical_robots() -> None:
    """Two robots of strength 9 share target 1 while target 2 is worth up to ln19 / (2 ln10)."""
    light = np.log(19) / (2 * np.log(10)) - 1e-9
    game = SensingGame.from_angles(np.full((2, 2), 9.0), np.zeros((2, 2)), weight=[1.0, light])
    worst = enumerate_count_rule(game, CountRule.EQUAL_SHARE).worst_nash_ratio
    assert worst == pytest.approx(2 * np.log(19) / (2 * np.log(10) + np.log(19)))


def test_equal_shares_and_own_only_earn_one_over_n(games: list[SensingGame]) -> None:
    """Both bound a target's believed rewards by its value, and a move by the value alone / N."""
    for game in games:
        equal = enumerate_count_rule(game, CountRule.EQUAL_SHARE).worst_nash_ratio
        own = enumerate_game(game, Feedback.OWN_ONLY).worst_nash_ratio
        assert min(equal, own) >= 1 / game.n_robots - 1e-12


def _crowding_out(n_weak: int, strong: float, weak: float = 1e-3) -> SensingGame:
    """A strong robot and n_weak weak ones; target 2 is worth just more to the strong robot
    alone than its equal share of target 1 among n_weak + 1 robots."""
    share = np.log1p((n_weak + 1) * strong) / (n_weak + 1)
    strength = np.array([[strong, np.expm1(share * (1 + 1e-6))]] + [[weak, weak**2]] * n_weak)
    return SensingGame.from_angles(strength, np.zeros_like(strength))


@pytest.mark.parametrize("n_weak", [1, 2, 3, 4])
def test_weak_robots_crowd_out_a_strong_one(n_weak: int) -> None:
    """The guarantee 1/N is tight: the share tends to 1/(n_weak + 1) as the strong robot grows."""
    shares = []
    for strong in (1e2, 1e4, 1e8):
        result = enumerate_count_rule(_crowding_out(n_weak, strong), CountRule.EQUAL_SHARE)
        crowded = np.ravel_multi_index([1] + [0] * n_weak, (2,) * (n_weak + 1))
        assert result.is_nash[crowded]
        shares.append(result.worst_nash_ratio)
    assert np.all(np.diff(shares) < 0)
    assert 1 / (n_weak + 1) <= shares[-1] < 1 / (n_weak + 1) + 0.02


# Pair curvature: exact for count-based welfare, but not a bound for general geometry.


def test_pair_curvature_of_an_aligned_pair() -> None:
    game = SensingGame.from_angles([[9.0], [9.0]], [[0.0], [0.0]])
    assert pair_curvature(game) == pytest.approx(1 - np.log(19 / 10) / np.log(10))
    assert pair_curvature(game) == pytest.approx(curvature(game))


def test_pair_curvature_never_exceeds_total_curvature(games: list[SensingGame]) -> None:
    for game in games:
        assert pair_curvature(game) <= curvature(game) + 1e-12


def test_pair_curvature_does_not_bound_equilibria() -> None:
    """Three views can each overlap little in pairs and still crowd a target together."""
    game = SensingGame.from_angles(
        strength=[[1.0, 150.0], [3.0, 80.0], [1.5, 70.0]],
        angle=np.radians([[105.0, 45.0], [165.0, 170.0], [50.0, 120.0]]),
        weight=[1.0, 0.35],
    )
    result = enumerate_game(game)
    assert result.worst_nash_ratio < 1 / (1 + pair_curvature(game)) - 0.1
    assert result.worst_nash_ratio >= 1 / (1 + curvature(game))
