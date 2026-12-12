"""Strength-sum feedback: the aligned surrogate, its potential, and its efficiency guarantee."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from looktogether import theory
from looktogether.equilibria import all_profiles, enumerate_game
from looktogether.feedback import (
    Feedback,
    aligned_curvature,
    aligned_gain,
    rewards,
    strength_sum_rewards,
)
from looktogether.objective import marginal_contributions, team_gain
from looktogether.scene import SensingGame


def _aligned_game(rng: np.random.Generator, n_robots: int, n_targets: int) -> SensingGame:
    """Random strengths, every robot's view of a target along the same line (mod pi)."""
    strength = rng.uniform(0.2, 20.0, size=(n_robots, n_targets))
    base = rng.uniform(0, np.pi, size=n_targets)
    flip = rng.integers(0, 2, size=(n_robots, n_targets)) * np.pi
    return SensingGame.from_angles(
        strength, base[None, :] + flip, weight=rng.uniform(0.5, 2, n_targets)
    )


def test_strength_sum_is_exact_when_views_align() -> None:
    """With aligned views the summed strength is all a robot needs."""
    rng = np.random.default_rng(1)
    for n, m in [(2, 2), (3, 2), (4, 3)]:
        game = _aligned_game(rng, n, m)
        profiles = all_profiles(n, m)
        assert np.allclose(
            strength_sum_rewards(game, profiles), marginal_contributions(game, profiles)
        )
        assert np.allclose(aligned_gain(game, profiles), team_gain(game, profiles))


def test_aligned_gain_is_an_exact_potential(games: list[SensingGame]) -> None:
    """A unilateral switch changes the switcher's reward by exactly the change in G^."""
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        reward = rewards(game, profiles, Feedback.STRENGTH_SUM)
        potential = aligned_gain(game, profiles)
        stride = game.n_targets ** np.arange(game.n_robots - 1, -1, -1)
        for i, k in itertools.product(range(game.n_robots), range(game.n_targets)):
            moved = np.arange(len(profiles)) + (k - profiles[:, i]) * stride[i]
            assert np.allclose(
                reward[moved, i] - reward[:, i], potential[moved] - potential, atol=1e-12
            )


def test_aligned_gain_sits_between_half_and_all_of_the_gain(games: list[SensingGame]) -> None:
    """G^ <= G, since det(I + M) >= 1 + tr M; and G^ >= G / 2, since det(I + M) <= (1 + tr M / 2)^2."""
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        gain, aligned = team_gain(game, profiles), aligned_gain(game, profiles)
        assert np.all(aligned <= gain + 1e-12)
        assert np.all(aligned >= 0.5 * gain - 1e-12)


def test_strength_sum_never_overstates_a_contribution(games: list[SensingGame]) -> None:
    """Aligned co-observers are the worst case, so the reward is a lower bound on U_i."""
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        assert np.all(
            strength_sum_rewards(game, profiles) <= marginal_contributions(game, profiles) + 1e-12
        )


def test_aligned_curvature_matches_its_definition(games: list[SensingGame]) -> None:
    """1 - min_e [G^(V) - G^(V - e)] / G^({e}), evaluated on sets of observations."""
    for game in games[:10]:
        full = game.alpha.sum(axis=0)
        ratios = [
            np.log((1 + full[j]) / (1 + full[j] - game.alpha[i, j])) / np.log1p(game.alpha[i, j])
            for i in range(game.n_robots)
            for j in range(game.n_targets)
        ]
        assert aligned_curvature(game) == pytest.approx(1 - min(ratios))


def test_strength_sum_equilibria_meet_their_bound(games: list[SensingGame]) -> None:
    """Theorem (strength sum): every equilibrium earns rho / (1 + c^) >= 1/4 of the optimum."""
    for game in games:
        result = enumerate_game(game, Feedback.STRENGTH_SUM)
        profiles = result.profiles
        rho = aligned_gain(game, profiles).max() / result.optimal_gain
        bound = rho / (1 + aligned_curvature(game))
        assert 0.5 - 1e-12 <= rho <= 1 + 1e-12
        assert result.worst_nash_ratio >= bound - 1e-9
        assert bound >= 0.25


@pytest.mark.parametrize("strong", [3.0, 9.0, 99.0])
@pytest.mark.parametrize("misalignment", [0.0, 0.7, np.pi / 2])
def test_strength_sum_lifts_count_only_blocking(strong: float, misalignment: float) -> None:
    """The blocking scene of the count-only proposition: S sees that W is weak and moves in."""
    weak = 0.01
    game = SensingGame.from_angles(
        strength=[[strong, 1.0], [weak, weak]], angle=[[0.0, 0.0], [misalignment, misalignment]]
    )
    result = enumerate_game(game, Feedback.STRENGTH_SUM)
    assert (1, 0) not in {tuple(p) for p in result.nash_profiles}
    assert result.worst_nash_ratio > float(theory.count_only_blocking_share(strong, weak))
    assert result.worst_nash_ratio >= 0.5


def test_strength_sum_is_optimal_on_the_herding_scene() -> None:
    """Own-only feedback collapses here; aligned identical robots are exactly what G^ assumes."""
    n = 5
    weight = np.ones(n)
    weight[0] += 1e-6
    game = SensingGame.from_angles(np.full((n, n), 9.0), np.zeros((n, n)), weight=weight)
    assert enumerate_game(game, Feedback.STRENGTH_SUM).worst_nash_ratio == pytest.approx(1.0)
