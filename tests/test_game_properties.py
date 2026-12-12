"""Properties the analysis rests on, checked on random geometric scenes.

Each test names the result in the paper it supports.
"""

from __future__ import annotations

import numpy as np
import pytest

from looktogether import theory
from looktogether.equilibria import all_profiles, enumerate_game
from looktogether.feedback import Feedback, rewards
from looktogether.objective import (
    curvature,
    marginal_contributions,
    set_gain,
    team_gain,
)
from looktogether.scene import SensingGame, random_scene, swapped_scene, two_robot_example

TOL = 1e-9


def test_gain_is_normalized_monotone_submodular(games: list[SensingGame]) -> None:
    """Lemma 1."""
    rng = np.random.default_rng(2)
    for game in games:
        shape = (game.n_robots, game.n_targets)
        assert float(set_gain(game, np.zeros(shape))) == 0.0
        for _ in range(50):
            Y = rng.random(shape) < 0.5
            X = Y & (rng.random(shape) < 0.5)
            free = np.argwhere(~Y)
            if len(free) == 0:
                continue
            e = np.zeros(shape, dtype=bool)
            e[tuple(free[rng.integers(len(free))])] = True
            gain_x = float(set_gain(game, X | e) - set_gain(game, X))
            gain_y = float(set_gain(game, Y | e) - set_gain(game, Y))
            assert gain_y >= -TOL
            assert gain_x >= gain_y - TOL


def test_marginal_contribution_matches_definition(games: list[SensingGame]) -> None:
    """U_i(a) = G(a) - G(a_-i), with robot i removed from the selection."""
    rng = np.random.default_rng(3)
    for game in games:
        a = rng.integers(game.n_targets, size=game.n_robots)
        mask = np.eye(game.n_targets)[a]
        U = marginal_contributions(game, a)
        for i in range(game.n_robots):
            without = mask.copy()
            without[i] = 0
            assert U[i] == pytest.approx(float(set_gain(game, mask) - set_gain(game, without)))


def test_unilateral_switch_changes_reward_by_change_in_gain(games: list[SensingGame]) -> None:
    """Proposition (exact potential): U_i(a'_i, a_-i) - U_i(a) = G(a'_i, a_-i) - G(a)."""
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        U = marginal_contributions(game, profiles)
        G = team_gain(game, profiles)
        lookup = {tuple(p): k for k, p in enumerate(profiles.tolist())}
        for k, a in enumerate(profiles.tolist()):
            for i in range(game.n_robots):
                for target in range(game.n_targets):
                    b = list(a)
                    b[i] = target
                    m = lookup[tuple(b)]
                    assert U[m, i] - U[k, i] == pytest.approx(G[m] - G[k], abs=1e-10)


def test_rewards_never_exceed_team_gain(games: list[SensingGame]) -> None:
    """Valid utility: sum_i U_i(a) <= G(a)."""
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        total = marginal_contributions(game, profiles).sum(axis=-1)
        assert np.all(total <= team_gain(game, profiles) + TOL)


def test_smoothness_inequality(games: list[SensingGame]) -> None:
    """Theorem (curvature): sum_i U_i(a*_i, a_-i) >= G(a*) - c G(a) for every pair a, a*."""
    for game in games:
        c = curvature(game)
        profiles = all_profiles(game.n_robots, game.n_targets)
        G = team_gain(game, profiles)
        for star, a_star in enumerate(profiles):
            # Row k, column i: profile k with robot i switched to a*_i.
            mixed = np.repeat(profiles[:, None, :], game.n_robots, axis=1)
            idx = np.arange(game.n_robots)
            mixed[:, idx, idx] = a_star
            U_dev = marginal_contributions(game, mixed)[:, idx, idx].sum(axis=-1)
            assert np.all(U_dev >= G[star] - c * G - TOL)


def test_every_equilibrium_meets_the_curvature_bound(games: list[SensingGame]) -> None:
    """Theorem (curvature), pure equilibria: G(a) >= G(a*) / (1 + c) >= G(a*) / 2."""
    for game in games:
        result = enumerate_game(game)
        bound = float(theory.curvature_bound(curvature(game)))
        assert result.worst_nash_ratio >= bound - TOL
        assert bound >= 0.5


@pytest.mark.parametrize("weak", [0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 50.0])
def test_curvature_bound_is_tight_for_aligned_range_sensors(weak: float) -> None:
    """Theorem (tightness): at S = W^2 + W the swap earns exactly G(a*) / (1 + c)."""
    game = swapped_scene(float(theory.tight_strong(weak)), weak)
    c = curvature(game)
    assert c == pytest.approx(float(theory.tight_curvature(weak)), rel=1e-10)
    result = enumerate_game(game)
    assert result.worst_nash_ratio == pytest.approx(float(theory.curvature_bound(c)), rel=1e-10)


def test_swap_curvature_closed_form() -> None:
    for strong in (1.0, 3.0, 8.0, 19.0, 50.0):
        for weak in (0.5, 1.0, 3.0):
            if strong >= weak:
                assert curvature(swapped_scene(strong, weak)) == pytest.approx(
                    float(theory.swap_curvature(strong, weak)), rel=1e-12
                )


def test_count_only_always_has_an_equilibrium(games: list[SensingGame]) -> None:
    """Proposition (count-only): a singleton congestion game with player-specific payoffs."""
    for game in games:
        assert enumerate_game(game, Feedback.COUNT_ONLY).is_nash.any()


def test_count_only_rewards_fall_with_crowding(games: list[SensingGame]) -> None:
    """Robot 0's count-only reward at a target never rises as k more robots join it."""
    for game in games:
        for target in range(game.n_targets):
            elsewhere = (target + 1) % game.n_targets
            crowd = np.full((game.n_robots, game.n_robots), elsewhere)
            crowd[:, 0] = target
            for k in range(game.n_robots):
                crowd[k, 1 : k + 1] = target
            r = rewards(game, crowd, Feedback.COUNT_ONLY)[:, 0]
            assert np.all(np.diff(r) <= TOL)


def test_own_only_equilibria_are_dominant_choices(games: list[SensingGame]) -> None:
    """Proposition (own-only): each robot's best target ignores everyone else."""
    for game in games:
        best = np.argmax(game.weight * np.log1p(game.alpha), axis=1)
        result = enumerate_game(game, Feedback.OWN_ONLY)
        assert {tuple(p) for p in result.nash_profiles} == {tuple(best)}


def test_crowding_pushes_curvature_to_one() -> None:
    """Proposition (crowding), on random scenes with 3 to 12 robots."""
    rng = np.random.default_rng(4)
    for n_robots in range(3, 13):
        for _ in range(10):
            game = random_scene(rng, n_robots, 2).game()
            bound = float(theory.crowding_curvature_bound(n_robots, game.alpha.min()))
            assert curvature(game) >= bound - TOL


@pytest.mark.parametrize("strength", [1.0, 9.0, 50.0])
@pytest.mark.parametrize("weight_ratio", [1.2, 2.0, 5.0])
def test_crossover_decides_optimum_and_equilibria(strength: float, weight_ratio: float) -> None:
    """Proposition (crossover): both at target 1 is optimal iff cos^2 <= K, and every
    equilibrium is optimal."""
    K = float(theory.crossover_cos2(strength, weight_ratio))
    for theta in np.linspace(0.0, np.pi / 2, 19):
        if abs(np.cos(theta) ** 2 - K) < 1e-6:
            continue
        result = enumerate_game(two_robot_example(theta, strength, weight_ratio))
        both_at_1 = tuple(result.optimum) == (0, 0)
        assert both_at_1 == (np.cos(theta) ** 2 < K)
        assert result.worst_nash_ratio == pytest.approx(1.0)


@pytest.mark.parametrize("strength", [1.0, 9.0, 100.0])
def test_crossover_weight_ratio_inverts_crossover_angle(strength: float) -> None:
    for rho in (1.1, 1.5, 2.0, 3.0):
        theta = float(theory.crossover_angle(strength, rho))
        if np.isfinite(theta) and theta > 0:
            assert float(theory.crossover_weight_ratio(strength, theta)) == pytest.approx(rho)
    assert float(theory.pair_curvature(strength, 0.0)) == pytest.approx(
        float(theory.aligned_pair_curvature(strength))
    )
    assert float(theory.crossover_weight_ratio(strength, np.pi / 2)) == pytest.approx(1.0)
