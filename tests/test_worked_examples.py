"""The numbers in the paper's worked examples, reproduced from the engine and from the closed forms."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether import theory
from looktogether.equilibria import enumerate_game
from looktogether.feedback import Feedback
from looktogether.objective import curvature, team_gain
from looktogether.scene import SensingGame, line_scene, swapped_scene, two_robot_example

ALIGNED, PERPENDICULAR = 0.0, np.pi / 2
BOTH_T1, SPLIT, BOTH_T2 = (0, 0), (0, 1), (1, 1)


# The two-robot example: s = 9, identity priors, weights (2, 1).


@pytest.mark.parametrize(
    ("angle", "profile", "expected"),
    [
        (ALIGNED, BOTH_T1, 2 * np.log(19)),
        (ALIGNED, SPLIT, 3 * np.log(10)),
        (ALIGNED, BOTH_T2, np.log(19)),
        (PERPENDICULAR, BOTH_T1, 2 * np.log(100)),
        (PERPENDICULAR, SPLIT, 3 * np.log(10)),
        (PERPENDICULAR, BOTH_T2, np.log(19)),
    ],
)
def test_two_robot_table(angle: float, profile: tuple[int, int], expected: float) -> None:
    assert float(team_gain(two_robot_example(angle), profile)) == pytest.approx(expected)


def test_two_robot_table_rounded() -> None:
    aligned, perp = two_robot_example(ALIGNED), two_robot_example(PERPENDICULAR)
    assert round(float(team_gain(aligned, BOTH_T1)), 2) == 5.89
    assert round(float(team_gain(perp, BOTH_T1)), 2) == 9.21
    assert round(float(team_gain(aligned, SPLIT)), 2) == 6.91
    assert round(float(team_gain(aligned, BOTH_T2)), 2) == 2.94


def test_second_robot_marginals() -> None:
    """Aligned: the second robot adds 1.28 at target 1 but 2.30 alone at target 2."""
    aligned = two_robot_example(ALIGNED)
    gain_one = 2 * np.log(10)
    assert float(team_gain(aligned, BOTH_T1)) - gain_one == pytest.approx(1.28, abs=5e-3)
    assert np.log(10) == pytest.approx(2.30, abs=5e-3)
    perp = two_robot_example(PERPENDICULAR)
    assert float(team_gain(perp, BOTH_T1)) - gain_one == pytest.approx(4.61, abs=5e-3)


@pytest.mark.parametrize("angle", [ALIGNED, PERPENDICULAR])
def test_identical_robots_have_only_optimal_equilibria(angle: float) -> None:
    result = enumerate_game(two_robot_example(angle))
    assert result.worst_nash_ratio == pytest.approx(1.0)


def test_crossover_angle() -> None:
    theta_star = float(theory.crossover_angle(9.0, 2.0))
    assert np.degrees(theta_star) == pytest.approx(23.25, abs=5e-3)
    below = enumerate_game(two_robot_example(theta_star - np.radians(0.5)))
    above = enumerate_game(two_robot_example(theta_star + np.radians(0.5)))
    assert sorted(set(below.optimum.tolist())) == [0, 1]
    assert tuple(above.optimum) == BOTH_T1
    assert tuple(above.nash_profiles[0]) == BOTH_T1
    assert len(above.nash_profiles) == 1


# Curvature.


def test_aligned_pair_curvature() -> None:
    pair = SensingGame.from_angles(strength=[[9.0], [9.0]], angle=[[0.0], [0.0]])
    assert curvature(pair) == pytest.approx(float(theory.aligned_pair_curvature(9.0)))
    assert round(curvature(pair), 2) == 0.72


def test_perpendicular_pair_has_zero_curvature() -> None:
    pair = SensingGame.from_angles(strength=[[9.0], [9.0]], angle=[[0.0], [np.pi / 2]])
    assert curvature(pair) == pytest.approx(0.0, abs=1e-12)


def test_weak_sensors_are_nearly_additive() -> None:
    c = [float(theory.aligned_pair_curvature(s)) for s in (1.0, 0.1, 0.01, 0.001)]
    assert all(np.diff(c) < 0)
    assert c[-1] < 1e-3


# The swapped equilibrium: S = 19, W = 4, all views aligned.


def test_swapped_scene() -> None:
    result = enumerate_game(swapped_scene())
    assert result.optimal_gain == pytest.approx(2 * np.log(20))
    assert round(result.optimal_gain, 2) == 5.99
    assert result.worst_nash_gain == pytest.approx(2 * np.log(5))
    assert round(result.worst_nash_gain, 2) == 3.22
    assert round(result.worst_nash_ratio, 2) == 0.54
    assert {tuple(p) for p in result.nash_profiles} == {(0, 1), (1, 0)}


def test_swapped_scene_curvature() -> None:
    c = curvature(swapped_scene())
    assert c == pytest.approx(float(theory.swap_curvature(19.0, 4.0)))
    assert round(c, 2) == 0.89
    assert round(float(theory.curvature_bound(c)), 2) == 0.53


def test_swapped_window() -> None:
    window = float(theory.swap_window(19.0, 4.0))
    assert np.degrees(window) == pytest.approx(6.59, abs=5e-3)
    inside = enumerate_game(swapped_scene(misalignment=window - np.radians(0.05)))
    outside = enumerate_game(swapped_scene(misalignment=window + np.radians(0.05)))
    assert (1, 0) in {tuple(p) for p in inside.nash_profiles}
    assert {tuple(p) for p in outside.nash_profiles} == {(0, 1)}
    assert outside.worst_nash_ratio == pytest.approx(1.0)


def test_wider_window_for_a_milder_swap() -> None:
    """S = 8, W = 3: the swap earns 63% and survives 24 degrees of misalignment."""
    window = float(theory.swap_window(8.0, 3.0))
    assert np.degrees(window) == pytest.approx(24.09, abs=5e-3)
    assert round(float(theory.swap_ratio(8.0, 3.0)), 2) == 0.63
    inside = enumerate_game(swapped_scene(8.0, 3.0, window - np.radians(0.1)))
    assert inside.worst_nash_ratio == pytest.approx(float(theory.swap_ratio(8.0, 3.0)))


def test_swap_needs_strong_below_w_squared_plus_w() -> None:
    weak = 4.0
    below = enumerate_game(swapped_scene(19.9, weak))
    above = enumerate_game(swapped_scene(20.1, weak))
    assert below.worst_nash_ratio < 1.0
    assert above.worst_nash_ratio == pytest.approx(1.0)
    assert np.isnan(theory.swap_window(20.1, weak))


def test_line_scene_realizes_swapped_scene() -> None:
    line = line_scene().game()
    np.testing.assert_allclose(line.alpha, [[19.0, 4.0], [4.0, 19.0]], rtol=1e-12)
    a, b = enumerate_game(line), enumerate_game(swapped_scene())
    np.testing.assert_allclose(a.gain, b.gain, rtol=1e-12)
    np.testing.assert_array_equal(a.is_nash, b.is_nash)


# Feedback models on the two-robot example.


@pytest.mark.parametrize(
    ("feedback", "angle", "share"),
    [
        (Feedback.EXACT, ALIGNED, 1.0),
        (Feedback.EXACT, PERPENDICULAR, 1.0),
        (Feedback.COUNT_ONLY, ALIGNED, 1.0),
        (Feedback.COUNT_ONLY, PERPENDICULAR, 3 * np.log(10) / (2 * np.log(100))),
        (Feedback.OWN_ONLY, ALIGNED, 2 * np.log(19) / (3 * np.log(10))),
        (Feedback.OWN_ONLY, PERPENDICULAR, 1.0),
        (Feedback.STRENGTH_SUM, ALIGNED, 1.0),
        (Feedback.STRENGTH_SUM, PERPENDICULAR, 3 * np.log(10) / (2 * np.log(100))),
    ],
)
def test_feedback_table(feedback: Feedback, angle: float, share: float) -> None:
    result = enumerate_game(two_robot_example(angle), feedback)
    assert result.worst_nash_ratio == pytest.approx(share)
    assert result.best_nash_ratio == pytest.approx(share)


def test_feedback_table_rounded() -> None:
    perp_count = enumerate_game(two_robot_example(PERPENDICULAR), Feedback.COUNT_ONLY)
    aligned_own = enumerate_game(two_robot_example(ALIGNED), Feedback.OWN_ONLY)
    assert round(perp_count.worst_nash_ratio, 2) == 0.75
    assert round(aligned_own.worst_nash_ratio, 2) == 0.85


# Own-observation collapse.


def _herding_scene(n_robots: int, strength: float, extra_weight: float) -> SensingGame:
    """N identical robots, all views aligned, M = N targets, target 1 slightly heavier."""
    weight = np.ones(n_robots)
    weight[0] += extra_weight
    return SensingGame.from_angles(
        strength=np.full((n_robots, n_robots), strength),
        angle=np.zeros((n_robots, n_robots)),
        weight=weight,
    )


def test_own_only_collapse_closed_form() -> None:
    assert round(float(theory.own_only_ratio(10, 9.0)), 2) == 0.20


@pytest.mark.parametrize("n_robots", [2, 3, 4, 5])
def test_own_only_collapse_matches_enumeration(n_robots: int) -> None:
    eps = 1e-6
    result = enumerate_game(_herding_scene(n_robots, 9.0, eps), Feedback.OWN_ONLY)
    assert {tuple(p) for p in result.nash_profiles} == {(0,) * n_robots}
    assert result.worst_nash_ratio == pytest.approx(
        float(theory.own_only_ratio(n_robots, 9.0)), rel=1e-5
    )
    exact = enumerate_game(_herding_scene(n_robots, 9.0, eps))
    assert exact.worst_nash_ratio >= 0.5


# Count-only blocking: a weak robot holds a target the strong robot undervalues.


@pytest.mark.parametrize("strong", [3.0, 9.0, 99.0, 999.0])
@pytest.mark.parametrize("misalignment", [0.0, 0.7, np.pi / 2])
def test_count_only_blocking(strong: float, misalignment: float) -> None:
    weak = 0.01
    game = SensingGame.from_angles(
        strength=[[strong, 1.0], [weak, weak]],
        angle=[[0.0, 0.0], [misalignment, misalignment]],
    )
    count = enumerate_game(game, Feedback.COUNT_ONLY)
    assert (1, 0) in {tuple(p) for p in count.nash_profiles}
    assert count.optimal_gain == pytest.approx(np.log1p(strong) + np.log1p(weak))
    assert count.worst_nash_ratio == pytest.approx(
        float(theory.count_only_blocking_share(strong, weak))
    )
    assert enumerate_game(game).worst_nash_ratio >= 0.5


def test_count_only_blocking_falls_below_half() -> None:
    assert round(float(theory.count_only_blocking_share(99.0, 0.0)), 2) == 0.15
