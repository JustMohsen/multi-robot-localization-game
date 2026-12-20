"""Robots with a wrong picture of their teammates."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether.beliefs import (
    believed_rewards,
    distortion,
    feedback_belief,
    misjudged_directions,
    misjudged_strengths,
    true_belief,
)
from looktogether.ensemble import sample_games
from looktogether.equilibria import all_profiles, nash_mask
from looktogether.feedback import Feedback, rewards
from looktogether.objective import curvature, team_gain
from looktogether.scene import SensingGame, swapped_scene


def games() -> list[SensingGame]:
    return sample_games(np.random.default_rng(21), per_shape=12, shapes=[(2, 3), (4, 2), (4, 3)])


@pytest.mark.parametrize("feedback", list(Feedback))
def test_every_feedback_model_is_a_belief(feedback: Feedback) -> None:
    for game in games():
        profiles = all_profiles(game.n_robots, game.n_targets)
        seen = believed_rewards(game, profiles, feedback_belief(game, feedback))
        np.testing.assert_allclose(seen, rewards(game, profiles, feedback), rtol=1e-6, atol=1e-9)


def test_no_error_is_the_true_belief() -> None:
    game = games()[0]
    shape = (game.n_robots, game.n_robots, game.n_targets)
    np.testing.assert_allclose(misjudged_strengths(game, np.ones(shape)), true_belief(game))
    np.testing.assert_allclose(misjudged_directions(game, np.zeros(shape)), true_belief(game))
    np.testing.assert_allclose(misjudged_directions(game, np.full(shape, np.pi)), true_belief(game))


@pytest.mark.parametrize("k", [1.5, 4.0, 30.0])
@pytest.mark.parametrize(("low", "high", "power"), [(-1, 1, 2), (0, 1, 1), (-1, 0, 1)])
def test_strength_errors_bound_the_distortion_and_the_loss(
    k: float, low: int, high: int, power: int
) -> None:
    rng = np.random.default_rng(22)
    for game in games():
        profiles = all_profiles(game.n_robots, game.n_targets)
        size = (game.n_robots, game.n_robots, game.n_targets)
        factor = k ** rng.uniform(low, high, size=size)
        seen = believed_rewards(game, profiles, misjudged_strengths(game, factor))
        kappa = distortion(seen, rewards(game, profiles, Feedback.EXACT))
        assert kappa <= k**power * (1 + 1e-6)
        gain = team_gain(game, profiles)
        equilibria = gain[nash_mask(seen, game.n_targets)]
        assert np.all(equilibria >= gain.max() / (kappa + curvature(game)) - 1e-9)


def test_any_belief_meets_the_distortion_bound() -> None:
    rng = np.random.default_rng(23)
    for game in games():
        profiles = all_profiles(game.n_robots, game.n_targets)
        gain, true = team_gain(game, profiles), rewards(game, profiles, Feedback.EXACT)
        size = (game.n_robots, game.n_robots, game.n_targets)
        beliefs = [feedback_belief(game, f) for f in Feedback]
        beliefs.append(misjudged_directions(game, rng.uniform(-np.pi / 2, np.pi / 2, size=size)))
        for belief in beliefs:
            seen = believed_rewards(game, profiles, belief)
            floor = gain.max() / (distortion(seen, true) + curvature(game))
            assert np.all(gain[nash_mask(seen, game.n_targets)] >= floor - 1e-9)


def test_overestimated_teammates_keep_ever_worse_swaps() -> None:
    """Robots that overrate teammates k times stay in the swap while S <= W + k W^2. With
    k W^2 = 4 the swap's share shrinks like 1 / sqrt(k), so no constant guarantee survives."""
    shares = []
    for k in (1e2, 1e4, 1e6):
        weak = 2 / np.sqrt(k)
        game = swapped_scene(strong=(weak + k * weak**2) * (1 - 1e-6), weak=weak)
        profiles = all_profiles(2, 2)
        seen = believed_rewards(game, profiles, misjudged_strengths(game, np.full((2, 2, 2), k)))
        gain = team_gain(game, profiles)
        assert nash_mask(seen, 2)[2]  # assignment (1, 0), the swap
        shares.append(gain[2] / gain.max())
    np.testing.assert_allclose(np.divide(shares[:-1], shares[1:]), 10, rtol=0.1)
