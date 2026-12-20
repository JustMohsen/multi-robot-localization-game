"""Robots that can't see every target: a view out of range is an observation worth nothing."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether import theory
from looktogether.beliefs import believed_rewards, distortion, feedback_belief
from looktogether.design import CountRule, count_rule_rewards
from looktogether.equilibria import all_profiles, nash_mask
from looktogether.estimator import epoch_ranges
from looktogether.feedback import Feedback, aligned_curvature, rewards
from looktogether.layouts import random_patrol
from looktogether.objective import curvature, pair_curvature, team_gain
from looktogether.patrol import Negotiation, blind_robots_sit_out, epoch_optimum, run_patrol
from looktogether.scene import RangeSensor, SensingGame


def blinkered(seed: int, hidden: float = 0.4) -> SensingGame:
    rng = np.random.default_rng(seed)
    strength = rng.uniform(0.5, 30, (4, 3)) * (rng.random((4, 3)) > hidden)
    return SensingGame.from_angles(
        strength, rng.uniform(0, np.pi, (4, 3)), weight=rng.uniform(0.5, 2, 3)
    )


def test_sensor_stops_at_its_range() -> None:
    sensor = RangeSensor(sigma_ref=0.3, range_ref=10.0, max_range=20.0)
    free = RangeSensor(sigma_ref=0.3, range_ref=10.0)
    assert sensor.strength(20.0) == free.strength(20.0)
    assert sensor.strength(20.01) == 0.0


@pytest.mark.parametrize("feedback", list(Feedback))
def test_models_pay_nothing_out_of_range_and_still_are_beliefs(feedback: Feedback) -> None:
    for seed in range(20):
        game = blinkered(seed)
        profiles = all_profiles(4, 3)
        paid = rewards(game, profiles, feedback)
        blind = ~game.sees[np.arange(4), profiles]
        assert np.all(paid[blind] == 0.0)
        assert np.all(paid[~blind] > 0.0)
        seen = believed_rewards(game, profiles, feedback_belief(game, feedback))
        np.testing.assert_allclose(seen, paid, rtol=1e-6, atol=1e-9)


def test_robots_out_of_range_are_not_counted() -> None:
    game = SensingGame.from_angles([[4.0, 1.0], [0.0, 1.0]], np.zeros((2, 2)))
    together, alone = np.array([0, 0]), np.array([0, 1])
    for pay in (
        lambda a: rewards(game, a, Feedback.COUNT_ONLY)[0],
        lambda a: count_rule_rewards(game, a, CountRule.EQUAL_SHARE)[0],
    ):
        assert pay(together) == pytest.approx(pay(alone))


def test_the_bounds_survive_a_limited_range() -> None:
    for seed in range(60):
        game = blinkered(seed)
        profiles = all_profiles(4, 3)
        gain, true = team_gain(game, profiles), rewards(game, profiles, Feedback.EXACT)
        c = curvature(game)
        assert 0.0 <= pair_curvature(game) <= c + 1e-12 <= 1.0 + 1e-12
        assert 0.0 <= aligned_curvature(game) <= 1.0
        floor = gain.max() * theory.curvature_bound(c)
        assert np.all(gain[nash_mask(true, 3)] >= floor - 1e-9)
        for feedback in Feedback:
            seen = rewards(game, profiles, feedback)
            floor = gain.max() / (distortion(seen, true) + c)
            assert np.all(gain[nash_mask(seen, 3)] >= floor - 1e-9)


def test_a_team_that_sees_nothing_has_nothing_to_lose() -> None:
    game = SensingGame.from_angles(np.zeros((2, 2)), np.zeros((2, 2)))
    assert curvature(game) == pair_curvature(game) == aligned_curvature(game) == 0.0
    true = rewards(game, all_profiles(2, 2), Feedback.EXACT)
    assert np.all(true == 0.0)
    assert distortion(true, true) == 1.0


def test_patrols_lose_views_but_keep_their_layout() -> None:
    free = random_patrol(np.random.default_rng(3), 4, 3)
    same = random_patrol(np.random.default_rng(3), 4, 3, max_range=1e3)
    short = random_patrol(np.random.default_rng(3), 4, 3, max_range=15.0)
    runs = [
        run_patrol(p, epoch_optimum, 5, np.random.default_rng(0), np.zeros(4, dtype=np.int64))
        for p in (free, same, short)
    ]
    np.testing.assert_array_equal(runs[0].information, runs[1].information)
    assert runs[2].trajectory_information[-1] <= runs[0].trajectory_information[-1]
    game = short.epoch_game(0, short.prior_information, None)
    middle = short.state_time(0)
    gap = np.linalg.norm(short.positions(middle)[:, None] - short.target_positions, axis=-1)
    np.testing.assert_array_equal(game.sees, gap <= 15.0)
    for j in range(3):
        taken = epoch_ranges(short, 0, np.full(4, j), np.ones(4))[j]
        assert (0 if taken is None else len(taken)) == 6 * game.sees[:, j].sum()


def test_blind_robots_hold_still_and_cost_the_rest_nothing() -> None:
    rng = np.random.default_rng(5)
    strength = np.array([[4.0, 1.0, 2.0], [0.0, 0.0, 0.0], [3.0, 0.0, 5.0]])
    game = SensingGame.from_angles(strength, rng.uniform(0, np.pi, (3, 3)))
    previous = np.array([0, 2, 0])
    _, choice = blind_robots_sit_out(epoch_optimum)(game, previous, rng)
    assert choice[1] == 2
    best = float(team_gain(game, all_profiles(3, 3)).max())
    assert float(team_gain(game, choice)) == pytest.approx(best)
    learn = blind_robots_sit_out(Negotiation(feedback=Feedback.EXACT))
    history, _ = learn(game, previous, rng)
    assert np.all(history[:, 1] == 2)
    nothing = SensingGame.from_angles(np.zeros((3, 3)), np.zeros((3, 3)))
    np.testing.assert_array_equal(learn(nothing, previous, rng)[1], previous)
    everyone = SensingGame.from_angles(strength + 1.0, np.zeros((3, 3)))
    a = learn(everyone, previous, np.random.default_rng(1))[0]
    b = Negotiation(feedback=Feedback.EXACT)(everyone, previous, np.random.default_rng(1))[0]
    np.testing.assert_array_equal(a, b)
