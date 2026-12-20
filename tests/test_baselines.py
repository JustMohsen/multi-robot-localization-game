"""The simple baselines the learners are judged against."""

from __future__ import annotations

import numpy as np

from looktogether import theory
from looktogether.baselines import best_replies, sequential_greedy, solo_best
from looktogether.ensemble import sample_games
from looktogether.equilibria import enumerate_game
from looktogether.feedback import Feedback, rewards
from looktogether.learners import GameTable
from looktogether.objective import curvature, marginal_contributions, team_gain
from looktogether.scene import SensingGame, swapped_scene


def games() -> list[SensingGame]:
    return sample_games(np.random.default_rng(11), per_shape=40, shapes=[(4, 3)])


def test_best_replies_settle_at_an_equilibrium() -> None:
    scenes = games()
    table = GameTable.build(scenes, Feedback.EXACT)
    start = np.random.default_rng(0).integers(0, 3, size=(len(scenes), 5, 4))
    path = best_replies(table, start, rounds=20)
    assert np.array_equal(path[0], table.index(start))
    assert np.array_equal(path[-1], path[-2])
    assert np.all(np.diff(table.shares_at(path), axis=0) >= -1e-12)
    for s, game in enumerate(scenes):
        assert np.all(enumerate_game(game).is_nash[path[-1, s]])


def test_best_replies_match_a_direct_replay() -> None:
    scenes = games()[:10]
    for feedback in Feedback:
        table = GameTable.build(scenes, feedback)
        start = np.stack([solo_best(g) for g in scenes])
        path = best_replies(table, start[:, None], rounds=2)
        for s, game in enumerate(scenes):
            a = start[s].copy()
            for t in (1, 2):
                for i in range(4):
                    trial = np.repeat(a[None], 3, axis=0)
                    trial[:, i] = np.arange(3)
                    a[i] = int(np.argmax(rewards(game, trial, feedback)[:, i]))
                assert path[t, s, 0] == table.index(a)


def test_solo_best_is_the_own_only_equilibrium() -> None:
    for game in games():
        result = enumerate_game(game, Feedback.OWN_ONLY)
        assert solo_best(game).tolist() in result.nash_profiles.tolist()


def test_sequential_greedy_adds_the_most_in_turn_and_meets_the_bound() -> None:
    for game in games():
        a = sequential_greedy(game)
        # The last robot sees everyone, so its choice is an exact best reply.
        trial = np.repeat(a[None], game.n_targets, axis=0)
        trial[:, -1] = np.arange(game.n_targets)
        assert int(np.argmax(marginal_contributions(game, trial)[:, -1])) == a[-1]
        share = float(team_gain(game, a)) / enumerate_game(game).optimal_gain
        assert share >= theory.curvature_bound(curvature(game)) - 1e-9


def test_best_replies_stay_in_the_swap() -> None:
    table = GameTable.build([swapped_scene()], Feedback.EXACT)
    path = best_replies(table, np.array([[[1, 0]]]), rounds=5)
    assert np.all(path == table.index([1, 0]))
