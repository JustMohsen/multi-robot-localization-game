"""Learners: the simulator against the exact chain, and the claims of the learning section."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether import theory
from looktogether.equilibria import all_profiles, nash_mask
from looktogether.feedback import Feedback, rewards
from looktogether.learners import (
    GameTable,
    LogLinear,
    SampleExperimentation,
    committed,
    first_hit,
    learn,
    learn_online,
    log_linear_hitting_time,
    most_played,
)
from looktogether.objective import curvature, marginal_contributions, team_gain
from looktogether.scene import SensingGame, swapped_scene, two_robot_example

SWAP, OPTIMUM, BOTH_AT_1 = 2, 1, 0
"""Profile indices in the two-robot, two-target swapped scene: (1, 0), (0, 1), (0, 0)."""


def test_table_indexing_round_trips(games: list[SensingGame]) -> None:
    game = games[-1]
    table = GameTable.build([game], Feedback.EXACT)
    profiles = all_profiles(game.n_robots, game.n_targets)
    index = table.index(profiles)
    assert np.array_equal(index, np.arange(len(profiles)))
    assert np.array_equal(table.profiles(index), profiles)
    assert table.share.max() == pytest.approx(1.0)


def test_table_rejects_mixed_shapes(games: list[SensingGame]) -> None:
    shapes = {(g.n_robots, g.n_targets) for g in games}
    assert len(shapes) > 1
    with pytest.raises(ValueError, match="same shape"):
        GameTable.build(games, Feedback.EXACT)


@pytest.mark.parametrize(
    ("feedback", "temperature", "rounds"),
    [(Feedback.EXACT, 0.05, 2000), (Feedback.COUNT_ONLY, 0.1, 4000)],
)
def test_log_linear_simulation_matches_exact_chain(
    feedback: Feedback, temperature: float, rounds: int
) -> None:
    """Mean rounds to first play the optimum from the swap, simulated vs solved exactly."""
    table = GameTable.build([swapped_scene()], feedback)
    learner = LogLinear(temperature=temperature, exploration=0.05)
    target = table.share >= 1 - 1e-12
    exact = log_linear_hitting_time(table.reward[0], 2, learner, SWAP, target[0])
    history = learn(table, learner, rounds, 1500, np.random.default_rng(3), start=(1, 0))
    hit = first_hit(history, target)
    assert np.all(np.isfinite(hit))
    standard_error = hit.std() / np.sqrt(hit.size)
    assert abs(hit.mean() - exact) < 4 * standard_error


def test_swap_barriers_match_rewards() -> None:
    """The cost of leaving the swap, in nats, under each feedback model."""
    for strong, weak in [(19.0, 4.0), (8.0, 4.0), (5.0, 1.0)]:
        game = swapped_scene(strong, weak)
        profiles = np.array([[1, 0], [0, 0]])
        exact = rewards(game, profiles, Feedback.EXACT)[:, 0]
        count = rewards(game, profiles, Feedback.COUNT_ONLY)[:, 0]
        assert exact[0] - exact[1] == pytest.approx(theory.swap_barrier(strong, weak))
        assert count[0] - count[1] == pytest.approx(theory.swap_barrier_count_only(strong, weak))
        gains = team_gain(game, profiles)
        assert gains[0] - gains[1] == pytest.approx(theory.swap_barrier(strong, weak))
    weak = np.array([0.5, 1.0, 4.0, 10.0])
    assert theory.swap_barrier(theory.tight_strong(weak), weak) == pytest.approx(0.0, abs=1e-12)


def test_canonical_swap_barriers() -> None:
    """The numbers quoted in the learning section."""
    exact = float(theory.swap_barrier(19.0, 4.0))
    count = float(theory.swap_barrier_count_only(19.0, 4.0))
    optimum = 2 * np.log(20.0)
    assert exact == pytest.approx(0.0408, abs=5e-5)  # Q: 0.041 nats
    assert count == pytest.approx(0.9416, abs=5e-5)  # Q: 0.94 nats
    assert count / exact == pytest.approx(23.1, abs=0.05)  # Q: 23 times deeper
    assert exact / optimum == pytest.approx(0.0068, abs=5e-5)  # Q: 0.7% of the optimum
    assert count / optimum == pytest.approx(0.157, abs=5e-4)  # Q: 16% of the optimum


def test_escape_time_grows_with_the_barrier() -> None:
    """For a barrier deep against tau, d ln h / d(1/tau) -> Delta (normalized units)."""
    table = GameTable.build([swapped_scene()], Feedback.COUNT_ONLY)
    target = table.share[0] >= 1 - 1e-12
    barrier = float(theory.swap_barrier_count_only(19.0, 4.0)) / (2 * np.log(20.0))
    taus = np.array([0.04, 0.03])
    h = np.array(
        [
            log_linear_hitting_time(
                table.reward[0], 2, LogLinear(temperature=t, exploration=1e-4), SWAP, target
            )
            for t in taus
        ]
    )
    slope = float(np.diff(np.log(h))[0] / np.diff(1 / taus)[0])
    assert slope == pytest.approx(barrier, rel=0.05)


@pytest.mark.parametrize("angle", [0.0, 15.0, 60.0, 90.0])
def test_log_linear_settles_on_the_optimum(angle: float) -> None:
    """Two-robot example: at low temperature the team commits to the optimum."""
    table = GameTable.build([two_robot_example(np.radians(angle))], Feedback.EXACT)
    learner = LogLinear(temperature=0.01, exploration=0.05)
    history = learn(table, learner, 1000, 400, np.random.default_rng(4))
    final = committed(table, history, 50)
    assert np.mean(table.share[0, final] >= 1 - 1e-12) > 0.97


def test_log_linear_leaves_the_swap_for_the_optimum() -> None:
    table = GameTable.build([swapped_scene()], Feedback.EXACT)
    learner = LogLinear(temperature=0.01, exploration=0.05)
    history = learn(table, learner, 2000, 400, np.random.default_rng(5), start=(1, 0))
    assert np.mean(committed(table, history, 50) == OPTIMUM) > 0.97


@pytest.mark.parametrize("feedback", [Feedback.EXACT, Feedback.COUNT_ONLY])
def test_sample_experimentation_settles_at_an_equilibrium(
    games: list[SensingGame], feedback: Feedback
) -> None:
    """Theorem 3.3 of Marden et al. (2009), in its regime: rare experiments, long phases."""
    learner = SampleExperimentation(
        exploration=0.01, phase_length=400, tolerance=0.002, inertia=0.5
    )
    rng = np.random.default_rng(6)
    at_nash = []
    for shape in sorted({(g.n_robots, g.n_targets) for g in games}):
        table = GameTable.build([g for g in games if (g.n_robots, g.n_targets) == shape], feedback)
        history = learn(table, learner, 16000, 10, rng)
        final = committed(table, history, learner.phase_length)
        for s in range(table.n_games):
            nash = nash_mask(table.reward[s], table.n_targets, tol=learner.tolerance)
            at_nash.append(nash[final[s]])
    assert np.mean(at_nash) > 0.97


def test_sample_experimentation_leaks_out_of_a_shallow_swap() -> None:
    """At eps = 0.05 the partner's experiments make the swap's exit look profitable."""
    table = GameTable.build([swapped_scene()], Feedback.EXACT)
    learner = SampleExperimentation(
        exploration=0.05, phase_length=400, tolerance=0.005, inertia=0.5
    )
    history = learn(table, learner, 8000, 200, np.random.default_rng(7), start=(1, 0))
    assert np.mean(committed(table, history, 400) == OPTIMUM) > 0.95


def test_sample_experimentation_holds_the_swap_under_count_only() -> None:
    table = GameTable.build([swapped_scene()], Feedback.COUNT_ONLY)
    learner = SampleExperimentation(
        exploration=0.05, phase_length=400, tolerance=0.005, inertia=0.5
    )
    history = learn(table, learner, 8000, 200, np.random.default_rng(8), start=(1, 0))
    assert np.mean(committed(table, history, 400) == SWAP) > 0.95


def test_leak_thresholds() -> None:
    """A robot at the swap prefers its strong target, in expectation over its partner's
    experiments, iff eps >= (Delta + delta) / (Delta + Gamma)."""
    delta = 0.005
    thresholds = {}
    for feedback in (Feedback.EXACT, Feedback.COUNT_ONLY):
        table = GameTable.build([swapped_scene()], feedback)
        u = table.reward[0, :, 0]  # robot A, by profile index
        barrier = u[SWAP] - u[BOTH_AT_1]
        gain = u[OPTIMUM] - u[3]
        thresholds[feedback] = (barrier + delta) / (barrier + gain)
    assert thresholds[Feedback.EXACT] == pytest.approx(0.025, abs=5e-4)  # Q: 2.5%
    assert thresholds[Feedback.COUNT_ONLY] == pytest.approx(0.29, abs=5e-3)  # Q: 29%


def test_bad_equilibria_are_shallow(games: list[SensingGame]) -> None:
    """Proposition: sum_i [U_i(a) - U_i(a*_i, a_-i)] <= (1 + c) G(a) - G(a*) at every equilibrium."""
    for game in games:
        profiles = all_profiles(game.n_robots, game.n_targets)
        U = marginal_contributions(game, profiles)
        G = team_gain(game, profiles)
        best = profiles[int(np.argmax(G))]
        c = curvature(game)
        for a in profiles[nash_mask(U, game.n_targets)]:
            toward = np.tile(a, (game.n_robots, 1))
            toward[np.arange(game.n_robots), np.arange(game.n_robots)] = best
            u_toward = marginal_contributions(game, toward)[
                np.arange(game.n_robots), np.arange(game.n_robots)
            ]
            slack = float(np.sum(marginal_contributions(game, a) - u_toward))
            assert slack <= (1 + c) * float(team_gain(game, a)) - G.max() + 1e-9


def test_tight_swap_is_weak_toward_the_optimum() -> None:
    """At S = W^2 + W the bound holds with equality, so each robot is indifferent to a*_i."""
    for weak in (0.5, 1.0, 4.0):
        game = swapped_scene(float(theory.tight_strong(weak)), weak)
        U = marginal_contributions(game, np.array([[1, 0], [0, 0], [1, 1]]))
        assert U[0, 0] == pytest.approx(U[1, 0])
        assert U[0, 1] == pytest.approx(U[2, 1])


@pytest.mark.parametrize("feedback", [Feedback.EXACT, Feedback.OWN_ONLY])
def test_online_learning_plays_what_the_table_plays(
    games: list[SensingGame], feedback: Feedback
) -> None:
    """Computing rewards as they are needed changes nothing: same generator, same play, same
    commitment."""
    learner = LogLinear(temperature=0.01, exploration=0.2)
    for game in games[::5]:
        table = GameTable.build([game], feedback)
        optimum = float(team_gain(game, all_profiles(game.n_robots, game.n_targets)).max())
        for start in (None, np.zeros(game.n_robots, dtype=np.int64)):
            tabled = learn(table, learner, 300, 1, np.random.default_rng(5), start=start)
            online = learn_online(
                game, feedback, learner, 300, np.random.default_rng(5), optimum, start=start
            )
            assert np.array_equal(table.profiles(tabled[:, 0, 0]), online)
            choice = committed(table, tabled, 50)[0, 0]
            assert np.array_equal(table.profiles(choice), most_played(online[-50:]))


def test_rewards_in_nats_learn_like_normalized_ones_at_the_scaled_temperature() -> None:
    game = swapped_scene()
    normalized = GameTable.build([game], Feedback.EXACT)
    nats = GameTable.build([game], Feedback.EXACT, normalize=False)
    optimum = float(nats.reward.max() / normalized.reward.max())
    assert np.allclose(nats.reward, optimum * normalized.reward)
    assert np.array_equal(nats.share, normalized.share)
    a, b = (
        learn(table, LogLinear(temperature=tau, exploration=0.1), 300, 20, np.random.default_rng(3))
        for table, tau in ((normalized, 0.05), (nats, 0.05 * optimum))
    )
    assert np.array_equal(a, b)
