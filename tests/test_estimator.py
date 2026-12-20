"""The estimator check: simulated ranges against the predicted information."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether.estimator import (
    Ranges,
    curvature_loss,
    epoch_ranges,
    gauss_newton,
    information_at,
    monte_carlo,
    simulate,
    track,
    track_in_loop,
)
from looktogether.patrol import (
    Motion,
    Patrol,
    PatrolRobot,
    PatrolRun,
    epoch_optimum,
    herding_patrol,
    run_patrol,
)
from looktogether.patrol import Path as PatrolPath
from looktogether.scene import RangeSensor, Robot, Scene, Target

SENSOR = RangeSensor(sigma_ref=1.0 / 3.0, range_ref=10.0)


def _one_range(alpha: float, prior_std: float, distance: float = 10.0) -> Ranges:
    """One range of strength alpha / prior_std^2 from `distance` west of the origin."""
    sensor = RangeSensor(sigma_ref=prior_std / np.sqrt(alpha), range_ref=distance, exponent=0.0)
    return Ranges.from_sensors([(-distance, 0.0)], [sensor])


def test_information_at_the_prior_mean_is_the_games() -> None:
    robots = ((-10.0, 0.0), (3.0, -8.0))
    scene = Scene(
        robots=tuple(Robot(position=p, sensor=SENSOR) for p in robots),
        targets=(Target(position=(0.0, 0.0), prior_cov=((1.0, 0.0), (0.0, 1.0))),),
    )
    ranges = Ranges.from_sensors(robots, [SENSOR, SENSOR])
    expected = scene.game().information[:, 0].sum(axis=0)
    assert np.allclose(information_at((0.0, 0.0), ranges), expected)


def test_gauss_newton_recovers_noise_free_targets() -> None:
    ranges = Ranges.from_sensors([(-10.0, 0.0), (0.0, -10.0), (7.0, 7.0)], [SENSOR] * 3)
    truth = np.array([[0.8, -0.5], [-1.5, 1.2]])
    z = simulate(truth, ranges, np.zeros((2, 3)))
    estimate = gauss_newton((0.0, 0.0), np.eye(2) * 1e-9, ranges, z)
    assert np.allclose(estimate.mean, truth, atol=1e-6)
    assert estimate.iterations < 50


def test_small_priors_match_the_prediction() -> None:
    """Far from the target the ranges are linear: no loss, and the estimator is honest."""
    c = monte_carlo(
        (0.0, 0.0), np.eye(2) * 0.01**2, _one_range(9.0, 0.01), 20000, np.random.default_rng(1)
    )
    assert abs(c.loss) < 1e-3
    lo, hi = c.nees_band()
    assert lo <= c.mean_nees <= hi
    assert c.reported_gain == pytest.approx(c.predicted_gain, abs=1e-4)


@pytest.mark.parametrize("ratio", [0.01, 0.03, 0.1])
def test_curvature_loss_predicts_the_monte_carlo(ratio: float) -> None:
    alpha, distance = 100.0, 10.0
    c = monte_carlo(
        (0.0, 0.0),
        np.eye(2) * (ratio * distance) ** 2,
        _one_range(alpha, ratio * distance, distance),
        40000,
        np.random.default_rng(2),
    )
    assert c.loss == pytest.approx(
        float(curvature_loss(alpha, ratio * distance, distance)), rel=0.2
    )


def test_curvature_loss_holds_for_an_elliptical_prior() -> None:
    """Only the spread across the view bends the range."""
    along, across, distance = 0.4, 0.8, 10.0
    c = monte_carlo(
        (0.0, 0.0),
        np.diag([along**2, across**2]),
        _one_range(9.0, along, distance),
        100000,
        np.random.default_rng(8),
    )
    assert c.loss == pytest.approx(float(curvature_loss(9.0, along, distance, across)), rel=0.2)


def test_large_priors_make_the_estimator_overconfident() -> None:
    c = monte_carlo(
        (0.0, 0.0), np.eye(2) * 1.0, _one_range(100.0, 1.0), 20000, np.random.default_rng(3)
    )
    assert c.loss > 0.4
    assert c.mean_nees > c.nees_band()[1]
    assert c.mean_nees == pytest.approx(2.8, abs=0.1)


def test_opposed_views_cancel_the_curvature() -> None:
    """A tangential offset lengthens both ranges alike, so their difference keeps no bias."""
    rng = np.random.default_rng(4)
    one = monte_carlo(
        (0.0, 0.0), np.eye(2), Ranges.from_sensors([(-10.0, 0.0)], [SENSOR]), 40000, rng
    )
    opposed = Ranges.from_sensors([(-10.0, 0.0), (10.0, 0.0)], [SENSOR, SENSOR])
    two = monte_carlo((0.0, 0.0), np.eye(2), opposed, 40000, rng)
    assert two.loss < 0.2 * one.loss


def test_a_robot_that_stands_still_takes_the_games_ranges() -> None:
    patrol = Patrol(
        robots=(
            PatrolRobot(path=PatrolPath(waypoints=((-12.0, 3.0),)), sensor=SENSOR, slew_rate=1.0),
            PatrolRobot(path=PatrolPath(waypoints=((5.0, -9.0),)), sensor=SENSOR, slew_rate=1.0),
        ),
        targets=(
            Target(position=(0.0, 0.0), prior_cov=((1.0, 0.0), (0.0, 1.0))),
            Target(position=(-6.0, -6.0), prior_cov=((2.0, 0.3), (0.3, 1.0))),
        ),
        epoch=6.0,
    )
    heading = np.array([0.4, -2.0])
    game = patrol.epoch_game(1, patrol.prior_information, heading)
    dwell = patrol.dwell(1, heading)
    for assignment in ([0, 0], [0, 1], [1, 0]):
        a = np.array(assignment)
        ranges = epoch_ranges(patrol, 1, a, dwell[np.arange(2), a])
        for j, r in enumerate(ranges):
            expected = game.information[a == j, j].sum(axis=0)
            got = np.zeros((2, 2)) if r is None else information_at(patrol.target_positions[j], r)
            assert np.allclose(got, expected)


@pytest.fixture(scope="module")
def short_patrol() -> tuple[Patrol, PatrolRun]:
    patrol = herding_patrol()
    return patrol, run_patrol(patrol, epoch_optimum, 3, np.random.default_rng(0))


def test_tracking_the_patrol_realizes_the_prediction(
    short_patrol: tuple[Patrol, PatrolRun],
) -> None:
    patrol, run = short_patrol
    tracking = track(patrol, run, 2000, np.random.default_rng(5))
    assert np.allclose(tracking.realized[0], 0.0)
    ratio = tracking.team(tracking.realized)[1:] / tracking.team(tracking.midpoint)[1:]
    assert np.all(np.abs(ratio - 1) < 0.03)
    assert np.all(np.abs(tracking.nees[1:] - 2) < 0.2)


def test_raw_realized_gain_is_zero_before_any_range() -> None:
    """Before the first range the errors are the prior's, whatever its size and shape."""
    patrol = herding_patrol()
    cov = ((0.25, 0.05), (0.05, 0.16))
    small = patrol.model_copy(
        update={"targets": tuple(t.model_copy(update={"prior_cov": cov}) for t in patrol.targets)}
    )
    run = run_patrol(small, epoch_optimum, 1, np.random.default_rng(0))
    tracking = track(small, run, 4000, np.random.default_rng(7))
    assert np.allclose(tracking.raw_realized[0], 0.0, atol=0.1)


def test_the_estimator_in_the_loop_starts_where_the_plan_does(
    short_patrol: tuple[Patrol, PatrolRun],
) -> None:
    patrol, run = short_patrol
    loop = track_in_loop(patrol, 1, 50, np.random.default_rng(6), reference=run.assignment)
    assert np.all(loop.assignment[:, 0] == run.assignment[0])
    assert loop.reference_share is not None
    assert np.allclose(loop.reference_share[:, 0], 1.0)


def test_moving_targets_are_tracked_honestly() -> None:
    """Targets drift at 0.36 m/s and random-walk with q = 0.05 m^2/s. The truth follows the
    walk, the filter's NEES stays near 2, and what it realizes stays within 3% of what the
    ranges as taken along the paths predict."""
    patrol = herding_patrol().model_copy(
        update={"motion": (Motion(velocity=(0.3, -0.2), diffusion=0.05),) * 3}
    )
    run = run_patrol(patrol, epoch_optimum, 4, np.random.default_rng(0))
    tracking = track(patrol, run, 1500, np.random.default_rng(5))
    drift = tracking.truth[-1].mean(axis=0) - patrol.target_positions
    assert np.allclose(drift, patrol.velocity * patrol.state_time(3), atol=0.15)
    step = tracking.truth[2] - tracking.truth[1] - patrol.velocity * patrol.epoch
    assert np.allclose(step.var(axis=0), 0.05 * patrol.epoch, rtol=0.15)
    ratio = tracking.team(tracking.realized)[1:] / tracking.team(tracking.along_path)[1:]
    assert np.all(np.abs(ratio - 1) < 0.03)
    assert np.all(np.abs(tracking.nees[1:] - 2) < 0.2)
    loop = track_in_loop(patrol, 3, 800, np.random.default_rng(6))
    assert np.all(np.abs(loop.nees[1:] - 2) < 0.3)


def test_targets_on_routes_are_tracked_honestly() -> None:
    """The heavy target drives a spline loop at 0.5 m/s with q = 0.05 m^2/s; the others stand
    still. The truth follows the route, and the filter stays honest."""
    base = herding_patrol()
    route = PatrolPath.spline(
        np.asarray(base.targets[0].position)
        + np.array([[0.0, 0.0], [4.0, -1.0], [7.0, 2.0], [3.0, 5.0], [-1.0, 3.0]]),
        speed=0.5,
    )
    patrol = Patrol(
        robots=base.robots,
        targets=base.targets,
        epoch=base.epoch,
        motion=(Motion(route=route, diffusion=0.05), Motion(), Motion()),
    )
    run = run_patrol(patrol, epoch_optimum, 4, np.random.default_rng(0))
    tracking = track(patrol, run, 1000, np.random.default_rng(5))
    centre = tracking.truth[-1].mean(axis=0)
    assert np.allclose(centre[0], route.position(patrol.state_time(3)), atol=0.15)
    assert np.allclose(tracking.truth[-1][:, 1:].std(axis=0), 1.0, rtol=0.1)
    ratio = tracking.team(tracking.realized)[1:] / tracking.team(tracking.along_path)[1:]
    assert np.all(np.abs(ratio - 1) < 0.03)
    assert np.all(np.abs(tracking.nees[1:] - 2) < 0.25)
