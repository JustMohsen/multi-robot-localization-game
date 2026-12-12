"""Patrol: the epoch game, its bookkeeping, and the whole-run guarantee."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from pydantic import ValidationError

from looktogether.equilibria import enumerate_game
from looktogether.feedback import Feedback
from looktogether.objective import curvature, logdet2, one_hot
from looktogether.patrol import (
    Motion,
    Negotiation,
    Path,
    Patrol,
    PatrolRobot,
    epoch_optimum,
    herding_patrol,
    own_best,
    plan_information,
    run_patrol,
    worst_equilibrium,
)
from looktogether.scene import RangeSensor, Robot, Scene, Target

SENSOR = RangeSensor(sigma_ref=0.3, range_ref=10.0)
PRIOR = ((1.0, 0.2), (0.2, 0.8))


def test_loop_returns_to_its_start() -> None:
    path = Path(waypoints=((0.0, 0.0), (4.0, 0.0), (4.0, 3.0)), speed=2.0)
    assert path.length == pytest.approx(12.0)
    assert np.allclose(path.position(6.0), (0.0, 0.0))
    assert np.allclose(path.position(1.0), (2.0, 0.0))


def test_line_turns_back_at_its_end() -> None:
    path = Path(waypoints=((0.0, 0.0), (10.0, 0.0)), closed=False, speed=1.0, offset=2.0)
    assert np.allclose(path.position([0.0, 8.0, 12.0, 20.0]), [[2, 0], [10, 0], [6, 0], [2, 0]])


def test_zero_length_path_stays_put() -> None:
    path = Path(waypoints=((3.0, -1.0),), speed=5.0)
    assert np.allclose(path.position(np.arange(4.0)), np.tile((3.0, -1.0), (4, 1)))


def static_patrol(rng: np.random.Generator, n_robots: int, n_targets: int, **kw: float) -> Patrol:
    robots = tuple(
        PatrolRobot(path=Path(waypoints=(tuple(rng.uniform(-10, 10, 2)),)), sensor=SENSOR)
        for _ in range(n_robots)
    )
    targets = tuple(
        Target(position=tuple(rng.uniform(15, 30, 2) * rng.choice([-1, 1], 2)), prior_cov=PRIOR)
        for _ in range(n_targets)
    )
    return Patrol(robots=robots, targets=targets, **kw)


def test_zero_length_paths_without_slew_reproduce_the_static_game() -> None:
    rng = np.random.default_rng(1)
    for _ in range(5):
        patrol = static_patrol(rng, 3, 3, epoch=4.0, rate=2.0)
        scene = Scene(
            robots=tuple(
                Robot(position=r.path.waypoints[0], sensor=r.sensor) for r in patrol.robots
            ),
            targets=patrol.targets,
        )
        static = scene.game()
        game = patrol.epoch_game(0, patrol.prior_information, None)
        assert np.allclose(game.strength, static.strength * patrol.epoch * patrol.rate)
        assert np.allclose(game.direction, static.direction)
        assert np.allclose(game.prior_info, static.prior_info)
        run = run_patrol(patrol, epoch_optimum, 1, rng)
        assert np.array_equal(run.assignment[0], enumerate_game(game).optimum)


def test_staying_costs_no_slew_and_turning_costs_its_angle() -> None:
    robot = PatrolRobot(path=Path(waypoints=((0.0, 0.0),)), sensor=SENSOR, slew_rate=1.0)
    targets = (
        Target(position=(10.0, 0.0), prior_cov=PRIOR),
        Target(position=(0.0, 10.0), prior_cov=PRIOR),
        Target(position=(-10.0, 0.0), prior_cov=PRIOR),
    )
    patrol = Patrol(robots=(robot,), targets=targets, epoch=5.0)
    heading = patrol.heading_after(0, [0])
    dwell = patrol.dwell(1, heading)[0]
    assert dwell == pytest.approx([1.0, 1 - (np.pi / 2) / 5.0, 1 - np.pi / 5.0])


def test_epoch_must_outlast_a_half_turn() -> None:
    robot = PatrolRobot(path=Path(waypoints=((0.0, 0.0),)), sensor=SENSOR, slew_rate=0.5)
    with pytest.raises(ValidationError, match="half a turn"):
        Patrol(robots=(robot,), targets=(Target(position=(5.0, 0.0), prior_cov=PRIOR),), epoch=6.0)


@pytest.mark.parametrize("feedback", list(Feedback))
def test_information_never_decreases(feedback: Feedback) -> None:
    patrol = herding_patrol()
    run = run_patrol(patrol, Negotiation(feedback=feedback), 12, np.random.default_rng(2))
    growth = np.diff(run.information, axis=0)
    assert np.linalg.eigvalsh(growth).min() >= -1e-9
    assert np.all(np.diff(run.team_information) >= 0)
    assert np.all(np.diff(run.ellipse_area(), axis=0) <= 1e-12)


def test_team_information_is_the_sum_of_epoch_gains() -> None:
    patrol = herding_patrol()
    run = run_patrol(patrol, Negotiation(feedback=Feedback.EXACT), 10, np.random.default_rng(3))
    assert np.allclose(np.diff(run.team_information), run.gain)
    assert run.team_information[-1] == pytest.approx(plan_information(patrol, run.assignment))
    assert np.all(run.gain <= run.optimum + 1e-12)


def test_herding_patrol_starts_herded() -> None:
    """Every robot's own best target at the start is the heavy one."""
    patrol = herding_patrol()
    assert np.array_equal(own_best(patrol.epoch_game(0, patrol.prior_information, None)), [0] * 5)


def moving_patrol(
    rng: np.random.Generator, n_robots: int, epoch: float, diffusion: float = 0.0
) -> Patrol:
    robots = tuple(
        PatrolRobot(
            path=Path(
                waypoints=(tuple(rng.uniform(-8, 8, 2)), tuple(rng.uniform(-8, 8, 2))),
                closed=False,
                speed=float(rng.uniform(0.5, 2)),
            ),
            sensor=RangeSensor(sigma_ref=float(rng.uniform(0.1, 0.6)), range_ref=10.0),
        )
        for _ in range(n_robots)
    )
    targets = tuple(
        Target(position=tuple(rng.uniform(12, 25, 2) * sign), prior_cov=PRIOR, weight=w)
        for sign, w in [(np.array([1, 1]), 1.0), (np.array([-1, 1]), float(rng.uniform(1, 2)))]
    )
    motion = None
    if diffusion > 0:
        motion = tuple(
            Motion(velocity=tuple(rng.uniform(-1, 1, 2)), diffusion=diffusion) for _ in targets
        )
    return Patrol(robots=robots, targets=targets, epoch=epoch, motion=motion)


@pytest.mark.parametrize("diffusion", [0.0, 0.05])
@pytest.mark.parametrize("n_robots", [2, 3])
def test_per_epoch_play_composes_over_the_run(n_robots: int, diffusion: float) -> None:
    """Proposition: without slew, epoch optima earn >= 1/2 of the clairvoyant plan, and epoch
    equilibria >= 1/(2 + c), c the largest epoch curvature along the run. For moving targets
    the run is scored by trajectory information."""
    rng = np.random.default_rng(4)
    n_epochs = 3
    for _ in range(4):
        patrol = moving_patrol(rng, n_robots, epoch=5.0, diffusion=diffusion)
        plans = itertools.product(range(patrol.n_targets), repeat=n_robots * n_epochs)
        clairvoyant = max(
            plan_information(patrol, np.reshape(plan, (n_epochs, n_robots))) for plan in plans
        )
        best = run_patrol(patrol, epoch_optimum, n_epochs, rng)
        assert best.trajectory_information[-1] >= clairvoyant / 2 - 1e-9
        worst = run_patrol(patrol, worst_equilibrium, n_epochs, rng)
        c = max(curvature(patrol.epoch_game(k, worst.prior[k], None)) for k in range(n_epochs))
        assert worst.trajectory_information[-1] >= clairvoyant / (2 + c) - 1e-9
        assert worst.trajectory_information[-1] <= clairvoyant + 1e-9


# Moving targets.


def test_still_targets_reproduce_the_static_patrol() -> None:
    static = herding_patrol()
    still = static.model_copy(update={"motion": (Motion(),) * static.n_targets})
    assert not still.moving
    runs = [
        run_patrol(p, Negotiation(feedback=Feedback.EXACT), 6, np.random.default_rng(5))
        for p in (static, still)
    ]
    for field in ("assignment", "dwell", "information", "prior", "gain", "optimum"):
        assert np.array_equal(getattr(runs[0], field), getattr(runs[1], field))
    assert np.array_equal(runs[0].prior, runs[0].information[:-1])
    assert np.allclose(runs[0].trajectory_information, runs[0].team_information)


def test_covariance_grows_by_q_dt_between_epochs() -> None:
    patrol = herding_patrol(diffusion=0.02)
    run = run_patrol(patrol, epoch_optimum, 5, np.random.default_rng(6))
    for k in range(run.n_epochs):
        dt = patrol.epoch / 2 if k == 0 else patrol.epoch
        expected = np.linalg.inv(run.information[k]) + 0.02 * dt * np.eye(2)
        assert np.allclose(np.linalg.inv(run.prior[k]), expected)


def test_targets_follow_their_nominal_paths() -> None:
    robot = PatrolRobot(path=Path(waypoints=((0.0, 0.0),)), sensor=SENSOR)
    target = Target(position=(10.0, 0.0), prior_cov=PRIOR)
    patrol = Patrol(
        robots=(robot,), targets=(target,), epoch=4.0, motion=(Motion(velocity=(0.0, 1.0)),)
    )
    for k in range(3):
        at = np.array([10.0, (k + 0.5) * 4.0])
        game = patrol.epoch_game(k, patrol.prior_information, None)
        assert np.allclose(game.direction[0, 0], at / np.linalg.norm(at))
        assert game.strength[0, 0] == pytest.approx(4.0 * SENSOR.strength(np.linalg.norm(at)))
    assert patrol.bearings(8.0)[0, 0] == pytest.approx(np.arctan2(8.0, 10.0))


def test_epoch_gains_are_trajectory_information_increments() -> None:
    """Solve the whole run jointly: stack each target's states at t = 0 and every epoch
    midpoint, with the random walk's covariance P0 + q min(t, t') I between them, and add each
    epoch's observations to its own state. The joint gain after epoch k is the sum of the epoch
    gains so far, and the joint posterior's last state is the filter's."""
    rng = np.random.default_rng(7)
    patrol = moving_patrol(rng, 3, epoch=5.0, diffusion=0.08)
    run = run_patrol(patrol, epoch_optimum, 4, rng)
    times = np.array([0.0] + [patrol.state_time(k) for k in range(run.n_epochs)])
    P0 = np.linalg.inv(patrol.prior_information)
    for j in range(patrol.n_targets):
        q = patrol.diffusion[j]
        cov = np.kron(np.ones((len(times), len(times))), P0[j]) + np.kron(
            q * np.minimum.outer(times, times), np.eye(2)
        )
        joint = np.linalg.inv(cov)
        prior = np.linalg.slogdet(joint)[1]
        gain = np.cumsum(
            [
                logdet2(run.information[k + 1, j]) - logdet2(run.prior[k, j])
                for k in range(run.n_epochs)
            ]
        )
        for k in range(run.n_epochs):
            game = patrol.epoch_game(k, run.prior[k], None)
            added = np.einsum(
                "i,ikl->kl", one_hot(run.assignment[k], 2)[:, j], game.information[:, j]
            )
            block = slice(2 * (k + 1), 2 * (k + 2))
            joint[block, block] += added
            assert np.linalg.slogdet(joint)[1] - prior == pytest.approx(gain[k], rel=1e-9)
            last = np.linalg.inv(joint)[block, block]
            assert np.allclose(np.linalg.inv(last), run.information[k + 1, j])
    assert run.trajectory_information[-1] == pytest.approx(plan_information(patrol, run.assignment))


def test_information_about_the_next_position_is_not_submodular() -> None:
    """Two views 5 degrees either side of a target's well-known axis add their information
    about its current position, but about its position after the random walk grows the
    covariance by 1 m^2 they are worth 69% more together than apart."""
    prior = np.diag([1 / 0.25, 1 / 25.0])
    views = [25.0 * np.outer(u, u) for u in ([np.cos(a), np.sin(a)] for a in np.radians([5, -5]))]

    def now(info: np.ndarray) -> float:
        return float(logdet2(info) - logdet2(prior))

    def ahead(info: np.ndarray) -> float:
        grown = np.linalg.inv(prior) + np.eye(2)
        return float(logdet2(grown) - logdet2(np.linalg.inv(info) + np.eye(2)))

    for gain, single, pair in ((now, 2.481, 4.947), (ahead, 0.665, 2.244)):
        values = (gain(prior + views[0]), gain(prior + views[1]), gain(prior + sum(views)))
        assert values == pytest.approx((single, single, pair), abs=1e-3)
    assert ahead(prior + sum(views)) / (2 * ahead(prior + views[0])) > 1.68


def test_arc_keeps_its_radius_and_turns_back() -> None:
    path = Path.arc((2.0, -1.0), 10.0, np.pi, np.pi / 2, speed=2.0)
    assert path.length == pytest.approx(10.0 * np.pi / 2, rel=1e-4)
    t = np.linspace(0.0, 3 * path.length / 2.0, 400)
    radius = np.linalg.norm(path.position(t) - (2.0, -1.0), axis=-1)
    sag = 10.0 * (1 - np.cos(np.pi / 180))  # a chord of the default 2-degree resolution
    assert np.all(radius <= 10.0 + 1e-12)
    assert np.all(radius >= 10.0 - sag - 1e-12)
    assert np.allclose(path.position(0.0), (-8.0, -1.0))
    assert np.allclose(path.position(path.length / 2.0), (2.0, 9.0))
    assert np.allclose(path.position(path.length), (-8.0, -1.0))


def test_sweeper_view_turns_across_the_herd() -> None:
    """Every robot keeps its range to the heavy target. At the start every view of it is
    within 20 degrees of east-west, modulo pi; by the fifth epoch the sweeper's view is within
    15 degrees of perpendicular to every other robot's."""
    patrol = herding_patrol()
    t = np.linspace(0.0, 25 * patrol.epoch, 301)
    radius = np.linalg.norm(patrol.positions(t) - patrol.target_positions[0], axis=-1)
    assert np.allclose(radius, radius[0], atol=0.05)

    def angle(a: np.ndarray, b: float) -> np.ndarray:
        return np.degrees(np.abs(np.angle(np.exp(2j * (a - b)))) / 2)

    start = patrol.bearings(0.0)[:, 0]
    assert angle(start, 0.0).max() <= 20.0 + 1e-9
    later = patrol.bearings(4.5 * patrol.epoch)[:, 0]
    assert np.delete(angle(later, later[3]), 3).min() >= 75.0
