"""Pose uncertainty: when submodularity survives, how it fails, and what failure costs."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether.equilibria import all_profiles
from looktogether.learners import LogLinear, log_linear_hitting_time
from looktogether.objective import team_gain
from looktogether.pose import (
    PoseScene,
    dr_bound,
    enumerate_pose_game,
    second_epoch,
    stag_hunt_game,
)
from looktogether.scene import RangeSensor, SensingGame, random_scene


def random_pose_cov(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    A = rng.normal(0.0, scale, (n, 2, 2))
    return np.asarray(np.einsum("nij,nkj->nik", A, A) + 1e-3 * np.eye(2))


def test_one_range_per_pose_only_adds_noise_along_the_view() -> None:
    """Independent pose priors and one range per robot: the static game with strengths
    s / (1 + s u' Sigma_i u), so G stays submodular."""
    rng = np.random.default_rng(3)
    for _ in range(4):
        scene = random_scene(rng, 3, 3, noise_spread=2.0)
        pose_cov = random_pose_cov(rng, 3, 0.7)
        game = PoseScene.from_scene(scene, pose_cov).game()
        static = scene.game()
        u, s = static.direction, static.strength
        widened = s / (1.0 + s * np.einsum("nmi,nij,nmj->nm", u, pose_cov, u))
        equivalent = SensingGame(widened, u, static.prior_info, static.weight)
        profiles = all_profiles(3, 3)
        assert np.allclose(game.gain(profiles), team_gain(equivalent, profiles))
        assert game.diminishing_returns_ratio() == pytest.approx(1.0)


def landmark_scene(pose_var: float) -> PoseScene:
    """One robot between a target 10 m east and a landmark 10 m west, every range 0.2 m."""
    sensor = RangeSensor(sigma_ref=0.2, range_ref=10.0, exponent=0.0)
    return PoseScene(
        robots=np.zeros((1, 2)),
        pose_cov=pose_var * np.eye(2)[None],
        sensors=(sensor,),
        targets=np.array([[10.0, 0.0]]),
        target_cov=np.eye(2)[None],
        weight=np.ones(1),
        landmarks=np.array([[-10.0, 0.0]]),
    )


def test_a_landmark_pays_only_in_a_later_epoch() -> None:
    """A landmark range earns nothing now. Next epoch, from the same position, it has shrunk
    the pose's variance along the view to 1 / (1/v + s), and the target range gains
    ln(1 + s~ sigma^2) with s~ = s / (1 + s v')."""
    s, v = 25.0, 4.0
    scene = landmark_scene(v)
    now = scene.game()
    assert now.gain(np.array([[1]]))[0] == pytest.approx(0.0, abs=1e-12)
    later = scene.game(history=[(0, 1)])
    shrunk = 1.0 / (1.0 / v + s)
    assert later.gain(np.array([[0]]))[0] == pytest.approx(np.log(1.0 + s / (1.0 + s * shrunk)))
    assert later.gain(np.array([[0]]))[0] > now.gain(np.array([[0]]))[0] + 1.0


def test_drift_grows_only_the_pose_covariance() -> None:
    """Odometry noise adds to the pose's covariance and leaves its correlation with the targets."""
    scene = landmark_scene(1.0)
    q = np.array([[[0.3, 0.1], [0.1, 0.2]]])
    before = np.linalg.inv(scene.game(history=[(0, 0)]).prior)
    after = np.linalg.inv(scene.game(history=[(0, 0)], drift=q).prior)
    change = np.zeros_like(before)
    change[2:, 2:] = q[0]
    assert np.allclose(after - before, change)


def test_split_poses_change_nothing_on_profiles() -> None:
    rng = np.random.default_rng(6)
    game = second_epoch(random_scene(rng, 3, 3), pose_std=1.5)
    profiles = game.profiles()
    assert np.allclose(game.split().gain(profiles), game.gain(profiles))


def test_marginal_contributions_are_an_exact_potential() -> None:
    rng = np.random.default_rng(4)
    game = second_epoch(random_scene(rng, 3, 2), pose_std=1.0)
    profiles = game.profiles()
    G, R = game.gain(profiles), game.rewards(profiles)
    index = {tuple(p): k for k, p in enumerate(profiles.tolist())}
    for k, p in enumerate(profiles.tolist()):
        for i in range(game.n_robots):
            for b in range(game.n_actions):
                q = list(p)
                q[i] = b
                m = index[tuple(q)]
                assert G[m] - G[k] == pytest.approx(R[m, i] - R[k, i], abs=1e-10)


def test_a_used_pose_breaks_submodularity_but_not_the_bound() -> None:
    """After one epoch each robot's pose is tied to the target it ranged, ranges complement
    each other, and still every equilibrium keeps gamma^2 / (1 + gamma^2)."""
    rng = np.random.default_rng(5)
    for pose_std in (0.5, 1.0, 2.0):
        for _ in range(3):
            game = second_epoch(random_scene(rng, 3, 3), pose_std)
            ratio = game.diminishing_returns_ratio()
            assert ratio < 0.99
            assert enumerate_pose_game(game).worst_share >= dr_bound(ratio) - 1e-9


def test_stag_hunt_has_an_arbitrarily_bad_equilibrium() -> None:
    """Stag: R1 ranges B, R2 the beacon A; hare: each its light target. Alone a stag range is
    worth nothing; together ln(1 + s sigma_B^2 / 3). The hare equilibrium earns
    2 eps ln(1 + s) of it, s = 25."""
    stag_value, hare_value = np.log(28 / 3), 2 * np.log(26)
    for hare in (0.01, 0.05, 0.2):
        game = stag_hunt_game(hare)
        result = enumerate_pose_game(game)
        assert {tuple(p) for p in result.profiles[result.nash].tolist()} == {(0, 0), (1, 1)}
        G = dict(zip(map(tuple, result.profiles.tolist()), result.gain, strict=True))
        assert G[(0, 0)] == pytest.approx(stag_value, abs=2e-3)
        assert G[(1, 1)] == pytest.approx(hare * hare_value, rel=2e-3)
        assert result.worst_share == pytest.approx(hare * hare_value / stag_value, rel=3e-3)
        R = game.rewards(result.profiles)
        assert R[1, 0] < 1e-3  # R1 ranges B while R2 watches D
        assert R[2, 1] == pytest.approx(0.0, abs=1e-9)  # R2 ranges A while R1 watches C
        assert game.diminishing_returns_ratio() == 0.0


def test_leaving_the_hare_takes_both_robots_at_once() -> None:
    """Each exit costs the deviating robot its hare, so one robot at a time waits e^(cost/tau).
    Robots exploring independently both try their stag in one round after about (2/omega)^2."""
    learner = LogLinear(temperature=0.01, exploration=0.05)
    game = stag_hunt_game(0.1)
    result = enumerate_pose_game(game)
    R = game.rewards(result.profiles) / result.optimum
    rounds = log_linear_hitting_time(R, 2, learner, 3, result.gain >= result.optimum - 1e-12)
    assert (2 / 0.05) ** 2 < rounds < 1.15 * (2 / 0.05) ** 2
    exit_cost = min(R[3, 0] - R[1, 0], R[3, 1] - R[2, 1])
    assert np.exp(exit_cost / learner.temperature) > 1e6
