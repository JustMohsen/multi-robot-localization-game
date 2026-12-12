"""Pose uncertainty: robots that do not know exactly where they are.

The joint state stacks every target's position and then every robot's, each 2D, under one
Gaussian prior. A range from robot i to target j, linearized at the means, measures
u^T (x_j - p_i) with u the unit vector from robot to target, so it adds s h h^T to the joint
information with h = E_j^T u - F_i^T u. A range to a landmark of known position measures
-u^T p_i alone. The team is scored by the weighted information about each target alone:

    G(X) = sum_j w_j [ln det Lambda_j(X) - ln det Lambda_j(0)],

where Lambda_j is the inverse of target j's block of the joint covariance, the Schur complement
of everything else. Targets of weight zero act as beacons: their position is unknown, and
ranging them matters only through the poses they tie down.

An observation is any (robot, action) pair; a set of observations may hold several per robot,
as the price-of-anarchy arguments need. Paying each robot its marginal contribution makes G an
exact potential whatever its shape, so equilibria exist; submodularity is what can fail.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from looktogether.equilibria import nash_mask
from looktogether.scene import RangeSensor, Scene

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

ABSENT = -1
"""A robot that takes no range, in a profile."""


def _block(n: int) -> slice:
    return slice(2 * n, 2 * n + 2)


@dataclass(frozen=True, eq=False)
class PoseGame:
    """One epoch's game over a joint Gaussian of targets and robot poses.

    rows: (N, A, D), robot i's action a adds rows[i, a] rows[i, a]^T to the joint information,
    the strength folded in. prior: (D, D) joint information, targets first. weight: (M,).
    """

    rows: FloatArray
    prior: FloatArray
    weight: FloatArray

    @property
    def n_robots(self) -> int:
        return int(self.rows.shape[0])

    @property
    def n_actions(self) -> int:
        return int(self.rows.shape[1])

    @property
    def n_targets(self) -> int:
        return int(self.weight.shape[0])

    def information(self, observations: Sequence[tuple[int, int]]) -> FloatArray:
        """(D, D) joint information after a set of (robot, action) observations."""
        J = self.prior.copy()
        for i, a in observations:
            J += np.outer(self.rows[i, a], self.rows[i, a])
        return J

    def target_information(self, joint: npt.ArrayLike) -> FloatArray:
        """(..., M, 2, 2) each target's marginal information from joint information (..., D, D)."""
        cov = np.linalg.inv(np.asarray(joint, dtype=float))
        blocks = np.stack([cov[..., _block(j), _block(j)] for j in range(self.n_targets)], -3)
        return np.asarray(np.linalg.inv(blocks))

    def value(self, sets: Sequence[Sequence[tuple[int, int]]]) -> FloatArray:
        """(S,) G of each set of observations."""
        joint = np.stack([self.information(s) for s in sets])
        L = np.linalg.slogdet(self.target_information(joint))[1]
        L0 = np.linalg.slogdet(self.target_information(self.prior))[1]
        return np.asarray(((L - L0) * self.weight).sum(axis=-1))

    def gain(self, profiles: npt.ArrayLike) -> FloatArray:
        """(P,) G of (P, N) profiles; ABSENT robots take no range."""
        a = np.asarray(profiles, dtype=np.int64)
        return self.value([[(i, int(x)) for i, x in enumerate(row) if x != ABSENT] for row in a])

    def profiles(self) -> IntArray:
        """(A^N, N) every profile, in `itertools.product` order."""
        actions = range(self.n_actions)
        return np.array(list(itertools.product(actions, repeat=self.n_robots)), dtype=np.int64)

    def rewards(self, profiles: npt.ArrayLike) -> FloatArray:
        """(P, N) each robot's marginal contribution G(a) - G(a_-i)."""
        a = np.asarray(profiles, dtype=np.int64)
        total = self.gain(a)
        out = np.empty(a.shape)
        for i in range(self.n_robots):
            without = a.copy()
            without[:, i] = ABSENT
            out[:, i] = total - self.gain(without)
        return out

    def split(self) -> PoseGame:
        """The same game over a larger state in which every observation (i, a) has its own copy
        of robot i's pose, drawn from the pose's distribution given the targets, independently
        of the other copies. It agrees with this game on every profile, since a profile holds
        one observation per robot, so its equilibria are this game's. Two ranges from one
        pose, which no profile holds, no longer complement each other. Needs poses that are
        conditionally independent given the targets, as robot-to-target ranges leave them."""
        m, N, A = 2 * self.n_targets, self.n_robots, self.n_actions
        J = self.prior
        pose = [slice(m + 2 * i, m + 2 * i + 2) for i in range(N)]
        scale = np.abs(J).max()
        for i, k in itertools.permutations(range(N), 2):
            if np.abs(J[pose[i], pose[k]]).max() > 1e-9 * scale:
                raise ValueError(f"poses {i} and {k} are coupled beyond the targets")
        D = m + 2 * N * A
        prior = np.zeros((D, D))
        prior[:m, :m] = J[:m, :m]
        rows = np.zeros((N, A, D))
        for i in range(N):
            cross, own = J[:m, pose[i]], J[pose[i], pose[i]]
            prior[:m, :m] += (A - 1) * cross @ np.linalg.solve(own, cross.T)
            for a in range(A):
                copy = slice(m + 2 * (i * A + a), m + 2 * (i * A + a) + 2)
                prior[:m, copy], prior[copy, :m], prior[copy, copy] = cross, cross.T, own
                rows[i, a, :m] = self.rows[i, a, :m]
                rows[i, a, copy] = self.rows[i, a, pose[i]]
        return PoseGame(rows, prior, self.weight)

    def diminishing_returns_ratio(self) -> float:
        """min G(e | A) / G(e | B) over observations e and sets A within B not holding e, on
        the split game: 1 exactly when it is submodular, and smaller the more observations
        complement each other. Enumerates every subset of the N A observations, so it is for
        small games."""
        ground = [(i, a) for i in range(self.n_robots) for a in range(self.n_actions)]
        n = len(ground)
        masks = np.arange(1 << n)
        sets = [[ground[k] for k in range(n) if m >> k & 1] for m in masks]
        G = self.split().value(sets)
        ratio = 1.0
        for k in range(n):
            bit = 1 << k
            rest = masks[(masks & bit) == 0]
            gain = G[rest | bit] - G[rest]  # G(e | B) for every B without e
            for B, gB in zip(rest, gain, strict=True):
                if gB <= 1e-12:
                    continue
                subsets = rest[(rest & ~B) == 0]  # every A within B
                gA = G[subsets | bit] - G[subsets]
                ratio = min(ratio, max(0.0, float(gA.min() / gB)))
        return ratio


def dr_bound(ratio: float) -> float:
    """The share of the optimum every coarse correlated equilibrium earns when G's diminishing
    returns ratio is `ratio`: gamma^2 / (1 + gamma^2), which is 1/2 for submodular G."""
    return ratio**2 / (1.0 + ratio**2)


@dataclass(frozen=True, eq=False)
class PoseScene:
    """Robots with uncertain positions, targets, and landmarks of known position.

    robots: (N, 2) mean positions; pose_cov: (N, 2, 2); sensors: one per robot. targets: (M, 2)
    means; target_cov: (M, 2, 2); weight: (M,). landmarks: (L, 2). Each robot's actions are the
    M targets, then the L landmarks.
    """

    robots: FloatArray
    pose_cov: FloatArray
    sensors: tuple[RangeSensor, ...]
    targets: FloatArray
    target_cov: FloatArray
    weight: FloatArray
    landmarks: FloatArray | None = None

    @classmethod
    def from_scene(cls, scene: Scene, pose_cov: npt.ArrayLike) -> PoseScene:
        """A static scene whose robots are unsure of their positions by `pose_cov` (N, 2, 2)."""
        return cls(
            robots=np.array([r.position for r in scene.robots], dtype=float),
            pose_cov=np.asarray(pose_cov, dtype=float),
            sensors=tuple(r.sensor for r in scene.robots),
            targets=np.array([t.position for t in scene.targets], dtype=float),
            target_cov=np.array([t.prior_cov for t in scene.targets], dtype=float),
            weight=np.array([t.weight for t in scene.targets], dtype=float),
        )

    @property
    def n_robots(self) -> int:
        return int(self.robots.shape[0])

    @property
    def n_targets(self) -> int:
        return int(self.targets.shape[0])

    @property
    def dimension(self) -> int:
        return 2 * (self.n_targets + self.n_robots)

    def prior(self) -> FloatArray:
        """(D, D) independent priors on every target and pose."""
        J = np.zeros((self.dimension, self.dimension))
        for j, cov in enumerate(self.target_cov):
            J[_block(j), _block(j)] = np.linalg.inv(cov)
        for i, cov in enumerate(self.pose_cov):
            J[_block(self.n_targets + i), _block(self.n_targets + i)] = np.linalg.inv(cov)
        return J

    def rows(self, strength_scale: float = 1.0) -> FloatArray:
        """(N, A, D) every robot's range to every target and then every landmark."""
        points = (
            self.targets if self.landmarks is None else np.vstack([self.targets, self.landmarks])
        )
        out = np.zeros((self.n_robots, len(points), self.dimension))
        for i, (p, sensor) in enumerate(zip(self.robots, self.sensors, strict=True)):
            for a, x in enumerate(points):
                d = float(np.linalg.norm(x - p))
                u = (x - p) / d
                root = np.sqrt(strength_scale * sensor.strength(d))
                if a < self.n_targets:
                    out[i, a, _block(a)] = root * u
                out[i, a, _block(self.n_targets + i)] = -root * u
        return out

    def game(
        self,
        history: Sequence[tuple[int, int]] = (),
        drift: npt.ArrayLike | None = None,
        strength_scale: float = 1.0,
    ) -> PoseGame:
        """This epoch's game after the (robot, action) ranges of `history`, taken from the same
        positions, and odometry drift (N, 2, 2) that has since grown each pose's covariance."""
        rows = self.rows(strength_scale)
        J = self.prior()
        for i, a in history:
            J += np.outer(rows[i, a], rows[i, a])
        if drift is not None:
            cov = np.linalg.inv(J)
            for i, q in enumerate(np.asarray(drift, dtype=float)):
                block = _block(self.n_targets + i)
                cov[block, block] += q
            J = np.linalg.inv(cov)
        return PoseGame(rows, J, np.asarray(self.weight, dtype=float))


@dataclass(frozen=True, eq=False)
class PoseEnumeration:
    profiles: IntArray
    gain: FloatArray
    nash: BoolArray

    @property
    def optimum(self) -> float:
        return float(self.gain.max())

    @property
    def worst_share(self) -> float:
        return float(self.gain[self.nash].min() / self.optimum)


def enumerate_pose_game(game: PoseGame, tol: float = 1e-9) -> PoseEnumeration:
    profiles = game.profiles()
    return PoseEnumeration(
        profiles, game.gain(profiles), nash_mask(game.rewards(profiles), game.n_actions, tol)
    )


def second_epoch(scene: Scene, pose_std: float) -> PoseGame:
    """The game a team plays after one epoch on `scene` with every robot unsure of its position
    by `pose_std` m in every direction: each robot has ranged its target in the first epoch's
    optimum, and has not moved since."""
    n = len(scene.robots)
    pose = PoseScene.from_scene(scene, np.broadcast_to(pose_std**2 * np.eye(2), (n, 2, 2)))
    first = enumerate_pose_game(pose.game())
    plan = first.profiles[int(np.argmax(first.gain))]
    return pose.game(history=[(i, int(a)) for i, a in enumerate(plan)])


def stag_hunt(hare: float, spread: float = 100.0) -> PoseScene:
    """Two robots that must range together or not at all.

    R1 sits at the origin and has already ranged beacon A, 10 m west, so its offset from A is
    known but neither position is: both are uncertain by `spread` m along the line, and R1
    knows its position across it to 1 cm. Beacon A has weight zero. Target B, of weight 1, lies
    10 m east of R1 on the same line. R2 knows where it is to 1 cm, 20 m west of R1 on the line,
    so it sees A along the line too. Light targets C and D, of weight `hare`, sit 10 m north of
    R1 and of R2. Every prior other than A's is a 1 m isotropic Gaussian, and every range has
    noise 0.2 m.

    Actions: R1 ranges B or C; R2 ranges A or D. Use `stag_hunt_game`.
    """
    sensor = RangeSensor(sigma_ref=0.2, range_ref=10.0, exponent=0.0)
    unit = np.eye(2)
    return PoseScene(
        robots=np.array([[0.0, 0.0], [-20.0, 0.0]]),
        pose_cov=np.array([np.diag([spread**2, 0.01**2]), 0.01**2 * unit]),
        sensors=(sensor, sensor),
        targets=np.array([[-10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [-20.0, 10.0]]),
        target_cov=np.array([spread**2 * unit, unit, unit, unit]),
        weight=np.array([0.0, 1.0, hare, hare]),
    )


STAG_ACTIONS = ((1, 2), (0, 3))
"""Each robot's two actions in the stag hunt, stag first: R1 ranges B or C, R2 A or D."""


def stag_hunt_game(hare: float, spread: float = 100.0) -> PoseGame:
    """The stag hunt as a two-action game: R1's earlier range to A in the prior."""
    scene = stag_hunt(hare, spread)
    full = scene.game(history=[(0, 0)])
    rows = np.stack([full.rows[i, list(acts)] for i, acts in enumerate(STAG_ACTIONS)])
    return PoseGame(rows, full.prior, full.weight)
