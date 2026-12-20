"""Range-only estimation: what the predicted information is worth on simulated ranges.

Every gain in the paper is predicted by linearizing each range at its target's prior mean. Here
true targets are drawn from the prior, ranges are simulated with range-dependent noise, and
each target is estimated by Gauss-Newton on its posterior (an iterated EKF): the estimate
maximizes the posterior density, and its information is the linearization at the estimate.

Over many trials the estimates' error covariance gives the realized information gain,
ln det P0 - ln det E[e e^T], against the predicted ln det Lambda_pred - ln det Lambda_0. The
normalized estimation error squared, e^T Lambda_hat e, has mean 2 when the estimator's own
covariance is honest.

On patrol the targets may move. Each trial's truth then follows the patrol's random walk from
state to state, and the filter predicts along the nominal path before every epoch's update.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from looktogether.objective import logdet2, one_hot, team_gain
from looktogether.patrol import Decide, Patrol, PatrolRun, epoch_optimum
from looktogether.scene import RangeSensor

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class Ranges:
    """n range measurements of one target: where each was taken and how noisy it is.

    positions: (n, 2) sensor positions, m. sigma_ref, range_ref, exponent: (n,) each sensor's
    noise model, sigma(d) = sigma_ref (d / range_ref)^exponent. fraction: (n,) the share of a
    full measurement's information each one carries, so its noise is sigma(d) / sqrt(fraction).
    """

    positions: FloatArray
    sigma_ref: FloatArray
    range_ref: FloatArray
    exponent: FloatArray
    fraction: FloatArray

    @classmethod
    def from_sensors(
        cls,
        positions: npt.ArrayLike,
        sensors: Sequence[RangeSensor],
        fraction: npt.ArrayLike | None = None,
    ) -> Ranges:
        p = np.asarray(positions, dtype=float).reshape(-1, 2)
        if len(sensors) != len(p):
            raise ValueError("one sensor per position")
        f = np.ones(len(p)) if fraction is None else np.asarray(fraction, dtype=float)
        if f.shape != (len(p),) or np.any(f <= 0):
            raise ValueError("fraction must be positive, one per position")
        return cls(
            positions=p,
            sigma_ref=np.array([s.sigma_ref for s in sensors]),
            range_ref=np.array([s.range_ref for s in sensors]),
            exponent=np.array([s.exponent for s in sensors]),
            fraction=f,
        )

    @classmethod
    def concat(cls, parts: Sequence[Ranges]) -> Ranges:
        return cls(
            *(
                np.concatenate([getattr(r, name) for r in parts])
                for name in ("positions", "sigma_ref", "range_ref", "exponent", "fraction")
            )
        )

    def __len__(self) -> int:
        return int(self.positions.shape[0])

    def offsets(self, point: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """(..., n, 2) unit lines of sight from each sensor to `point` (..., 2), and (..., n)
        the ranges."""
        offset = np.asarray(point, dtype=float)[..., None, :] - self.positions
        distance = np.linalg.norm(offset, axis=-1)
        return offset / distance[..., None], distance

    def sigma(self, distance: npt.ArrayLike) -> FloatArray:
        """(..., n) noise standard deviation at the given ranges, m."""
        d = np.asarray(distance, dtype=float)
        base = self.sigma_ref * (d / self.range_ref) ** self.exponent
        return np.asarray(base / np.sqrt(self.fraction))


def information_at(point: npt.ArrayLike, ranges: Ranges) -> FloatArray:
    """(..., 2, 2) information the ranges add, linearized at `point` (..., 2): the paper's
    sum of s u u^T with s = 1 / sigma(d)^2."""
    u, d = ranges.offsets(point)
    s = ranges.sigma(d) ** -2.0
    return np.asarray(np.einsum("...n,...ni,...nj->...ij", s, u, u))


def simulate(truth: npt.ArrayLike, ranges: Ranges, noise: npt.ArrayLike) -> FloatArray:
    """(T, n) ranges to each true position (T, 2), with standard normal `noise` (T, n) scaled by
    the noise at the true range."""
    _, d = ranges.offsets(np.asarray(truth, dtype=float).reshape(-1, 2))
    return np.asarray(d + ranges.sigma(d) * np.asarray(noise, dtype=float))


@dataclass(frozen=True, eq=False)
class Estimate:
    """(T, 2) posterior modes and (T, 2, 2) the information at each, prior included."""

    mean: FloatArray
    information: FloatArray
    iterations: int


def gauss_newton(
    prior_mean: npt.ArrayLike,
    prior_info: npt.ArrayLike,
    ranges: Ranges,
    z: npt.ArrayLike,
    max_iterations: int = 50,
    tol: float = 1e-9,
) -> Estimate:
    """Posterior mode of each target given its ranges z (T, n), by Gauss-Newton from the prior.

    The cost is (x - mu)' Lambda_0 (x - mu) + sum ((z - |x - p|) / sigma)^2, with sigma evaluated
    at the current iterate and held fixed within a step. Each step backtracks until the cost
    falls, so the iteration cannot diverge. prior_mean and prior_info may be shared, (2,) and
    (2, 2), or one per trial.
    """
    z_arr = np.atleast_2d(np.asarray(z, dtype=float))
    n_trials = z_arr.shape[0]
    mu = np.broadcast_to(np.asarray(prior_mean, dtype=float), (n_trials, 2))
    L0 = np.broadcast_to(np.asarray(prior_info, dtype=float), (n_trials, 2, 2))

    def cost(x: FloatArray, w: FloatArray) -> FloatArray:
        _, d = ranges.offsets(x)
        dx = x - mu
        return np.asarray(np.einsum("ti,tij,tj->t", dx, L0, dx) + (w * (z_arr - d) ** 2).sum(-1))

    x = mu.copy()
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        u, d = ranges.offsets(x)
        w = ranges.sigma(d) ** -2.0
        normal = L0 + np.einsum("tn,tni,tnj->tij", w, u, u)
        rhs = np.einsum("tij,tj->ti", L0, mu - x) + np.einsum("tn,tni->ti", w * (z_arr - d), u)
        step = np.linalg.solve(normal, rhs[..., None])[..., 0]
        before = cost(x, w)
        scale = np.ones(n_trials)
        for _ in range(30):
            trial = x + scale[:, None] * step
            worse = cost(trial, w) > before
            if not worse.any():
                break
            scale = np.where(worse, scale / 2, scale)
        x = x + scale[:, None] * step
        if np.max(np.abs(scale[:, None] * step)) < tol:
            break
    information = np.asarray(L0 + information_at(x, ranges))
    return Estimate(mean=x, information=information, iterations=iterations)


@dataclass(frozen=True, eq=False)
class Consistency:
    """Monte-Carlo comparison of one target's predicted and realized information.

    prior_info and predicted_info: (2, 2), the latter linearized at the prior mean.
    error_cov: (2, 2) empirical E[e e^T] of the estimates' errors e. twin_cov: the same for the
    linear twin, the Kalman estimate from ranges that are exactly linear at the prior mean, drawn
    with the same targets and noise; its true error covariance is the predicted one, so it
    measures the sampling error. nees: (T,) e' Lambda_hat e with each estimate's own information.
    """

    prior_info: FloatArray
    predicted_info: FloatArray
    error_cov: FloatArray
    twin_cov: FloatArray
    nees: FloatArray
    reported_info: FloatArray

    @property
    def predicted_gain(self) -> float:
        return float(logdet2(self.predicted_info) - logdet2(self.prior_info))

    @property
    def realized_gain(self) -> float:
        """ln det P0 - ln det E[e e^T]: how far the estimates' errors actually shrank."""
        return float(-logdet2(self.prior_info) - logdet2(self.error_cov))

    @property
    def loss(self) -> float:
        """Predicted minus realized gain, measured against the linear twin on the same draws:
        ln det E[e e^T] - ln det E[e_twin e_twin^T]. Sampling error largely cancels."""
        return float(logdet2(self.error_cov) - logdet2(self.twin_cov))

    @property
    def reported_gain(self) -> float:
        """The gain the estimator reports for itself, averaged over trials."""
        return float(np.mean(logdet2(self.reported_info)) - logdet2(self.prior_info))

    @property
    def mean_nees(self) -> float:
        return float(np.mean(self.nees))

    def nees_band(self, level: float = 0.95) -> tuple[float, float]:
        """Two-sided band for the mean NEES of an honest estimator: chi^2_2 has variance 4."""
        from scipy.stats import norm

        half = float(norm.ppf(0.5 + level / 2)) * 2.0 / np.sqrt(len(self.nees))
        return 2.0 - half, 2.0 + half


def monte_carlo(
    prior_mean: npt.ArrayLike,
    prior_cov: npt.ArrayLike,
    ranges: Ranges,
    n_trials: int,
    rng: np.random.Generator,
) -> Consistency:
    """Draw targets from the prior, simulate the ranges, estimate, and compare."""
    mean = np.asarray(prior_mean, dtype=float)
    cov = np.asarray(prior_cov, dtype=float)
    prior_info = np.linalg.inv(cov)
    truth = rng.multivariate_normal(mean, cov, size=n_trials)
    noise = rng.standard_normal((n_trials, len(ranges)))
    estimate = gauss_newton(mean, prior_info, ranges, simulate(truth, ranges, noise))
    error = estimate.mean - truth

    u, d = ranges.offsets(mean)
    sigma = ranges.sigma(d)
    predicted = prior_info + information_at(mean, ranges)
    innovation = (truth - mean) @ u.T + sigma * noise
    twin = mean + innovation @ (u / sigma[:, None] ** 2) @ np.linalg.inv(predicted)
    twin_error = twin - truth
    return Consistency(
        prior_info=prior_info,
        predicted_info=predicted,
        error_cov=np.asarray(error.T @ error / n_trials),
        twin_cov=np.asarray(twin_error.T @ twin_error / n_trials),
        nees=np.asarray(np.einsum("ti,tij,tj->t", error, estimate.information, error)),
        reported_info=estimate.information,
    )


def curvature_loss(
    alpha: npt.ArrayLike,
    prior_std: npt.ArrayLike,
    distance: npt.ArrayLike,
    lateral_std: npt.ArrayLike | None = None,
) -> FloatArray:
    """Second-order prediction of the gain one range loses to its curvature, nats.

    For an isotropic prior of standard deviation sigma0 at range d, a tangential offset t moves the
    range by t^2 / (2 d). Gauss-Newton from the prior mean keeps t at zero, where its gradient
    vanishes, and shrinks the radial residual by alpha / (1 + alpha), so the radial error gains
    second moment (alpha / (1 + alpha))^2 E[t^4] / (4 d^2) = (alpha / (1 + alpha))^2 3 sigma0^4 /
    (4 d^2) on top of the predicted sigma0^2 / (1 + alpha). The realized gain is ln(1 + alpha)
    less the returned value, ln(1 + 3 alpha^2 sigma0^2 / (4 (1 + alpha) d^2)).

    For an elliptical prior, `prior_std` is its standard deviation along the view and
    `lateral_std` the one across it, whose fourth power sets E[t^4]. Any correlation between the
    two is ignored.
    """
    a = np.asarray(alpha, dtype=float)
    along = np.asarray(prior_std, dtype=float)
    across = along if lateral_std is None else np.asarray(lateral_std, dtype=float)
    r = across**2 / (along * np.asarray(distance, dtype=float))
    return np.asarray(np.log1p(0.75 * a**2 / (1.0 + a) * r**2))


# Patrol: ranges taken along the paths, tracked epoch by epoch.


def epoch_ranges(
    patrol: Patrol, k: int, assignment: npt.ArrayLike, dwell: npt.ArrayLike
) -> tuple[Ranges | None, ...]:
    """Per target, the ranges taken in epoch k by the robots assigned to it, or None.

    A robot observes for the last fraction `dwell` of the epoch, after panning. Its rate * T
    samples are spread evenly over that window, each carrying the dwell fraction of a full
    measurement's information, so their total is the game's pooled strength rate T f / sigma^2.
    As in the game, a robot out of range at the epoch midpoint takes none.
    """
    a = np.asarray(assignment, dtype=np.int64)
    f = np.asarray(dwell, dtype=float)
    n = max(1, round(patrol.rate * patrol.epoch))
    per_sample = f * patrol.rate * patrol.epoch / n
    parts: list[list[Ranges]] = [[] for _ in range(patrol.n_targets)]
    middle = patrol.state_time(k)
    for i, robot in enumerate(patrol.robots):
        gap = patrol.nominal_positions(middle)[a[i]] - robot.path.position(middle)
        if not robot.sensor.sees(float(np.linalg.norm(gap))):
            continue
        start = (k + 1 - f[i]) * patrol.epoch
        times = start + (np.arange(n) + 0.5) * f[i] * patrol.epoch / n
        parts[a[i]].append(
            Ranges.from_sensors(
                robot.path.position(times), [robot.sensor] * n, np.full(n, per_sample[i])
            )
        )
    return tuple(Ranges.concat(p) if p else None for p in parts)


@dataclass(frozen=True, eq=False)
class Tracking:
    """A patrol's information per target at t = 0 and each epoch's state, predicted and realized.

    weight: (M,) and prior_info: (M, 2, 2). All gains are (K+1, M) log-det gains over the prior.
    midpoint: as the epoch games predict them, each robot's ranges pooled at the epoch midpoint.
    along_path: the ranges as actually taken, still linearized on the nominal paths. realized:
    from the estimates' error covariance over the trials. error_cov: (K+1, M, 2, 2) the errors'
    second moments, whose log-det gives the raw realized gain. nees: (K+1, M) mean NEES.
    assignment: (T, K, N) what each trial committed. truth, mean: (K+1, T, M, 2) and
    information: (K+1, T, M, 2, 2), each trial's targets, estimates and estimated information.
    reference_share: (T, K), with the estimator in the loop and a reference plan, the reference
    assignment's value in each trial's epoch game over the committed one's; else None.
    """

    weight: FloatArray
    prior_info: FloatArray
    midpoint: FloatArray
    along_path: FloatArray
    realized: FloatArray
    error_cov: FloatArray
    nees: FloatArray
    assignment: IntArray
    truth: FloatArray
    mean: FloatArray
    information: FloatArray
    reference_share: FloatArray | None = None

    def team(self, gains: FloatArray) -> FloatArray:
        """(K+1,) weighted team information from per-target gains."""
        return np.asarray((gains * self.weight).sum(axis=-1))

    @property
    def raw_realized(self) -> FloatArray:
        """(K+1, M) ln det P0 - ln det E[e e^T], with no twin to cancel sampling error."""
        return np.asarray(-logdet2(self.prior_info) - logdet2(self.error_cov))


def _draw_targets(patrol: Patrol, n_trials: int, rng: np.random.Generator) -> FloatArray:
    root = np.linalg.cholesky(np.linalg.inv(patrol.prior_information))
    z = rng.standard_normal((n_trials, patrol.n_targets, 2))
    return np.asarray(patrol.target_positions + np.einsum("mij,tmj->tmi", root, z))


def _walk(
    patrol: Patrol, k: int, truth: FloatArray, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Each trial's targets carried from the previous state to epoch k's, and the random-walk
    step each took beyond the nominal path."""
    dt = patrol.step(k)
    step = np.sqrt(patrol.diffusion * dt)[:, None] * rng.standard_normal(truth.shape)
    return np.asarray(truth + patrol.displacement(k) + step), np.asarray(step)


def _error_stats(
    mean: FloatArray, information: FloatArray, truth: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """(M, 2, 2) error second moments over trials and (M,) mean NEES."""
    error = mean - truth
    cov = np.einsum("tmi,tmj->mij", error, error) / len(truth)
    nees = np.einsum("tmi,tmij,tmj->m", error, information, error) / len(truth)
    return np.asarray(cov), np.asarray(nees)


def track(
    patrol: Patrol,
    run: PatrolRun,
    n_trials: int,
    rng: np.random.Generator,
    targets: np.random.Generator | None = None,
) -> Tracking:
    """Replay a patrol's committed assignments on simulated ranges and track every target.

    The true targets and their random walk are drawn from `targets`, by default `rng`; pass
    generators seeded alike to replay different runs on the same truth.

    Each epoch's ranges update each target by Gauss-Newton from the previous estimate (an
    iterated EKF), after predicting it along the nominal path if targets move. The realized
    gain is measured against a linear twin, the Kalman filter on ranges that are exactly linear
    on the nominal paths, run on the same targets, random walk and noise:
    realized = along_path - (ln det E[e e^T] - ln det E[e_twin e_twin^T]).
    """
    L0 = patrol.prior_information
    walk = rng if targets is None else targets
    truth = _draw_targets(patrol, n_trials, walk)
    mean = np.broadcast_to(patrol.target_positions, truth.shape).copy()
    info = np.broadcast_to(L0, (n_trials, *L0.shape)).copy()
    along = L0.copy()
    twin = mean - truth  # the twin's error, per trial and target
    history: dict[str, list[FloatArray]] = {
        k: [] for k in ("along", "realized", "nees", "cov", "truth", "mean", "info")
    }

    def record() -> None:
        cov, nees = _error_stats(mean, info, truth)
        twin_cov = np.einsum("tmi,tmj->mij", twin, twin) / n_trials
        gain = logdet2(along) - logdet2(L0)
        history["cov"].append(cov)
        history["along"].append(gain)
        history["realized"].append(gain - (logdet2(cov) - logdet2(twin_cov)))
        history["nees"].append(nees)
        history["truth"].append(truth.copy())
        history["mean"].append(mean.copy())
        history["info"].append(info.copy())

    record()
    for k in range(run.n_epochs):
        if patrol.moving:
            truth, step = _walk(patrol, k, truth, walk)
            mean = mean + patrol.displacement(k)
            info = patrol.propagate(info, k)
            along = patrol.propagate(along, k)
            twin = twin - step
        at = patrol.nominal_positions(patrol.state_time(k))
        for j, ranges in enumerate(epoch_ranges(patrol, k, run.assignment[k], run.dwell[k])):
            if ranges is None:
                continue
            noise = rng.standard_normal((n_trials, len(ranges)))
            estimate = gauss_newton(
                mean[:, j], info[:, j], ranges, simulate(truth[:, j], ranges, noise)
            )
            mean[:, j], info[:, j] = estimate.mean, estimate.information
            u, d = ranges.offsets(at[j])
            before = along[j].copy()
            along[j] += information_at(at[j], ranges)
            innovation = (noise / ranges.sigma(d)) @ u
            twin[:, j] = np.linalg.solve(along[j], (twin[:, j] @ before + innovation).T).T
        record()
    midpoint = logdet2(run.information) - logdet2(L0)
    assignment = np.broadcast_to(run.assignment, (n_trials, *run.assignment.shape))
    return Tracking(
        weight=patrol.weight,
        prior_info=L0,
        midpoint=np.asarray(midpoint),
        along_path=np.array(history["along"]),
        realized=np.array(history["realized"]),
        error_cov=np.array(history["cov"]),
        nees=np.array(history["nees"]),
        assignment=np.asarray(assignment),
        truth=np.array(history["truth"]),
        mean=np.array(history["mean"]),
        information=np.array(history["info"]),
    )


def track_in_loop(
    patrol: Patrol,
    epochs: int,
    n_trials: int,
    rng: np.random.Generator,
    decide: Decide = epoch_optimum,
    start: npt.ArrayLike | None = None,
    reference: npt.ArrayLike | None = None,
) -> Tracking:
    """Patrol with the estimator in the loop: each trial's epoch game is linearized at its
    current estimates and posterior, and its committed assignment is what that game decides.

    Sensors pan toward the prior means, as in `run_patrol`, so slew is unchanged; only the
    games' geometry and priors follow the estimates. The `midpoint` and `along_path` fields hold
    each trial's own predictions averaged over trials, and `realized` is ln det P0 - ln det
    E[e e^T] without a twin, since the trials no longer share their ranges. A `reference` plan
    (K, N), such as the open-loop run's assignments, is scored in every trial's epoch game.
    Moving targets are predicted along the nominal path before each epoch, as in `track`.
    """
    L0 = patrol.prior_information
    truth = _draw_targets(patrol, n_trials, rng)
    mean = np.broadcast_to(patrol.target_positions, truth.shape).copy()
    info = np.broadcast_to(L0, (n_trials, *L0.shape)).copy()
    first = np.zeros(patrol.n_robots, dtype=np.int64) if start is None else np.asarray(start)
    previous = np.broadcast_to(first.astype(np.int64), (n_trials, patrol.n_robots)).copy()
    midpoint_info = np.broadcast_to(L0, (n_trials, *L0.shape)).copy()
    along_info = midpoint_info.copy()
    committed = np.zeros((n_trials, epochs, patrol.n_robots), dtype=np.int64)
    plan = None if reference is None else np.asarray(reference, dtype=np.int64)
    share = np.ones((n_trials, epochs))
    history: dict[str, list[FloatArray]] = {
        k: [] for k in ("realized", "nees", "mid", "along", "cov", "truth", "mean", "info")
    }

    def record() -> None:
        cov, nees = _error_stats(mean, info, truth)
        history["cov"].append(cov)
        history["realized"].append(-logdet2(L0) - logdet2(cov))
        history["nees"].append(nees)
        history["mid"].append(np.mean(logdet2(midpoint_info) - logdet2(L0), axis=0))
        history["along"].append(np.mean(logdet2(along_info) - logdet2(L0), axis=0))
        history["truth"].append(truth.copy())
        history["mean"].append(mean.copy())
        history["info"].append(info.copy())

    record()
    for k in range(epochs):
        if patrol.moving:
            truth, _ = _walk(patrol, k, truth, rng)
            mean = mean + patrol.displacement(k)
            info = patrol.propagate(info, k)
            midpoint_info = patrol.propagate(midpoint_info, k)
            along_info = patrol.propagate(along_info, k)
        at = patrol.nominal_positions(patrol.state_time(k))
        headings: dict[tuple[int, ...], FloatArray | None] = {}
        for t in range(n_trials):
            prev = previous[t]
            heading = None if k == 0 else patrol.heading_after(k - 1, prev)
            game = patrol.epoch_game(k, info[t], heading, targets=mean[t])
            warm = None if (k == 0 and start is None) else prev
            _, choice = decide(game, warm, rng)
            committed[t, k] = choice
            if plan is not None:
                values = team_gain(game, np.stack([plan[k], choice]))
                share[t, k] = values[0] / values[1]
            midpoint_info[t] += np.einsum(
                "ij,ijkl->jkl", one_hot(choice, patrol.n_targets), game.information
            )
            headings[tuple(prev)] = heading
        keys = np.concatenate([previous, committed[:, k]], axis=1)
        for key in np.unique(keys, axis=0):
            rows = np.nonzero((keys == key).all(axis=1))[0]
            prev, choice = key[: patrol.n_robots], key[patrol.n_robots :]
            heading = headings[tuple(prev)]
            dwell = patrol.dwell(k, heading)[np.arange(patrol.n_robots), choice]
            for j, ranges in enumerate(epoch_ranges(patrol, k, choice, dwell)):
                if ranges is None:
                    continue
                noise = rng.standard_normal((len(rows), len(ranges)))
                estimate = gauss_newton(
                    mean[rows, j], info[rows, j], ranges, simulate(truth[rows, j], ranges, noise)
                )
                mean[rows, j], info[rows, j] = estimate.mean, estimate.information
                along_info[rows, j] += information_at(at[j], ranges)
        previous = committed[:, k].copy()
        record()
    return Tracking(
        weight=patrol.weight,
        prior_info=L0,
        midpoint=np.array(history["mid"]),
        along_path=np.array(history["along"]),
        realized=np.array(history["realized"]),
        error_cov=np.array(history["cov"]),
        nees=np.array(history["nees"]),
        assignment=committed,
        truth=np.array(history["truth"]),
        mean=np.array(history["mean"]),
        information=np.array(history["info"]),
        reference_share=None if plan is None else share,
    )
