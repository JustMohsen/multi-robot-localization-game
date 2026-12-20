"""Random-scene ensembles and their equilibrium statistics, shared by the enumeration figures."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from looktogether.design import CountRule, enumerate_count_rule
from looktogether.equilibria import enumerate_game
from looktogether.feedback import Feedback, aligned_curvature, aligned_gain
from looktogether.objective import curvature
from looktogether.scene import RangeSensor, Scene, SensingGame, random_scene

FloatArray = npt.NDArray[np.float64]

DESIGNED_RULES = (CountRule.EQUAL_SHARE, CountRule.OPTIMAL)
"""Count-only rewards paid by a designed rule. The marginal rule is count-only feedback itself."""

SHAPES: tuple[tuple[int, int], ...] = tuple((n, m) for n in range(2, 7) for m in (2, 3))
"""(N, M) pairs in the ensemble: up to six robots and three targets, at most 729 assignments."""


def sample_scenes(
    rng: np.random.Generator,
    per_shape: int,
    shapes: Sequence[tuple[int, int]] = SHAPES,
    sigma_range: tuple[float, float] = (0.05, 2.0),
    noise_spread: float = 2.0,
) -> list[Scene]:
    """Random geometric scenes, `per_shape` for each (N, M).

    Each scene draws its sensor noise at 10 m log-uniformly from `sigma_range` metres, so the
    signal-to-noise ratio, and with it the curvature, spans several orders of magnitude. Robots
    then differ by up to a factor `noise_spread` in noise, and by their positions.
    """
    scenes = []
    lo, hi = np.log(sigma_range[0]), np.log(sigma_range[1])
    for n_robots, n_targets in shapes:
        for _ in range(per_shape):
            sensor = RangeSensor(sigma_ref=float(np.exp(rng.uniform(lo, hi))), range_ref=10.0)
            scenes.append(
                random_scene(rng, n_robots, n_targets, sensor=sensor, noise_spread=noise_spread)
            )
    return scenes


def sample_games(
    rng: np.random.Generator,
    per_shape: int,
    shapes: Sequence[tuple[int, int]] = SHAPES,
    sigma_range: tuple[float, float] = (0.05, 2.0),
    noise_spread: float = 2.0,
) -> list[SensingGame]:
    """The games of `sample_scenes`."""
    scenes = sample_scenes(rng, per_shape, shapes, sigma_range, noise_spread)
    return [scene.game() for scene in scenes]


def summarize(games: Sequence[SensingGame]) -> dict[str, FloatArray]:
    """Per-scene statistics: shape, curvature, SNR, and equilibrium shares under each feedback.

    Shares are equilibrium team scores divided by the optimum, all scored by the true G. The
    aligned surrogate's curvature and its best share of the optimum, rho = max G^ / max G, set
    the strength-sum guarantee rho / (1 + c^). Keys `worst_count_<rule>` hold the worst share
    under count-only beliefs paid by each designed rule.
    """
    rows: dict[str, list[float]] = {
        "n_robots": [],
        "n_targets": [],
        "curvature": [],
        "alpha_median": [],
        "aligned_curvature": [],
        "aligned_rho": [],
    }
    for feedback in Feedback:
        rows[f"worst_{feedback}"] = []
        rows[f"best_{feedback}"] = []
        rows[f"n_nash_{feedback}"] = []
    for rule in DESIGNED_RULES:
        rows[f"worst_count_{rule}"] = []
    for game in games:
        rows["n_robots"].append(game.n_robots)
        rows["n_targets"].append(game.n_targets)
        rows["curvature"].append(curvature(game))
        rows["alpha_median"].append(float(np.median(game.alpha)))
        rows["aligned_curvature"].append(aligned_curvature(game))
        results = {feedback: enumerate_game(game, feedback) for feedback in Feedback}
        for feedback, result in results.items():
            rows[f"worst_{feedback}"].append(result.worst_nash_ratio)
            rows[f"best_{feedback}"].append(result.best_nash_ratio)
            rows[f"n_nash_{feedback}"].append(float(result.is_nash.sum()))
        for rule in DESIGNED_RULES:
            rows[f"worst_count_{rule}"].append(enumerate_count_rule(game, rule).worst_nash_ratio)
        exact = results[Feedback.EXACT]
        rows["aligned_rho"].append(
            float(aligned_gain(game, exact.profiles).max()) / exact.optimal_gain
        )
    return {key: np.asarray(value, dtype=float) for key, value in rows.items()}


ENSEMBLE_SEED = 20261211
ENSEMBLE_PER_SHAPE = 1000
"""The ensemble behind F3 and F6: 1000 scenes for each of the ten (N, M) shapes."""


def default_scenes() -> list[Scene]:
    """The paper's random scenes, redrawn from their fixed seed."""
    return sample_scenes(np.random.default_rng(ENSEMBLE_SEED), ENSEMBLE_PER_SHAPE)


def default_games() -> list[SensingGame]:
    """The games of `default_scenes`."""
    return [scene.game() for scene in default_scenes()]


def default_ensemble() -> dict[str, FloatArray]:
    """Statistics of the paper's random-scene ensemble."""
    return summarize(default_games())
