"""The random-scene ensemble behind the enumeration figures."""

from __future__ import annotations

import numpy as np

from looktogether import theory
from looktogether.ensemble import sample_games, summarize


def test_ensemble_statistics_are_consistent() -> None:
    games = sample_games(np.random.default_rng(5), per_shape=2, shapes=[(2, 2), (4, 3)])
    stats = summarize(games)
    assert len(stats["curvature"]) == 4
    assert np.all(stats["worst_exact"] >= theory.curvature_bound(stats["curvature"]) - 1e-9)
    strength_sum_bound = stats["aligned_rho"] / (1 + stats["aligned_curvature"])
    assert np.all(stats["worst_strength_sum"] >= strength_sum_bound - 1e-9)
    for feedback in ("exact", "count_only", "own_only", "strength_sum"):
        assert np.all(stats[f"worst_{feedback}"] <= stats[f"best_{feedback}"] + 1e-12)
        assert np.all(stats[f"best_{feedback}"] <= 1.0 + 1e-12)
        assert np.all(stats[f"n_nash_{feedback}"] >= 1)
    assert np.all(stats["best_exact"] == 1.0)
    assert np.all(stats["worst_count_equal_share"] >= 1 / stats["n_robots"] - 1e-12)
    for rule in ("equal_share", "optimal"):
        assert np.all(stats[f"worst_count_{rule}"] <= 1.0 + 1e-12)


def test_noise_spread_makes_robots_differ() -> None:
    games = sample_games(np.random.default_rng(6), per_shape=1, shapes=[(4, 2)], noise_spread=4.0)
    s = games[0].strength
    distance_free = s / s.mean(axis=0, keepdims=True)
    assert np.ptp(distance_free) > 0
