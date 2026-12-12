"""The closed-form pair gain and its consequences: additivity iff orthogonal, angles mod pi."""

from __future__ import annotations

import numpy as np
import pytest

from looktogether.objective import logdet2
from looktogether.sensing import alpha, overlap, pair_gain, pair_shortfall


def _unit(theta: float) -> np.ndarray:
    return np.array([np.cos(theta), np.sin(theta)])


def _random_pd(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(2, 2))
    return A @ A.T + 0.1 * np.eye(2)


def test_pair_gain_matches_log_det() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        P0 = _random_pd(rng)
        sa, sb = rng.uniform(0.1, 30.0, size=2)
        ua, ub = _unit(rng.uniform(0, np.pi)), _unit(rng.uniform(0, np.pi))
        L0 = np.linalg.inv(P0)
        exact = logdet2(L0 + sa * np.outer(ua, ua) + sb * np.outer(ub, ub)) - logdet2(L0)
        closed = pair_gain(alpha(sa, ua, P0), alpha(sb, ub, P0), overlap(sa, ua, sb, ub, P0))
        assert closed == pytest.approx(float(exact), rel=1e-12)


def test_views_add_exactly_iff_orthogonal_in_prior_metric() -> None:
    rng = np.random.default_rng(1)
    for _ in range(100):
        P0 = _random_pd(rng)
        sa, sb = rng.uniform(0.1, 30.0, size=2)
        ua = _unit(rng.uniform(0, np.pi))
        ub_orth = np.array([[0.0, -1.0], [1.0, 0.0]]) @ P0 @ ua
        ub_orth /= np.linalg.norm(ub_orth)
        aa, ab = alpha(sa, ua, P0), alpha(sb, ub_orth, P0)
        g = overlap(sa, ua, sb, ub_orth, P0)
        assert g == pytest.approx(0.0, abs=1e-10)
        assert pair_gain(aa, ab, g) == pytest.approx(np.log1p(aa) + np.log1p(ab), rel=1e-12)

        ub = _unit(rng.uniform(0, np.pi))
        g = overlap(sa, ua, sb, ub, P0)
        if abs(g) > 1e-6:
            assert pair_shortfall(aa, alpha(sb, ub, P0), g) > 0


def test_angles_count_modulo_pi() -> None:
    P0 = np.diag([0.5, 2.0])
    for theta in np.linspace(0, np.pi, 7):
        same = overlap(9.0, _unit(0.3), 4.0, _unit(0.3 + theta), P0)
        flipped = overlap(9.0, _unit(0.3), 4.0, _unit(0.3 + theta + np.pi), P0)
        assert same**2 == pytest.approx(flipped**2, rel=1e-12)
