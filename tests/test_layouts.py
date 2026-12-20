"""Random patrol layouts."""

from __future__ import annotations

import numpy as np

from looktogether.layouts import random_patrol


def test_random_patrols_keep_clear_of_targets_and_redraw_exactly() -> None:
    for seed in range(5):
        still = random_patrol(np.random.default_rng(seed), 4, 3)
        moving = random_patrol(np.random.default_rng(seed), 4, 3, diffusion=0.1)
        assert (still.n_robots, still.n_targets) == (4, 3)
        assert still.robots == moving.robots
        assert still.targets == moving.targets
        assert not still.moving
        assert moving.moving
        robots = still.positions(np.arange(0, 150, 0.25))
        gap = np.linalg.norm(robots[:, :, None] - still.target_positions, axis=-1)
        assert gap.min() >= 5.0 - 0.1  # waypoints are 0.5 m apart
        std = np.sqrt(np.linalg.eigvalsh(np.linalg.inv(still.prior_information)))
        assert np.all((std >= 0.3 - 1e-9) & (std <= 1.0 + 1e-9))
