from __future__ import annotations

import numpy as np
import pytest

from looktogether.scene import SensingGame, random_scene

SHAPES = [(2, 2), (3, 2), (2, 3), (3, 3), (4, 2), (4, 3)]


def random_games(seed: int, per_shape: int = 5) -> list[SensingGame]:
    rng = np.random.default_rng(seed)
    return [random_scene(rng, n, m).game() for n, m in SHAPES for _ in range(per_shape)]


@pytest.fixture(scope="session")
def games() -> list[SensingGame]:
    """Thirty random geometric scenes, up to four robots and three targets."""
    return random_games(seed=20261211)
