"""T6: do the random scenes and layouts sit where the predictions hold? Printed for the text.

Scenes: every robot-target view of the paper's 10,000 random scenes is scored by the bend law
(`estimator.curvature_loss`, with the prior's spread along and across the view). A view is bent if
it alone would lose over LIMIT of its predicted gain, and a scene is clean if it has no bent view.
The equilibrium statistics are then split by that. The law assumes an uncorrelated prior, so a
sample of views is also checked against simulated ranges.

Layouts: teams on T3's wandering layouts, taking turns, with their committed assignments replayed
through the estimator on simulated ranges. Both costs are the mean weighted log-area (ln det of the
error covariance) per unit weight over the last LATE epochs, relative to the myopic reference.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from looktogether.ensemble import default_scenes, summarize
from looktogether.estimator import Ranges, curvature_loss, monte_carlo, track
from looktogether.layouts import random_patrol
from looktogether.patrol import epoch_optimum, own_best, run_patrol
from looktogether.scene import RangeSensor, Scene, SensingGame
from t3_layouts import EPOCHS, LATE, SEED, TEAMS, WANDER, WORKERS
from t5_wander import policies

LIMIT = 0.05
SENSOR_RANGE_REF = 10.0
CHECKED_VIEWS, CHECK_TRIALS = 400, 10000
TRACKED, TRIALS = 25, 200


def ranges_of(scene: Scene) -> np.ndarray:
    """(N, M) distances from robots to targets."""
    robots = np.array([r.position for r in scene.robots])
    targets = np.array([t.position for t in scene.targets])
    return np.linalg.norm(robots[:, None] - targets, axis=-1)


def bend(game: SensingGame, distance: np.ndarray) -> np.ndarray:
    """(N, M) predicted share of each view's solo gain lost to its bend."""
    u = game.direction
    across = np.stack([-u[..., 1], u[..., 0]], axis=-1)
    along_std, across_std = (
        np.sqrt(np.einsum("ijk,jkl,ijl->ij", v, game.prior_cov, v)) for v in (u, across)
    )
    return curvature_loss(game.alpha, along_std, distance, across_std) / np.log1p(game.alpha)


def check_view(job: tuple[np.ndarray, np.ndarray, float, float, int]) -> float:
    """Simulated share of one view's gain lost, against the linear twin."""
    cov, u, strength, distance, seed = job
    sensor = RangeSensor(
        sigma_ref=float(strength**-0.5 * SENSOR_RANGE_REF / distance), range_ref=SENSOR_RANGE_REF
    )
    ranges = Ranges.from_sensors([tuple(-distance * u)], [sensor])
    c = monte_carlo((0.0, 0.0), cov, ranges, CHECK_TRIALS, np.random.default_rng([SEED, seed]))
    return c.loss / c.predicted_gain


def replay(job: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """{team: (predicted, simulated) extra log-area per unit weight over the reference's}."""
    team, layout = job
    patrol = random_patrol(
        np.random.default_rng([SEED, team, layout]), *TEAMS[team], diffusion=WANDER**2 / 6.0
    )
    start = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    cost = {}
    for name, decide in {"reference": epoch_optimum, **policies()}.items():
        run = run_patrol(patrol, decide, EPOCHS, np.random.default_rng(0), start)
        # The same truth and noise streams for every team.
        seen = track(
            patrol,
            run,
            TRIALS,
            np.random.default_rng([SEED, team, layout, 5]),
            np.random.default_rng([SEED, team, layout, 6]),
        )
        cost[name] = np.array(
            [-seen.team(g)[-LATE:].mean() for g in (seen.along_path, seen.raw_realized)]
        )
    weight = patrol.weight.sum()
    return {n: tuple((c - cost["reference"]) / weight) for n, c in cost.items()}


def main() -> None:
    scenes = default_scenes()
    games, distances = [s.game() for s in scenes], [ranges_of(s) for s in scenes]
    lost = [bend(g, d) for g, d in zip(games, distances, strict=True)]
    worst = np.array([x.max() for x in lost])
    clean = worst <= LIMIT
    views = np.concatenate([x.ravel() for x in lost])
    print(f"bent views {np.mean(views > LIMIT):.1%}; scenes with one or more {np.mean(~clean):.1%}")
    flat = [
        (s, i, j)
        for s, g in enumerate(games)
        for i in range(g.n_robots)
        for j in range(g.n_targets)
    ]
    rng = np.random.default_rng([SEED, 7])
    # Half the sample from bent views, half from the rest: a uniform one would see few bent views.
    picks = np.concatenate(
        [
            rng.choice(np.flatnonzero(m), CHECKED_VIEWS // 2, replace=False)
            for m in (views > LIMIT, views <= LIMIT)
        ]
    )
    sample = [
        (
            games[s].prior_cov[j],
            games[s].direction[i, j],
            games[s].strength[i, j],
            distances[s][i, j],
            int(p),
        )
        for p in picks
        for s, i, j in [flat[p]]
    ]
    groups = [games[k : k + 250] for k in range(0, len(games), 250)]
    cells = [(t, i) for i in range(TRACKED) for t in range(len(TEAMS))]
    with ProcessPoolExecutor(WORKERS) as pool:
        simulated = np.array(list(pool.map(check_view, sample, chunksize=50)))
        parts = list(pool.map(summarize, groups))
        tracked = list(pool.map(replay, cells, chunksize=2))
    law = views[picks]
    half = CHECKED_VIEWS // 2
    print(
        f"simulated: {np.mean(simulated[:half] > LIMIT):.1%} of views the law calls bent lose over "
        f"the limit, and {np.mean(simulated[half:] > LIMIT):.1%} of the others; "
        f"rank correlation {np.corrcoef(law.argsort().argsort(), simulated.argsort().argsort())[0, 1]:.3f}"
    )
    stats = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for name, mask in (("all scenes", clean | ~clean), ("clean", clean), ("bent", ~clean)):
        print(f"{name}: {mask.sum()}, median curvature {np.median(stats['curvature'][mask]):.2f}")
        for key, v in stats.items():
            if key.startswith("worst_"):
                x = v[mask]
                print(
                    f"  {key[6:]:18s} worst equilibrium mean {np.nanmean(x):.3f} "
                    f"min {np.nanmin(x):.3f} below half {np.mean(x < 0.5):.1%}"
                )
    print(
        f"{len(cells)} wandering layouts, extra log-area over the reference: predicted, simulated"
    )
    for name in tracked[0]:
        x = np.array([r[name] for r in tracked])
        print(f"  {name:14s} {x[:, 0].mean():.3f} {x[:, 1].mean():.3f}")
    for col, kind in enumerate(("predicted", "simulated")):
        worse = [r["count_only"][col] > r["own_only"][col] for r in tracked]
        print(f"  count only worse than own only on {np.mean(worse):.0%} ({kind})")


if __name__ == "__main__":
    main()
