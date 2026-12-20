"""T7: log-linear learning without knowing the optimum, printed for the text.

F5 and the patrols divide costs by the optimum, which real robots don't know. Here costs stay in
nats and one temperature, fixed in advance, serves every scene and epoch. All of TEMPERATURES are
reported, next to the normalized learner.

Scenes: F5(c)'s 1,000 random scenes, 10 runs each, 3000 rounds. Patrols: T3's 200 layouts with
wandering targets, 150 rounds per epoch.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from f5_learning import SCENE_ROUNDS, SCENE_RUNS, WINDOW, scene_games
from looktogether.ensemble import SHAPES
from looktogether.feedback import Feedback
from looktogether.layouts import random_patrol
from looktogether.learners import GameTable, LogLinear, committed, learn
from looktogether.patrol import Negotiation, epoch_optimum, own_best, run_patrol
from t3_layouts import EPOCHS, LAYOUTS, SEED, TEAMS, WANDER, WORKERS

TEMPERATURES = (None, 0.01, 0.03, 0.1, 0.3, 1.0)
"""Nats; None is the paper's learner, at 0.01 of each game's optimum."""
FEEDBACK = (Feedback.EXACT, Feedback.COUNT_ONLY)


def rule(tau: float | None) -> LogLinear:
    return LogLinear(temperature=0.01 if tau is None else tau, exploration=0.05)


def scenes(job: tuple[int, int, int]) -> np.ndarray:
    """(S, R) committed shares on the scenes of one shape."""
    shape, t, f = job
    group = [g for g in scene_games() if (g.n_robots, g.n_targets) == SHAPES[shape]]
    table = GameTable.build(group, FEEDBACK[f], normalize=TEMPERATURES[t] is None)
    rng = np.random.default_rng([SEED, 8, shape, t, f])
    history = learn(table, rule(TEMPERATURES[t]), SCENE_ROUNDS, SCENE_RUNS, rng)
    return table.shares_at(committed(table, history, WINDOW))


def patrols(job: tuple[int, int]) -> np.ndarray:
    """(temperatures, feedback) trajectory information over the reference's."""
    team, layout = job
    patrol = random_patrol(
        np.random.default_rng([SEED, team, layout]), *TEAMS[team], diffusion=WANDER**2 / 6.0
    )
    start = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start)
    out = np.empty((len(TEMPERATURES), len(FEEDBACK)))
    for t, tau in enumerate(TEMPERATURES):
        for f, feedback in enumerate(FEEDBACK):
            decide = Negotiation(
                feedback=feedback, learner=rule(tau), rounds=150, window=50, normalize=tau is None
            )
            rng = np.random.default_rng([SEED, team, layout, 9, t, f])
            run = run_patrol(patrol, decide, EPOCHS, rng, start)
            out[t, f] = run.trajectory_information[-1] / reference.trajectory_information[-1]
    return out


def main() -> None:
    settings = [(t, f) for t in range(len(TEMPERATURES)) for f in range(len(FEEDBACK))]
    scene_jobs = [(s, t, f) for t, f in settings for s in range(len(SHAPES))]
    cells = [(t, i) for i in range(LAYOUTS) for t in range(len(TEAMS))]
    with ProcessPoolExecutor(WORKERS) as pool:
        shares = list(pool.map(scenes, scene_jobs))
        runs = np.array(list(pool.map(patrols, cells, chunksize=4)))
    for k, (t, f) in enumerate(settings):
        x = np.concatenate([a.ravel() for a in shares[k * len(SHAPES) : (k + 1) * len(SHAPES)]])
        y = runs[:, t, f]
        tau = "0.01 of optimum" if TEMPERATURES[t] is None else f"{TEMPERATURES[t]:g} nats"
        print(
            f"{FEEDBACK[f]:10s} tau {tau:15s} scenes mean {x.mean():.3f} p5 {np.quantile(x, 0.05):.3f}"
            f" | patrols mean {y.mean():.3f} p5 {np.quantile(y, 0.05):.3f} min {y.min():.3f}"
        )


if __name__ == "__main__":
    main()
