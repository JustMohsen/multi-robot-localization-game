"""T5: how the cost of cheap feedback grows with how far targets wander, printed for the text.

The 200 layouts of T3 with targets wandering each of LEVELS metres per epoch. Teams take turns at
best replies, scored as in T3: trajectory information over the myopic reference's, and ellipse area
over the reference's.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from looktogether.beliefs import feedback_belief
from looktogether.feedback import Feedback
from looktogether.layouts import random_patrol
from looktogether.objective import curvature
from looktogether.patrol import Decide, epoch_optimum, own_best, run_patrol
from t3_layouts import (
    EPOCHS,
    LAYOUTS,
    SEED,
    TEAMS,
    WORKERS,
    area_ratio,
    equal_shares,
    paired,
    turn_taking,
)

LEVELS = (0.1, 0.25, 0.5, 1.0)


def policies() -> dict[str, Decide]:
    out: dict[str, Decide] = {
        str(f): turn_taking(lambda g, _, f=f: feedback_belief(g, f)) for f in Feedback
    }
    out["equal shares"] = equal_shares(learning=False)
    return out


def run_layout(job: tuple[int, int, float]) -> dict[str, tuple[float, float]]:
    team, layout, wander = job
    patrol = random_patrol(
        np.random.default_rng([SEED, team, layout]), *TEAMS[team], diffusion=wander**2 / 6.0
    )
    start = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start)
    late = [
        curvature(patrol.epoch_game(k, reference.prior[k], None))
        for k in range(EPOCHS - 10, EPOCHS)
    ]
    row = {"late curvature": (float(np.mean(late)), np.nan)}
    for name, decide in policies().items():
        run = run_patrol(patrol, decide, EPOCHS, np.random.default_rng(0), start)
        share = run.trajectory_information[-1] / reference.trajectory_information[-1]
        row[name] = (float(share), area_ratio(patrol, run, reference))
    return row


def main() -> None:
    cells = [(t, i) for i in range(LAYOUTS) for t in range(len(TEAMS))]
    jobs = [(t, i, w) for w in LEVELS for t, i in cells]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run_layout, jobs, chunksize=4))
    rng = np.random.default_rng(0)
    for k, wander in enumerate(LEVELS):
        rows = results[k * len(cells) : (k + 1) * len(cells)]
        x = {name: np.array([r[name] for r in rows]) for name in rows[0]}
        curv = x.pop("late curvature")[:, 0].mean()
        print(f"\nwander {wander:g} m per epoch, late curvature {curv:.2f}")
        for name, v in x.items():
            print(
                f"  {name:14s} info/ref mean {v[:, 0].mean():.3f} p5 {np.quantile(v[:, 0], 0.05):.3f}"
                f" | ellipse area {np.exp(np.log(v[:, 1]).mean()):.3f}"
            )
        for a, b in (
            ("exact", "count_only"),
            ("own_only", "count_only"),
            ("equal shares", "count_only"),
        ):
            print(f"    {a} - {b}: {paired(x[a][:, 0], x[b][:, 0], rng)}")


if __name__ == "__main__":
    main()
