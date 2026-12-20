"""T4: the random patrols of T3 when robots see only so far, printed for the text.

The 200 layouts of T3 with wandering targets, on a 50 m square, with every sensor cut off at each
of RANGES metres. Teams take turns at best replies under each feedback model and under equal
shares; one more learns under exact feedback. Scores are trajectory information over the myopic
reference's at the same range. Robots that see nothing in an epoch sit it out, in every team and
in the reference. The unlimited rows repeat T3's.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from looktogether.beliefs import feedback_belief
from looktogether.feedback import Feedback
from looktogether.layouts import random_patrol
from looktogether.objective import curvature
from looktogether.patrol import (
    Decide,
    Negotiation,
    blind_robots_sit_out,
    epoch_optimum,
    own_best,
    run_patrol,
)
from t3_layouts import (
    EPOCHS,
    LAYOUTS,
    SEED,
    TEAMS,
    WANDER,
    WORKERS,
    equal_shares,
    paired,
    turn_taking,
)

RANGES = (12.0, 18.0, 25.0, 35.0, None)


def policies() -> dict[str, Decide]:
    out: dict[str, Decide] = {
        f"turns {f}": turn_taking(lambda g, _, f=f: feedback_belief(g, f)) for f in Feedback
    }
    out["turns equal shares"] = equal_shares(learning=False)
    out["learn exact"] = Negotiation(feedback=Feedback.EXACT, rounds=150, window=50)
    return {name: blind_robots_sit_out(decide) for name, decide in out.items()}


def run_layout(job: tuple[int, int]) -> list[dict[str, float]]:
    """One row per range: scores, and what the robots can see along the reference run."""
    team, layout = job
    rows = []
    for reach in RANGES:
        patrol = random_patrol(
            np.random.default_rng([SEED, team, layout]),
            *TEAMS[team],
            diffusion=WANDER**2 / 6.0,
            max_range=reach,
        )
        start = own_best(patrol.epoch_game(0, patrol.prior_information, None))
        best = blind_robots_sit_out(epoch_optimum)
        reference = run_patrol(patrol, best, EPOCHS, np.random.default_rng(0), start)
        games = [patrol.epoch_game(k, reference.prior[k], None) for k in range(EPOCHS)]
        total = reference.trajectory_information[-1]
        row = {
            "total": float(total),
            "in sight": float(np.mean([g.sees.mean() for g in games])),
            "robots with a choice": float(np.mean([(g.sees.sum(1) > 1).mean() for g in games])),
            "robots seeing nothing": float(np.mean([(~g.sees.any(1)).mean() for g in games])),
            "curvature": float(np.mean([curvature(g) for g in games[-10:]])),
        }
        for i, (name, decide) in enumerate(policies().items()):
            run = run_patrol(
                patrol, decide, EPOCHS, np.random.default_rng([SEED, team, layout, 3, i]), start
            )
            # A team that never sees a target has nothing to lose.
            row[name] = float(run.trajectory_information[-1] / total) if total > 0 else 1.0
        rows.append(row)
    return rows


def main() -> None:
    jobs = [(t, i) for i in range(LAYOUTS) for t in range(len(TEAMS))]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run_layout, jobs, chunksize=4))
    rng = np.random.default_rng(0)
    free = np.array([r[-1]["total"] for r in results])
    for k, reach in enumerate(RANGES):
        x = {key: np.array([r[k][key] for r in results]) for key in results[0][k]}
        print(
            f"\nrange {'unlimited' if reach is None else f'{reach:g} m'}: reference keeps "
            f"{100 * np.mean(x['total'] / free):.0f}% of the unlimited one's information | "
            + " | ".join(
                f"{key} {x[key].mean():.2f}"
                for key in (
                    "in sight",
                    "robots with a choice",
                    "robots seeing nothing",
                    "curvature",
                )
            )
            + f" | layouts seeing nothing {np.sum(x['total'] == 0)}"
        )
        for name in policies():
            print(
                f"  {name:20s} mean {x[name].mean():.3f} p5 {np.quantile(x[name], 0.05):.3f} "
                f"min {x[name].min():.3f}"
            )
        for a, b in (
            ("turns own_only", "turns count_only"),
            ("turns equal shares", "turns count_only"),
            ("turns equal shares", "turns own_only"),
            ("turns equal shares", "turns strength_sum"),
        ):
            print(f"    {a} - {b}: {paired(x[a], x[b], rng)}")


if __name__ == "__main__":
    main()
