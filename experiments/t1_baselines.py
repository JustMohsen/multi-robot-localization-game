"""T1: what simple baselines get on the 10,000 random scenes, printed for the text.

Central greedy, sequential greedy in index order, and rounds of best replies under each feedback
model, started from each robot's best solo target and from random assignments. The last block
repeats the comparison on the 1,000 scenes of F5(c), where the learners ran.
"""

from __future__ import annotations

import numpy as np

from f5_learning import scene_games
from looktogether.baselines import best_replies, sequential_greedy, solo_best
from looktogether.ensemble import SHAPES, default_games
from looktogether.feedback import Feedback
from looktogether.learners import GameTable
from looktogether.patrol import greedy_assignment
from looktogether.scene import SensingGame

SEED = 20261219
ROUNDS = 30
RANDOM_RUNS = 10


def report(name: str, share: np.ndarray, note: str = "") -> None:
    print(
        f"  {name:34s} mean {share.mean():.3f}  p5 {np.quantile(share, 0.05):.3f}  "
        f"min {share.min():.3f}  below 1/2 {100 * np.mean(share < 0.5):.2f}%{note}"
    )


def compare(games: list[SensingGame], rng: np.random.Generator) -> None:
    parts: dict[str, list[np.ndarray]] = {}
    moving: dict[str, list[np.ndarray]] = {}
    for shape in SHAPES:
        group = [g for g in games if (g.n_robots, g.n_targets) == shape]
        solo = np.stack([solo_best(g) for g in group])[:, None]
        random = rng.integers(0, shape[1], size=(len(group), RANDOM_RUNS, shape[0]))
        for feedback in Feedback:
            table = GameTable.build(group, feedback)
            if feedback is Feedback.EXACT:
                for name, pick in (
                    ("central greedy", greedy_assignment),
                    ("sequential greedy", sequential_greedy),
                ):
                    chosen = table.index(np.stack([pick(g) for g in group]))[:, None]
                    parts.setdefault(name, []).append(table.shares_at(chosen).ravel())
            for label, start in (("solo", solo), ("random", random)):
                path = best_replies(table, start, ROUNDS)
                key = f"best replies {feedback}, {label}"
                share = table.shares_at(path)
                parts.setdefault(f"{key}, 1 round", []).append(share[1].ravel())
                parts.setdefault(key, []).append(share[-1].ravel())
                moved = (path[1:] != path[:-1]).reshape(ROUNDS, -1)
                rounds = np.where(moved.any(0), ROUNDS - moved[::-1].argmax(0), 0)
                moving.setdefault(key, []).append(rounds)
    for key, value in parts.items():
        note = ""
        if key in moving:
            r = np.concatenate(moving[key])
            note = f"  rounds mean {r.mean():.1f} max {r.max()}  cycling {100 * np.mean(r == ROUNDS):.2f}%"
        report(key, np.concatenate(value), note)


def main() -> None:
    print("10,000 random scenes:")
    compare(default_games(), np.random.default_rng([SEED, 0]))
    print("the 1,000 scenes of F5(c):")
    compare(scene_games(), np.random.default_rng([SEED, 1]))


if __name__ == "__main__":
    main()
