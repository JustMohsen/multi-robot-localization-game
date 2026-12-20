"""T2: which mistakes about teammates matter, on the 10,000 random scenes, printed for the text.

Each robot misjudges each teammate's view of each target independently: its strength by a
log-uniform factor up to k (either way, only over, or only under), or its direction by a uniform
angle up to a maximum. Per setting: the worst equilibrium's share of the optimum, what best
replies from the best solo targets reach, and the slack over the bound 1/(kappa + c).
The shapes run in separate processes, each from its own random stream.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from looktogether.baselines import best_replies, solo_best
from looktogether.beliefs import (
    believed_rewards,
    distortion,
    feedback_belief,
    misjudged_directions,
    misjudged_strengths,
)
from looktogether.ensemble import SHAPES, default_games
from looktogether.equilibria import all_profiles, nash_mask
from looktogether.feedback import Feedback, rewards
from looktogether.learners import GameTable
from looktogether.objective import curvature, team_gain
from looktogether.scene import SensingGame

SEED = 20261220
FACTORS = (2.0, 3.0, 10.0, 100.0)
ANGLES = (10, 20, 45, 90)
WAYS = {"either way": (-1, 1), "over": (0, 1), "under": (-1, 0)}
WORKERS = 4


def settings(game: SensingGame, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Every belief tested on one scene; the same draws scale across error sizes."""
    size = (game.n_robots, game.n_robots, game.n_targets)
    out = {f"feedback {f}": feedback_belief(game, f) for f in Feedback}
    unit = rng.uniform(size=size)
    for way, (low, high) in WAYS.items():
        for k in FACTORS:
            factor = k ** (low + (high - low) * unit)
            out[f"strength {way} x{k:g}"] = misjudged_strengths(game, factor)
    turn = rng.uniform(-1, 1, size=size)
    for degrees in ANGLES:
        out[f"direction +-{degrees} deg"] = misjudged_directions(game, np.radians(degrees) * turn)
    return out


def run_shape(index: int) -> dict[str, np.ndarray]:
    """{setting: (S, 4)}: worst equilibrium (nan if none), best replies, slack, kappa."""
    n, m = SHAPES[index]
    rng = np.random.default_rng([SEED, index])
    profiles = all_profiles(n, m)
    rows: dict[str, list[tuple[float, ...]]] = {}
    for game in (g for g in default_games() if (g.n_robots, g.n_targets) == (n, m)):
        share = team_gain(game, profiles)
        share = share / share.max()
        true, c = rewards(game, profiles, Feedback.EXACT), curvature(game)
        for name, belief in settings(game, rng).items():
            seen = believed_rewards(game, profiles, belief)
            nash = nash_mask(seen, m)
            worst = float(share[nash].min()) if nash.any() else np.nan
            table = GameTable(seen[None], share[None], m)
            end = best_replies(table, solo_best(game)[None, None], 10)[-1, 0, 0]
            kappa = distortion(seen, true)
            rows.setdefault(name, []).append((worst, share[end], worst - 1 / (kappa + c), kappa))
    return {name: np.array(value) for name, value in rows.items()}


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(run_shape, reversed(range(len(SHAPES)))))
    print(f"{'':26s} worst equilibrium: mean  p5    min   | best replies: mean  min")
    for name in parts[0]:
        worst, reply, slack, kappa = np.concatenate([p[name] for p in parts]).T
        found = worst[~np.isnan(worst)]
        print(
            f"{name:26s}                    {found.mean():.3f} {np.quantile(found, 0.05):.3f} "
            f"{found.min():.3f} |               {reply.mean():.3f} {reply.min():.3f} | "
            f"slack min {np.nanmin(slack):.4f} | kappa median {np.median(kappa):.1f} | "
            f"no pure equilibrium {np.isnan(worst).sum()}"
        )


if __name__ == "__main__":
    main()
