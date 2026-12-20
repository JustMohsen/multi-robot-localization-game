"""T3: the patrol on 200 random layouts, printed for the text.

Fifty layouts for each team shape, every draw kept. Each runs 25 epochs twice, with still targets
and with targets wandering WANDER m per epoch, from the same paths. Teams either learn (the log-
linear negotiation of F7) or take turns at best replies from their last assignment, under each
feedback model, and by best replies under three kinds of wrong belief:

- random strengths: every robot's error about every teammate and target is redrawn each epoch;
- miscalibrated: one factor per robot, wrong in the same way for all its teammates, all run long;
- random directions: redrawn each epoch.

Two more teams get count-only feedback but split each target's value equally (the equal-share rule
of F8), one learning and one taking turns.

Scores are trajectory information over the myopic reference's, which commits each epoch's optimum.
A second score is how well the team knows where the targets are now: how much larger its
uncertainty ellipses are than the reference's, the weighted geometric mean over targets and the
last LATE epochs.
Differences between teams are paired by layout, with bootstrap 95% intervals. For turn-taking teams
each epoch's loss is split in two: what the best assignment with the team's own head-count per
target would win back (wrong robots), and the rest (wrong head-count).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from looktogether.baselines import best_replies
from looktogether.beliefs import (
    believed_rewards,
    feedback_belief,
    misjudged_directions,
    misjudged_strengths,
)
from looktogether.design import CountRule, count_rule_rewards
from looktogether.equilibria import all_profiles
from looktogether.feedback import Feedback
from looktogether.layouts import random_patrol
from looktogether.learners import GameTable, LogLinear, committed, learn
from looktogether.objective import curvature, one_hot, team_gain
from looktogether.patrol import (
    Decide,
    Negotiation,
    Patrol,
    PatrolRun,
    epoch_optimum,
    own_best,
    run_patrol,
)
from looktogether.scene import SensingGame

SEED = 20261221
TEAMS = ((3, 3), (4, 3), (5, 3), (5, 4))
LAYOUTS = 50
EPOCHS = 25
WANDER = 0.5
LATE = 15
FACTOR = 10.0
WORKERS = 8
SPLIT = (*(f"turns {f}" for f in Feedback), "turns equal shares")

Believe = Callable[[SensingGame, np.random.Generator], np.ndarray]


def turn_taking(believe: Believe) -> Decide:
    """Best replies under a belief, from the last assignment, until nobody moves (or 10 rounds)."""

    def decide(
        game: SensingGame, previous: np.ndarray | None, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        assert previous is not None
        profiles = all_profiles(game.n_robots, game.n_targets)
        seen = believed_rewards(game, profiles, believe(game, rng))
        table = GameTable(seen[None], team_gain(game, profiles)[None], game.n_targets)
        path = table.profiles(best_replies(table, previous[None, None], 10)[:, 0, 0])
        return path, path[-1]

    return decide


def equal_shares(learning: bool) -> Decide:
    """Count-only feedback paid by equal shares, negotiated as the other teams do."""

    def decide(
        game: SensingGame, previous: np.ndarray | None, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        assert previous is not None
        profiles = all_profiles(game.n_robots, game.n_targets)
        gain = team_gain(game, profiles)
        reward = count_rule_rewards(game, profiles, CountRule.EQUAL_SHARE) / gain.max()
        table = GameTable(reward[None], (gain / gain.max())[None], game.n_targets)
        if learning:
            rule = LogLinear(temperature=0.01, exploration=0.05)
            history = learn(table, rule, 150, 1, rng, start=previous)
            choice = table.profiles(committed(table, history, 50)[0, 0])
            return table.profiles(history[:, 0, 0]), choice
        path = table.profiles(best_replies(table, previous[None, None], 10)[:, 0, 0])
        return path, path[-1]

    return decide


def policies(n_robots: int, rng: np.random.Generator) -> dict[str, Decide]:
    out: dict[str, Decide] = {}
    for f in Feedback:
        out[f"learn {f}"] = Negotiation(feedback=f, rounds=150, window=50)
        out[f"turns {f}"] = turn_taking(lambda g, _, f=f: feedback_belief(g, f))
    calibration = FACTOR ** rng.uniform(-1, 1, size=n_robots)

    def size(g: SensingGame) -> tuple[int, int, int]:
        return g.n_robots, g.n_robots, g.n_targets

    out["turns random strengths"] = turn_taking(
        lambda g, r: misjudged_strengths(g, FACTOR ** r.uniform(-1, 1, size=size(g)))
    )
    out["turns miscalibrated"] = turn_taking(
        lambda g, _: misjudged_strengths(g, np.broadcast_to(calibration[None, :, None], size(g)))
    )
    out["turns random directions"] = turn_taking(
        lambda g, r: misjudged_directions(g, r.uniform(-np.pi / 2, np.pi / 2, size=size(g)))
    )
    out["learn equal shares"] = equal_shares(learning=True)
    out["turns equal shares"] = equal_shares(learning=False)
    return out


def split_loss(patrol: Patrol, run: PatrolRun) -> tuple[float, float]:
    """Mean share of the epoch optimum lost to the wrong robots, and to the wrong head-count."""
    profiles = all_profiles(patrol.n_robots, patrol.n_targets)
    counts = one_hot(profiles, patrol.n_targets).sum(axis=1)
    heading = None
    robots, heads = [], []
    for k, assignment in enumerate(run.assignment):
        gain = team_gain(patrol.epoch_game(k, run.prior[k], heading), profiles)
        own = np.bincount(assignment, minlength=patrol.n_targets)
        same = gain[(counts == own).all(axis=1)].max()
        robots.append((same - run.gain[k]) / gain.max())
        heads.append((gain.max() - same) / gain.max())
        heading = patrol.heading_after(k, assignment)
    return float(np.mean(robots)), float(np.mean(heads))


def area_ratio(patrol: Patrol, run: PatrolRun, reference: PatrolRun) -> float:
    """Ellipse area over the reference's, a weighted geometric mean over targets and late epochs.
    The log-det of a 2x2 covariance is twice its ellipse's log-area."""
    gap = reference.team_information[-LATE:] - run.team_information[-LATE:]
    return float(np.exp(gap.mean() / patrol.weight.sum() / 2))


def run_layout(job: tuple[int, int]) -> dict[str, dict[str, tuple[float, ...]]]:
    """{still or wandering: {policy: (information over the reference's, mean epoch share,
    ellipse area over the reference's)}}."""
    team, layout = job
    out: dict[str, dict[str, tuple[float, ...]]] = {}
    for kind, wander in (("still", 0.0), ("wandering", WANDER)):
        patrol = random_patrol(
            np.random.default_rng([SEED, team, layout]), *TEAMS[team], diffusion=wander**2 / 6.0
        )
        start = own_best(patrol.epoch_game(0, patrol.prior_information, None))
        reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start)
        total = reference.trajectory_information[-1]
        late = [
            curvature(patrol.epoch_game(k, reference.prior[k], None))
            for k in range(EPOCHS - 10, EPOCHS)
        ]
        row: dict[str, tuple[float, ...]] = {"late curvature": (float(np.mean(late)), np.nan)}
        choices = policies(patrol.n_robots, np.random.default_rng([SEED, team, layout, 1]))
        for i, (name, decide) in enumerate(choices.items()):
            rng = np.random.default_rng([SEED, team, layout, 2, i])
            run = run_patrol(patrol, decide, EPOCHS, rng, start)
            share = float(np.mean(run.gain / run.optimum))
            row[name] = (
                float(run.trajectory_information[-1] / total),
                share,
                area_ratio(patrol, run, reference),
            )
            if name in SPLIT:
                row[f"split {name}"] = split_loss(patrol, run)
        out[kind] = row
    return out


def paired(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> str:
    d = a - b
    boot = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return f"{100 * d.mean():+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] points, ahead on {100 * np.mean(d > 0):.0f}%"


def main() -> None:
    jobs = [(t, i) for i in range(LAYOUTS) for t in range(len(TEAMS))]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run_layout, jobs, chunksize=4))
    team = np.array([t for t, _ in jobs])
    rng = np.random.default_rng(0)
    for kind in ("still", "wandering"):
        score = {n: np.array([r[kind][n][0] for r in results]) for n in results[0][kind]}
        share = {n: np.array([r[kind][n][1] for r in results]) for n in results[0][kind]}
        curv = score.pop("late curvature")
        area = {
            n: np.array([r[kind][n][2] for r in results])
            for n in results[0][kind]
            if len(results[0][kind][n]) == 3
        }
        print(f"\n{kind} targets, {len(jobs)} layouts, late curvature {curv.mean():.2f}")
        for name in SPLIT:
            robots, heads = score.pop(f"split {name}").mean(), share[f"split {name}"].mean()
            print(
                f"  {name:26s} epoch loss {100 * (robots + heads):.1f}%: wrong robots "
                f"{100 * robots:.1f}, wrong head-count {100 * heads:.1f}"
            )
        for name, x in score.items():
            by_team = " ".join(f"{x[team == t].mean():.3f}" for t in range(len(TEAMS)))
            print(
                f"  {name:26s} info/ref mean {x.mean():.3f} p5 {np.quantile(x, 0.05):.3f} "
                f"min {x.min():.3f} | by team {by_team} | epoch share {share[name].mean():.3f} "
                f"| ellipse area {np.exp(np.log(area[name]).mean()):.3f}"
            )
        for a, b in (
            ("learn exact", "learn count_only"),
            ("learn exact", "learn own_only"),
            ("learn own_only", "learn count_only"),
            ("learn strength_sum", "learn own_only"),
            ("turns exact", "learn exact"),
            ("turns own_only", "turns count_only"),
            ("turns strength_sum", "turns own_only"),
            ("turns random strengths", "turns strength_sum"),
            ("turns miscalibrated", "turns strength_sum"),
            ("turns random directions", "turns strength_sum"),
            ("learn equal shares", "learn count_only"),
            ("learn equal shares", "learn own_only"),
            ("learn equal shares", "learn strength_sum"),
            ("turns equal shares", "turns count_only"),
            ("turns equal shares", "turns own_only"),
            ("turns equal shares", "turns strength_sum"),
        ):
            print(f"    {a} - {b}: {paired(score[a], score[b], rng)}")
        for how in ("learn", "turns"):
            worse = area[f"{how} count_only"] > area[f"{how} own_only"]
            print(f"    {how}: count only's ellipses larger than own only's on {worse.mean():.0%}")


if __name__ == "__main__":
    main()
