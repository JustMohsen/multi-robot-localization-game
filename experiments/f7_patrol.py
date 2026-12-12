"""F7: the herding patrol under each feedback model.

Every policy starts from the naive assignment, each robot at its own best target, which herds
all five robots onto the heavy target. Each epoch the robots negotiate for ROUNDS rounds of
log-linear learning, warm-started from the last assignment, and commit to the assignment played
most in the last WINDOW rounds. The reference commits each epoch game's optimum.

(a) Team information relative to that myopic reference. (b) Each epoch's committed share of its
own optimum, against the per-epoch bound 1/(1+c_k) along the reference run. (c) How many robots
observe the heavy target. The script also prints each target's final 95% ellipse area.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style
from looktogether.feedback import Feedback
from looktogether.objective import curvature, one_hot, set_gain, team_gain
from looktogether.patrol import (
    Negotiation,
    PatrolRun,
    epoch_optimum,
    herding_patrol,
    own_best,
    run_patrol,
)
from looktogether.theory import curvature_bound

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261213
EPOCHS, SEEDS = 25, 20
ROUNDS, WINDOW = 150, 50
MODELS = {
    Feedback.EXACT: ("exact", style.BLUE),
    Feedback.COUNT_ONLY: ("count only", style.ORANGE),
    Feedback.OWN_ONLY: ("own only", style.AQUA),
}
TEXT_ONLY = {Feedback.STRENGTH_SUM: "strength sum"}
"""Feedback models run and reported in the text but not drawn."""
TARGETS = ("heavy", "north", "south")
SWEEPER = 3


def epoch_curvature(run: PatrolRun) -> np.ndarray:
    patrol = herding_patrol()
    heading = None
    values = []
    for k in range(run.n_epochs):
        values.append(curvature(patrol.epoch_game(k, run.information[k], heading)))
        heading = patrol.heading_after(k, run.assignment[k])
    return np.array(values)


def sweeper_values(run: PatrolRun) -> np.ndarray:
    """(K, 3) for the sweeper, every other robot as committed: what it adds at the heavy target,
    what it adds at its best light target (nats), and the angle between its view of the heavy
    target and that target's long axis at the epoch start (degrees)."""
    patrol = herding_patrol()
    heading = None
    rows = []
    for k in range(run.n_epochs):
        game = patrol.epoch_game(k, run.information[k], heading)
        options = np.repeat(run.assignment[k][None], patrol.n_targets, axis=0)
        options[:, SWEEPER] = np.arange(patrol.n_targets)
        mask = one_hot(options, patrol.n_targets)
        mask[:, SWEEPER] = 0.0
        added = team_gain(game, options) - set_gain(game, mask)
        bearing = patrol.bearings((k + 0.5) * patrol.epoch)[SWEEPER, 0]
        long_axis = np.linalg.eigh(np.linalg.inv(run.information[k, 0]))[1][:, 1]
        cosine = abs(np.cos(bearing) * long_axis[0] + np.sin(bearing) * long_axis[1])
        rows.append((added[0], added[1:].max(), np.degrees(np.arccos(min(cosine, 1.0)))))
        heading = patrol.heading_after(k, run.assignment[k])
    return np.array(rows)


def on_heavy(run: PatrolRun) -> np.ndarray:
    """(K,) how many robots observe the heavy target in each epoch."""
    return np.asarray((run.assignment == 0).sum(axis=1))


def main() -> None:
    patrol = herding_patrol()
    naive = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start=naive)
    curv = epoch_curvature(reference)

    runs: dict[Feedback, list[PatrolRun]] = {}
    for f in [*MODELS, *TEXT_ONLY]:
        negotiate = Negotiation(feedback=f, rounds=ROUNDS, window=WINDOW)
        runs[f] = [
            run_patrol(patrol, negotiate, EPOCHS, np.random.default_rng([SEED, s]), start=naive)
            for s in range(SEEDS)
        ]

    style.apply()
    fig, (ax_a, ax_b, ax_c) = style.plt.subplots(
        1, 3, figsize=(style.TEXT_WIDTH, 2.1), gridspec_kw={"wspace": 0.42}
    )
    t = reference.times[1:]
    for f, (name, color) in MODELS.items():
        ratio = np.array([r.team_information[1:] / reference.team_information[1:] for r in runs[f]])
        lo, hi = np.quantile(ratio, [0.1, 0.9], axis=0)
        ax_a.fill_between(t, lo, hi, color=color, alpha=style.WASH_ALPHA, linewidth=0)
        ax_a.plot(t, ratio.mean(axis=0), color=color, label=name, zorder=3)
        share = np.array([r.gain / r.optimum for r in runs[f]]).mean(axis=0)
        ax_b.plot(np.arange(EPOCHS), share, color=color, zorder=3)
    style.reference_line(ax_a, y=1.0)
    ax_a.legend(loc="lower right")
    ax_a.set_xlim(0, t[-1])
    ax_a.set_ylim(0.7, 1.01)
    ax_a.set_xlabel("time (s)")
    ax_a.set_ylabel("team information / myopic optimum")
    ax_a.set_title("(a) information over the run", loc="left", color=style.INK)

    ax_b.plot(
        np.arange(EPOCHS),
        curvature_bound(curv),
        color=style.INK_SECONDARY,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        zorder=2,
    )
    style.label(ax_b, 3.5, 0.6, "$1/(1+c_k)$", ha="left", color=style.INK_SECONDARY)
    ax_b.set_xlim(0, EPOCHS - 1)
    ax_b.set_ylim(0.5, 1.02)
    ax_b.set_xlabel("epoch $k$")
    ax_b.set_ylabel("share of the epoch optimum")
    ax_b.set_title("(b) each epoch's game", loc="left", color=style.INK)

    epochs = np.arange(EPOCHS)
    for f, (_, color) in MODELS.items():
        herd = np.array([on_heavy(r) for r in runs[f]]).mean(axis=0)
        ax_c.plot(epochs, herd, color=color, zorder=3)
    ax_c.step(
        epochs,
        on_heavy(reference),
        where="mid",
        color=style.INK,
        linewidth=1.0,
        zorder=4,
        label="myopic optimum",
    )
    ax_c.legend(loc="lower right")
    ax_c.set_xlim(0, EPOCHS - 1)
    ax_c.set_ylim(0, 5.2)
    ax_c.set_xlabel("epoch $k$")
    ax_c.set_ylabel("robots on the heavy target")
    ax_c.set_title("(c) herding", loc="left", color=style.INK)

    style.save(fig, ROOT, "f7_patrol")

    final = {f: np.array([r.ellipse_area()[-1] for r in runs[f]]).mean(axis=0) for f in runs}
    print(f"epoch curvature along the myopic run: {np.round(curv[[0, 1, 2, 5, 10, 24]], 2)}")
    print(
        f"myopic reference: info {reference.team_information[-1]:.2f} nats, "
        f"areas {np.round(reference.ellipse_area()[-1], 3)}, first {reference.assignment[0]}"
    )
    sweep = sweeper_values(reference)[:9]
    print(f"sweeper on the myopic run, epochs 0-8: on {reference.assignment[:9, SWEEPER]}")
    print(f"  adds at heavy {np.round(sweep[:, 0], 2)}")
    print(f"  adds at light {np.round(sweep[:, 1], 2)}")
    print(f"  view off the heavy target's long axis {np.round(sweep[:, 2]).astype(int)}")
    names = {f: name for f, (name, _) in MODELS.items()} | TEXT_ONLY
    for f, name in names.items():
        ratio = np.array([r.team_information[1:] / reference.team_information[1:] for r in runs[f]])
        share = np.array([r.gain / r.optimum for r in runs[f]])
        dwell = np.mean([r.dwell.mean() for r in runs[f]])
        first = runs[f][0].assignment[0]
        print(
            f"{name:12s} info/ref @ epochs 1,2,5,10,25 {np.round(ratio.mean(0)[[0, 1, 4, 9, 24]], 3)}"
            f" | epoch share @0,1,2 {np.round(share.mean(0)[:3], 3)} mean {share.mean():.3f}"
            f" | final areas {np.round(final[f], 3)} | dwell {dwell:.2f} | first {first}"
            f" | on heavy @0..7 {np.round(np.mean([on_heavy(r) for r in runs[f]], axis=0)[:8], 1)}"
        )


if __name__ == "__main__":
    main()
