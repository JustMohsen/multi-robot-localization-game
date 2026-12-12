"""F10: the herding patrol of F7 with targets that random-walk.

Every target wanders about its start with diffusion q, so its covariance grows by qT per epoch.
Everything else is F7: the same paths, naive start, negotiation, commit rule and seeds. The run
is scored by trajectory information, the sum of the epoch gains, which for static targets is
F7's team information.

(a) Trajectory information relative to the myopic reference, with each target wandering WANDER
m per epoch. (b) Each epoch's committed share of its own optimum, against 1/(1+c_k) along the
reference run. (c) How many robots observe the heavy target. (d) Panel (a)'s final ratio against
how far targets wander per epoch, sqrt(qT); the leftmost point is F7.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style
from looktogether.feedback import Feedback
from looktogether.objective import curvature
from looktogether.patrol import (
    Negotiation,
    Patrol,
    PatrolRun,
    epoch_optimum,
    herding_patrol,
    own_best,
    run_patrol,
)
from looktogether.theory import curvature_bound

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261213  # F7's, so the zero-noise point of (d) is F7
EPOCHS, SEEDS = 25, 20
ROUNDS, WINDOW = 150, 50
WANDER = 0.5
"""Random-walk standard deviation per epoch in (a)-(c), m."""
SWEEP = np.round(np.arange(0.0, 1.01, 0.1), 2)
MODELS = {
    Feedback.EXACT: ("exact", style.BLUE),
    Feedback.COUNT_ONLY: ("count only", style.ORANGE),
    Feedback.OWN_ONLY: ("own only", style.AQUA),
}
TEXT_ONLY = {Feedback.STRENGTH_SUM: "strength sum"}
"""Feedback models run and reported in the text but not drawn."""
LATE = 10
"""The last epochs, where the run has settled."""


def patrol_wandering(wander: float) -> Patrol:
    epoch = herding_patrol().epoch
    return herding_patrol(diffusion=wander**2 / epoch)


def runs_for(patrol: Patrol) -> tuple[PatrolRun, dict[Feedback, list[PatrolRun]]]:
    naive = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start=naive)
    runs = {
        f: [
            run_patrol(
                patrol,
                Negotiation(feedback=f, rounds=ROUNDS, window=WINDOW),
                EPOCHS,
                np.random.default_rng([SEED, s]),
                start=naive,
            )
            for s in range(SEEDS)
        ]
        for f in [*MODELS, *TEXT_ONLY]
    }
    return reference, runs


def ratio(runs: list[PatrolRun], reference: PatrolRun) -> np.ndarray:
    """(seeds, K) trajectory information over the reference's at each epoch's end."""
    base = reference.trajectory_information[1:]
    return np.array([r.trajectory_information[1:] / base for r in runs])


def on_heavy(run: PatrolRun) -> np.ndarray:
    return np.asarray((run.assignment == 0).sum(axis=1))


def main() -> None:
    patrol = patrol_wandering(WANDER)
    reference, runs = runs_for(patrol)
    curv = np.array(
        [curvature(patrol.epoch_game(k, reference.prior[k], None)) for k in range(EPOCHS)]
    )

    sweep: dict[Feedback, list[np.ndarray]] = {f: [] for f in [*MODELS, *TEXT_ONLY]}
    sweep_share: dict[Feedback, list[float]] = {f: [] for f in sweep}
    sweep_curv = []
    for wander in SWEEP:
        p = patrol_wandering(float(wander))
        ref, by_model = runs_for(p)
        for f, rs in by_model.items():
            sweep[f].append(ratio(rs, ref)[:, -1])
            sweep_share[f].append(float(np.mean([r.gain[-LATE:] / r.optimum[-LATE:] for r in rs])))
        sweep_curv.append(
            np.mean(
                [
                    curvature(p.epoch_game(k, ref.prior[k], None))
                    for k in range(EPOCHS - LATE, EPOCHS)
                ]
            )
        )

    style.apply()
    fig, (ax_a, ax_b, ax_c, ax_d) = style.plt.subplots(
        1, 4, figsize=(style.TEXT_WIDTH, 2.1), gridspec_kw={"wspace": 0.55}
    )
    t = reference.times[1:]
    epochs = np.arange(EPOCHS)
    for f, (name, color) in MODELS.items():
        r = ratio(runs[f], reference)
        lo, hi = np.quantile(r, [0.1, 0.9], axis=0)
        ax_a.fill_between(t, lo, hi, color=color, alpha=style.WASH_ALPHA, linewidth=0)
        ax_a.plot(t, r.mean(axis=0), color=color, label=name, zorder=3)
        share = np.array([run.gain / run.optimum for run in runs[f]]).mean(axis=0)
        ax_b.plot(epochs, share, color=color, zorder=3)
        ax_c.plot(
            epochs, np.array([on_heavy(run) for run in runs[f]]).mean(axis=0), color=color, zorder=3
        )
        final = np.array(sweep[f])
        lo, hi = np.quantile(final, [0.1, 0.9], axis=1)
        ax_d.fill_between(SWEEP, lo, hi, color=color, alpha=style.WASH_ALPHA, linewidth=0)
        ax_d.plot(SWEEP, final.mean(axis=1), color=color, marker="o", markersize=3, zorder=3)

    style.reference_line(ax_a, y=1.0)
    ax_a.legend(loc="lower right")
    ax_a.set_xlim(0, t[-1])
    ax_a.set_ylim(0.7, 1.01)
    ax_a.set_xlabel("time (s)")
    ax_a.set_ylabel("trajectory information /\nmyopic optimum")
    ax_a.set_title("(a) over the run", loc="left", color=style.INK)

    ax_b.plot(
        epochs,
        curvature_bound(curv),
        color=style.INK_SECONDARY,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        zorder=2,
    )
    style.label(ax_b, 12, 0.57, "$1/(1+c_k)$", ha="left", color=style.INK_SECONDARY)
    ax_b.set_xlim(0, EPOCHS - 1)
    ax_b.set_ylim(0.45, 1.02)
    ax_b.set_xlabel("epoch $k$")
    ax_b.set_ylabel("share of the epoch optimum")
    ax_b.set_title("(b) each epoch", loc="left", color=style.INK)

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

    style.reference_line(ax_d, y=1.0)
    ax_d.axvline(WANDER, color=style.INK_SECONDARY, linestyle=(0, (1, 2)), linewidth=0.8, zorder=1)
    ax_d.set_xlim(0, SWEEP[-1])
    ax_d.set_ylim(0.7, 1.01)
    ax_d.set_xlabel(r"wander per epoch $\sqrt{qT}$ (m)")
    ax_d.set_ylabel("final ratio, as in (a)")
    ax_d.set_title("(d) against wander", loc="left", color=style.INK)

    style.save(fig, ROOT, "f10_moving")

    print(f"wander {WANDER} m per epoch, q = {patrol.diffusion[0]:.4f} m^2/s")
    print(f"epoch curvature along the myopic run: {np.round(curv[[0, 1, 2, 5, 10, 24]], 2)}")
    print(
        f"myopic reference: trajectory info {reference.trajectory_information[-1]:.1f} nats, "
        f"final areas {np.round(reference.ellipse_area()[-1], 2)}, "
        f"on heavy late {on_heavy(reference)[-LATE:].mean():.1f}"
    )
    names = {f: name for f, (name, _) in MODELS.items()} | TEXT_ONLY
    for f, name in names.items():
        r = ratio(runs[f], reference)
        share = np.array([run.gain / run.optimum for run in runs[f]])
        heavy = np.array([on_heavy(run) for run in runs[f]])
        print(
            f"{name:12s} info/ref @ epochs 1,2,5,10,25 {np.round(r.mean(0)[[0, 1, 4, 9, 24]], 3)}"
            f" | epoch share mean {share.mean():.3f} late {share[:, -LATE:].mean():.3f}"
            f" first {share[:, 0].mean():.3f}"
            f" | on heavy late {heavy[:, -LATE:].mean():.1f}, all five {np.mean(heavy[:, -LATE:] == 5):.0%}"
        )
    print(f"sweep wander {SWEEP}")
    print(f"  late curvature {np.round(sweep_curv, 2)}")
    for f, name in names.items():
        final = np.array(sweep[f]).mean(axis=1)
        print(f"  {name:12s} final {np.round(final, 3)}")
        print(f"  {'':12s} late share {np.round(sweep_share[f], 3)}")


if __name__ == "__main__":
    main()
