"""F9: the predicted information against an estimator on simulated ranges.

(a), (b) F1's robot R1 alone on T1, 10 m away with noise 1/3 m: estimation errors over many
trials, with the predicted (dashed) and empirical (solid) 95% ellipses, for the paper's 1 m prior
and a 3 m one. A range curves across a wide prior, so the errors bend along the arc.
(c) One range of strength alpha: realized over predicted gain against the prior's sag over the
range noise, sigma0^2 / (d sigma). Markers: Monte Carlo against the linear twin; lines: the
second-order law ln(1 + alpha) - ln(1 + 3 alpha^2 sigma0^2 / (4 (1 + alpha) d^2)).
(d) F7's reference patrol replayed on simulated ranges, as ratios to the game's midpoint
prediction: the prediction from the ranges as taken along the paths, and the gain realized by
an iterated EKF, open loop and with each epoch's game linearized at the current estimates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style
from looktogether.estimator import (
    Ranges,
    curvature_loss,
    gauss_newton,
    information_at,
    monte_carlo,
    simulate,
    track,
    track_in_loop,
)
from looktogether.patrol import CHI2_95, epoch_optimum, herding_patrol, own_best, run_patrol
from looktogether.scene import RangeSensor

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261214
SENSOR = RangeSensor(sigma_ref=1.0 / 3.0, range_ref=10.0)
R1 = (-10.0, 0.0)
PRIORS = (1.0, 3.0)
ALPHAS = {1.0: "#9cc4f0", 9.0: style.BLUE, 100.0: "#0f4a94"}
EPOCHS, PATROL_TRIALS, LOOP_TRIALS = 25, 4000, 1500
CLOUD_TRIALS, CLOUD_POINTS, SWEEP_TRIALS = 40000, 700, 40000


def ellipse(cov: np.ndarray) -> np.ndarray:
    """(2, 200) the 95% ellipse of a covariance, centred at zero."""
    w, v = np.linalg.eigh(cov)
    angle = np.linspace(0, 2 * np.pi, 200)
    return np.asarray(
        v @ (np.sqrt(CHI2_95 * w)[:, None] * np.stack([np.cos(angle), np.sin(angle)]))
    )


def cloud_panel(ax: style.Axes, prior_std: float, rng: np.random.Generator, title: str) -> float:
    ranges = Ranges.from_sensors([R1], [SENSOR])
    prior_cov = np.eye(2) * prior_std**2
    truth = rng.multivariate_normal((0.0, 0.0), prior_cov, size=CLOUD_TRIALS)
    noise = rng.standard_normal((CLOUD_TRIALS, 1))
    estimate = gauss_newton(
        (0.0, 0.0), np.linalg.inv(prior_cov), ranges, simulate(truth, ranges, noise)
    )
    error = estimate.mean - truth
    predicted = np.linalg.inv(np.linalg.inv(prior_cov) + information_at((0.0, 0.0), ranges))
    ax.scatter(*error[:CLOUD_POINTS].T, s=1.5, color=style.BLUE, alpha=0.25, linewidths=0, zorder=2)
    ax.plot(
        *ellipse(predicted),
        color=style.INK_SECONDARY,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        zorder=3,
    )
    ax.plot(*ellipse(error.T @ error / CLOUD_TRIALS), color=style.BLUE, zorder=4)
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", color=style.INK)
    consistency = monte_carlo((0.0, 0.0), prior_cov, ranges, CLOUD_TRIALS, rng)
    return 1 - consistency.loss / consistency.predicted_gain


def main() -> None:
    rng = np.random.default_rng(SEED)
    style.apply()
    fig, (ax_a, ax_b, ax_c, ax_d) = style.plt.subplots(
        1,
        4,
        figsize=(style.TEXT_WIDTH, 2.25),
        gridspec_kw={"width_ratios": [0.62, 0.62, 1.2, 1.2], "wspace": 0.5},
    )

    shares = []
    for ax, prior_std, tag in ((ax_a, 1.0, "(a)"), (ax_b, 3.0, "(b)")):
        share = cloud_panel(ax, prior_std, rng, f"{tag} {prior_std:.0f} m prior")
        shares.append(share)
        style.label(
            ax,
            0.5,
            0.985,
            f"{100 * share:.0f}% realized",
            transform=ax.transAxes,
            ha="center",
            va="top",
            bbox={"facecolor": style.SURFACE, "edgecolor": "none", "pad": 1.0},
        )
    ax_a.set_xlim(-1.2, 1.2)
    ax_a.set_ylim(-3.6, 4.2)
    ax_a.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax_b.set_xlim(-3.0, 6.0)
    ax_b.set_ylim(-10.8, 12.6)
    ax_a.set_xlabel("east error (m)")
    ax_b.set_xlabel("east error (m)")
    ax_a.set_ylabel("north error (m)")

    sweep_rows = []
    for alpha, color in ALPHAS.items():
        sag = np.geomspace(0.01, 3.0, 300)
        ratio = sag / np.sqrt(alpha)  # sigma0 / d, since sag = (sigma0 / d) sqrt(alpha)
        keep = ratio <= 0.5
        law = 1 - curvature_loss(alpha, ratio[keep], 1.0) / np.log1p(alpha)
        ax_c.plot(sag[keep], law, color=color, zorder=3)
        points = np.geomspace(0.02, 3.0, 9)
        points = points[points / np.sqrt(alpha) <= 0.5]
        mc = []
        for b in points:
            prior_std = 10.0 * b / np.sqrt(alpha)
            sensor = RangeSensor(sigma_ref=prior_std / np.sqrt(alpha), range_ref=10.0, exponent=0.0)
            c = monte_carlo(
                (0.0, 0.0),
                np.eye(2) * prior_std**2,
                Ranges.from_sensors([(-10.0, 0.0)], [sensor]),
                SWEEP_TRIALS,
                rng,
            )
            mc.append(1 - c.loss / c.predicted_gain)
            sweep_rows.append((alpha, b, mc[-1], float(law[np.argmin(np.abs(sag[keep] - b))])))
        ax_c.scatter(
            points, mc, s=12, facecolor=style.SURFACE, edgecolor=color, linewidths=1.0, zorder=4
        )
        ax_c.plot([], [], color=color, label=f"$\\alpha={alpha:g}$")
    style.reference_line(ax_c, y=0.95)
    style.label(ax_c, 0.012, 0.935, "95%", va="top", color=style.INK_SECONDARY)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.01, 3.0)
    ax_c.set_ylim(0.3, 1.03)
    ax_c.legend(loc="lower left")
    ax_c.set_xlabel(r"sag over noise, $\sigma_0^2/(d\sigma)$")
    ax_c.set_ylabel("realized / predicted gain")
    ax_c.set_title("(c) one range", loc="left", color=style.INK)

    patrol = herding_patrol()
    naive = own_best(patrol.epoch_game(0, patrol.prior_information, None))
    reference = run_patrol(patrol, epoch_optimum, EPOCHS, np.random.default_rng(0), start=naive)
    tracking = track(patrol, reference, PATROL_TRIALS, np.random.default_rng([SEED, 1]))
    loop = track_in_loop(
        patrol,
        EPOCHS,
        LOOP_TRIALS,
        np.random.default_rng([SEED, 2]),
        start=naive,
        reference=reference.assignment,
    )
    open_raw = track(patrol, reference, LOOP_TRIALS, np.random.default_rng([SEED, 2]))
    midpoint = tracking.team(tracking.midpoint)[1:]
    epochs = np.arange(1, EPOCHS + 1)
    ax_d.plot(
        epochs,
        tracking.team(tracking.along_path)[1:] / midpoint,
        color=style.INK_SECONDARY,
        linewidth=1.0,
        label="along the paths",
        zorder=2,
    )
    ax_d.plot(
        epochs,
        tracking.team(tracking.realized)[1:] / midpoint,
        color=style.BLUE,
        label="realized",
        zorder=3,
    )
    ax_d.plot(
        epochs,
        loop.team(loop.raw_realized)[1:] / midpoint,
        color=style.BLUE,
        linestyle=(0, (3.5, 2)),
        label="realized in the loop",
        zorder=3,
    )
    style.reference_line(ax_d, y=1.0)
    ax_d.set_xlim(1, EPOCHS)
    ax_d.set_ylim(0.97, 1.035)
    ax_d.set_xlabel("epoch $k$")
    ax_d.set_ylabel("over midpoint prediction")
    ax_d.legend(loc="lower right")
    ax_d.set_title("(d) the patrol", loc="left", color=style.INK)

    style.save(fig, ROOT, "f9_estimator")

    print(
        f"F1, R1 alone: realized/predicted {shares[0]:.3f} (1 m prior), {shares[1]:.3f} (3 m prior)"
    )
    for name, robots in (
        ("R1 alone", [R1]),
        ("perpendicular pair", [R1, (0.0, -10.0)]),
        ("opposed pair", [R1, (10.0, 0.0)]),
    ):
        c = monte_carlo(
            (0.0, 0.0), np.eye(2), Ranges.from_sensors(robots, [SENSOR] * len(robots)), 100000, rng
        )
        print(
            f"  1 m prior, {name:18s}: predicted {c.predicted_gain:.3f}, loss {c.loss:.4f} "
            f"({100 * c.loss / c.predicted_gain:.1f}%), NEES {c.mean_nees:.3f}"
        )
    for alpha, b, mc, law in sweep_rows:
        print(f"  sweep alpha={alpha:5g} sag/noise={b:6.3f}: MC {mc:.4f} law {law:.4f}")
    for alpha in ALPHAS:
        sag = np.geomspace(0.01, 5, 5000)
        law = 1 - curvature_loss(alpha, sag / np.sqrt(alpha), 1.0) / np.log1p(alpha)
        print(
            f"  law: 5% short at sag/noise = {sag[np.argmax(law < 0.95)]:.2f} for alpha={alpha:g}"
        )
    real = tracking.team(tracking.realized)[1:] / midpoint
    along = tracking.team(tracking.along_path)[1:] / midpoint
    print(
        f"patrol: realized/midpoint {real.min():.4f}..{real.max():.4f}, final {real[-1]:.4f}; "
        f"along/midpoint {along.min():.4f}..{along.max():.4f}, final {along[-1]:.4f}; "
        f"NEES {tracking.nees[1:].min():.2f}..{tracking.nees[1:].max():.2f}"
    )
    differ = (loop.assignment != reference.assignment[None]).any(axis=2)
    assert loop.reference_share is not None
    share = loop.reference_share[differ]
    se = 2 * np.sqrt((patrol.weight**2).sum() / LOOP_TRIALS)
    print(
        f"in the loop: assignment differs in {100 * differ.mean():.0f}% of epochs "
        f"({100 * differ[:, :5].mean():.0f}% of the first five); where it differs the plan earns "
        f"median {np.median(share):.3f}, 5th pct {np.quantile(share, 0.05):.3f} of the committed "
        f"assignment; final realized {loop.team(loop.raw_realized)[-1]:.2f} in the loop vs "
        f"{open_raw.team(open_raw.raw_realized)[-1]:.2f} open loop (same targets, SE ~{se:.2f} each); "
        f"NEES {loop.nees[1:].min():.2f}..{loop.nees[1:].max():.2f}"
    )


if __name__ == "__main__":
    main()
