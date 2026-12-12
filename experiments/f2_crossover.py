"""F2: when should the second robot join the first? Crossover phase diagram in (theta, rho).

Two identical robots, identity priors, weights (rho, 1). The second robot belongs at target 1
iff rho (1 - c_theta) >= 1, with c_theta the curvature of the pair at angle theta. Lines are the
analytic boundary for three signal-to-noise ratios. Markers are crossover angles found by
bisecting the enumerated optimum, one per weight ratio.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style, theory
from looktogether.equilibria import enumerate_game
from looktogether.scene import two_robot_example

ROOT = Path(__file__).resolve().parents[1]
STRENGTHS = {100.0: style.ORANGE, 9.0: style.BLUE, 1.0: style.AQUA}
LABEL_AT = {100.0: (1.0, 6.85), 9.0: (11.5, 3.05), 1.0: (1.0, 1.83)}
"""Where each curve's direct label sits (theta in degrees, rho), clear of the other curves."""
RHO_MAX = 7.5
RHO_CHECKS = (1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)


def enumerated_crossover(strength: float, rho: float) -> float | None:
    """Smallest angle at which enumeration puts both robots at target 1, by bisection."""

    def doubles_up(theta: float) -> bool:
        return tuple(enumerate_game(two_robot_example(theta, strength, rho)).optimum) == (0, 0)

    lo, hi = 0.0, np.pi / 2
    if doubles_up(lo) or not doubles_up(hi):
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if doubles_up(mid) else (mid, hi)
    return 0.5 * (lo + hi)


def main() -> None:
    style.apply()
    fig, ax = style.plt.subplots(figsize=(style.COLUMN_WIDTH, 2.45))
    theta = np.linspace(0.0, np.pi / 2, 400)
    deg = np.degrees(theta)

    for s, color in STRENGTHS.items():
        ax.plot(deg, theory.crossover_weight_ratio(s, theta), color=color, zorder=3)
        found = [(t, rho) for rho in RHO_CHECKS if (t := enumerated_crossover(s, rho)) is not None]
        t_deg = np.degrees([t for t, _ in found])
        ax.scatter(
            t_deg,
            [rho for _, rho in found],
            s=16,
            facecolor=style.SURFACE,
            edgecolor=color,
            linewidths=1.0,
            zorder=4,
        )
        style.label(ax, *LABEL_AT[s], f"$s={s:g}$", va="bottom")

    theta_star = float(np.degrees(theory.crossover_angle(9.0, 2.0)))
    ax.scatter(
        [theta_star],
        [2.0],
        s=30,
        color=style.BLUE,
        edgecolor=style.SURFACE,
        linewidths=1.2,
        zorder=5,
    )
    style.label(ax, theta_star + 2.0, 2.12, f"{theta_star:.1f}°", va="bottom")

    style.label(ax, 60, 5.0, "both observe target 1", ha="center", color=style.INK_SECONDARY)
    style.label(ax, 1.5, 1.2, "one robot per target", ha="left", color=style.INK_SECONDARY)

    ax.set_xlim(0, 90)
    ax.set_ylim(1, RHO_MAX)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel(r"angle between the two views of target 1, $\theta$ (deg)")
    ax.set_ylabel(r"weight ratio $\rho = w_1 / w_2$")
    style.save(fig, ROOT, "f2_crossover")


if __name__ == "__main__":
    main()
