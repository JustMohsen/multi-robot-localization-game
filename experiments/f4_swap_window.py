"""F4: the worse the swapped equilibrium, the less misalignment it survives.

Two robots, two equally weighted targets, identity priors; robot A adds S at target 1 and W at
target 2, robot B the reverse, with B's views rotated by theta. For each W, S runs from W
(the swap is optimal) to W^2 + W (the aligned swap is a weak equilibrium earning exactly
1/(1+c)). Lines: the analytic window of Proposition 6 against the swap's share of the optimum.
Markers: windows found by bisecting the enumerated equilibrium set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style, theory
from looktogether.equilibria import enumerate_game
from looktogether.scene import swapped_scene

ROOT = Path(__file__).resolve().parents[1]
WEAK = {0.5: "#84b9f3", 1.0: "#257de0", 4.0: "#0f4a96"}
"""W and its step on the sequential blue ramp: lighter is weaker."""


def enumerated_window(strong: float, weak: float) -> float:
    """Largest misalignment at which enumeration still lists the swap as an equilibrium."""

    def swap_survives(theta: float) -> bool:
        result = enumerate_game(swapped_scene(strong, weak, theta))
        return (1, 0) in {tuple(p) for p in result.nash_profiles.tolist()}

    lo, hi = 0.0, np.pi / 2
    if swap_survives(hi):
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if swap_survives(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def main() -> None:
    style.apply()
    fig, ax = style.plt.subplots(figsize=(style.COLUMN_WIDTH, 2.45))
    style.reference_line(ax, x=0.5)

    for weak, color in WEAK.items():
        top = float(theory.tight_strong(weak))
        strong = weak + (top - weak) * np.logspace(-7, 0, 800)
        share = theory.swap_ratio(strong, weak)
        window = np.degrees(theory.swap_window(strong, weak))
        ax.plot(share, window, color=color, zorder=3, label=f"$W={weak:g}$")

        checks = weak + (top - weak) * np.array([0.15, 0.4, 0.65, 0.85, 0.97])
        found = [np.degrees(enumerated_window(float(s), weak)) for s in checks]
        ax.scatter(
            theory.swap_ratio(checks, weak),
            found,
            s=14,
            facecolor=style.SURFACE,
            edgecolor=color,
            linewidths=1.0,
            zorder=4,
        )

    s_ex, w_ex = 19.0, 4.0
    x_ex = float(theory.swap_ratio(s_ex, w_ex))
    y_ex = float(np.degrees(theory.swap_window(s_ex, w_ex)))
    ax.scatter(
        [x_ex], [y_ex], s=30, color=WEAK[4.0], edgecolor=style.SURFACE, linewidths=1.2, zorder=5
    )
    style.label(ax, 0.506, 36, f"$S=19$, $W=4$:\n{100 * x_ex:.0f}%, {y_ex:.1f}°", ha="left")
    ax.annotate(
        "",
        xy=(x_ex, y_ex + 1.8),
        xytext=(0.515, 30.5),
        arrowprops={"arrowstyle": "-", "color": style.INK_SECONDARY, "lw": 0.6},
    )
    style.label(ax, 0.506, 86, "Vetta: 1/2", ha="left", color=style.INK_SECONDARY)
    ax.scatter(
        [],
        [],
        s=14,
        facecolor=style.SURFACE,
        edgecolor=style.INK_SECONDARY,
        linewidths=1.0,
        label="enumerated",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.05, 0.9), handletextpad=0.6)

    ax.set_xlim(0.48, 1.0)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("swapped equilibrium / optimum")
    ax.set_ylabel("misalignment it survives (deg)")
    style.save(fig, ROOT, "f4_swap_window")


if __name__ == "__main__":
    main()
