"""F3: how bad is the worst equilibrium, against the curvature bound?

Each dot is one random scene from the default ensemble (N <= 6 robots, M <= 3 targets, noise
spanning several orders of magnitude): its total curvature c against the worst pure
equilibrium's share of the optimum, by exhaustive enumeration. The dashed curve is the bound
1/(1+c) of Theorem 7; the open markers are the aligned two-robot scenes of Theorem 10, which
attain it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style, theory
from looktogether.ensemble import default_ensemble
from looktogether.equilibria import enumerate_game
from looktogether.objective import curvature
from looktogether.scene import swapped_scene

ROOT = Path(__file__).resolve().parents[1]
TIGHT_WEAK = (0.15, 0.4, 1.0, 2.0, 4.0, 10.0, 40.0)


def main() -> None:
    stats = default_ensemble()
    np.savez(ROOT / "runs" / "ensemble.npz", **stats)
    c, worst = stats["curvature"], stats["worst_exact"]

    style.apply()
    fig, ax = style.plt.subplots(figsize=(style.COLUMN_WIDTH, 2.45))
    optimal = worst > 1 - 1e-9
    ax.scatter(c[optimal], worst[optimal], s=2, color=style.BLUE, alpha=0.15, lw=0, zorder=2)
    ax.scatter(c[~optimal], worst[~optimal], s=3, color=style.BLUE, alpha=0.45, lw=0, zorder=2)

    grid = np.linspace(0, 1, 200)
    ax.plot(
        grid,
        theory.curvature_bound(grid),
        color=style.INK_SECONDARY,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        zorder=3,
    )
    style.reference_line(ax, y=0.5)

    tight_c, tight_share = [], []
    for weak in TIGHT_WEAK:
        result = enumerate_game(swapped_scene(float(theory.tight_strong(weak)), weak))
        tight_c.append(curvature(swapped_scene(float(theory.tight_strong(weak)), weak)))
        tight_share.append(result.worst_nash_ratio)
    ax.scatter(
        tight_c,
        tight_share,
        s=22,
        facecolor=style.SURFACE,
        edgecolor=style.ORANGE,
        linewidths=1.2,
        zorder=4,
    )

    style.label(ax, 0.04, 0.80, r"$1/(1+c)$", color=style.INK_SECONDARY)
    style.label(ax, 0.02, 0.475, "Vetta: 1/2", color=style.INK_SECONDARY)
    style.label(ax, 0.26, 0.545, "aligned scenes (Thm. 10)", ha="left")
    share_optimal = 100 * optimal.mean()
    style.label(
        ax,
        0.02,
        1.035,
        f"{share_optimal:.0f}% of {len(c):,} scenes: every equilibrium optimal",
        ha="left",
        color=style.INK_SECONDARY,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0.44, 1.06)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("total curvature $c$")
    ax.set_ylabel("worst equilibrium / optimum")
    style.save(fig, ROOT, "f3_curvature_bound")

    worst_overall = worst.min()
    print(
        f"scenes {len(c)}, all equilibria optimal {share_optimal:.1f}%, "
        f"worst share {worst_overall:.3f} at c = {c[np.argmin(worst)]:.3f}, "
        f"min slack over bound {np.min(worst - theory.curvature_bound(c)):.4f}"
    )


if __name__ == "__main__":
    main()
