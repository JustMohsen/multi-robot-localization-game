"""F6: what each feedback model costs.

(a) Over the default random-scene ensemble, the fraction of scenes whose worst equilibrium earns
less than a given share of the optimum, under each feedback model. Strength sum is exact
feedback without the directions, so it is drawn in exact's blue, dashed. Equilibria are those of the
game the robots play under that feedback; every assignment is scored by the true G.
(b) The own-observation collapse of Proposition 10: N identical robots with aligned views and
M = N targets, the first slightly heavier. Line: closed form; markers: enumeration.

Also writes the summary table paper/figures/f6_table.tex, whose last two rows are count-only
feedback paid by the designed rules of F8.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style, theory
from looktogether.ensemble import default_ensemble
from looktogether.equilibria import enumerate_game
from looktogether.feedback import Feedback
from looktogether.scene import SensingGame

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    Feedback.EXACT: ("exact", style.BLUE, "-"),
    Feedback.STRENGTH_SUM: ("strength sum", style.BLUE, (0, (3.5, 2))),
    Feedback.COUNT_ONLY: ("count only", style.ORANGE, "-"),
    Feedback.OWN_ONLY: ("own only", style.AQUA, "-"),
}
DESIGNED = {
    "count_equal_share": "Count only, equal shares",
    "count_optimal": "Count only, optimal rule",
}
STRENGTH = 9.0
EXTRA_WEIGHT = 1e-6


def herding_scene(n_robots: int) -> SensingGame:
    weight = np.ones(n_robots)
    weight[0] += EXTRA_WEIGHT
    return SensingGame.from_angles(
        strength=np.full((n_robots, n_robots), STRENGTH),
        angle=np.zeros((n_robots, n_robots)),
        weight=weight,
    )


def table_row(name: str, worst: np.ndarray) -> str:
    bad = 100 * np.mean(worst < 1 - 1e-9)
    return (
        f"  {name} & {worst.mean():.3f} & {np.quantile(worst, 0.05):.3f} & "
        f"{worst.min():.3f} & {bad:.0f}\\% \\\\"
    )


def write_table(stats: dict[str, np.ndarray]) -> None:
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"  \toprule",
        r"  Feedback & Mean & 5th pct. & Worst & Bad eq. \\",
        r"  \midrule",
    ]
    for feedback, (name, _, _) in MODELS.items():
        lines.append(table_row(name.capitalize(), stats[f"worst_{feedback}"]))
    lines.append(r"  \midrule")
    for key, name in DESIGNED.items():
        lines.append(table_row(name, stats[f"worst_{key}"]))
    lines += [r"  \bottomrule", r"\end{tabular}", ""]
    (ROOT / "paper" / "figures" / "f6_table.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    stats = default_ensemble()
    write_table(stats)

    style.apply()
    fig, (ax_a, ax_b) = style.plt.subplots(
        1, 2, figsize=(style.TEXT_WIDTH, 2.2), gridspec_kw={"wspace": 0.28}
    )

    x = np.linspace(0.3, 1.0, 700)
    for feedback, (name, color, dash) in MODELS.items():
        worst = np.sort(stats[f"worst_{feedback}"])
        below = np.searchsorted(worst, x - 1e-9, side="left") / len(worst)
        ax_a.plot(x, below, color=color, linestyle=dash, label=name, zorder=3)
    style.reference_line(ax_a, x=0.5)
    style.label(ax_a, 0.493, 0.76, "1/2", ha="right", color=style.INK_SECONDARY)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.31, 1.0))
    ax_a.set_xlim(0.3, 1.0)
    ax_a.set_ylim(0, 0.8)
    ax_a.set_xlabel("share of the optimum, $x$")
    ax_a.set_ylabel("scenes whose worst\nequilibrium earns $< x$")
    ax_a.set_title("(a) random scenes", loc="left", color=style.INK)

    n = np.arange(2, 21)
    ax_b.plot(n, theory.own_only_ratio(n, STRENGTH), color=style.AQUA, zorder=3)
    ax_b.plot(n, np.ones_like(n, dtype=float), color=style.BLUE, zorder=3)
    small = np.arange(2, 7)
    own = [enumerate_game(herding_scene(k), Feedback.OWN_ONLY).worst_nash_ratio for k in small]
    exact = [enumerate_game(herding_scene(k)).worst_nash_ratio for k in small]
    for feedback in (Feedback.COUNT_ONLY, Feedback.STRENGTH_SUM):
        share = [enumerate_game(herding_scene(k), feedback).worst_nash_ratio for k in small]
        assert np.allclose(share, 1.0)
    assert np.allclose(exact, 1.0)
    marker = {"s": 14, "facecolor": style.SURFACE, "linewidths": 1.0, "zorder": 4}
    ax_b.scatter(small, own, edgecolor=style.AQUA, **marker)
    ax_b.scatter(small, exact, edgecolor=style.BLUE, **marker)
    style.reference_line(ax_b, y=0.5)
    style.label(ax_b, 20, 1.04, "exact, strength sum, count only", ha="right", va="bottom")
    style.label(ax_b, 20, 0.225, "own only", ha="right", va="bottom")
    style.label(ax_b, 20, 0.52, "1/2", ha="right", va="bottom", color=style.INK_SECONDARY)
    share_10 = float(theory.own_only_ratio(10, STRENGTH))
    ax_b.scatter(
        [10], [share_10], s=26, color=style.AQUA, edgecolor=style.SURFACE, linewidths=1.2, zorder=5
    )
    style.label(ax_b, 9.6, share_10 - 0.05, f"{share_10:.2f} at $N=10$", ha="right", va="top")
    ax_b.set_xlim(2, 20)
    ax_b.set_ylim(0, 1.12)
    ax_b.set_xticks([2, 5, 10, 15, 20])
    ax_b.set_xlabel("robots $N$ (and targets $M=N$), aligned views, $s=9$")
    ax_b.set_ylabel("equilibrium / optimum")
    ax_b.set_title("(b) own-observation collapse", loc="left", color=style.INK)

    style.save(fig, ROOT, "f6_feedback")
    for feedback, (name, _, _) in MODELS.items():
        worst = stats[f"worst_{feedback}"]
        print(
            f"{name:12s} mean {worst.mean():.3f}  p5 {np.quantile(worst, 0.05):.3f}  "
            f"worst {worst.min():.3f}  below 1/2 {100 * np.mean(worst < 0.5):.2f}%  "
            f"bad {100 * np.mean(worst < 1 - 1e-9):.0f}%"
        )

    bound = stats["aligned_rho"] / (1 + stats["aligned_curvature"])
    strength, count, own = (stats[f"worst_{f}"] for f in ("strength_sum", "count_only", "own_only"))
    exact_worst = stats["worst_exact"]
    print(
        f"strength-sum bound rho/(1+c^): min {bound.min():.3f} median {np.median(bound):.3f} max {bound.max():.3f}; "
        f"rho min {stats['aligned_rho'].min():.3f} median {np.median(stats['aligned_rho']):.3f}; "
        f"slack min {np.min(strength - bound):.4f}"
    )
    print(
        f"strength sum vs count only: better {100 * np.mean(strength > count + 1e-9):.0f}%, "
        f"worse {100 * np.mean(strength < count - 1e-9):.0f}%; vs own only: better "
        f"{100 * np.mean(strength > own + 1e-9):.0f}%, worse {100 * np.mean(strength < own - 1e-9):.0f}%; "
        f"vs exact: worse {100 * np.mean(strength < exact_worst - 1e-9):.0f}%, "
        f"better {100 * np.mean(strength > exact_worst + 1e-9):.0f}%"
    )


if __name__ == "__main__":
    main()
