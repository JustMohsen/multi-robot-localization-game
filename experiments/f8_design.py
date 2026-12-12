"""F8: designing the reward.

(a), (b) Exact worst-case share of the optimum, from the programs of Paccagnan, Chandan and Marden,
for a target worth ln(1 + n s) to n observers: marginal contribution, equal shares and the optimal
rule, against team size N at s = 9 and against strength s at N = 6. The curvature bound 1/(1+c)
of the curvature theorem is drawn for comparison. The programs allow any action sets.
(c) Over the default random-scene ensemble, the fraction of scenes whose worst equilibrium earns
less than a given share of the optimum, under count-only feedback paid by each rule, with exact
feedback for reference. Hue is the feedback (orange: count only, as in F6), dash is the rule.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import style
from looktogether.design import (
    equal_share_rule,
    log_welfare,
    marginal_rule,
    optimal_rule,
    price_of_anarchy,
    total_curvature,
)
from looktogether.ensemble import default_ensemble

ROOT = Path(__file__).resolve().parents[1]
DASHED, DOTTED = (0, (3.5, 2)), (0, (1, 1.4))
RULES = {
    "marginal": ("marginal", "-"),
    "equal_share": ("equal shares", DASHED),
    "optimal": ("optimal rule", DOTTED),
}
STRENGTH = 9.0
TEAM = 6


def program_values(strength: float, n: int) -> dict[str, float]:
    w = log_welfare(strength, n)
    return {
        "marginal": price_of_anarchy(marginal_rule(w), w),
        "equal_share": price_of_anarchy(equal_share_rule(w), w),
        "optimal": optimal_rule(w).price_of_anarchy,
        "curvature": 1 / (1 + total_curvature(w)),
    }


def sweep(strengths: np.ndarray, sizes: np.ndarray) -> dict[str, np.ndarray]:
    rows = [program_values(float(s), int(n)) for s, n in np.broadcast(strengths, sizes)]
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def draw_rules(ax: style.Axes, x: np.ndarray, values: dict[str, np.ndarray]) -> None:
    for key in ("optimal", "equal_share", "marginal"):
        name, dash = RULES[key]
        ax.plot(x, values[key], color=style.ORANGE, linestyle=dash, label=name, zorder=3)
    ax.plot(x, values["curvature"], color=style.INK_SECONDARY, linewidth=1.0, zorder=2)
    style.reference_line(ax, y=0.5)


def main() -> None:
    sizes = np.arange(2, 21)
    by_size = sweep(np.full(len(sizes), STRENGTH), sizes)
    strengths = np.geomspace(1e-2, 1e3, 61)
    by_strength = sweep(strengths, np.full(len(strengths), TEAM))
    stats = default_ensemble()

    style.apply()
    fig, (ax_a, ax_b, ax_c) = style.plt.subplots(
        1, 3, figsize=(style.TEXT_WIDTH, 2.25), gridspec_kw={"wspace": 0.3}
    )

    draw_rules(ax_a, sizes, by_size)
    for key, dy in (("optimal", 0.012), ("equal_share", -0.014), ("marginal", 0.013)):
        style.label(ax_a, 20, by_size[key][-1] + dy, RULES[key][0], ha="right")
    style.label(ax_a, 20, by_size["curvature"][-1] + 0.013, "$1/(1+c)$", ha="right")
    style.label(ax_a, 2.3, 0.487, "1/2", color=style.INK_SECONDARY, va="top")
    ax_a.set_xlim(2, 20)
    ax_a.set_ylim(0.45, 0.8)
    ax_a.set_xticks([2, 5, 10, 15, 20])
    ax_a.set_xlabel(f"robots $N$, strength $s={STRENGTH:.0f}$")
    ax_a.set_ylabel("worst equilibrium / optimum")
    ax_a.set_title("(a) by team size", loc="left", color=style.INK)

    draw_rules(ax_b, strengths, by_strength)
    ax_b.set_xscale("log")
    ax_b.legend(loc="upper right", handlelength=1.8)
    style.label(ax_b, 0.012, 0.6, "$1/(1+c)$")
    ax_b.set_xlim(1e-2, 1e3)
    ax_b.set_ylim(0.45, 1.02)
    ax_b.set_xlabel(f"strength $s$, $N={TEAM}$ robots")
    ax_b.set_title("(b) by strength", loc="left", color=style.INK)

    x = np.linspace(0.3, 1.0, 700)
    curves = {
        "exact feedback": (stats["worst_exact"], style.BLUE, "-"),
        "count only, marginal": (stats["worst_count_only"], style.ORANGE, "-"),
        "count only, equal shares": (stats["worst_count_equal_share"], style.ORANGE, DASHED),
        "count only, optimal rule": (stats["worst_count_optimal"], style.ORANGE, DOTTED),
    }
    for name, (worst, color, dash) in curves.items():
        below = np.searchsorted(np.sort(worst), x - 1e-9, side="left") / len(worst)
        ax_c.plot(x, below, color=color, linestyle=dash, label=name, zorder=3)
    style.reference_line(ax_c, x=0.5)
    ax_c.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        handlelength=1.6,
        frameon=True,
        facecolor=style.SURFACE,
        edgecolor="none",
        framealpha=1.0,
    )
    ax_c.set_xlim(0.3, 1.0)
    ax_c.set_ylim(0, 1.12)
    ax_c.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("share of the optimum, $x$")
    ax_c.set_ylabel("scenes with worst eq. $< x$")
    ax_c.set_title("(c) random scenes", loc="left", color=style.INK)

    style.save(fig, ROOT, "f8_design")

    for s in (0.1, 1.0, 9.0, 100.0):
        for n in (2, 6, 20):
            v = program_values(s, n)
            print(
                f"s={s:<5g} N={n:<2d} marginal {v['marginal']:.3f}  equal {v['equal_share']:.3f}  "
                f"optimal {v['optimal']:.3f}  1/(1+c) {v['curvature']:.3f}"
            )
    for name, (worst, _, _) in curves.items():
        print(
            f"{name:26s} mean {worst.mean():.3f}  p5 {np.quantile(worst, 0.05):.3f}  "
            f"worst {worst.min():.3f}  below 1/2 {100 * np.mean(worst < 0.5):.2f}%  "
            f"bad {100 * np.mean(worst < 1 - 1e-9):.0f}%"
        )
    equal, optimal = stats["worst_count_equal_share"], stats["worst_count_optimal"]
    for name, other in (
        ("count only", stats["worst_count_only"]),
        ("strength sum", stats["worst_strength_sum"]),
        ("own only", stats["worst_own_only"]),
        ("exact", stats["worst_exact"]),
        ("optimal rule", optimal),
    ):
        print(
            f"equal shares vs {name}: better {100 * np.mean(equal > other + 1e-9):.0f}%, "
            f"worse {100 * np.mean(equal < other - 1e-9):.0f}%, mean gap {np.mean(equal - other):+.3f}"
        )
    slack = equal - 1 / stats["n_robots"]
    print(f"equal shares over 1/N: min slack {slack.min():.3f}")


if __name__ == "__main__":
    main()
