"""F11: robots unsure of where they are.

(a) The stag hunt: R1 has ranged beacon A, so its offset from A is known but neither position is
along the line. R1's range to B pays only once R2 has ranged A; the light targets C and D pay
alone. (b) Random scenes after one epoch from uncertain positions: the diminishing-returns ratio
of the split game and the worst equilibrium's share of the optimum, against the pose's standard
deviation. (c) The stag hunt's bad equilibrium: expected rounds for log-linear learning to reach
the optimum from it, exactly, against the estimate for one robot moving at a time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes

from looktogether import render, style
from looktogether.learners import LogLinear, log_linear_hitting_time
from looktogether.pose import (
    dr_bound,
    enumerate_pose_game,
    second_epoch,
    stag_hunt,
    stag_hunt_game,
)
from looktogether.scene import RangeSensor, random_scene

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261216
SCENES = 200
POSE_STD = (0.001, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
SIGMA_RANGE = (0.05, 2.0)
"""Range noise at 10 m, log-uniform, as in the paper's random scenes."""
HARES = np.geomspace(0.005, 0.3, 16)
LEARNER = LogLinear(temperature=0.01, exploration=0.05)


def random_scenes() -> dict[float, np.ndarray]:
    """(scenes, 2) worst share and ratio per pose standard deviation, the same scenes for each."""
    out = {}
    lo, hi = np.log(SIGMA_RANGE[0]), np.log(SIGMA_RANGE[1])
    for std in POSE_STD:
        rng = np.random.default_rng(SEED)
        rows = []
        for _ in range(SCENES):
            sensor = RangeSensor(sigma_ref=float(np.exp(rng.uniform(lo, hi))), range_ref=10.0)
            game = second_epoch(random_scene(rng, 3, 3, sensor=sensor, noise_spread=2.0), std)
            rows.append((enumerate_pose_game(game).worst_share, game.diminishing_returns_ratio()))
        out[std] = np.array(rows)
    return out


def escapes() -> np.ndarray:
    """(H, 3) bad equilibrium's share, exact expected escape, one-robot-at-a-time estimate."""
    rows = []
    for hare in HARES:
        game = stag_hunt_game(float(hare))
        result = enumerate_pose_game(game)
        R = game.rewards(result.profiles) / result.optimum
        exact = log_linear_hitting_time(R, 2, LEARNER, 3, result.gain >= result.optimum - 1e-12)
        cost = np.array([R[3, 0] - R[1, 0], R[3, 1] - R[2, 1]])
        rate = (LEARNER.exploration / 2) / (1.0 + np.exp(cost / LEARNER.temperature))
        rows.append((result.gain[3] / result.optimum, exact, 1.0 / rate.sum()))
    return np.array(rows)


def draw_stag_hunt(ax: Axes) -> None:
    """A schematic, not to scale across the line: solid the optimum, dashed the bad
    equilibrium, dotted R1's earlier range."""
    scene = stag_hunt(0.05)
    r1, r2 = scene.robots
    A, B, C, D = scene.targets
    ax.set_xlim(-24.0, 14.0)
    ax.set_ylim(-7.0, 13.0)
    ax.set_axis_off()
    ax.plot([r1[0], A[0]], [r1[1], A[1]], color=style.AXIS, linestyle=(0, (1, 1.5)), lw=1.4)
    for start, end in ((r2, A), (r1, B)):
        ax.plot(*np.stack([start, end]).T, color=style.INK, lw=1.4, zorder=3)
    for start, end in ((r1, C), (r2, D)):
        ax.plot(*np.stack([start, end]).T, color=style.INK_SECONDARY, lw=1.2, ls=(0, (3, 2)))
    ax.plot(*scene.robots.T, zorder=6, **(render.ROBOT_MARKER | {"markersize": 6}))
    ax.plot(*np.stack([B, C, D]).T, zorder=6, **(render.TARGET_MARKER | {"markersize": 6}))
    ax.plot(*A, marker="D", markersize=4.5, color=style.INK, zorder=6, linestyle="none")
    for x in (A[0], r1[0]):
        ax.annotate(
            "",
            (x - 4.0, -4.0),
            (x + 4.0, -4.0),
            arrowprops={"arrowstyle": "<->", "color": style.INK_SECONDARY, "lw": 0.8},
        )
    style.label(
        ax,
        (A[0] + r1[0]) / 2,
        -6.2,
        "unknown along the line",
        ha="center",
        fontsize=6.5,
        color=style.INK_SECONDARY,
    )
    labels = (
        (r1, "R1", (0.0, -2.0), "center"),
        (r2, "R2", (0.0, -2.0), "center"),
        (A, "A, $w=0$", (0.0, 2.0), "center"),
        (B, "B, $w=1$", (0.0, 2.0), "center"),
        (C, "C, $w$", (1.4, 0.0), "left"),
        (D, "D, $w$", (1.4, 0.0), "left"),
    )
    for point, text, (dx, dy), ha in labels:
        style.label(ax, point[0] + dx, point[1] + dy, text, ha=ha, fontsize=7)


def main() -> None:
    scenes = random_scenes()
    escape = escapes()

    style.apply()
    fig, (ax_a, ax_b, ax_c) = style.plt.subplots(
        1,
        3,
        figsize=(style.TEXT_WIDTH, 2.1),
        gridspec_kw={"wspace": 0.42, "width_ratios": (1.1, 1, 1)},
    )
    draw_stag_hunt(ax_a)
    ax_a.set_title("(a) a stag hunt", loc="left", color=style.INK)

    std = np.array(POSE_STD)
    worst = np.array([scenes[s][:, 0] for s in POSE_STD])
    ratio = np.array([scenes[s][:, 1] for s in POSE_STD])
    ax_b.plot(
        std,
        np.quantile(worst, 0.05, axis=1),
        color=style.BLUE,
        marker="o",
        markersize=3,
        zorder=3,
        label="worst eq., 5th pct.",
    )
    ax_b.plot(
        std,
        worst.min(axis=1),
        color=style.BLUE,
        linestyle=(0, (3, 2)),
        zorder=3,
        label="worst eq., min",
    )
    ax_b.plot(
        std,
        np.quantile(ratio, 0.1, axis=1),
        color=style.INK,
        marker="o",
        markersize=3,
        zorder=3,
        label="$\\gamma$, 10th pct.",
    )
    ax_b.plot(
        std,
        np.mean(ratio < 0.99, axis=1),
        color=style.INK,
        linestyle=(0, (1, 1.5)),
        zorder=3,
        label="share with $\\gamma<0.99$",
    )
    ax_b.legend(loc="lower right", fontsize=6)
    ax_b.set_xlim(0, std[-1])
    ax_b.set_ylim(0.0, 1.04)
    ax_b.set_xlabel("pose standard deviation (m)")
    ax_b.set_ylabel("share")
    ax_b.set_title("(b) random scenes", loc="left", color=style.INK)

    share, exact, single = escape.T
    ax_c.plot(
        share,
        exact,
        color=style.BLUE,
        marker="o",
        markersize=3,
        zorder=3,
        label="log-linear, exact",
    )
    ax_c.plot(
        share,
        single,
        color=style.INK_SECONDARY,
        linestyle=(0, (1, 1.5)),
        label="one robot at a time",
    )
    style.reference_line(ax_c, y=(2 / LEARNER.exploration) ** 2)
    style.label(
        ax_c, 0.55, 9e3, "$(2/\\omega)^2$", ha="left", color=style.INK_SECONDARY, fontsize=7
    )
    ax_c.set_yscale("log")
    ax_c.set_xlim(0, share.max())
    ax_c.set_ylim(1e2, 1e10)
    ax_c.set_xlabel("bad equilibrium / optimum")
    ax_c.set_ylabel("expected rounds to escape")
    ax_c.legend(loc="center right", fontsize=6)
    ax_c.set_title("(c) escaping it", loc="left", color=style.INK)

    style.save(fig, ROOT, "f11_pose")

    game = stag_hunt_game(0.05)
    result = enumerate_pose_game(game)
    print(
        f"stag hunt, eps = 0.05: G per profile (stag-stag, stag-hare, hare-stag, hare-hare) {np.round(result.gain, 4)}"
    )
    print(f"  rewards {np.round(game.rewards(result.profiles), 4).tolist()}")
    print(
        f"  worst share {result.worst_share:.3f}, DR ratio {game.diminishing_returns_ratio():.3f}"
    )
    for s in POSE_STD:
        w, r = scenes[s].T
        print(
            f"pose std {s:5.3f}: worst mean {w.mean():.3f} p5 {np.quantile(w, 0.05):.3f} min {w.min():.3f}"
            f" | gamma < 0.99 in {np.mean(r < 0.99):.0%}, median {np.median(r):.3f}, p10 {np.quantile(r, 0.1):.3f},"
            f" min {r.min():.3f} | bound holds {bool(np.all(w >= [dr_bound(x) - 1e-9 for x in r]))}"
        )
    used = np.concatenate([scenes[s] for s in POSE_STD[1:]])
    print(
        f"all used poses: gamma < 0.99 in {np.mean(used[:, 1] < 0.99):.0%}, min gamma {used[:, 1].min():.3f},"
        f" worst mean {used[:, 0].mean():.3f}, min {used[:, 0].min():.3f}; known: worst mean {scenes[POSE_STD[0]][:, 0].mean():.3f}"
        f" min {scenes[POSE_STD[0]][:, 0].min():.3f}"
    )
    for row in escape[[0, 4, 8, 12, 15]]:
        print(f"escape: share {row[0]:.3f} exact {row[1]:,.0f} one at a time {row[2]:,.0f}")


if __name__ == "__main__":
    main()
