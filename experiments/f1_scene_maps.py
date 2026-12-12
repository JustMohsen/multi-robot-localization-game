"""F1: the two-robot example in the plane.

T1 (w = 2) and T2 (w = 1) have 1 m isotropic priors. The sensor's noise is 1/3 m at 10 m, so a
robot 10 m from a target adds s = 9 along its line of sight. R1 sits 10 m west of T1. R2 sits
10 m from both targets, either (a) east of T1, on the far side from R1, or (b) south of T1, at a
right angle to R1. Every range that matters is 10 m, so the scores are those of the paper's table.
Each panel draws the optimal assignment, the prior ellipses (dashed) and the posterior ellipses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from looktogether import render, style
from looktogether.equilibria import all_profiles
from looktogether.objective import one_hot, team_gain
from looktogether.scene import RangeSensor, Robot, Scene, Target

ROOT = Path(__file__).resolve().parents[1]
SENSOR = RangeSensor(sigma_ref=1.0 / 3.0, range_ref=10.0)
PRIOR = ((1.0, 0.0), (0.0, 1.0))
TARGETS = (
    Target(position=(0.0, 0.0), prior_cov=PRIOR, weight=2.0),
    Target(position=(10.0, -10.0), prior_cov=PRIOR, weight=1.0),
)
PANELS = {"(a) aligned": (10.0, 0.0), "(b) perpendicular": (0.0, -10.0)}
EXPECTED = {(10.0, 0.0): ((0, 1), 3 * np.log(10)), (0.0, -10.0): ((0, 0), 2 * np.log(100))}


def optimum(scene: Scene) -> tuple[np.ndarray, float, np.ndarray]:
    """The optimal assignment, its team score, and the posterior covariances (M, 2, 2)."""
    game = scene.game()
    profiles = all_profiles(game.n_robots, game.n_targets)
    gains = team_gain(game, profiles)
    best = profiles[int(np.argmax(gains))]
    info = game.prior_info + np.einsum(
        "ij,ijkl->jkl", one_hot(best, game.n_targets), game.information
    )
    return best, float(gains.max()), np.linalg.inv(info)


def main() -> None:
    style.apply()
    fig, axes = style.plt.subplots(
        1, 2, figsize=(style.COLUMN_WIDTH, 1.55), gridspec_kw={"wspace": 0.06}
    )
    for ax, (title, r2) in zip(axes, PANELS.items(), strict=True):
        scene = Scene(
            robots=(Robot(position=(-10.0, 0.0), sensor=SENSOR), Robot(position=r2, sensor=SENSOR)),
            targets=TARGETS,
        )
        best, score, posterior = optimum(scene)
        expected_best, expected_score = EXPECTED[r2]
        assert tuple(best) == expected_best, (title, best)
        assert np.isclose(score, expected_score), (title, score)

        render.map_axes(ax, (-15.5, 20.5), (-16.0, 5.0))
        targets = np.array([t.position for t in TARGETS])
        robots = np.array([r.position for r in scene.robots])
        for robot, target in zip(robots, best, strict=True):
            ax.plot(
                *np.stack([robot, targets[target]]).T,
                color=style.INK_SECONDARY,
                linewidth=0.9,
                zorder=2,
            )
        for j, target in enumerate(TARGETS):
            render.ellipse_patch(
                ax, target.prior_cov, target.position, fill=False, zorder=3, **render.PRIOR_EDGE
            )
            render.ellipse_patch(
                ax,
                posterior[j],
                target.position,
                facecolor=style.BLUE,
                edgecolor=style.BLUE,
                alpha=0.35,
                linewidth=0.8,
                zorder=4,
            )
        ax.plot(*targets.T, "+", color=style.INK, markersize=4, markeredgewidth=0.8, zorder=5)
        ax.plot(*robots.T, zorder=5, **{**render.ROBOT_MARKER, "markersize": 4.5})
        style.label(ax, 0.0, 3.0, "T1, $w=2$", fontsize=6.5, ha="center", va="bottom")
        style.label(ax, 13.0, -10.0, "T2, $w=1$", fontsize=6.5)
        style.label(ax, -11.5, 0.0, "R1", fontsize=6.5, ha="right")
        below = r2[1] < 0
        style.label(
            ax,
            r2[0],
            r2[1] + (-1.4 if below else 1.4),
            "R2",
            fontsize=6.5,
            ha="center",
            va="top" if below else "bottom",
        )
        style.label(ax, -15.5, -14.5, f"score {score:.2f}", fontsize=6.5, color=style.INK_SECONDARY)
        ax.set_title(title, loc="left", color=style.INK, fontsize=7)
        print(f"{title}: optimum {best}, score {score:.2f}")
    render.scale_bar(axes[1], 14.0, -14.0, 5.0, fontsize=6)
    style.save(fig, ROOT, "f1_scene_maps")


if __name__ == "__main__":
    main()
