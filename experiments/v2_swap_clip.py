"""V2: escaping the swap, for both learners under exact and count-only feedback.

The line scene: T1, robot A, robot B and T2 on one line, so each robot is near one target and
far from the other (S = 19, W = 4). Every run starts at the swap, each robot on its far target.
The learners are those of F5. Arcs show the committed profile, the joint profile played most
over the last WINDOW rounds; a faint dashed arc marks a robot experimenting away from it.
Rounds advance on a log clock.

Each panel shows one representative run: of RUNS runs, the one with the median round of first
committing to the optimum.

    uv run python experiments/v2_swap_clip.py            # runs/videos/v2_swap.mp4
    uv run python experiments/v2_swap_clip.py --preview  # a few frames as PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from looktogether import render, style
from looktogether.feedback import Feedback
from looktogether.learners import (
    GameTable,
    Learner,
    LogLinear,
    SampleExperimentation,
    committed,
    learn,
)
from looktogether.scene import line_scene

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261214
ROUNDS, WINDOW, RUNS = 3000, 50, 101
FPS, CLOCK_FRAMES, LEAD, HOLD = 20, 300, 20, 50
LEARNERS: dict[str, tuple[Learner, str]] = {
    "log-linear learning": (LogLinear(temperature=0.01, exploration=0.05), style.BLUE),
    "sample experimentation": (
        SampleExperimentation(exploration=0.05, phase_length=50, tolerance=0.005, inertia=0.5),
        style.ORANGE,
    ),
}
FEEDBACK = {Feedback.EXACT: "exact feedback", Feedback.COUNT_ONLY: "count-only feedback"}
SWAP, OPTIMUM = (1, 0), (0, 1)
NAMES = ("A", "B")
PREVIEW = (5, 120, 200, 280, 360)


def commitments(table: GameTable, history: np.ndarray) -> np.ndarray:
    """(rounds+1, R) committed profile index after every round."""
    return np.stack(
        [committed(table, history[: t + 1], WINDOW)[0] for t in range(history.shape[0])]
    )


def median_run(table: GameTable, learner: Learner, rng: np.random.Generator):
    """The played and committed histories, (rounds+1,), of the run with the median first
    commitment to the optimum, and that round (inf if it never commits)."""
    history = learn(table, learner, ROUNDS, RUNS, rng, start=SWAP)
    commit = commitments(table, history)
    at_optimum = commit == int(table.index(OPTIMUM))
    first = np.where(at_optimum.any(axis=0), at_optimum.argmax(axis=0), np.inf)
    run = int(np.argsort(first, kind="stable")[RUNS // 2])
    return history[:, 0, run], commit[:, run], first[run], first


class SwapCell:
    """One learner under one feedback model: the line scene and its committed share."""

    def __init__(self, fig, spec, scene, table, played, commit, color):
        self.table, self.played, self.commit = table, played, commit
        self.xs = [p.position[0] for p in scene.targets]
        self.robot_x = [r.position[0] for r in scene.robots]
        inner = spec.subgridspec(2, 1, height_ratios=(1.25, 1), hspace=0.15)
        ax = fig.add_subplot(inner[0])
        ax.set_xlim(-5.0, 37.0)
        ax.set_ylim(-10.0, 10.0)
        ax.set_axis_off()
        ax.plot(self.xs, [0, 0], color=style.AXIS, linewidth=0.8, zorder=1)
        ax.plot(self.xs, [0, 0], zorder=5, **render.TARGET_MARKER)
        ax.plot(self.robot_x, [0, 0], zorder=5, **render.ROBOT_MARKER)
        for x, name, dx, ha in zip(
            self.xs, ("T1", "T2"), (-1.0, 1.0), ("right", "left"), strict=True
        ):
            ax.text(x + dx, 0, name, ha=ha, va="center", fontsize=10, color=style.INK)
        for x, name, dy, va in zip(
            self.robot_x, NAMES, (-1.6, 1.6), ("top", "bottom"), strict=True
        ):
            ax.text(x, dy, name, ha="center", va=va, fontsize=10, color=style.INK)
        self.bow = (1.0, -1.0)
        self.arcs = [ax.plot([], [], color=color, linewidth=2.0, zorder=3)[0] for _ in NAMES]
        self.trials = [
            ax.plot([], [], color=color, linewidth=1.2, alpha=0.45, linestyle=(0, (3, 2)))[0]
            for _ in NAMES
        ]
        self.status = ax.text(-5, 10, "", fontsize=10, color=style.INK, va="top")

        trace = fig.add_subplot(inner[1])
        share = table.share[0, commit]
        self.x, self.share = np.arange(len(commit)), share
        self.line = trace.plot([], [], color=color, linewidth=1.6)[0]
        self.cursor = trace.axvline(1.0, color=style.INK, linewidth=0.8)
        rounds = len(commit) - 1
        swap_share = table.share[0, int(table.index(SWAP))]
        trace.set_xscale("log")
        trace.set_xlim(1, rounds)
        ticks = 10 ** np.arange(int(np.log10(rounds)) + 1)
        trace.set_xticks(ticks, [f"{x:d}" for x in ticks])
        trace.minorticks_off()
        trace.set_ylim(0.45, 1.06)
        trace.set_yticks([swap_share, 1.0], ["swap", "optimum"])
        trace.tick_params(labelsize=9)
        trace.set_xlabel("round", fontsize=9, labelpad=1)
        self.trace = trace

    def update(self, t: int) -> None:
        commit = self.table.profiles(self.commit[t])
        played = self.table.profiles(self.played[t])
        for i in range(len(NAMES)):
            self.arcs[i].set_data(*self.arc(i, commit[i]).T)
            trial = self.arc(i, played[i]) if played[i] != commit[i] else np.empty((0, 2))
            self.trials[i].set_data(*trial.T)
        state = {SWAP: "at the swap", OPTIMUM: "at the optimum"}.get(tuple(commit), "elsewhere")
        self.status.set_text(f"committed: {state}")
        shown = self.x <= t
        self.line.set_data(self.x[shown], self.share[shown])
        self.cursor.set_xdata([max(t, 1), max(t, 1)])

    def arc(self, robot: int, target: int) -> np.ndarray:
        """Robot A's lines of sight bow above the line, B's below; longer ones bow higher."""
        x0, x1 = self.robot_x[robot], self.xs[target]
        return render.arc_points(x0, x1, self.bow[robot] * (3.0 + 0.25 * abs(x1 - x0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true", help="write a few PNG frames only")
    args = parser.parse_args()

    scene = line_scene()
    style.apply()
    fig = style.plt.figure(figsize=(12.8, 7.2), dpi=100)
    grid = fig.add_gridspec(
        2, 2, left=0.13, right=0.97, top=0.84, bottom=0.07, hspace=0.3, wspace=0.12
    )
    cells = []
    for row, (f, f_name) in enumerate(FEEDBACK.items()):
        table = GameTable.build([scene.game()], f)
        for col, (l_name, (learner, color)) in enumerate(LEARNERS.items()):
            rng = np.random.default_rng([SEED, row, col])
            played, commit, first, firsts = median_run(table, learner, rng)
            never = np.isinf(firsts).mean()
            print(
                f"{f_name:20s} {l_name:23s} median first commitment {first:.0f} "
                f"(quartiles {np.quantile(firsts, [0.25, 0.75], method='lower')}, never {never:.0%})"
            )
            cells.append(SwapCell(fig, grid[row, col], scene, table, played, commit, color))
            if row == 0:
                fig.text(
                    cells[-1].trace.get_position().x0,
                    0.865,
                    l_name,
                    fontsize=13,
                    color=style.INK,
                    va="bottom",
                )
        fig.text(
            0.015,
            grid[row, 0].get_position(fig).y0 + 0.17,
            f_name.replace(" ", "\n", 1),
            fontsize=13,
            color=style.INK,
            va="center",
        )

    fig.text(0.015, 0.965, "Escaping the swap", fontsize=15, color=style.INK, va="center")
    fig.text(
        0.015,
        0.93,
        f"Both robots start on their far targets. Each panel is the median of {RUNS} runs"
        " by the round it first commits to the optimum.",
        fontsize=10,
        color=style.INK_SECONDARY,
        va="center",
    )
    clock = fig.text(0.97, 0.965, "", fontsize=12, color=style.INK, ha="right", va="center")

    ticks = np.geomspace(1, ROUNDS + 1, CLOCK_FRAMES).astype(int) - 1
    rounds = np.concatenate([np.zeros(LEAD, int), ticks, np.full(HOLD, ROUNDS)])

    def draw(i: int) -> None:
        t = int(rounds[i])
        for cell in cells:
            cell.update(t)
        clock.set_text(f"round {t} of {ROUNDS}")

    if args.preview:
        out = ROOT / "runs" / "videos" / "v2_preview"
        out.mkdir(parents=True, exist_ok=True)
        for i in PREVIEW:
            draw(i)
            fig.savefig(out / f"frame_{i:04d}.png", dpi=100, bbox_inches=None)
        print(f"wrote {len(PREVIEW)} frames to {out}")
        return
    path = render.write_frames(
        fig, draw, len(rounds), ROOT / "runs" / "videos" / "v2_swap.mp4", FPS
    )
    print(f"wrote {path} ({len(rounds)} frames, {len(rounds) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
