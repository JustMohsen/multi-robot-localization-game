"""F5: what payoff-based learning finds, and how feedback changes it.

(a) The swapped scene (S = 19, W = 4, aligned), every run started at the swap: the share of runs
    committed to the optimum. (b) Log-linear learning's expected rounds to first play the
    optimum from the swap, solved exactly on the learner's Markov chain (lines) and simulated
    (markers). (c) Random scenes: the mean share of the optimum the team would commit to if
    negotiation stopped at round t.

Committed profile: the joint profile played most over the last WINDOW rounds.

Both learners also run under own-only and strength-sum feedback on the scenes of (c), from separate
random streams. Own-only is drawn in (c); both are printed for the text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from looktogether import style, theory
from looktogether.ensemble import SHAPES, sample_games
from looktogether.equilibria import all_profiles, nash_mask
from looktogether.feedback import Feedback, aligned_gain
from looktogether.learners import (
    GameTable,
    Learner,
    LogLinear,
    SampleExperimentation,
    committed,
    first_hit,
    learn,
    log_linear_hitting_time,
)
from looktogether.scene import SensingGame, swapped_scene

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261212
WINDOW = 50

LEARNERS: dict[str, tuple[Learner, str]] = {
    "log-linear": (LogLinear(temperature=0.01, exploration=0.05), style.BLUE),
    "sample experimentation": (
        SampleExperimentation(exploration=0.05, phase_length=50, tolerance=0.005, inertia=0.5),
        style.ORANGE,
    ),
}
FEEDBACK = {Feedback.EXACT: "-", Feedback.COUNT_ONLY: (0, (3.5, 2))}
OWN_ONLY_DASH = (0, (1, 1.2))

SWAP_ROUNDS, SWAP_RUNS = 3000, 2000
SCENES_PER_SHAPE, SCENE_RUNS, SCENE_ROUNDS = 100, 10, 3000
ESCAPE_TAUS = np.array([0.2, 0.1, 0.05, 0.03, 0.02, 0.01])
ESCAPE_RUNS = 1000


def checkpoints(rounds: int) -> np.ndarray:
    return np.unique(np.geomspace(WINDOW, rounds, 24).astype(int))


def committed_share(table: GameTable, history: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(len(at), S, R) true share of the profile committed to at each checkpoint."""
    games = np.arange(table.n_games)[:, None]
    return np.stack([table.share[games, committed(table, history[: t + 1], WINDOW)] for t in at])


def swapped_panel(ax: Axes, rng: np.random.Generator) -> dict[str, float]:
    at = checkpoints(SWAP_ROUNDS)
    out = {}
    for feedback, dash in FEEDBACK.items():
        table = GameTable.build([swapped_scene()], feedback)
        for name, (learner, color) in LEARNERS.items():
            history = learn(table, learner, SWAP_ROUNDS, SWAP_RUNS, rng, start=(1, 0))
            at_optimum = (committed_share(table, history, at) >= 1 - 1e-12).mean(axis=(1, 2))
            ax.plot(at, at_optimum, color=color, linestyle=dash, zorder=3)
            out[f"{name} {feedback}"] = float(at_optimum[-1])
    ax.set_xscale("log")
    ax.set_xlim(WINDOW, SWAP_ROUNDS)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("round")
    ax.set_ylabel("runs committed to the optimum")
    ax.set_title("(a) swapped scene", loc="left", color=style.INK)
    return out


def escape_panel(ax: Axes, rng: np.random.Generator) -> dict[str, float]:
    learner, color = LEARNERS["log-linear"]
    omega = learner.exploration
    taus = 1 / np.linspace(4, 105, 60)
    out = {}
    for feedback, dash in FEEDBACK.items():
        table = GameTable.build([swapped_scene()], feedback)
        target = table.share >= 1 - 1e-12

        def exact(tau: float, table: GameTable = table, target: np.ndarray = target) -> float:
            return log_linear_hitting_time(
                table.reward[0], 2, LogLinear(temperature=tau, exploration=omega), 2, target[0]
            )

        ax.plot(1 / taus, [exact(t) for t in taus], color=color, linestyle=dash, zorder=3)
        simulated = []
        for tau in ESCAPE_TAUS:
            mean_exact = exact(tau)
            p = LogLinear(temperature=tau, exploration=omega)
            history = learn(table, p, int(12 * mean_exact), ESCAPE_RUNS, rng, start=(1, 0))
            hit = first_hit(history, target)
            assert np.all(np.isfinite(hit))
            assert abs(hit.mean() - mean_exact) < 4 * hit.std() / np.sqrt(hit.size)
            simulated.append(hit.mean())
        ax.scatter(
            1 / ESCAPE_TAUS,
            simulated,
            s=14,
            facecolor=style.SURFACE,
            edgecolor=color,
            linewidths=1.0,
            zorder=4,
        )
        out[str(feedback)] = exact(learner.temperature)
    style.label(ax, 103, 1350, "count only", ha="right", va="bottom")
    style.label(ax, 103, 165, "exact", ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(80, 2500)
    ax.set_xlim(0, 105)
    ax.set_xlabel(r"inverse temperature $1/\tau$")
    ax.set_ylabel("rounds to reach the optimum")
    ax.set_title("(b) escape from the swap", loc="left", color=style.INK)
    return out


def scene_games() -> list[SensingGame]:
    """The random scenes of panel (c), from their own stream."""
    return sample_games(np.random.default_rng([SEED, 0]), SCENES_PER_SHAPE)


def scenes_panel(ax: Axes, rng: np.random.Generator) -> dict[str, np.ndarray]:
    games = scene_games()
    at = checkpoints(SCENE_ROUNDS)
    curves: dict[str, list[np.ndarray]] = {}
    worst: dict[Feedback, list[np.ndarray]] = {f: [] for f in FEEDBACK}
    for shape in SHAPES:
        group = [g for g in games if (g.n_robots, g.n_targets) == shape]
        for feedback in FEEDBACK:
            table = GameTable.build(group, feedback)
            nash = np.stack(
                [nash_mask(table.reward[s], table.n_targets) for s in range(table.n_games)]
            )
            worst[feedback].append(np.where(nash, table.share, np.inf).min(axis=1))
            for name, (learner, _) in LEARNERS.items():
                history = learn(table, learner, SCENE_ROUNDS, SCENE_RUNS, rng)
                share = committed_share(table, history, at).reshape(len(at), -1)
                curves.setdefault(f"{name} {feedback}", []).append(share)
    out = {key: np.concatenate(parts, axis=1) for key, parts in curves.items()}
    for feedback, dash in FEEDBACK.items():
        for name, (_, color) in LEARNERS.items():
            mean = out[f"{name} {feedback}"].mean(axis=1)
            ax.plot(at, mean, color=color, linestyle=dash, zorder=3)
    for feedback in FEEDBACK:
        out[f"worst equilibrium {feedback}"] = np.concatenate(worst[feedback])
    out["rounds"] = at
    ax.set_xscale("log")
    ax.set_xlim(WINDOW, SCENE_ROUNDS)
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("round")
    ax.set_ylabel("mean share of the optimum")
    ax.set_title("(c) random scenes", loc="left", color=style.INK)
    return out


def text_scenes(feedback: Feedback, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Panel (c)'s scenes under one more feedback model: learners' committed shares per checkpoint.

    Log-linear learning selects the maximizer of the aligned surrogate G^, the potential of
    strength-sum feedback; its true share is reported as "surrogate optimum".
    """
    games = scene_games()
    parts: dict[str, list[np.ndarray]] = {}
    at = checkpoints(SCENE_ROUNDS)
    for shape in SHAPES:
        group = [g for g in games if (g.n_robots, g.n_targets) == shape]
        table = GameTable.build(group, feedback)
        nash = np.stack([nash_mask(table.reward[s], table.n_targets) for s in range(table.n_games)])
        parts.setdefault("worst equilibrium", []).append(
            np.where(nash, table.share, np.inf).min(axis=1)
        )
        if feedback is Feedback.STRENGTH_SUM:
            surrogate = np.stack([aligned_gain(g, all_profiles(*shape)) for g in group])
            parts.setdefault("surrogate optimum", []).append(
                table.share[np.arange(table.n_games), surrogate.argmax(axis=1)]
            )
        for name, (learner, _) in LEARNERS.items():
            history = learn(table, learner, SCENE_ROUNDS, SCENE_RUNS, rng)
            parts.setdefault(name, []).append(
                committed_share(table, history, at).reshape(len(at), -1)
            )
    return {key: np.concatenate(value, axis=-1) for key, value in parts.items()}


def legend(fig: Figure) -> None:
    handles = [Line2D([], [], color=color, label=name) for name, (_, color) in LEARNERS.items()] + [
        Line2D([], [], color=style.INK_SECONDARY, linestyle=dash, label=str(f).replace("_", " "))
        for f, dash in (*FEEDBACK.items(), (Feedback.OWN_ONLY, OWN_ONLY_DASH))
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=5,
        handlelength=2.4,
        columnspacing=1.6,
    )


def main() -> None:
    style.apply()
    fig, (ax_a, ax_b, ax_c) = style.plt.subplots(
        1, 3, figsize=(style.TEXT_WIDTH, 2.1), gridspec_kw={"wspace": 0.42}
    )
    swap = swapped_panel(ax_a, np.random.default_rng([SEED, 1]))
    escape = escape_panel(ax_b, np.random.default_rng([SEED, 2]))
    scenes = scenes_panel(ax_c, np.random.default_rng([SEED, 3]))
    extra = {
        feedback: text_scenes(feedback, np.random.default_rng([SEED, stream]))
        for stream, feedback in ((4, Feedback.STRENGTH_SUM), (5, Feedback.OWN_ONLY))
    }
    for name, (_, color) in LEARNERS.items():
        mean = extra[Feedback.OWN_ONLY][name].mean(axis=1)
        ax_c.plot(scenes["rounds"], mean, color=color, linestyle=OWN_ONLY_DASH, zorder=3)
    legend(fig)
    style.save(fig, ROOT, "f5_learning")
    np.savez(ROOT / "runs" / "f5_scenes.npz", **scenes)

    print("swapped scene, runs committed to the optimum at the last round:")
    for key, value in swap.items():
        print(f"  {key:36s} {value:.3f}")
    print(
        f"escape at tau = 0.01: exact {escape['exact']:.0f}, count-only {escape['count_only']:.0f}"
    )
    barrier = {
        "exact": theory.swap_barrier(19.0, 4.0),
        "count_only": theory.swap_barrier_count_only(19.0, 4.0),
    }
    print("barriers (nats):", {k: round(float(v), 4) for k, v in barrier.items()})
    print("random scenes, committed share at the last round:")
    at = scenes["rounds"]
    for key, value in scenes.items():
        if key == "rounds":
            continue
        final = value[-1] if value.ndim == 2 else value
        line = f"  {key:36s} mean {final.mean():.3f} p5 {np.quantile(final, 0.05):.3f}"
        line += f" min {final.min():.3f} below 0.99 {np.mean(final < 0.99):.2f}"
        if value.ndim == 2:
            feedback = key.rsplit(" ", 1)[1]
            floor = np.repeat(scenes[f"worst equilibrium {feedback}"], SCENE_RUNS)
            line += f" >5% below worst eq {np.mean(final < floor - 0.05):.3f}"
            mean = value.mean(axis=1)
            settle = at[np.argmax(mean >= mean[-1] - 0.01)]
            line += f" | mean@{at[[0, 4, 8, 12]].tolist()} {np.round(mean[[0, 4, 8, 12]], 3)}"
            line += f" within 1% of final by round {settle}"
        print(line)
    for feedback, results in extra.items():
        print(f"random scenes under {feedback} feedback, committed share at the last round:")
        for key, value in results.items():
            final = value[-1] if value.ndim == 2 else value
            print(
                f"  {key:36s} mean {final.mean():.3f} p5 {np.quantile(final, 0.05):.3f} "
                f"min {final.min():.3f} below 0.99 {np.mean(final < 0.99):.2f}"
            )


if __name__ == "__main__":
    main()
