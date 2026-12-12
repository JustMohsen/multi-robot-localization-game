# Choosing Where to Look Together

A potential game for multi-robot target localization.

Robots at fixed positions each choose one target to observe with a range sensor. The team scores an assignment by its weighted log-det information gain on the targets' positions. Rewarding each robot with its marginal contribution makes this an exact potential game. The project asks how viewing geometry shapes the efficiency of its equilibria, and whether payoff-based learners can find efficient assignments from limited feedback.

## Layout

- `SCOPE.md`: locked scope and effort budget
- `PLAN.md`: phased plan, figure list, risks
- `src/looktogether/`: the game engine: scenes, sensing, objective, feedback models, equilibrium enumeration, closed forms
- `tests/`: every number in the analysis, plus the properties the proofs rely on, checked on random scenes
- `paper/`: LaTeX source of the paper
- `proposal/proposal.md`: research proposal
- `local_data/`: local-only files, never committed

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

The tests reproduce every number stated in the paper's analysis section.

Build the paper with [Tectonic](https://tectonic-typesetting.github.io/):

```
tectonic -X compile paper/main.tex --outdir paper/build
```
