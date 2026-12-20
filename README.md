# Choosing Where to Look Together

**When should two robots watch the same target, and when should they split up?**

A range sensor tells a robot how far away a target is, but little about where it sits across the line of sight. A second robot looking along the same line mostly repeats the first. One looking from the side fills in what is missing. So the right choice depends on the angle between the views, and on what the team gives up elsewhere.

This project sets that choice up as a game. Each robot picks one target to watch, and the team's cost is how uncertain it still is about all of them. Each robot is charged the change it makes to that cost. That makes it a *potential game*: whenever a robot lowers its own cost, it lowers the team's by the same amount. I used standard tools from game theory and estimation, and worked out what they say about viewing geometry, limited information and robots on patrol.

![Five robots on arcs around a heavy target, with exact feedback in blue and own-only feedback in aqua](docs/v1_patrol.gif)

*Two teams drive the same paths around one important target and two lesser ones. Blue robots know exactly what they add to the team. Aqua robots know only what their own measurement is worth, so they pile onto the important target. Dashed lines mean a team is still deciding, and shrinking ellipses mean it is getting more certain.*

## What I found

- **Geometry sets the worst case.** Two views add up fully only when they are perpendicular, in a sense that accounts for what is already known. How much views can overlap gives a number `c` between 0 and 1, and every equilibrium gets at least `1/(1+c)` of the best possible improvement.
- **Bad equilibria are common but mild.** On 10,000 random scenes, 39% have an equilibrium that isn't optimal, but the worst equilibrium still averages 97% of the optimum. Robots that take turns picking their best target average 99%.
- **A wrong picture of your teammates costs more.** Robots that know only how many others share their target, and assume those others are copies of themselves, can get badly stuck. On 200 random patrols with wandering targets, they end 13 points behind robots that know their exact cost.
- **Splitting the cost equally fixes most of that.** It uses the same single number per target, and wins back about three quarters of the gap.
- **This matters most when views keep overlapping**, as when targets wander and sensors reach far. With still targets or short-range sensors, the type of feedback hardly matters.

The [paper](paper/main.tex) has the full story, and the [design notes](docs/design-notes.md) explain the main choices, the surprises and the open questions.

## Limits

Everything here is simulated. The scenes that can be checked completely are small, with at most six robots and three targets. Robots follow fixed paths, and targets are never mistaken for one another. When robots are unsure of their own positions, the guarantee can fail.

## Run it

You need [uv](https://docs.astral.sh/uv/). The videos also need [ffmpeg](https://ffmpeg.org/), and the PDF needs [Tectonic](https://tectonic-typesetting.github.io/).

```
uv sync
uv run pytest
uv run python experiments/run_all.py --gif --paper
```

The last command rebuilds every figure, video and the paper (`paper/build/main.pdf`). Add `--figures-only` to skip the videos. Random seeds are fixed, so reruns give the same results.

## What's where

- `src/looktogether/`: the game, the learning rules, the patrol simulation and the estimator
- `experiments/`: one script per figure (`f1` to `f11`), numerical study (`t1` to `t7`) and video (`v1` to `v4`)
- `tests/`: checks of the paper's numbers and of the properties its proofs rely on
- `paper/`: LaTeX source and figures
- `docs/`: design notes and the GIF above

## Use of AI

I built this project with Claude as a coding and writing assistant. The research direction and any mistakes are mine.
