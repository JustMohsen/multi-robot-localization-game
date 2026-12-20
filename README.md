# Choosing Where to Look Together

A potential game for multi-robot target localization.

Each robot picks one target to observe with a range sensor. The team scores an assignment by the weighted log-det information it adds about the targets' positions. Paying each robot its marginal contribution makes that score an exact potential. Viewing geometry then sets how good the equilibria are. Two range views of one target add exactly when they are orthogonal in the prior's metric, and the objective's total curvature measures how far a scene is from that. Every coarse correlated equilibrium earns at least 1/(1+c) of the optimum, and the bound is tight. Bad equilibria exist, but they are fragile under misalignment and shallow enough for payoff-based log-linear learning to leave within a few hundred rounds. A wrong picture of the teammates costs more than geometry does. Robots that know only how many teammates share their target, and take them for copies of themselves, block good assignments; robots that know only their own measurement's value herd onto the heaviest target. Random mistakes about teammates do little harm; systematic ones, such as assuming every view overlaps fully or not at all, do. On 200 random patrols with wandering targets, robots told only the count end 13 points behind exact feedback, and behind robots told nothing on 95% of layouts (76% if scored by how well the team knows where the targets are now). Splitting each target's value equally among its watchers wins back three quarters of that gap with the same count. The size of that gap depends on how much views overlap: with robots taking turns it grows from 4% at 0.1 m of wander per epoch to 14% at 1 m, and shrinks to 3% with a 25 m sensing range. When robots can price every target, a round or two of best replies already averages 99% of the optimum; learning is for robots that see only their own payoff. On patrol, where the game repeats as the robots move, per-epoch equilibria compose to at least 1/(2+c) of a clairvoyant plan.

The extensions push each piece further. Telling a robot its co-observers' summed strength, still one number per target, restores a potential and a quarter of the optimum, and paying count-only feedback by equal shares guarantees a tight 1/N. An iterated EKF on simulated ranges realizes the predicted information while each prior sags across the line of sight by less than about half the range noise. With moving targets, per-epoch play still composes once the run is scored by information about the trajectories, and the gap between feedback models persists. When robots are unsure of their own positions, a position used twice makes ranges complementary: the guarantee degrades with a diminishing-returns ratio, and a two-robot stag hunt has equilibria as bad as one likes, which log-linear learning leaves only when both robots move at once. On random scenes the worst equilibrium barely moves.

The largest scene, V4, puts a dozen robots on spline loops, figure-eights and serpentines across a 200 m map, with six still targets and six driving known routes. Each epoch is a game of 12¹² assignments, negotiated by log-linear learning with rewards computed as needed. Exact feedback keeps 97% of the myopic reference's trajectory information; count-only feedback, which blocks robots from sharing targets, keeps 79%.

![Patrol: five robots on arcs around a heavy target, exact feedback (blue) against own-observation feedback (aqua)](docs/v1_patrol.gif)

*Five robots drive arcs centred on a heavy target, with two light targets to the west. Blue sight lines: the team with exact marginal-contribution rewards. Aqua: the team that sees only its own measurement's value, which herds onto the heavy target. Dashed lines mean the team is still negotiating. The sweeper's view turns across the herd's until the heavy target becomes worth watching from there.*

## Layout

- `src/looktogether/`: the game engine: scenes, sensing, objective, feedback models, wrong beliefs about teammates, equilibrium enumeration, closed forms, learners, simple baselines, utility design, patrol, estimator, pose uncertainty, rendering
- `tests/`: every number in the paper's analysis, plus the properties the proofs rely on, checked on random scenes
- `experiments/`: one script per figure (`f1`–`f11`) and video (`v1`–`v4`), the baseline comparison (`t1`), the wrong-belief study (`t2`), random patrol layouts (`t3`) with limited sensing range (`t4`) and more or less wander (`t5`), checks of the linearization (`t6`) and of learning without knowing the optimum (`t7`), and `run_all.py`
- `paper/`: LaTeX source of the paper
- `SCOPE.md`, `PLAN.md`: scope and phased plan
- `DECISIONS.md`: the judgment calls made in the extension phases
- `proposal/proposal.md`: research proposal

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). The videos and the GIF also need [ffmpeg](https://ffmpeg.org/), and the PDF needs [Tectonic](https://tectonic-typesetting.github.io/).

```
uv sync
uv run pytest
uv run python experiments/run_all.py --gif --paper
```

The tests check every number stated in the analysis. `run_all.py` rewrites the figures in `paper/figures`, writes the videos to `runs/videos`, converts the patrol video to `docs/v1_patrol.gif`, and builds `paper/build/main.pdf`. Every script seeds its own generators, so a rerun reproduces the committed figures. Pass `--figures-only` to skip the videos.
