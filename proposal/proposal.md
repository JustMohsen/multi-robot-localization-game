# Choosing Where to Look Together: A Potential Game for Multi-Robot Target Localization

## The question

Two robots have a clear view of a high-priority target. Should both observe it, or should one turn to a second target? A range measurement tells a robot how far away a target is. Near the estimated position, that measurement constrains position along the line of sight. A second robot looking along the same line can improve precision in that direction. A robot looking from the side can also resolve uncertainty across that line. The right assignment depends on how much each view adds and what the team gives up by leaving the other target alone.

**When does viewing geometry favor observing a target together, and can robots learn an efficient assignment from limited feedback?**

Arslan, Marden and Shamma (2007) formulate target assignment as a game in which robots choose their own targets and receive rewards tied to a team objective. I will start with a small binary-detection example from that model to check the assignment and payoff calculations. The extension is to score an assignment by how precisely the team expects to locate the targets. This connects finite games, potential games and learning in repeated games to a concrete estimation problem. [Original target-assignment paper](https://experts.illinois.edu/en/publications/autonomous-vehicle-target-assignment-a-game-theoretical-formulati/)

## One sensing decision

There are $N$ robots at known positions and $M$ targets with uncertain 2D positions. Each robot chooses one target to observe. For each scene, the target priors, nominal viewing geometry and sensor noise models are fixed. Each round evaluates a candidate assignment for the same sensing decision. This lets us study how assignments change as the robots learn. Carrying the posterior into the next round would create a different problem, in which the value of each action changes over time.

For target $j$, let $\Lambda_{0,j}$ be its positive definite prior information matrix (the inverse of its prior covariance). Let $I_{ij}=H_{ij}^{\mathsf T}R_{ij}^{-1}H_{ij}$ be the information that robot $i$ would add by observing it. Here $H_{ij}$ is the measurement Jacobian at the nominal target position, and $R_{ij}$ is the measurement noise covariance. Assuming independent Gaussian measurement errors, the linearized model gives

$$
\Lambda_j(a)=\Lambda_{0,j}+\sum_{i:\,a_i=j}I_{ij},
\qquad P_j(a)=\Lambda_j(a)^{-1}.
$$

The team scores assignment $a$ by its weighted log-determinant information gain,

$$
G(a)=\sum_{j=1}^M w_j\big[\log\det\Lambda_j(a)-\log\det\Lambda_{0,j}\big],
$$

where $w_j>0$ is the importance of target $j$. A larger gain means a greater reduction in the area of the target uncertainty ellipses on a logarithmic scale. The score can be computed before taking a measurement.

## A two-robot example

Suppose target 1 has twice the weight of target 2. Each target starts with the identity information matrix, and each robot contributes 9 units of information along one direction. Hold everything fixed except the angle between the two measurement directions at target 1. The table gives the team score for each assignment.

| Assignment | Aligned at target 1 | Perpendicular at target 1 |
| --- | ---: | ---: |
| Both observe target 1 | $2\ln(19)=5.89$ | $2\ln(100)=9.21$ |
| One robot per target | $3\ln(10)=6.91$ | $3\ln(10)=6.91$ |
| Both observe target 2 (aligned) | $\ln(19)=2.94$ | $\ln(19)=2.94$ |

If one robot already observes target 1, the second adds only $5.89-4.61=1.28$ there when their views align. It can earn $2.30$ by observing target 2 alone. When the views at target 1 are perpendicular, the second robot adds $4.61$ there, enough to justify leaving target 2 alone. This gives the simulation two cases with known answers and a clear reason for the change in assignment.

## What the game guarantees

Give each robot its marginal contribution, also called Wonderful Life Utility. If $a_{-i}$ denotes the assignments of the other robots and $G(a_{-i})$ is their score with robot $i$ absent, then

$$
U_i(a)=G(a)-G(a_{-i}).
$$

When robot $i$ alone switches targets, $G(a_{-i})$ stays fixed. Its reward therefore changes by exactly the change in the team score. This makes $G$ an exact potential (or $-G$ under a cost-minimization convention). A pure Nash equilibrium exists, and any sequence of strict unilateral improvements terminates at one because the game is finite.

Equilibrium efficiency is a separate question. With fixed, additive information matrices, the gain is a normalized, monotone submodular function of the selected robot–target observations. Adding one observation yields a smaller or equal gain when more observations are already available. With marginal-contribution rewards, this also bounds the sum of the robots’ rewards by the team score. Vetta’s valid-utility theorem then gives a worst-case guarantee for this model: every pure equilibrium earns at least half the optimal team score. In small scenes I can enumerate the assignments to see how close the equilibria actually come to the optimum. [Vetta (2002)](https://web.mit.edu/6.454/www/www_fall_2004/gametheory/VettaNashEquilibria.pdf)

## What the robots can learn

I will run the same payoff-based learning rule in the same scenes with two different rewards. In both cases a robot knows its own sensor model and the target prior, chooses a target, and receives a score for that choice.

| Feedback | What the robot can score |
| --- | --- |
| Exact marginal contribution | A fusion process for the chosen target combines the observers’ information matrices and returns the gain attributable to this robot. Only observations of that target enter the calculation. |
| Own observation only | The robot scores the gain its measurement would provide over the target prior on its own. It needs no message from teammates. Two robots with overlapping views can each value their observation as if the other were absent. |

I will score both groups against the same team objective and the same centralized optimum. I will compare gain over learning rounds and final assignment frequencies across repeated runs. Plotting the target uncertainty ellipses for representative assignments will show which direction each additional observation helped constrain.

## Choices to make during implementation

The first comparison needs one directional sensor model and one payoff-based learner. The exact layout, sensor mix and learning rule can be chosen once the two-robot example works. If exact feedback helps, a natural follow-up is to test how much of that benefit survives delayed or missing feedback. If learning performs poorly even with exact feedback, the next question is whether the learner struggles to reach equilibrium or instead reaches an inefficient one. Those results can guide the choice of a second learner, a degradation experiment or a more detailed stability analysis.
