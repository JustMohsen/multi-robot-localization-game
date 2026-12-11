# Choosing Where to Look Together: A Potential Game for Multi-Robot Target Localization

## The question

Two robots have a clear view of a high-priority target. Should both observe it, or should one turn to a second target? A range measurement tells a robot how far away a target is. Near the estimated position, that measurement constrains position along the line of sight. A second robot looking along the same line can improve precision in that direction. A robot looking from the side can also resolve uncertainty across that line. The right assignment depends on how much each view adds and what the team gives up by leaving the other target alone.

**When does viewing geometry favor observing a target together, and can robots learn an efficient assignment from limited feedback?**

Arslan, Marden and Shamma (2007) formulate target assignment as a game in which robots choose their own targets and receive rewards tied to a team objective. Their detection objective is already submodular, so the potential-game structure and the worst-case efficiency bound below carry over unchanged. What is new here is geometry. I score an assignment by how precisely the team expects to locate the targets. The angle between two views then sets the curvature of the team objective, and curvature controls both how bad an equilibrium can be and whether bad equilibria exist at all. [Original target-assignment paper](https://experts.illinois.edu/en/publications/autonomous-vehicle-target-assignment-a-game-theoretical-formulati/)

## One sensing decision

There are $N$ robots at known positions and $M$ targets with uncertain 2D positions. Each robot chooses one target to observe. For each scene, the target priors, nominal viewing geometry and sensor noise models are fixed. Each round evaluates a candidate assignment for the same sensing decision. This lets us study how assignments change as the robots learn. Carrying the posterior into the next round would create a different problem, in which the value of each action changes over time.

For target $j$, let $\Lambda_{0,j}$ be its positive definite prior information matrix and $P_{0,j}=\Lambda_{0,j}^{-1}$ its prior covariance. Let $I_{ij}=H_{ij}^{\mathsf T}R_{ij}^{-1}H_{ij}$ be the information that robot $i$ would add by observing it. Here $H_{ij}$ is the measurement Jacobian at the prior mean of the target position, and $R_{ij}$ is the measurement noise covariance. The linearization holds when the prior standard deviation is small relative to the robot–target distance, so the line of sight barely turns across the prior. I will keep scenes in that regime. Assuming independent Gaussian measurement errors, the linearized model gives

$$
\Lambda_j(a)=\Lambda_{0,j}+\sum_{i:\,a_i=j}I_{ij},
\qquad P_j(a)=\Lambda_j(a)^{-1}.
$$

The team scores assignment $a$ by its weighted log-determinant information gain,

$$
G(a)=\sum_{j=1}^M w_j\big[\log\det\Lambda_j(a)-\log\det\Lambda_{0,j}\big],
$$

where $w_j>0$ is the importance of target $j$. Each target's term equals $2\ln(A_{0,j}/A_j(a))$, where $A$ is the area of the target's uncertainty ellipse, so a larger gain means smaller ellipses. The score can be computed before taking a measurement.

## Viewing geometry in closed form

A range measurement is scalar, so $I_{ij}=s_{ij}u_{ij}u_{ij}^{\mathsf T}$, where $u_{ij}$ is the unit line-of-sight vector and $s_{ij}=1/\sigma_{ij}^2$. At one target with prior covariance $P_0$, write $\alpha_k=s_k u_k^{\mathsf T}P_0u_k$ for observer $k$ and $\gamma=\sqrt{s_as_b}\,u_a^{\mathsf T}P_0u_b$ for the overlap between observers $a$ and $b$. Alone, observer $k$ adds $\ln(1+\alpha_k)$. Together, by Sylvester's determinant identity,

$$
\log\det(\Lambda_0+I_a+I_b)-\log\det\Lambda_0=\ln\big[(1+\alpha_a)(1+\alpha_b)-\gamma^2\big].
$$

The pair falls short of the sum of its parts by $-\ln\big[1-\gamma^2/\big((1+\alpha_a)(1+\alpha_b)\big)\big]\ge0$. Three things follow.

- **Watching together is at best additive.** Two views add exactly when $\gamma=0$, that is, when the lines of sight are orthogonal in the prior's metric. Otherwise the second view is worth less than it would be alone. There is no synergy to exploit, only overlap to avoid. For a general $H$, Fischer's inequality gives the same condition on the cross term $H_aP_0H_b^{\mathsf T}$.
- **Angles count modulo $\pi$.** With an isotropic prior, $\gamma^2\propto\cos^2\theta$. Two robots on opposite sides of a target measure along the same line and are aligned in information terms.
- **Crowds always overlap.** In 2D at most two lines of sight are mutually orthogonal, so three or more observers at one target always lose information to overlap.

## A two-robot example

Suppose target 1 has twice the weight of target 2. Each target starts with the identity information matrix, and each robot contributes 9 units of information along its line of sight. The robots' views at target 2 are aligned in both cases. Only the angle between their views at target 1 changes. The table gives the team score for each assignment.

| Assignment | Aligned at target 1 | Perpendicular at target 1 |
| --- | ---: | ---: |
| Both observe target 1 | $2\ln(19)=5.89$ | $2\ln(100)=9.21$ |
| One robot per target | $3\ln(10)=6.91$ | $3\ln(10)=6.91$ |
| Both observe target 2 | $\ln(19)=2.94$ | $\ln(19)=2.94$ |

If one robot already observes target 1, the second adds only $5.89-4.61=1.28$ there when their views align. It can earn $2.30$ by observing target 2 alone. When the views at target 1 are perpendicular, the second robot adds $4.61$ there, enough to justify leaving target 2 alone.

The closed form gives the whole transition. With equal strengths $s$, isotropic unit priors and weight ratio $\rho=w_1/w_2$, the second robot belongs at target 1 exactly when

$$
\cos^2\theta\le\frac{(1+s)^2}{s^2}\Big[1-(1+s)^{-(\rho-1)/\rho}\Big].
$$

For $s=9$ and $\rho=2$ the crossover is at $\theta^\star\approx23^\circ$. This gives a phase diagram in $(\theta,\rho)$ to check the simulations against.

In both columns the only equilibria are the optimal assignments. With identical robots this is forced: whether to stay at target 1 or leave is the same comparison from either robot's side. Inefficient equilibria need heterogeneous robots, which the next section constructs.

## What the game guarantees

Give each robot its marginal contribution, also called Wonderful Life Utility. If $a_{-i}$ denotes the assignments of the other robots and $G(a_{-i})$ is their score with robot $i$ absent, then

$$
U_i(a)=G(a)-G(a_{-i}).
$$

When robot $i$ alone switches targets, $G(a_{-i})$ stays fixed. Its reward therefore changes by exactly the change in the team score. This makes $G$ an exact potential (or $-G$ under a cost-minimization convention). A pure Nash equilibrium exists, and any sequence of strict unilateral improvements terminates at one because the game is finite.

Equilibrium efficiency is a separate question. With fixed, additive information matrices, the gain is a normalized, monotone submodular function of the selected robot–target observations. With marginal-contribution rewards, submodularity also bounds the sum of the robots' rewards by the team score. Vetta's valid-utility theorem then guarantees that every Nash equilibrium, pure or mixed, earns at least half the optimal team score. Roughgarden (2009) shows that valid-utility games are smooth, which extends the bound to coarse correlated equilibria and so to the time-averaged score of any no-regret learner. [Vetta (2002)](https://web.mit.edu/6.454/www/www_fall_2004/gametheory/VettaNashEquilibria.pdf)

**Curvature sharpens the bound.** Let $V$ be the set of all robot–target observations, and let

$$
c=1-\min_{e\in V}\frac{G(V)-G(V\setminus e)}{G(\{e\})}
$$

be the total curvature of $G$ (Conforti and Cornuéjols, 1984). Then every pure equilibrium $a$ satisfies $G(a)\ge G(a^\star)/(1+c)$, where $a^\star$ is optimal. The proof bounds $G(a\cup a^\star)$ from both sides. Adding the optimal observations to $a$ one at a time, submodularity and the equilibrium condition give $G(a\cup a^\star)\le2G(a)-G(a\cap a^\star)$. Curvature gives $G(a\cup a^\star)\ge G(a^\star)+(1-c)\big[G(a)-G(a\cap a^\star)\big]$. Combining the two, $G(a^\star)\le(1+c)G(a)-c\,G(a\cap a^\star)\le(1+c)G(a)$. This is a short extension of Vetta's argument; I still need to check whether it appears in the literature in this form.

At $c=0$ every equilibrium is optimal, and as $c\to1$ the bound returns to $\tfrac12$. The closed form ties $c$ to geometry. Two aligned views of strength 9 give $c\approx0.72$, and two perpendicular views give $c=0$. Curvature also depends on signal-to-noise ratio. Weak sensors are nearly additive ($c\to0$ as $s\to0$), while strong ones saturate. In crowded scenes $c$ approaches 1 for any geometry, so the bound says most for small teams or weak sensors. The enumeration below will show how conservative it is.

**Bad equilibria exist, and geometry removes them.** Take two robots and two equally weighted targets with isotropic unit priors. Robot A contributes 19 units at target 1 and 4 at target 2. Robot B contributes 4 at target 1 and 19 at target 2. Placing all four on a line in the order T1, A, B, T2, with noise variance growing with squared range, realizes this pattern with every view aligned. The assignment A→T1, B→T2 is optimal with $G=2\ln20=5.99$. The swapped assignment is also an equilibrium, with $G=2\ln5=3.22$, or 54% of the optimum. In the swap, moving A to target 1 would add $\ln4.8$ there but give up $\ln5$ at target 2, and B faces the mirror image, so neither robot moves. This scene has $c\approx0.89$, so the bound is 53%, and the example sits just above it.

Geometry decides whether the swap survives. Rotating B's lines of sight by 7° makes it unstable and leaves only the optimum. More generally, with strong view $S$ and weak view $W$, the swap is an equilibrium while $S<W^2+W$ and the views stay within an angle $\theta$ satisfying $\cos^2\theta\ge(1+W)(S-W)/(SW)$. Pushing $S$ toward $W^2+W$ drives the ratio $\ln(1+W)/\ln(1+S)$ to $\tfrac12$ as $W$ grows, so Vetta's bound is tight for aligned range sensors. The worse the equilibrium, the narrower its window: 6.6° at 54%, but 24° at 63% ($S=8$, $W=3$). Mapping that trade-off is one of the planned figures.

## What the robots can learn

I will run two payoff-based learners, chosen so that the efficiency results above show up in the simulations.

- **Log-linear learning** in its payoff-based form (Marden and Shamma, 2012). In a potential game its stochastically stable states are the potential maximizers, so it targets the optimum and the efficiency bounds never bind. For this learner the question is speed: how many rounds it needs, and at what exploration temperature.
- **Sample experimentation dynamics** (Marden, Young, Arslan and Shamma, 2009), a payoff-based better-reply rule with inertia. In weakly acyclic games, with a small enough experimentation rate, it spends almost all of its time at pure Nash equilibria, but it does not choose among them. It can stop at the swapped equilibrium above, so the bounds describe this learner.

The contrast is the central experiment: exploration finds the optimum, while myopic play can stop at 54%.

Each learner runs under three feedback models. They differ only in what a robot assumes about the geometry of the other robots observing its target.

| Feedback | What the robot scores | Assumed overlap with co-observers |
| --- | --- | --- |
| Exact marginal contribution | $G(a)-G(a_{-i})$, returned by a fusion process for the chosen target | The true geometry |
| Count only | Its gain if each of the $n_j-1$ co-observers duplicated its own measurement, $w_j\ln\frac{1+n_j\alpha_{ij}}{1+(n_j-1)\alpha_{ij}}$ | Full overlap |
| Own observation only | $w_j\ln(1+\alpha_{ij})$, with no message from teammates | No overlap |

The two-robot example shows why the geometry matters. Each partial model gets one column right and the other wrong.

| Feedback | Aligned at target 1 | Perpendicular at target 1 |
| --- | ---: | ---: |
| Exact marginal contribution | 6.91 (optimal) | 9.21 (optimal) |
| Count only | 6.91 (optimal) | 6.91 (75%) |
| Own observation only | 5.89 (85%) | 9.21 (optimal) |

Own observation only needs no simulation. The reward ignores $a_{-i}$, so each robot has a dominant strategy and nothing is left to learn. I will treat it analytically. Take $N$ identical robots whose views of target 1 are aligned, $M=N$ targets, and target 1 weighted slightly above the rest. Every robot picks target 1, and the team earns about $\ln(1+Ns)/(N\ln(1+s))$ of the optimum, which goes to zero: 0.20 at $N=10$ and $s=9$. Exact feedback guarantees at least half.

Count only gives a singleton congestion game with player-specific payoffs. A robot's reward depends on how many robots share its target, falls as that number grows, and differs across robots. Such games need not have a potential, but Milchtaich (1996) shows that from any starting assignment some sequence of best replies reaches a pure equilibrium. The game is therefore weakly acyclic, and sample experimentation dynamics still apply. Log-linear learning still runs but loses its optimality guarantee.

All runs are scored against the same team objective and the same centralized optimum, found by enumeration in small scenes. I will compare gain over learning rounds and final assignment frequencies across repeated runs. Plotting the target uncertainty ellipses for representative assignments will show which direction each additional observation helped constrain.

## Scope

The design for the first round of work is fixed.

1. **Analysis.** The closed-form pair gain, the crossover angle, the curvature bound and its tightness, and the own-observation proposition.
2. **Enumeration.** Random small scenes ($N\le6$, $M\le3$, at most 729 assignments) to plot the worst equilibrium's share of the optimum against curvature, alongside $1/(1+c)$ and $\tfrac12$. Also the trade-off between how bad an equilibrium is and how much misalignment it survives.
3. **Learning.** Both learners under exact and count-only feedback, on the two-robot example, the swapped-equilibrium scene and the random scenes.

Two follow-ups extend the feedback question if time allows. The first adds noise: each round scores the gain at a target position drawn from the prior, which is closer to what a robot would actually measure. The second is utility design. Chandan, Paccagnan and Marden (2021) show that optimally designed utilities reach $1-c/e$ in resource-allocation games whose welfare depends only on how many agents share a resource, which beats $1/(1+c)$ for every $c>0$. Here the welfare depends on which robots share a target, not just how many, so whether a comparable design exists is open.

## References

- G. Arslan, J. R. Marden and J. S. Shamma, "Autonomous vehicle-target assignment: A game-theoretical formulation," *J. Dyn. Sys., Meas., Control*, 129(5), 2007.
- A. Vetta, "Nash equilibria in competitive societies, with applications to facility location, traffic routing and auctions," *FOCS*, 2002.
- T. Roughgarden, "Intrinsic robustness of the price of anarchy," *STOC*, 2009.
- M. Conforti and G. Cornuéjols, "Submodular set functions, matroids and the greedy algorithm: Tight worst-case bounds and some generalizations of the Rado–Edmonds theorem," *Discrete Applied Mathematics*, 7(3), 1984.
- J. R. Marden and J. S. Shamma, "Revisiting log-linear learning: Asynchrony, completeness and payoff-based implementation," *Games and Economic Behavior*, 75(2), 2012.
- J. R. Marden, H. P. Young, G. Arslan and J. S. Shamma, "Payoff-based dynamics for multiplayer weakly acyclic games," *SIAM J. Control Optim.*, 48(1), 2009.
- I. Milchtaich, "Congestion games with player-specific payoff functions," *Games and Economic Behavior*, 13(1), 1996.
- R. Chandan, D. Paccagnan and J. R. Marden, "Tractable mechanisms for computing near-optimal utility functions," *AAMAS*, 2021. [arXiv:2102.04542](https://arxiv.org/abs/2102.04542)
