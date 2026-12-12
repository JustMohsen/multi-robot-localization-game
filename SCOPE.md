# Scope

Locked on 2026-12-11; patrol simulation and video added the same day. Effort budget: 4 full-time days.

Extended on 2026-12-12 with five extensions, Phases 8 to 12 of [PLAN.md](PLAN.md), budgeted at about 4 more days. The core took one.

## Problem

- 2D. $N$ robots, $M$ static targets with Gaussian position priors.
- Each robot carries a range sensor on a pan mount: linearized at the prior mean, independent Gaussian noise that grows with range.
- Team objective: weighted log-det information gain $G(a)$ of one sensing decision.
- Rewards: each robot's marginal contribution (wonderful life utility), which makes $G$ an exact potential.
- The formulation follows Arslan, Marden and Shamma (2007) and Choi and Lee (2014). This project adds the geometry and efficiency analysis, the payoff-based learning comparison, and a patrol demonstration.

## Core

1. **Analysis**
   - Closed-form pair gain for range sensors: additivity condition, angles count modulo $\pi$.
   - Crossover angle at which doubling up on a target becomes optimal.
   - Efficiency: Vetta's $\tfrac12$ (pure, mixed, coarse correlated). The curvature bound $G(a)\ge G(a^\star)/(1+c)$ with proof, its tightness for aligned sensors, and the angular window in which the bad equilibrium survives.
   - Own-observation feedback: dominant strategies, efficiency tends to zero.
   - Count-only feedback: congestion game with player-specific payoffs, weakly acyclic (Milchtaich, 1996).
2. **Numerics.** Exhaustive enumeration of small scenes ($N\le6$, $M\le3$): optimum, every pure equilibrium, and worst-equilibrium share of the optimum against curvature, alongside $1/(1+c)$ and $\tfrac12$. Crossover phase diagram. Trade-off between how bad an equilibrium is and how much misalignment it survives.
3. **Learning simulation.** Payoff-based log-linear learning and sample experimentation dynamics, each under exact and count-only feedback, on static scenes: the two-robot example, the swapped-equilibrium scene, and random scenes. Metrics: team score over rounds, share of the optimum, final-assignment frequencies.
4. **Patrol simulation.** Each robot drives its own fixed path at constant speed. Every $T$ seconds the robots negotiate on predicted rewards (the learner runs a fixed budget of rounds, warm-started from the last assignment), commit, and observe for the rest of the epoch. Slewing the sensor to a new target eats into dwell time, so information scales with the dwell fraction. The posterior carries forward between epochs. Each epoch is still the static potential game, so every bound holds per epoch. Without slew the per-epoch bounds compose over the run (locally greedy over a partition matroid); with slew nothing is claimed over the whole run.
5. **Video** (locked deliverable). One map carrying both teams on the same patrol scenario, exact feedback against own-observation feedback, each in its own color (first planned as two panels). Robots move along their paths; each epoch opens with the negotiation shown as a brief flicker of dashed lines, then committed observations as solid lines; ellipses shrink as information accumulates; a team-information trace runs underneath. Exported as MP4, with GIF as fallback. A static swapped-equilibrium clip comes as a by-product (same engine, zero-length paths), along with static scene maps.

## Realism cap

Slew time and range-dependent noise, plus, in the extensions, target process noise and robot odometry drift. No field-of-view limits, occlusion or vehicle dynamics.

## Extensions

6. **Feedback repair.** Report each co-observer's strength along with the count. The repaired reward is the exact marginal contribution of an aligned surrogate of $G$, so the game stays a potential game; bound its equilibria and test it on random scenes.
7. **Utility design.** With identical robots, aligned views and equal strengths, each target's value depends only on how many robots observe it, $W(n)=\ln(1+ns)$. That fits the framework of Paccagnan, Chandan and Marden. Use their linear programs to compute the exact worst-case efficiency of marginal-contribution rewards and the optimal reward rule, and compare the two.
8. **Estimator check.** Simulate noisy ranges, run an estimator, and compare empirical error ellipses with the predicted ones. The same check covers the patrol's epoch-midpoint geometry.
9. **Moving targets.** Targets follow known nominal paths with process noise. Extend the whole-run guarantee by scoring trajectory information; a 25-epoch patrol and video.
10. **Pose uncertainty.** Robots with Gaussian pose priors and odometry drift, and a known landmark they may range. Find where submodularity fails, what that does to equilibria and to learning, and what the team does with the landmark on patrol.

## Out of scope

- Full SLAM: landmark mapping, data association, robots ranging each other.
- Robots choosing their own paths, and learning across epochs from realized rewards.
- 3D worlds, vision, real data, trained models.
- No-regret learners (EXP3), a joint strategy fictitious play baseline, noisy feedback, continuous time allocation.
