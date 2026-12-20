# Design notes

The choices behind this project that the paper has no room for, along with what surprised me and what is still open. The [README](../README.md) gives the short version of the results.

## Modelling choices

**One decision at a time.** In the basic game, each robot picks one target, once. Patrols repeat that game every few seconds and carry forward what the team has learned. Each round is then still the basic game, so its guarantees apply round by round.

**Costs in the paper, rewards in the code.** The paper charges each robot the change it makes to the team's uncertainty. The code uses the same quantity with the sign flipped, as a reward. Results are reported as a share of the best possible improvement, because the cost itself has no natural zero.

**Four kinds of feedback.** They differ in what a robot knows about the others watching its target:

| Feedback | What the robot is told | What it assumes |
| --- | --- | --- |
| Exact | What it really adds | Nothing |
| Strength sum | The others' total measurement strength | All views line up |
| Count only | How many others there are | They are copies of itself, looking the same way |
| Own only | Nothing | Nobody else is there |

All four can be written as beliefs about teammates, so one guarantee covers them and random errors too.

**Realistic where it matters.** Noise grows with distance, and turning a sensor uses up observation time. Sensing range can be limited. Occlusion, field of view and vehicle dynamics are left out.

**Patrols are scored against a short-sighted reference.** It picks the best assignment each round but never plans ahead, so a score of 100% doesn't mean the best possible patrol.

## What surprised me

**The arc patrol was misleading.** The patrol in the GIF was built to make robots pile onto one target. It made count-only feedback look about as good as own-only. On 200 random layouts with wandering targets, count-only was worse on 95% of them. The broad claims therefore rest on the random layouts.

**Misjudging strength hardly matters.** Robots that get their teammates' strengths wrong still do well, even when they are always wrong in the same way. The harm comes from the wrong picture of the team: assuming that teammates are copies, that every view overlaps, or that nobody else is there.

**The better rule beats the better number.** Telling robots their teammates' total strength helps less than sending a plain count and splitting the cost equally. The equal split has a weaker guarantee, though, so the case for it rests on the simulations.

**Learning isn't always needed.** When robots can work out the value of every target, taking turns is enough, usually within a round or two. Learning is for robots that only see the cost of the choice they just made.

**Depth isn't everything.** When robots are unsure of their own positions, two of them can get stuck in a poor choice that only pays to leave together. The time to escape stops growing as the trap gets deeper, because both robots sometimes experiment in the same round.

## How far to trust the numbers

- **Predictions against simulated measurements.** The game predicts how much a range measurement will help by treating it as linear. That works while the target's uncertainty is small compared with its distance. An estimator running on simulated ranges agrees closely in the main scenes.
- **Some random scenes break that assumption.** About 38% of the 10,000 contain at least one view that would lose over 5% of its predicted value on its own. Dropping those scenes raises every average and leaves the overall picture unchanged.
- **The score matters.** The patrol results count everything learned about where targets have been. Judged only on where targets are now, learning robots with count-only feedback trail own-only ones on 76% of layouts instead of 95%.
- **The learning rule doesn't need to know the optimum.** The figures scale costs by the best possible improvement, which real robots wouldn't know. One fixed setting without that scaling works about as well, provided it isn't too high.

## Left out of the paper

Six figures support results that the paper states briefly or omits. Their scripts still run:

- `f2_crossover.py`: the angle at which doubling up becomes worthwhile
- `f4_swap_window.py`: how much misalignment a bad equilibrium survives
- `f8_design.py`: the best count-based rules for sharing the cost
- `f9_estimator.py`: predicted against simulated uncertainty
- `f10_moving.py`: the arc patrol with wandering targets
- `f11_pose.py`: robots unsure of their own positions, where the guarantee can fail

`v4_large_patrol.py` runs twelve robots and twelve targets on a 200 m map. In that larger scene, exact feedback keeps 97% of the reference's information and count-only keeps 79%.

## Open questions

- What if robots could choose where to drive? At short sensing range the limit is which targets are in view, and better choices among them can't fix that.
- Can robots value future rounds? A robot never stops to look at a landmark now, because the benefit only comes later.
- Is there a simple sharing rule that accounts for viewing angle?
- How tight is the guarantee for wrong beliefs? It is safe but loose, and it doesn't predict which feedback does best.
- Why do strength sums lose more than predicted when the estimator runs on the random patrols? I don't have an explanation yet.
