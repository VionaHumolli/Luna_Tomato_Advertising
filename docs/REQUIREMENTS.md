# Requirements checklist

Tick a box (`[x]`) only when it is done **and** verified. `python tasks.py check` reads this file.

## Problem & data
- [x] Problem statement copied from the official page (docs/PROBLEM.md)
- [x] Official data + evaluation code downloaded and wired (`python tasks.py data`) <!-- auto:data -->
- [ ] Official packages installed (heyoka) and the target Morse signal generated
- [x] Own signal reconstruction / MSE matches udp.fitness on sample solutions
- [ ] Official example / sample solution evaluates to the expected value (test)

## Algorithms
- [x] Baseline (random search) runs end to end with the official fitness <!-- auto:baseline -->
- [x] Constructive heuristic: greedily add (orbit, phase) occultations that cover target pulses
- [x] Pruning step: remove spacecraft while mse ≤ 0.05
- [x] Phase optimisation for fixed selection (local search / SA / CMA-ES)
- [x] At least one idea designed or modified by us (documented in DECISIONS.md)

## Analysis
- [x] Pseudocode for every algorithm (README)
- [x] Time & space complexity for every algorithm (README)
- [x] Why the problem is hard / why heuristics are used

## Experiments
- [x] Metrics recorded: fitness, runtime, peak memory, fitness evaluations <!-- auto:metrics -->
- [x] Results on every problem instance
- [x] Algorithm comparison table
- [x] Convergence plot (best fitness over time) per problem
- [x] Theory vs measured performance (scaling discussion)

## Delivery
- [x] Submission JSON per problem, checked with the official fitness function
- [x] README report complete (all sections filled)
- [ ] Defense preparation: can explain every algorithm and design decision
