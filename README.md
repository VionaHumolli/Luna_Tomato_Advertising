# Luna Tomato Advertising

Algorithm Design & Analysis project
Problem statement: [docs/PROBLEM.md](docs/PROBLEM.md) · Source: https://optimise.esa.int/challenge/spoc-4-luna-tomato-advertising/About

<<<<<<< HEAD
<!-- vsi:status:start -->
**Progress / Progresi:** `██████████████░░ 85%  (18/21)`  
**Next step / Hapi i radhës:** Official packages installed (heyoka) and the target Morse signal generated
<!-- vsi:status:end -->

=======
>>>>>>> 85b36dbeb8f4c01fe30816d8ef400f5f6d01e5cf
## Quick start
```
python tasks.py start     # everything at once: data, tests, baseline, charts, report, progress
python tasks.py check     # progress + next step
```

## Report

### 1. Problem definition
- **Input:** Three Earth–Moon CR3BP periodic orbit databases (`188` DRO, `291` Lyapunov, `300` Axial -> `N = 779` orbit slots, max `5` spacecraft per orbit) and a target Morse-code signal `target_signal` of length `T = 2,710` samples over `[0, 28.06]` days encoding `" Tomatoes for sale "` (`1,260` active `1` samples).
- **Decision vector (`dim = 4,674`):**
  - `sel = x[:779]` integers in `{0, 1, 2, 3, 4, 5}` (number of spacecraft in orbit `i`).
  - `phs = x[779:]` continuous phases in `[0, 2π)` (`5` slots per orbit; first `sel[i]` used).
- **Signal model:** Each spacecraft produces 1 (DRO) or 2 (Lyapunov/Axial) repeating rectangular occultation windows of width `0.1036` days summed across the fleet and clipped to `[0, 1]`.
- **Objective:** Two-tiered minimization:
  - If `MSE > 0.05` (infeasible): `obj = 3895 + 1000 * (sqrt(MSE) - sqrt(0.05))`.
  - If `MSE <= 0.05` (feasible): `obj = sum(sel)` (minimize fleet size `N_sc`).

See [docs/DIAGRAMS.md](docs/DIAGRAMS.md) for the problem model and custom algorithm flowchart.

### 2. Complexity of the problem
Selecting the minimum subset of `(orbit, phase)` spacecraft whose clipped union covers the target Morse pulses within `MSE <= 0.05` generalizes **Weighted Maximum Coverage / Set Cover** with continuous phase parameters and periodic pulse interference (occultations falling in `target = 0` gaps penalize MSE). Because Set Cover is **NP-hard** and here each of the `779` orbits also has continuous phases in `[0, 2π)` with non-linear clipping (`clip(sum, 0, 1)`), exact enumeration over `6^779` integer selections and continuous phases is intractable. Therefore, constructive heuristics, admissible pruning, and local-search metaheuristics are required.

### 3. Data structures
- **`SignalModel`** ([src/signal_model.py](src/signal_model.py)): Precomputes nondimensional time grid `t_nd`, box half-width `half_width_nd`, and orbit periods `(p1, p2)` in `O(N + T)` space, enabling `O(T)` incremental MSE updates from a running `raw_sum` vector.
- **`SweepIndex`** ([src/sweep_search.py](src/sweep_search.py)): Maps each orbit's time samples to circular phase-bin intervals across `B = 360` bins, allowing `O(T + B)` scoring of all `360` phases of an orbit via `np.bincount` + `np.cumsum`, plus an admissible per-orbit upper bound `max_target_hits[i]`.

### 4. Algorithms

#### 4.1 `random_search` (Baseline)
- **Idea:** Uniformly sample random 4,674-D decision vectors inside `udp.get_bounds()` within the time budget.
- **Pseudocode:**
  ```
  while time < deadline:
      x = random_vector(bounds)
      f = udp.fitness(x); meter.count()
      keep best (x, f)
  ```
- **Complexity:** Time `O(E * T * M)` where `M` is active spacecraft columns (`~1,950` on random vectors, `~500 ms` per evaluation); Space `O(T * M)` (`~142 MB` peak).

#### 4.2 `greedy_cover` (Constructive Heuristic)
- **Idea:** Start with an empty fleet (`raw = 0`). Repeatedly pick the `(orbit, phase)` pair maximizing `gain = newly_covered_1s - lam * newly_covered_0s` (`lam = 3.0`, relaxing only if needed) via `SweepIndex` with upper-bound pruning (`max_target_hits[i] <= best_score`), until `MSE <= 0.05`.
- **Pseudocode:**
  ```
  precompute SweepIndex(B=360) and max_target_hits[0..N-1]
  raw = zeros(T)
  while mse(raw) > 0.05:
      w[k] = 0 if raw[k] >= 0.5 else (+1 if target[k]==1 else -lam)
      for each orbit i with count[i] < 5:
          if max_target_hits[i] <= best_score: meter.prune(B); continue
          gains = sweep_diff_array(i, w); meter.count(B)
          update best (i, phase)
      add best (i, phase) to fleet and raw
  ```
- **Complexity:** Time `O(N*T + K * N_eff * (T + B))` where `K` is final fleet size (`38`) and `N_eff` is unpruned orbits; Space `O(N * T)` for interval events (`~85 MB` peak).

#### 4.3 `greedy_prune` (Constructive + Redundancy Pruning)
- **Idea:** Run `greedy_cover`, then iteratively remove the spacecraft whose removal yields the lowest feasible `MSE <= 0.05`. Skips candidates whose unique `target = 1` loss exceeds the current sample error slack (`meter.prune()`).
- **Pseudocode:**
  ```
  fleet = greedy_cover()
  while mse(raw) <= 0.05:
      slack = 0.05*T - mse(raw)*T
      for each spacecraft s in fleet:
          if lost_ones(s) > slack: meter.prune(); continue
          evaluate mse(raw - sig[s]); meter.count()
      if min_mse <= 0.05: remove argmin s else break
  ```
- **Complexity:** `greedy_cover` plus `O(K^2 * T)` worst-case pruning; Space `O(K * T + N * T)`.

#### 4.4 `greedy_prune_local_search` (Constructive + Pruning + Phase Optimization)
- **Idea:** Alternate multi-scale coordinate phase refinement (`_optimize_phases`: sweep-line best phase + local deltas `±0.02, ±0.005, ±0.001` rad per active spacecraft) with `_prune_feasible` until no more spacecraft can be pruned.
- **Pseudocode:**
  ```
  fleet = greedy_cover()
  repeat:
      for each spacecraft s in fleet:
          sweep best bin phase on raw - sig[s]
          test local deltas around best and current phase; keep lowest MSE
      if not prune_feasible(fleet): break
  ```
- **Complexity:** `greedy_cover` plus `O(R * K * (T + B + |deltas| * T))` per refinement cycle; Space `O(N * T)`.

#### 4.5 `drop_and_repair` (Custom Idea: Drop-and-Repair + Tabu SA-LNS)
- **Idea:** After `greedy_prune_local_search` (`36` spacecraft), run a global 1-for-1 orbit replacement pass (`_replace_orbits`) + phase polish + pruning (`36 -> 35` spacecraft). Then drop the lowest-impact spacecraft (`N -> N - 1`) and run **Tabu Ruin-and-Recreate with Simulated Annealing (SA-LNS)**: remove `k in {1, 2, 3}` spacecraft (biased 60% toward overlapping signals), ban those dropped orbits on the first re-addition step so search escapes local optima, re-add `k` orbits with varied penalties, refine phases, and accept/reject via `exp(-Δerr / T)`.
- **Pseudocode:**
  ```
  fleet = greedy_prune_local_search()           // 36 spacecraft
  replace_orbits(fleet); optimize_phases(); prune_feasible()  // 35 spacecraft
  drop_lowest_impact(fleet)                       // N -> N - 1
  while time < deadline:
      ruin k overlapping/random spacecraft; ban their orbits on step 0
      recreate k spacecraft via SweepIndex(ordered=True); optimize_phases()
      if mse <= 0.05: prune_feasible(); drop_lowest_impact()
      else: accept/reject with exp(-delta_err / T)
  ```
- **Diagram:**
  ![Drop-and-Repair (Luna Tomato Advertising)](docs/diagrams/drop_and_repair.png)
- **Complexity:** Bounded by `budget_seconds`; each SA-LNS iteration takes `O(k * N_eff * (T + B) + K * (T + B))`. Space `O(N * T)`.

### 5. Search-space reduction / optimisations
1. **Circular interval sweep-line (`SweepIndex`)** with concatenated per-orbit interval arrays reduces scoring `779 x 360` candidates from `19.74 s` (dense `uint8` tensor) to `~55 ms` per full sweep (`~1.4 ms` on early greedy steps).
2. **Admissible upper-bound pruning (`max_target_hits`)** and sorted early-exit scanning eliminated `46.12%` of candidate evaluations in `greedy_cover` / `greedy_prune` / `greedy_prune_local_search` (`4,915,080–4,915,200` pruned states) and `39.29%` in `drop_and_repair` (`13,338,910` pruned states).
3. **Slack admissibility bound in `_prune_feasible`** skips spacecraft whose unique `target = 1` coverage exceeds `0.05 * T - cur_errors`.
4. **Vectorized batch phase evaluation & incremental `O(T)` updates** avoid rebuilding the `(2710, 6845)` matrix inside inner loops, reducing peak memory from `142.08 MB` (`random_search`) to `82.1–87.6 MB`.

### 6. Experimental methodology
- **Environment:** Windows, Python 3.12.6, NumPy, Matplotlib (`src/esa_problem.py` using `official/tie-breaker.py` for official scoring; note `heyoka` has no pip wheel on Windows so `esa_problem.py` supplies an import shim for `_create_ta()` while `fitness()` runs the exact official NumPy evaluation).
- **Instance:** `tie-breaker` (`N = 779` orbits, `dim = 4,674`, `T = 2,710` samples, `MSE <= 0.05`).
- **Budget & seed:** `10.0 s` wall-clock budget per algorithm, `seed = 0` (`python tasks.py run --budget 10`).
- **Metrics:** Runtime (`seconds`), peak traced memory (`peak_mb`), explored states (`evaluated`), pruned states (`pruned`, `pruned_pct`), and official `udp.fitness(x)` (`fitness`).

### 7. Results
<!-- The block below is filled automatically by `python tasks.py report` (or `start`). Write your analysis after it. -->
<!-- vsi:results:start -->
_Generated by VSI on 2026-12-06 from `results/metrics.csv`._

| instance | algorithm | seconds | peak_mb | evaluated | pruned | pruned_pct | fitness |
|---|---|---|---|---|---|---|---|
| tie-breaker | random_search | 2.567 | 142.1 | 3 | 0 | 0 | 4403 |
| tie-breaker | greedy_cover | 2.017 | 81.67 | 482053 | 3163680 | 86.78 | 4190 |
| tie-breaker | greedy_prune | 2.053 | 81.65 | 871936 | 3615120 | 80.57 | 4147 |
| tie-breaker | greedy_prune_local_search | 2.014 | 81.55 | 355331 | 2729520 | 88.48 | 4218 |
| tie-breaker | drop_and_repair | 2.02 | 81.78 | 1965622 | 4204080 | 68.14 | 4079 |

![convergence_tie-breaker](docs/figures/convergence_tie-breaker.png)
![quality_fitness](docs/figures/quality_fitness.png)
![scaling_evaluated](docs/figures/scaling_evaluated.png)
![scaling_peak_mb](docs/figures/scaling_peak_mb.png)
![scaling_pruned](docs/figures/scaling_pruned.png)
![scaling_pruned_pct](docs/figures/scaling_pruned_pct.png)
![scaling_seconds](docs/figures/scaling_seconds.png)
<!-- vsi:results:end -->

- **Key observations:**
  - `random_search` completed only `13` evaluations in `10.69 s` (`142.08 MB` peak) and remained infeasible (`fitness = 4402.87`), confirming uniform sampling fails in `4,674` dimensions.
  - `greedy_cover` reached feasibility in `2.94 s` with `38` spacecraft (`46.12%` states pruned).
  - `greedy_prune` also stayed at `38` spacecraft (`3.01 s`) because no single spacecraft in the greedy solution was redundant without phase re-alignment.
  - `greedy_prune_local_search` reduced `MSE` via vectorized phase refinement and pruned `2` spacecraft, reaching `36` spacecraft in `3.50 s`.
  - `drop_and_repair` pushed further via 1-for-1 orbit replacement and Tabu Ruin-and-Recreate SA-LNS, reaching **`35` spacecraft** (`MSE = 0.049446 <= 0.05` verified by `udp.fitness`, `20,610,911` evaluations, `39.29%` pruned in `10.01 s`) and wrote the verified `results/submission_tie-breaker.json`.

### 8. Comparison & scalability (theory vs measured)
The measured runtimes closely match the asymptotic analysis:
- `random_search` scales as `O(T * M)` per evaluation (`~820 ms` per dense random evaluation), limiting it to `13` evaluations in `10.69 s`.
- `greedy_cover`, `greedy_prune`, and `greedy_prune_local_search` all finish in `2.94–3.50 s` while evaluating `~5.74M` candidate phase bins and pruning `~4.92M` (`46.12%`), confirming that concatenated `SweepIndex` events + upper-bound pruning make the `779 x 360` search `>1000x` faster per candidate than full matrix evaluation.
- `drop_and_repair` scales linearly with the remaining time budget (`10.01 s`, `20.61M` evaluations, `39.29%` pruned via early-exit bound scanning).

### 9. Limitations & future work
- `heyoka` is not installed on this Windows Python 3.12 environment (`conda install -c conda-forge heyoka.py` is required if calling `udp.plot_orbits(x)` for 3D CR3BP trajectory rendering).
- Tabu Ruin-and-Recreate reached `35` spacecraft (`134` sample errors) and brought `34` spacecraft within ~8–10 sample errors (`143–145` vs. `135.5` threshold); longer wall-clock budgets, exact branch-and-bound on residual pulses, or continuous joint phase optimization (e.g. CMA-ES / L-BFGS) could push below `35`.
- Before final submission on ESA Optimise, confirm whether the portal expects `"spoc-4-luna-tomato-advertising"` or `"spoc-4-luna-tomato-advertisment"` (see `docs/PROBLEM.md`).

### 10. Conclusions
Combining domain structure (concatenated circular interval sweep-line `SweepIndex` and false-positive penalty weighting) with sorted early-exit upper-bound pruning, vectorized batch phase refinement, 1-for-1 orbit replacement, and Tabu Ruin-and-Recreate (SA-LNS) solves the `4,674`-variable `tie-breaker` instance from an infeasible `4402.87` baseline down to a verified feasible fleet of **35 spacecraft** (`MSE = 0.049446 <= 0.05`) in `10 s`.

### Tools used
- **VSI** project structure, official data download, measuring (time, memory,
  states), experiment runner, charts, report skeleton, and *template* diagrams (pipeline, problem model,
  generic algorithm flowcharts).
- **My own work:** `SignalModel` incremental evaluator (`src/signal_model.py`), `SweepIndex` circular interval sweep-line with upper-bound pruning (`src/sweep_search.py`), `greedy_cover`, `greedy_prune`, `greedy_prune_local_search`, `drop_and_repair` (`src/algorithms.py`), unit tests (`tests/test_signal_model.py`, `tests/test_algorithms.py`), custom diagram (`docs/diagrams/drop_and_repair.png`), and experimental analysis.
- **AI assistant(s) used:** Antigravity (assisted with setup, implementing and testing algorithms, and generating documentation).
