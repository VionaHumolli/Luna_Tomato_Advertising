# Design decisions log

Append one entry per decision (agents: always do this when adding or changing an algorithm).

## 2026-12-04 — Incremental `SignalModel` and `heyoka` import fallback
- What: Implemented `src/signal_model.py` (`SignalModel`) to evaluate single-spacecraft occultation signals and incremental MSE updates in `O(T)` (`T = 2710` samples), and added a minimal `heyoka` shim in `src/esa_problem.py` used only when `heyoka` is not installed.
- Why: Calling `udp.fitness(x)` allocates a `(2710, 6845)` matrix (`~33.7 ms`, `142 MB` peak), making iterative search slow. On Windows Python 3.12 (`pip`), `heyoka` has no wheel; `official/tie-breaker.py` only uses `heyoka` in `_create_ta()` / `propagate_orbit()` / `plot_orbits()`, while `fitness()` uses NumPy and exact `TU`/`LU` constants.
- Complexity: `O(T)` per single-spacecraft addition, removal, or phase edit (vs. `O(T * M)` matrix build in `udp.fitness`).
- Alternatives tried / rejected: Installing `heyoka` via `pip` (no Windows wheels); modifying `official/tie-breaker.py` directly (rejected to keep official ESA code untouched).

## 2026-12-04 — Circular interval `SweepIndex` with upper-bound pruning
- What: Implemented `src/sweep_search.py` (`SweepIndex`), mapping each time sample `t_nd` to circular phase intervals across `B = 360` bins for all `779` orbits, using `np.bincount` + `np.cumsum` and admissible upper-bound pruning (`max_target_hits[i] <= best_score`).
- Why: Precomputing a dense `(779, 120, 2710)` `uint8` tensor took `19.74 s` and `253.3 MB`. `SweepIndex` initializes in `~0.4 s` and sweeps all `779 x 360 = 280,440` `(orbit, phase)` candidates in `~0.08 s` while pruning `~32%–46%` of candidates via `meter.prune()`.
- Complexity: Init `O(N * T)`; one full sweep `O(N * (T + B))` worst-case, much faster with upper-bound pruning.
- Alternatives tried / rejected: Brute-force dense `(779, 180, 2710)` `float64` tensor (`31.5 s`, `>3 GB` RAM).

## 2026-12-04 — False-positive penalty (`lam = 3.0`) in `greedy_cover`
- What: Weighted uncovered `target = 1` samples by `+1.0` and uncovered `target = 0` samples by `-lam` (`3.0`, relaxing to `2.0, 1.2, 1.0` only if needed) during constructive greedy selection.
- Why: With equal `+1/-1` weights, greedy cover eagerly selects short-period orbits (`~0.8` days) with high `1`-coverage (`220` ones vs. `120` zeros), accumulating `422` false positives (`MSE = 0.1557 > 0.05`) where no future addition can ever make the solution feasible. Penalizing false positives (`lam = 3.0`) protects the `135.5`-error budget and reaches `38` spacecraft (`MSE = 0.04871 <= 0.05`).
- Complexity: `O(K * N * (T + B))` where `K` is the selected fleet size (`K = 38`).
- Alternatives tried / rejected: Unweighted `+1/-1` greedy (`N = 48, MSE = 0.1557`, infeasible); `lam = 10.0` (`N = 40, MSE = 0.04686`, fewer false positives but needs slightly more spacecraft).

## 2026-12-04 — `greedy_prune` and `greedy_prune_local_search`
- What: Added feasibility-preserving redundancy pruning (`_prune_feasible`, skipping spacecraft whose unique `target = 1` loss exceeds remaining MSE slack via `meter.prune()`) and multi-scale coordinate phase refinement (`_optimize_phases`: sweep-line best phase + local deltas `±0.02, ±0.005, ±0.001` rad).
- Why: Optimizing continuous phases lowers `MSE` from `0.04871` down to `~0.041`, creating error slack that allows `_prune_feasible` to reduce the fleet from `38` to `36` spacecraft.
- Complexity: Phase optimization `O(R * K * (T + B))`; pruning `O(K^2 * T)` worst-case.
- Alternatives tried / rejected: Pure pruning without phase refinement (`greedy_prune` stayed at `38` spacecraft because no spacecraft was trivially removable before phase alignment).

## 2026-12-04 — Custom idea: `drop_and_repair` (Drop-and-Repair + 1-for-1 Orbit Replacement)
- What: Designed `drop_and_repair` in `src/algorithms.py`, combining `greedy_prune_local_search` with global 1-for-1 orbit replacement (`_replace_orbits`) and a Drop-and-Repair loop that temporarily drops the lowest-impact spacecraft (`N -> N - 1`, even when `MSE > 0.05`) and attempts to restore `MSE <= 0.05` via phase re-optimization and orbit substitution.
- Why: Once `greedy_prune_local_search` reaches a local optimum where every single removal pushes `MSE > 0.05`, simultaneous re-tuning of remaining spacecraft phases/orbits is needed to cross the feasibility boundary to `N - 1`.
- Complexity: Up to `budget_seconds`; each Drop-and-Repair attempt takes `O(K * (T + B))` for phase repair plus `O(K * N * (T + B))` if orbit replacement triggers.
- Alternatives tried / rejected: `random_search` within `10 s` (`16` evaluations, infeasible `fitness = 4402.87`); running `_replace_orbits` inside every initial prune step (starved the time budget before pruning completed).

## 2026-12-06 — `SweepIndex` event concatenation, sorted early-exit pruning, and vectorized `_optimize_phases`
- What: Concatenated per-orbit circular interval segments in `src/sweep_search.py` into one contiguous `(lo, hi, idx)` tuple per orbit, added descending `max_target_hits` early-exit scanning (`ordered=True`) and `banned` orbit exclusion to `SweepIndex.best_candidate`, and vectorized `_optimize_phases` using `SignalModel.spacecraft_signals_batch`.
- Why: Calling `np.bincount` up to 22 times per orbit in Python doubled sweep latency (`~110 ms -> ~55 ms` per sweep), starving `drop_and_repair` before it could complete Phase 2 (`_replace_orbits`). With concatenated events, early-exit bound pruning, and batched phase evaluation, `greedy_cover` / `greedy_prune` / `greedy_prune_local_search` run ~34–42% faster (`~2.9–3.5 s`), and Phase 2 drops the fleet from `36` down to **`35` spacecraft** (`MSE = 0.049446`).
- Complexity: Same `O(N * (T + B))` worst-case per sweep with lower constant factor and O(1) bulk `meter.prune()` on early exit; `_optimize_phases` evaluates `O(K)` NumPy batches per round.
- Alternatives tried / rejected: Single giant `np.bincount` across all `779` orbits simultaneously (`103.9 ms/sweep` due to L2/L3 cache misses across `779 x 361` bins); chunked per-window upper bounds (`0` additional prunes because independent chunk phases still sum above late-stage scores).

## 2026-12-06 — Upgraded `drop_and_repair` with Tabu Ruin-and-Recreate (Simulated Annealing LNS)
- What: Replaced the single-drop loop in `drop_and_repair` (`src/algorithms.py`) with a three-phase hybrid: (1) `greedy_construct` + phase opt + prune (`38 -> 36`), (2) 1-for-1 `_replace_orbits` + phase polish + prune (`36 -> 35`), and (3) dropping to `N - 1` (`34`) and running Tabu Ruin-and-Recreate with Simulated Annealing (`k in {1, 2, 3}` spacecraft removed with 60% signal-overlap clustering, banning the removed orbits on the first reconstruction step, re-adding `k` orbits with varied penalties, refining phases, and accepting/rejecting via `exp(-Δerr / T)`).
- Why: Pure 1-drop local search stalled because re-adding orbits greedily immediately restored the just-removed orbits, and `2`-for-`1` moves require restructuring overlapping time windows simultaneously. Within `10.01 s`, `drop_and_repair` reaches **`35` spacecraft** (`20.61M` evaluations, `39.29%` pruned) and drives `N = 34` down to `143–145` sample errors (within `8–10` samples of feasibility).
- Complexity: Bounded by `budget_seconds`; each SA-LNS iteration performs `k` sweeps (`O(k * N_eff * (T + B))`) and 2 rounds of vectorized phase refinement (`O(K * (T + B))`). Space `O(N * T)`.
- Alternatives tried / rejected: Multi-start jittered greedy (`36–39` spacecraft); running full `_replace_orbits` inside every SA-LNS improvement (`~2 s` per call, starving iteration count); unbanned random `k`-drops (`re-selected` the same dropped orbits on most steps).
