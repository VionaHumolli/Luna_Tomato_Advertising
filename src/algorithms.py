"""Optimisers for ESA SpOC 4 — Luna Tomato Advertising (`tie-breaker`).

Each registered algorithm has signature:
    fn(udp, budget_seconds, meter, rng) -> list[list[float]]

Algorithms implemented (from simplest baseline to our custom design):
1. `random_search`             - uniform random baseline within UDP bounds
2. `greedy_cover`              - constructive sweep-line greedy cover of Morse pulses
3. `greedy_prune`              - greedy cover followed by redundancy pruning (MSE <= 0.05)
4. `greedy_prune_local_search` - greedy + pruning + multi-scale phase optimisation
5. `drop_and_repair`           - our custom Drop-and-Repair + 1-for-1 orbit replacement
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from signal_model import SignalModel
from sweep_search import SweepIndex
from vsi.pareto import pareto_filter


def random_vector(udp, rng):
    lower, upper = udp.get_bounds()
    n_int = udp.get_nix() if hasattr(udp, "get_nix") else 0
    n = len(lower)
    x = []
    for i in range(n):
        integer = i >= n - n_int or (isinstance(lower[i], int) and isinstance(upper[i], int))
        if integer:
            x.append(rng.randint(int(lower[i]), int(upper[i])))
        else:
            x.append(rng.uniform(lower[i], upper[i]))
    return x


def n_objectives(udp) -> int:
    return udp.get_nobj() if hasattr(udp, "get_nobj") else 1


def random_search(udp, budget_seconds, meter, rng):
    """Baseline: sample random 4,674-D decision vectors until the time budget expires."""
    multi = n_objectives(udp) >= 2
    archive = []
    best_x, best_f = None, None
    deadline = time.perf_counter() + budget_seconds
    while time.perf_counter() < deadline:
        x = random_vector(udp, rng)
        f = list(udp.fitness(x))
        meter.count()
        if multi:
            archive = pareto_filter(archive + [((f[0], f[1]), x)])
        elif best_f is None or f < best_f:
            best_x, best_f = x, f
            meter.record(f[0])
    if multi:
        return [x for _, x in archive]
    return [best_x] if best_x is not None else []


class _FleetState:
    """Mutable working state for constructive, pruning, and local-search optimisers."""

    def __init__(self, model: SignalModel, index: SweepIndex, meter) -> None:
        self.model = model
        self.index = index
        self.meter = meter
        self.ones = model.target > 0.5
        self.fleet: list[tuple[int, float]] = []
        self.sigs: list[np.ndarray] = []
        self.counts = np.zeros(model.num_orbits, dtype=int)
        self.raw = np.zeros(model.n_samples, dtype=np.float64)
        self.best_obj, self.best_mse = model.objective_from_raw(self.raw, 0)
        self.best_fleet: list[tuple[int, float]] = []

    def mse(self) -> float:
        return self.model.mse_from_raw(self.raw)

    def objective(self) -> tuple[float, float]:
        return self.model.objective_from_raw(self.raw, len(self.fleet))

    def maybe_record_best(self) -> None:
        obj, mse = self.objective()
        if obj < self.best_obj - 1e-12 or (
            abs(obj - self.best_obj) <= 1e-12 and mse < self.best_mse - 1e-12
        ):
            self.best_obj = obj
            self.best_mse = mse
            self.best_fleet = list(self.fleet)
            self.meter.record(obj)

    def add(self, orbit_idx: int, phase: float, sig: np.ndarray | None = None) -> None:
        if sig is None:
            sig = self.model.spacecraft_signal(orbit_idx, phase)
        self.raw += sig
        self.counts[orbit_idx] += 1
        self.fleet.append((orbit_idx, float(phase % (2.0 * np.pi))))
        self.sigs.append(sig)
        self.meter.count()
        self.maybe_record_best()

    def remove(self, pos: int) -> tuple[int, float, np.ndarray]:
        orbit_idx, phase = self.fleet.pop(pos)
        sig = self.sigs.pop(pos)
        self.raw -= sig
        self.counts[orbit_idx] -= 1
        self.meter.count()
        self.maybe_record_best()
        return orbit_idx, phase, sig

    def replace(self, pos: int, new_orbit: int, new_phase: float, new_sig: np.ndarray) -> None:
        old_orbit, _ = self.fleet[pos]
        self.raw = self.raw - self.sigs[pos] + new_sig
        self.counts[old_orbit] -= 1
        self.counts[new_orbit] += 1
        self.fleet[pos] = (new_orbit, float(new_phase % (2.0 * np.pi)))
        self.sigs[pos] = new_sig
        self.meter.count()
        self.maybe_record_best()

    def clone_snapshot(self) -> tuple[list[tuple[int, float]], list[np.ndarray], np.ndarray, np.ndarray]:
        return (
            list(self.fleet),
            [s.copy() for s in self.sigs],
            self.counts.copy(),
            self.raw.copy(),
        )

    def restore_snapshot(self, snap: tuple[list[tuple[int, float]], list[np.ndarray], np.ndarray, np.ndarray]) -> None:
        fleet, sigs, counts, raw = snap
        self.fleet = list(fleet)
        self.sigs = [s.copy() for s in sigs]
        self.counts = counts.copy()
        self.raw = raw.copy()


def _greedy_construct(state: _FleetState, deadline: float, fp_penalty: float = 3.0) -> None:
    """Greedily add `(orbit, phase)` spacecraft until `MSE <= 0.05` or deadline."""
    model = state.model
    # Start with higher false-positive penalty to protect the MSE <= 0.05 budget,
    # then relax if no strictly positive candidate remains before feasibility.
    penalties = (fp_penalty, 2.0, 1.2, 1.0)
    p_idx = 0

    while time.perf_counter() < deadline and state.mse() > model.mse_thresh:
        cov = state.raw >= 0.5
        lam = penalties[p_idx]
        weights = np.where(cov, 0.0, np.where(state.ones, 1.0, -lam))
        score, orbit_idx, phase = state.index.best_candidate(weights, state.counts, state.meter)
        if orbit_idx < 0 or score <= 0.0:
            if p_idx + 1 < len(penalties):
                p_idx += 1
                continue
            break
        state.add(orbit_idx, phase)


def _prune_feasible(state: _FleetState, deadline: float) -> bool:
    """Iteratively remove the spacecraft whose removal gives the lowest feasible MSE."""
    removed_any = False
    model = state.model
    while time.perf_counter() < deadline and len(state.fleet) > 0:
        cur_mse = state.mse()
        if cur_mse > model.mse_thresh:
            break
        # Any spacecraft whose unique coverage of target=1 exceeds the total error
        # allowance cannot possibly leave MSE <= 0.05 when removed.
        max_errors_allowed = model.mse_thresh * model.n_samples
        cur_errors = cur_mse * model.n_samples
        slack_samples = max_errors_allowed - cur_errors

        best_pos = -1
        best_mse = model.mse_thresh + 1e-12
        for pos in range(len(state.fleet)):
            raw_without = state.raw - state.sigs[pos]
            # Fast admissibility check: count samples that drop from >=0.5 to <0.5 while target==1.
            lost_ones = float(np.sum(state.ones & (state.raw >= 0.5) & (raw_without < 0.5)))
            if lost_ones > slack_samples + 1e-6:
                state.meter.prune()
                continue
            mse_without = model.mse_from_raw(raw_without)
            state.meter.count()
            if mse_without < best_mse:
                best_mse = mse_without
                best_pos = pos

        if best_pos < 0:
            break
        state.remove(best_pos)
        removed_any = True
    return removed_any


def _optimize_phases(state: _FleetState, deadline: float, max_rounds: int = 4) -> None:
    """Vectorized coordinate phase refinement on the active fleet to minimize MSE."""
    model = state.model
    deltas = np.array([0.0, -0.02, 0.02, -0.005, 0.005, -0.001, 0.001])

    for _ in range(max_rounds):
        if time.perf_counter() >= deadline:
            break
        improved = False
        for pos in range(len(state.fleet)):
            if time.perf_counter() >= deadline:
                break
            orbit_idx, cur_ph = state.fleet[pos]
            raw_without = state.raw - state.sigs[pos]
            cov = raw_without >= 0.5
            weights = np.where(cov, 0.0, np.where(state.ones, 1.0, -1.0))
            _, sweep_ph = state.index.best_phase_for_orbit(orbit_idx, weights)

            cands = (sweep_ph + deltas) % (2.0 * np.pi)
            if abs(sweep_ph - cur_ph) > 1e-4:
                cands = np.concatenate([cands, (cur_ph + deltas) % (2.0 * np.pi)])

            # Evaluate all candidate phases for `orbit_idx` in a single vectorized NumPy batch.
            sigs = model.spacecraft_signals_batch(orbit_idx, cands)
            clipped = np.clip(raw_without[None, :] + sigs, 0.0, 1.0)
            mses = np.mean((clipped - model.target[None, :]) ** 2, axis=1)
            state.meter.count(len(cands))

            best_idx = int(np.argmin(mses))
            if float(mses[best_idx]) < state.mse() - 1e-12:
                state.replace(pos, orbit_idx, float(cands[best_idx]), sigs[best_idx])
                improved = True
        if not improved:
            break


def _replace_orbits(state: _FleetState, deadline: float) -> bool:
    """Try 1-for-1 orbit replacements: swap each spacecraft for a better `(orbit, phase)`."""
    improved_any = False
    model = state.model
    for pos in range(len(state.fleet)):
        if time.perf_counter() >= deadline:
            break
        old_orbit, old_ph = state.fleet[pos]
        raw_without = state.raw - state.sigs[pos]
        cur_mse = state.mse()

        cov = raw_without >= 0.5
        weights = np.where(cov, 0.0, np.where(state.ones, 1.0, -1.0))
        # Temporarily free the slot of old_orbit when searching globally.
        state.counts[old_orbit] -= 1
        _, cand_orbit, cand_ph = state.index.best_candidate(
            weights, state.counts, state.meter, ordered=True
        )
        state.counts[old_orbit] += 1

        if cand_orbit < 0 or (cand_orbit == old_orbit and abs(cand_ph - old_ph) < 1e-9):
            continue
        cand_sig = model.spacecraft_signal(cand_orbit, cand_ph)
        cand_mse = model.mse_from_raw(raw_without + cand_sig)
        state.meter.count()
        if cand_mse < cur_mse - 1e-12:
            state.replace(pos, cand_orbit, cand_ph, cand_sig)
            improved_any = True
    return improved_any


def greedy_cover(udp, budget_seconds, meter, rng):
    """Constructive heuristic: greedily add `(orbit, phase)` pairs via circular sweep-line."""
    del rng
    model = SignalModel(udp)
    deadline = time.perf_counter() + budget_seconds
    index = SweepIndex(model, n_bins=360)
    state = _FleetState(model, index, meter)
    _greedy_construct(state, deadline, fp_penalty=3.0)
    return [model.encode(state.best_fleet or state.fleet)]


def greedy_prune(udp, budget_seconds, meter, rng):
    """Constructive heuristic followed by feasibility-preserving redundancy pruning."""
    del rng
    model = SignalModel(udp)
    deadline = time.perf_counter() + budget_seconds
    index = SweepIndex(model, n_bins=360)
    state = _FleetState(model, index, meter)
    _greedy_construct(state, deadline, fp_penalty=3.0)
    _prune_feasible(state, deadline)
    return [model.encode(state.best_fleet or state.fleet)]


def greedy_prune_local_search(udp, budget_seconds, meter, rng):
    """Alternating constructive cover, phase refinement, and redundancy pruning."""
    del rng
    model = SignalModel(udp)
    deadline = time.perf_counter() + budget_seconds
    index = SweepIndex(model, n_bins=360)
    state = _FleetState(model, index, meter)
    _greedy_construct(state, deadline, fp_penalty=3.0)
    while time.perf_counter() < deadline:
        _optimize_phases(state, deadline, max_rounds=4)
        if not _prune_feasible(state, deadline):
            break
    return [model.encode(state.best_fleet or state.fleet)]


def _drop_lowest_impact(state: _FleetState) -> None:
    """Remove the single spacecraft whose removal leaves the smallest MSE."""
    best_pos = 0
    best_mse = float("inf")
    for pos in range(len(state.fleet)):
        mse_wo = state.model.mse_from_raw(state.raw - state.sigs[pos])
        state.meter.count()
        if mse_wo < best_mse:
            best_mse = mse_wo
            best_pos = pos
    state.remove(best_pos)


def drop_and_repair(udp, budget_seconds, meter, rng):
    """Custom algorithm: Greedy + Prune + Orbit Replacement + Tabu Ruin-and-Recreate (SA-LNS).

    Phase 1 builds a compact feasible fleet (`38 -> 36`). Phase 2 applies global
    1-for-1 orbit replacements and pruning (`36 -> 35`). Phase 3 drops one
    spacecraft (`N -> N - 1`, temporarily allowing `MSE > 0.05`) and runs
    Simulated-Annealing Tabu Ruin-and-Recreate: removing `k in {1, 2, 3}`
    spacecraft (biased toward overlapping signals), banning those dropped orbits on
    the first re-addition step to escape local optima, and repairing phases.
    """
    model = SignalModel(udp)
    start_t = time.perf_counter()
    deadline = start_t + budget_seconds
    index = SweepIndex(model, n_bins=360)
    state = _FleetState(model, index, meter)

    # Phase 1: constructive cover + alternating phase optimization and pruning.
    _greedy_construct(state, deadline, fp_penalty=3.0)
    while time.perf_counter() < deadline:
        _optimize_phases(state, deadline, max_rounds=4)
        if not _prune_feasible(state, deadline):
            break

    # Phase 2: 1-for-1 orbit replacement + phase polish + pruning.
    if time.perf_counter() < deadline:
        _replace_orbits(state, deadline)
        _optimize_phases(state, deadline, max_rounds=4)
        _prune_feasible(state, deadline)

    # Phase 3: step down to N - 1 and run Tabu Ruin-and-Recreate with Simulated Annealing.
    if time.perf_counter() < deadline and state.mse() <= model.mse_thresh and len(state.fleet) > 1:
        _drop_lowest_impact(state)
        _optimize_phases(state, deadline, max_rounds=3)
        cur_err = state.mse() * model.n_samples
        best_err = cur_err

        while time.perf_counter() < deadline and len(state.fleet) > 1:
            snap = state.clone_snapshot()
            k = min(len(state.fleet) - 1, rng.choice((1, 2, 2, 3, 3)))
            if k <= 0:
                break

            # Ruin: 60% localized (clustered by signal overlap), 40% uniform random.
            if k > 1 and rng.random() < 0.6:
                seed_pos = rng.randrange(len(state.fleet))
                seed_sig = state.sigs[seed_pos]
                overlaps = [
                    (float(np.dot(seed_sig, state.sigs[j])), j)
                    for j in range(len(state.fleet))
                    if j != seed_pos
                ]
                overlaps.sort(key=lambda item: item[0], reverse=True)
                pool = [j for _, j in overlaps[: min(len(overlaps), k * 2)]]
                drop_indices = [seed_pos] + rng.sample(pool, min(k - 1, len(pool)))
            else:
                drop_indices = rng.sample(range(len(state.fleet)), k)

            dropped_orbits = set()
            for pos in sorted(drop_indices, reverse=True):
                dropped_orbits.add(state.fleet[pos][0])
                state.remove(pos)

            # Recreate `k` spacecraft, banning dropped orbits on step 0 to force diversity.
            for step in range(k):
                if time.perf_counter() >= deadline:
                    break
                cov = state.raw >= 0.5
                lam = 1.0 if step == k - 1 else rng.choice((1.0, 1.2, 1.5, 2.0))
                weights = np.where(cov, 0.0, np.where(state.ones, 1.0, -lam))
                ban = dropped_orbits if step == 0 else None
                _, cand_orb, cand_ph = index.best_candidate(
                    weights, state.counts, meter, banned=ban, ordered=True
                )
                if cand_orb < 0:
                    break
                state.add(cand_orb, cand_ph)

            _optimize_phases(state, deadline, max_rounds=2)
            err_now = state.mse() * model.n_samples

            if state.mse() <= model.mse_thresh:
                # Reached feasibility at `N - 1`! Prune extras and drop one more if time allows.
                _prune_feasible(state, deadline)
                if time.perf_counter() >= deadline or len(state.fleet) <= 1:
                    break
                _drop_lowest_impact(state)
                _optimize_phases(state, deadline, max_rounds=3)
                cur_err = state.mse() * model.n_samples
                best_err = cur_err
                continue

            # Simulated annealing acceptance over total sample errors at fixed N - 1.
            elapsed_frac = min(1.0, (time.perf_counter() - start_t) / max(budget_seconds, 1e-6))
            temp = max(0.35, 3.0 * (1.0 - elapsed_frac))
            if err_now < best_err - 1e-6:
                best_err = err_now
                cur_err = err_now
            elif err_now <= cur_err or rng.random() < math.exp(-(err_now - cur_err) / temp):
                cur_err = err_now
            else:
                state.restore_snapshot(snap)

    return [model.encode(state.best_fleet or state.fleet)]


ALGORITHMS: dict[str, Callable] = {
    "random_search": random_search,
    "greedy_cover": greedy_cover,
    "greedy_prune": greedy_prune,
    "greedy_prune_local_search": greedy_prune_local_search,
    "drop_and_repair": drop_and_repair,
}
