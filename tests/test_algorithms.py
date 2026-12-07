"""Correctness tests for the Luna Tomato Advertising algorithms."""

import random

import numpy as np

import algorithms
import esa_problem
from vsi.measure import Meter


def _check_bounds(udp, x):
    lb, ub = udp.get_bounds()
    assert len(x) == len(lb) == len(ub)
    for i, (lo, hi, val) in enumerate(zip(lb, ub, x)):
        assert lo <= val <= hi, f"out of bounds at {i}: {val} not in [{lo}, {hi}]"


def test_sweep_index_matches_exact_gain():
    from signal_model import SignalModel
    from sweep_search import SweepIndex

    udp = esa_problem.load_udp("tie-breaker")
    model = SignalModel(udp)
    index = SweepIndex(model, n_bins=120)
    weights = np.where(model.target > 0.5, 1.0, -3.0)

    for orbit_idx in (5, 180, 210, 500):
        gains = index.score_orbit(orbit_idx, weights)
        for b in (0, 37, 89):
            ph = b * index.dbin
            # For Lyap/Axial, self-overlap can count a sample twice in additive sweep score;
            # DRO has 1 window so it matches exact dot product, and Lyap/Axial matches unclipped sum.
            unclipped = model.spacecraft_signal(orbit_idx, ph)
            assert abs(float(np.dot(unclipped, weights)) - float(gains[b])) < 1e-6

    # Ordered early-exit pruning must achieve the exact same optimal score as full scan,
    # and banned orbits must be excluded.
    counts = np.zeros(model.num_orbits, dtype=int)
    s_std, o_std, _ = index.best_candidate(weights, counts, ordered=False)
    s_ord, o_ord, _ = index.best_candidate(weights, counts, ordered=True)
    assert abs(s_std - s_ord) < 1e-9
    _, o_ban, _ = index.best_candidate(weights, counts, banned={o_ord}, ordered=True)
    assert o_ban != o_ord


def test_constructive_pruning_and_drop_repair_feasible():
    udp = esa_problem.load_udp("tie-breaker")
    rng = random.Random(0)

    results = {}
    for name in ("greedy_cover", "greedy_prune", "greedy_prune_local_search", "drop_and_repair"):
        with Meter() as meter:
            vecs = algorithms.ALGORITHMS[name](udp, 8.0, meter, rng)
        assert len(vecs) == 1
        x = vecs[0]
        _check_bounds(udp, x)
        obj, n_sc, mse = udp.fitness(x, postprocess=True)
        assert mse <= udp.mse_thresh, f"{name} infeasible: mse={mse}"
        assert obj[0] == n_sc
        assert meter.evaluated > 0
        results[name] = (int(n_sc), float(mse))

    assert results["greedy_prune"][0] <= results["greedy_cover"][0]
    assert results["greedy_prune_local_search"][0] <= results["greedy_prune"][0]
    assert results["drop_and_repair"][0] <= results["greedy_prune_local_search"][0]
    assert results["drop_and_repair"][0] <= 35
