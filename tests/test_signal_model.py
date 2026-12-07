"""Tests verifying our fast SignalModel matches the official ESA `udp.fitness`."""

import random

import numpy as np

import esa_problem
from signal_model import SignalModel


def test_target_morse_signal_shape():
    udp = esa_problem.load_udp("tie-breaker")
    model = SignalModel(udp)
    assert model.num_orbits == 779
    assert model.n_samples == 2710
    assert int(model.target.sum()) == 1260
    pulses = model.target_pulses()
    assert len(pulses) > 20
    assert all(model.target[a:b].min() == 1.0 for a, b in pulses)


def test_signal_model_matches_official_fitness():
    udp = esa_problem.load_udp("tie-breaker")
    model = SignalModel(udp)
    rng = random.Random(42)

    # Empty fleet
    empty_x = model.encode([])
    obj_off, n_off, mse_off = udp.fitness(empty_x, postprocess=True)
    raw = model.raw_sum_from_fleet([])
    obj_fast, mse_fast = model.objective_from_raw(raw, 0)
    assert n_off == 0
    assert abs(mse_fast - mse_off) < 1e-12
    assert abs(obj_fast - obj_off[0]) < 1e-9

    # Several random sparse fleets covering DRO, Lyapunov, and Axial orbits
    for n_sc in (1, 15, 60, 150):
        fleet = []
        counts = [0] * model.num_orbits
        while len(fleet) < n_sc:
            orb = rng.randrange(model.num_orbits)
            if counts[orb] < model.max_per_orbit:
                counts[orb] += 1
                fleet.append((orb, rng.uniform(0.0, 2.0 * np.pi)))
        x = model.encode(fleet)
        obj_off, n_off, mse_off = udp.fitness(x, postprocess=True)
        raw = model.raw_sum_from_fleet(fleet)
        obj_fast, mse_fast = model.objective_from_raw(raw, len(fleet))
        assert n_off == len(fleet)
        assert abs(mse_fast - mse_off) < 1e-12
        assert abs(obj_fast - obj_off[0]) < 1e-9
