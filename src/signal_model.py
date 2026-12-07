"""Fast, exact signal-reconstruction helper matching ESA's `tie-breaker` UDP.

Each spacecraft `(orbit_idx, phase)` produces a non-negative contribution vector
of length `T = len(udp.t)` (`2710` samples). The total raw signal is the sum of
active spacecraft contributions, clipped to `[0, 1]`. Maintaining that running
raw sum lets constructive, pruning, and local-search algorithms evaluate single
additions, removals, or phase changes in O(T) microseconds instead of rebuilding
the full `(2710, 6845)` matrix in `udp.fitness(x)`.
"""

from __future__ import annotations

import numpy as np


class SignalModel:
    """Exact precomputed evaluator and chromosome encoder/decoder for `tie-breaker`."""

    def __init__(self, udp) -> None:
        self.udp = udp
        self.t = np.asarray(udp.t, dtype=np.float64)
        self.target = np.asarray(udp.target_signal, dtype=np.float64)
        self.n_samples = len(self.t)
        self.num_dro = int(udp.num_dro)
        self.num_lyap = int(udp.num_lyap)
        self.num_axial = int(udp.num_axial)
        self.num_orbits = int(udp.num_orbits)
        self.max_per_orbit = int(udp.max_per_orbit)
        self.mse_thresh = float(udp.mse_thresh)
        self.sqrt_thresh = float(np.sqrt(self.mse_thresh))
        self.max_selected = self.max_per_orbit * self.num_orbits

        # Precompute nondimensional time grid and box half-width once.
        self.t_nd = (self.t * 24.0 * 3600.0) / float(udp.TU)
        self.half_width_nd = 0.5 * (float(udp.width) * 24.0 * 3600.0) / float(udp.TU)

        # Store per-orbit frequencies (f1, and f2 for 2-occultation families) and periods.
        self.f1 = np.empty(self.num_orbits, dtype=np.float64)
        self.f2 = np.zeros(self.num_orbits, dtype=np.float64)
        self.has_second = np.zeros(self.num_orbits, dtype=bool)

        self.f1[: self.num_dro] = udp.frequencies_dro
        i_lyap = self.num_dro
        self.f1[i_lyap : i_lyap + self.num_lyap] = udp.frequencies_lyap[: self.num_lyap]
        self.f2[i_lyap : i_lyap + self.num_lyap] = udp.frequencies_lyap[self.num_lyap :]
        self.has_second[i_lyap : i_lyap + self.num_lyap] = True

        i_axial = i_lyap + self.num_lyap
        self.f1[i_axial:] = udp.frequencies_axial[: self.num_axial]
        self.f2[i_axial:] = udp.frequencies_axial[self.num_axial :]
        self.has_second[i_axial:] = True

        self.p1 = 1.0 / self.f1
        self.p2 = np.where(self.has_second, 1.0 / np.maximum(self.f2, 1e-30), 0.0)

    @staticmethod
    def _heaviside(x: np.ndarray, k: float = 1e6) -> np.ndarray:
        return np.minimum(1.0, np.maximum(0.0, k * x))

    def _box_window(self, center: float, period: float) -> np.ndarray:
        phase_t = (self.t_nd - center + 0.5 * period) % period - 0.5 * period
        left = self._heaviside(phase_t + self.half_width_nd)
        right = self._heaviside(phase_t - self.half_width_nd)
        return left - right

    def spacecraft_signal(self, orbit_idx: int, phase: float) -> np.ndarray:
        """Exact contribution of one spacecraft on `orbit_idx` at `phase` in [0, 2*pi)."""
        c1 = (2.0 * np.pi - phase) / (2.0 * np.pi) * self.p1[orbit_idx]
        sig = self._box_window(c1, self.p1[orbit_idx])
        if self.has_second[orbit_idx]:
            c2 = (phase + np.pi) * self.p2[orbit_idx]
            sig = sig + self._box_window(c2, self.p2[orbit_idx])
        return sig

    def spacecraft_signals_batch(self, orbit_idx: int, phases: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of shape (len(phases), n_samples) for one orbit."""
        phases = np.asarray(phases, dtype=np.float64)[:, None]
        p1 = self.p1[orbit_idx]
        c1 = (2.0 * np.pi - phases) / (2.0 * np.pi) * p1
        phase_t1 = (self.t_nd[None, :] - c1 + 0.5 * p1) % p1 - 0.5 * p1
        sig = self._heaviside(phase_t1 + self.half_width_nd) - self._heaviside(phase_t1 - self.half_width_nd)
        if self.has_second[orbit_idx]:
            p2 = self.p2[orbit_idx]
            c2 = (phases + np.pi) * p2
            phase_t2 = (self.t_nd[None, :] - c2 + 0.5 * p2) % p2 - 0.5 * p2
            sig = sig + (
                self._heaviside(phase_t2 + self.half_width_nd)
                - self._heaviside(phase_t2 - self.half_width_nd)
            )
        return sig

    def mse_from_raw(self, raw_sum: np.ndarray) -> float:
        """Compute exact MSE from the unclipped sum of active spacecraft signals."""
        clipped = np.clip(raw_sum, 0.0, 1.0)
        diff = clipped - self.target
        return float(np.mean(diff * diff))

    def objective_from_raw(self, raw_sum: np.ndarray, num_selected: int) -> tuple[float, float]:
        """Return `(objective, mse)` matching `udp.fitness(x, postprocess=True)`."""
        mse = self.mse_from_raw(raw_sum)
        if mse > self.mse_thresh:
            obj = float(self.max_selected + 1e3 * (np.sqrt(mse) - self.sqrt_thresh))
        else:
            obj = float(num_selected)
        return obj, mse

    def encode(self, fleet: list[tuple[int, float]]) -> list[float]:
        """Encode a list of `(orbit_idx, phase)` pairs into a 4674-element chromosome."""
        sel = [0] * self.num_orbits
        phs = [0.0] * (self.num_orbits * self.max_per_orbit)
        for orbit_idx, phase in fleet:
            slot = sel[orbit_idx]
            if slot >= self.max_per_orbit:
                raise ValueError(f"Orbit {orbit_idx} exceeds max_per_orbit={self.max_per_orbit}")
            phs[orbit_idx * self.max_per_orbit + slot] = float(phase % (2.0 * np.pi))
            sel[orbit_idx] += 1
        return sel + phs

    def decode(self, x) -> list[tuple[int, float]]:
        """Decode a chromosome into a list of `(orbit_idx, phase)` spacecraft."""
        selections = np.maximum(np.round(x[: self.num_orbits]).astype(int), 0)
        phases = x[self.num_orbits :]
        fleet: list[tuple[int, float]] = []
        for orbit_idx, count in enumerate(selections):
            for j in range(min(int(count), self.max_per_orbit)):
                fleet.append((orbit_idx, float(phases[orbit_idx * self.max_per_orbit + j])))
        return fleet

    def raw_sum_from_fleet(self, fleet: list[tuple[int, float]]) -> np.ndarray:
        """Compute the exact unclipped sum vector for a fleet."""
        raw = np.zeros(self.n_samples, dtype=np.float64)
        for orbit_idx, phase in fleet:
            raw += self.spacecraft_signal(orbit_idx, phase)
        return raw

    def target_pulses(self) -> list[tuple[int, int]]:
        """Return contiguous `[start, end)` sample intervals where `target_signal == 1`."""
        pulses: list[tuple[int, int]] = []
        in_pulse = False
        start = 0
        for idx, val in enumerate(self.target):
            if val > 0.5 and not in_pulse:
                start = idx
                in_pulse = True
            elif val <= 0.5 and in_pulse:
                pulses.append((start, idx))
                in_pulse = False
        if in_pulse:
            pulses.append((start, len(self.target)))
        return pulses
