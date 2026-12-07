"""Sweep-line circular interval index for fast phase search over all 779 orbits.

For any orbit `i`, each time sample `k` in `t_nd` is covered by the spacecraft's
repeating box window iff its phase `ph in [0, 2*pi)` falls inside one (DRO) or
up to ~7 (Lyapunov/Axial second occultation) circular intervals.

Precomputing these bin intervals once lets us score all `B` candidate phases of
an orbit against any sample-weight vector `w` in O(T + B) time using `np.bincount`
and `np.cumsum`, instead of O(B * T) signal evaluations.
"""

from __future__ import annotations

import numpy as np

from signal_model import SignalModel


class SweepIndex:
    """Precomputed circular-interval difference-array index for `SignalModel`."""

    def __init__(self, model: SignalModel, n_bins: int = 360) -> None:
        self.model = model
        self.n_bins = int(n_bins)
        self.dbin = 2.0 * np.pi / self.n_bins
        self.events: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.max_target_hits = np.zeros(model.num_orbits, dtype=np.float64)

        ones_weight = np.where(model.target > 0.5, 1.0, 0.0)
        hw = model.half_width_nd

        for i in range(model.num_orbits):
            p1 = model.p1[i]
            ph_c1 = (2.0 * np.pi * (1.0 - (model.t_nd % p1) / p1)) % (2.0 * np.pi)
            dph1 = min(np.pi, 2.0 * np.pi * hw / p1)
            ev: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            # Map [ph_c1 - dph1, ph_c1 + dph1] across wrap boundaries (-2*pi, 0, +2*pi).
            for shift in (-2.0 * np.pi, 0.0, 2.0 * np.pi):
                a = np.ceil((ph_c1 + shift - dph1 - 1e-12) / self.dbin).astype(np.int32)
                b = np.floor((ph_c1 + shift + dph1 + 1e-12) / self.dbin).astype(np.int32) + 1
                a_clip = np.maximum(a, 0)
                b_clip = np.minimum(b, self.n_bins)
                mask = a_clip < b_clip
                if mask.any():
                    ev.append((a_clip[mask], b_clip[mask], np.where(mask)[0]))

            if model.has_second[i]:
                p2 = model.p2[i]
                d2 = hw / p2
                u2 = (model.t_nd / p2 - np.pi) % 1.0
                for m_int in range(-1, 7):
                    a = np.ceil((u2 + m_int - d2 - 1e-12) / self.dbin).astype(np.int32)
                    b = np.floor((u2 + m_int + d2 + 1e-12) / self.dbin).astype(np.int32) + 1
                    a_clip = np.maximum(a, 0)
                    b_clip = np.minimum(b, self.n_bins)
                    mask = a_clip < b_clip
                    if mask.any():
                        ev.append((a_clip[mask], b_clip[mask], np.where(mask)[0]))

            # Concatenate all segments of orbit `i` into one contiguous tuple so `score_orbit`
            # executes only two `np.bincount` calls instead of 3-11 Python loop iterations.
            if ev:
                lo_cat = np.concatenate([a for a, _, _ in ev])
                hi_cat = np.concatenate([b for _, b, _ in ev])
                ix_cat = np.concatenate([c for _, _, c in ev])
            else:
                lo_cat = np.empty(0, dtype=np.int32)
                hi_cat = np.empty(0, dtype=np.int32)
                ix_cat = np.empty(0, dtype=np.int32)
            self.events.append((lo_cat, hi_cat, ix_cat))

            # Upper bound on how many target=1 samples any phase of orbit `i` can cover.
            gains_ones = self.score_orbit(i, ones_weight)
            self.max_target_hits[i] = float(np.max(gains_ones))

        # Descending upper-bound order enables O(1) early-exit pruning of all remaining orbits.
        self.order = [int(i) for i in np.argsort(-self.max_target_hits, kind="stable")]

    def score_orbit(self, orbit_idx: int, weights: np.ndarray) -> np.ndarray:
        """Return candidate score for every phase bin `0..n_bins-1` of `orbit_idx`."""
        B = self.n_bins
        lo, hi, idx = self.events[orbit_idx]
        if len(lo) == 0:
            return np.zeros(B, dtype=np.float64)
        w_sub = weights[idx]
        diff = np.bincount(lo, weights=w_sub, minlength=B + 1) - np.bincount(
            hi, weights=w_sub, minlength=B + 1
        )
        return np.cumsum(diff[:B])

    def best_phase_for_orbit(self, orbit_idx: int, weights: np.ndarray) -> tuple[float, float]:
        """Return `(best_score, best_phase)` for a single orbit under `weights`."""
        gains = self.score_orbit(orbit_idx, weights)
        best_bin = int(np.argmax(gains))
        return float(gains[best_bin]), best_bin * self.dbin

    def best_candidate(
        self,
        weights: np.ndarray,
        counts: np.ndarray,
        meter=None,
        banned: set[int] | None = None,
        ordered: bool = False,
    ) -> tuple[float, int, float]:
        """Find best `(score, orbit_idx, phase)` across all orbits below `max_per_orbit`.

        Uses `max_target_hits[i]` as an admissible upper bound to prune orbits that
        cannot beat the current best score. When `ordered=True`, scans orbits in
        descending `max_target_hits` order and exits early once the bound is beaten.
        """
        best_score = -1e18
        best_orbit = -1
        best_phase = 0.0
        max_per = self.model.max_per_orbit
        scan = self.order if ordered else range(self.model.num_orbits)

        for idx_pos, i in enumerate(scan):
            if counts[i] >= max_per or (banned is not None and i in banned):
                if meter is not None:
                    meter.prune(self.n_bins)
                continue
            if self.max_target_hits[i] <= best_score:
                if ordered:
                    if meter is not None:
                        remaining = self.model.num_orbits - idx_pos
                        meter.prune(remaining * self.n_bins)
                    break
                if meter is not None:
                    meter.prune(self.n_bins)
                continue
            gains = self.score_orbit(i, weights)
            if meter is not None:
                meter.count(self.n_bins)
            b = int(np.argmax(gains))
            sc = float(gains[b])
            if sc > best_score:
                best_score = sc
                best_orbit = i
                best_phase = b * self.dbin

        return best_score, best_orbit, best_phase
