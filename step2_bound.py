import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
sys.path.insert(0, "src")
from esa_problem import load_udp
from signal_model import SignalModel

BINS = 360   # use 180 if the LP is too slow
udp = load_udp("tie-breaker")
m = SignalModel(udp)
ones = m.target > 0.5
n1 = int(ones.sum())
budget = m.mse_thresh * m.n_samples
print("target ones:", n1, "| error budget (samples):", round(budget, 1))

phases = np.arange(BINS) * (2 * np.pi / BINS)
blocks, orbit_of = [], []
t0 = time.time()
for i in range(m.num_orbits):
    cov = m.spacecraft_signals_batch(i, phases) >= 0.5
    keep = cov[:, ~ones].sum(axis=1) <= budget     # a candidate with more zero-errors than the whole budget is unusable
    if keep.any():
        blocks.append(sp.csr_matrix(cov[keep][:, ones].astype(np.float64)))
        orbit_of += [i] * int(keep.sum())
print("candidates kept:", len(orbit_of), "| build seconds:", round(time.time() - t0, 1))

A = sp.vstack(blocks, format="csr")          # (N, n1): candidate covers one-sample s
N = A.shape[0]
orbit_of = np.array(orbit_of)

# variables: [x (N), y (n1)];  minimise sum(x)
c = np.concatenate([np.ones(N), np.zeros(n1)])
A1 = sp.hstack([-A.T, sp.identity(n1)], format="csr")                  # y_s <= sum_c cov * x_c
b1 = np.zeros(n1)
A2 = sp.csr_matrix(np.concatenate([np.zeros(N), -np.ones(n1)])[None, :])  # sum(y) >= n1 - budget
b2 = np.array([-(n1 - budget)])
O = sp.csr_matrix((np.ones(N), (orbit_of, np.arange(N))), shape=(m.num_orbits, N))
A3 = sp.hstack([O, sp.csr_matrix((m.num_orbits, n1))], format="csr")   # <= 5 per orbit
b3 = np.full(m.num_orbits, 5.0)

res = linprog(c, A_ub=sp.vstack([A1, A2, A3], format="csr"), b_ub=np.concatenate([b1, b2, b3]),
              bounds=[(0, 1)] * (N + n1), method="highs")
print("status:", res.message)
print("LP lower bound:", res.fun, "-> at least", int(np.ceil(res.fun - 1e-6)), "spacecraft (on this relaxation)")