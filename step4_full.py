import sys, time
import numpy as np, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
sys.path.insert(0, "src")
from esa_problem import load_udp, CHALLENGE
from signal_model import SignalModel
from vsi.esa import write_submission

TIME = float(sys.argv[1]) if len(sys.argv) > 1 else 900
K    = int(sys.argv[2]) if len(sys.argv) > 2 else 6      # local-max phases kept per orbit
LAM  = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7  # penalty for breaking target=0 samples
ERR  = int(sys.argv[4]) if len(sys.argv) > 4 else 135    # error budget in the binary model
BINS = 360

udp = load_udp("tie-breaker"); m = SignalModel(udp)
ones_i = np.where(m.target > 0.5)[0]; zeros_i = np.where(m.target <= 0.5)[0]
phases = np.arange(BINS) * (2 * np.pi / BINS)
cand = sp.load_npz("cand_cache.npz").tocsr().astype(np.int8)

gain = np.asarray(cand[:, ones_i].sum(axis=1)).ravel()
zerr = np.asarray(cand[:, zeros_i].sum(axis=1)).ravel()
score = gain - LAM * zerr
score[zerr > ERR] = -1e9

sel = []
for i in range(m.num_orbits):
    s = score[i * BINS:(i + 1) * BINS]
    lm = np.where((s >= np.roll(s, 1)) & (s >= np.roll(s, -1)) & (s > 0))[0]
    lm = lm[np.argsort(-s[lm])][:K]
    sel += [i * BINS + int(t) for t in lm]
idx = np.array(sel); P = len(idx)
orbit_of = idx // BINS
sub = cand[idx]
print("pool:", P, "candidates")

A_U = sub[:, ones_i].T.tocsr()                       # (n1, P)
Zc = sub[:, zeros_i].tocoo()
used = np.unique(Zc.col); zmap = {int(z): k for k, z in enumerate(used)}
zc = np.array([zmap[int(c)] for c in Zc.col]); npair = len(zc)
n1, ne = len(ones_i), len(used)

cover = sp.hstack([A_U, sp.identity(n1), sp.csr_matrix((n1, ne))], format="csr")
pairs = sp.hstack([sp.csr_matrix((-np.ones(npair), (np.arange(npair), Zc.row)), shape=(npair, P)),
                   sp.csr_matrix((npair, n1)),
                   sp.csr_matrix((np.ones(npair), (np.arange(npair), zc)), shape=(npair, ne))], format="csr")
tot = sp.csr_matrix(np.concatenate([np.zeros(P), np.ones(n1 + ne)])[None, :])
uo, inv = np.unique(orbit_of, return_inverse=True)
cap = sp.hstack([sp.csr_matrix((np.ones(P), (inv, np.arange(P))), shape=(len(uo), P)),
                 sp.csr_matrix((len(uo), n1 + ne))], format="csr")

A = sp.vstack([cover, pairs, tot, cap], format="csr")
lb = np.concatenate([np.ones(n1), np.zeros(npair), [-np.inf], np.full(len(uo), -np.inf)])
ub = np.concatenate([np.full(n1, np.inf), np.full(npair, np.inf), [float(ERR)], np.full(len(uo), 5.0)])
c = np.concatenate([np.ones(P), np.full(n1 + ne, 1e-3)])
integ = np.concatenate([np.ones(P), np.zeros(n1 + ne)])

t0 = time.time()
res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integ, bounds=Bounds(0, 1),
           options={"time_limit": TIME, "disp": True})
print("status:", res.message, "| seconds:", round(time.time() - t0))
if res.x is None:
    sys.exit("no feasible solution found: try a larger K or longer time")

chosen = idx[np.where(res.x[:P] > 0.5)[0]]
fleet = [(int(k // BINS), float(phases[k % BINS])) for k in chosen]
x = np.array(m.encode(fleet))
f, num, mse = udp.fitness(x, postprocess=True)
print("OFFICIAL fitness:", f[0], "| spacecraft:", num, "| mse:", mse, "| feasible:", mse <= udp.mse_thresh)
if mse <= udp.mse_thresh:
    np.save("best_milp.npy", x)
    write_submission(CHALLENGE, "tie-breaker", list(map(float, x)), "results/submission_milp.json")
    print("saved best_milp.npy")