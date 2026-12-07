import sys, time, random, os
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
sys.path.insert(0, "src")
from esa_problem import load_udp, CHALLENGE
from signal_model import SignalModel
from vsi.esa import write_submission

BUDGET_S   = float(sys.argv[1]) if len(sys.argv) > 1 else 600   # total seconds
SEED       = int(sys.argv[2]) if len(sys.argv) > 2 else 0
BINS       = 360
POOL       = 6000
MILP_TIME  = 60

rng = random.Random(SEED)
udp = load_udp("tie-breaker")
m = SignalModel(udp)
ones = m.target > 0.5
zeros = ~ones
T = m.n_samples
max_err = int(np.floor(m.mse_thresh * T))          # 135
phases = np.arange(BINS) * (2 * np.pi / BINS)

# ---- candidate matrix (all orbits x all phase bins), cached ----
if os.path.exists("cand_cache.npz"):
    cand = sp.load_npz("cand_cache.npz").tocsr()
else:
    t0 = time.time()
    blocks = [sp.csr_matrix(m.spacecraft_signals_batch(i, phases) >= 0.5) for i in range(m.num_orbits)]
    cand = sp.vstack(blocks, format="csr")
    sp.save_npz("cand_cache.npz", cand)
    print("built candidates in", round(time.time() - t0), "s")
cand = cand.astype(np.int8).tocsr()
orbit_of = np.repeat(np.arange(m.num_orbits), BINS)
phase_of = np.tile(phases, m.num_orbits)
print("candidates:", cand.shape)

# ---- starting fleet from the verified submission ----
x0 = np.load("best_lns.npy") if os.path.exists("best_lns.npy") else np.load("best_baseline.npy")
fleet = list(m.decode(x0))
sigs = [m.spacecraft_signal(o, p) for o, p in fleet]

def state_mse(sg):
    return m.mse_from_raw(np.sum(sg, axis=0)) if sg else 1.0

cur_mse = state_mse(sigs)
print("start:", len(fleet), "spacecraft, mse", cur_mse)

def pick_removal(R):
    n = len(fleet)
    if rng.random() < 0.5:
        return rng.sample(range(n), R)
    seed = rng.randrange(n)
    ov = sorted(((float(np.dot(sigs[seed], sigs[j])), j) for j in range(n) if j != seed), reverse=True)
    pool = [j for _, j in ov[:2 * R]]
    return [seed] + rng.sample(pool, R - 1)

def solve_round(R):
    global fleet, sigs, cur_mse
    rem = set(pick_removal(R))
    keep = [i for i in range(len(fleet)) if i not in rem]
    raw = np.sum([sigs[i] for i in keep], axis=0)
    fixed_cov = raw >= 0.5
    U = np.where(ones & ~fixed_cov)[0]                 # target=1 samples still uncovered
    E0 = int(np.sum(zeros & fixed_cov))                # errors already made by kept fleet
    Zf = np.where(zeros & ~fixed_cov)[0]               # zeros that a new spacecraft could newly break
    room = max_err - E0
    if room < 0:
        return False
    gain = np.asarray(cand[:, U].sum(axis=1)).ravel()
    zerr = np.asarray(cand[:, Zf].sum(axis=1)).ravel()
    counts = np.zeros(m.num_orbits, int)
    for i in keep:
        counts[fleet[i][0]] += 1
    ok = (gain > 0) & (zerr <= room) & (counts[orbit_of] < m.max_per_orbit)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return False
    score = gain[idx] - 0.7 * zerr[idx]
    idx_s = idx[np.argsort(-score)]
    taken = {}
    keep_k = []
    for k, c_ in enumerate(idx_s):
        o, b = int(orbit_of[c_]), int(c_ % BINS)
        lst = taken.setdefault(o, [])
        if len(lst) < 3 and all(min(abs(b - q), BINS - abs(b - q)) >= 4 for q in lst):
            lst.append(b)
            keep_k.append(k)
    idx = idx_s[keep_k][:POOL]
    P = len(idx)
    sub = cand[idx]
    A_U = sub[:, U].T.tocsr()                          # (|U|, P)
    sub_Z = sub[:, Zf].tocoo()
    used_z = np.unique(sub_Z.col)
    zmap = {int(z): k for k, z in enumerate(used_z)}
    nu, ne = len(U), len(used_z)
    nv = P + nu + ne
    rows = []
    # coverage: sum_c cov*x_c + u_s >= 1
    rows.append((sp.hstack([A_U, sp.identity(nu), sp.csr_matrix((nu, ne))], format="csr"), np.ones(nu), np.full(nu, np.inf)))
    # zero errors: e_z - x_c >= 0 for each (c,z)
    r = np.array([zmap[int(c)] for c in sub_Z.col]); c_ = sub_Z.row
    npair = len(r)
    if npair:
        Mx = sp.csr_matrix((-np.ones(npair), (np.arange(npair), c_)), shape=(npair, P))
        Me = sp.csr_matrix((np.ones(npair), (np.arange(npair), r)), shape=(npair, ne))
        rows.append((sp.hstack([Mx, sp.csr_matrix((npair, nu)), Me], format="csr"), np.zeros(npair), np.full(npair, np.inf)))
    # total error budget
    tot = sp.csr_matrix(np.concatenate([np.zeros(P), np.ones(nu + ne)])[None, :])
    rows.append((tot, np.array([-np.inf]), np.array([float(room)])))
    # per-orbit cap
    orbs = orbit_of[idx]
    uo, inv = np.unique(orbs, return_inverse=True)
    O = sp.csr_matrix((np.ones(P), (inv, np.arange(P))), shape=(len(uo), P))
    cap = (m.max_per_orbit - counts[uo]).astype(float)
    rows.append((sp.hstack([O, sp.csr_matrix((len(uo), nu + ne))], format="csr"), np.full(len(uo), -np.inf), cap))
    A = sp.vstack([a for a, _, _ in rows], format="csr")
    lb = np.concatenate([l for _, l, _ in rows]); ub = np.concatenate([u for _, _, u in rows])
    c = np.concatenate([np.full(P, 1000.0), np.ones(nu + ne)])
    integrality = np.concatenate([np.ones(P), np.zeros(nu + ne)])
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integrality,
               bounds=Bounds(0, 1), options={"time_limit": MILP_TIME})
    if res.x is None:
        return False
    chosen = idx[np.where(res.x[:P] > 0.5)[0]]
    new_fleet = [fleet[i] for i in keep] + [(int(orbit_of[k]), float(phase_of[k])) for k in chosen]
    new_sigs = [sigs[i] for i in keep] + [m.spacecraft_signal(int(orbit_of[k]), float(phase_of[k])) for k in chosen]
    new_mse = state_mse(new_sigs)
    if new_mse > m.mse_thresh:
        return False                                   # binary model and exact model disagree: reject
    if len(new_fleet) < len(fleet) or (len(new_fleet) == len(fleet) and new_mse < cur_mse - 1e-9):
        fleet, sigs, cur_mse = new_fleet, new_sigs, new_mse
        return True
    return False

def save():
    x = np.array(m.encode(fleet))
    f, num, mse = udp.fitness(x, postprocess=True)
    if mse <= udp.mse_thresh:
        np.save(f"best_lns_seed{SEED}.npy", x)
        write_submission(CHALLENGE, "tie-breaker", list(map(float, x)), f"results/submission_lns_seed{SEED}.json")
        print(f"   saved seed {SEED}: official fitness {f[0]} (mse {mse:.5f})")

t_start = time.time(); it = 0
while time.time() - t_start < BUDGET_S:
    it += 1
    R = rng.choice((8, 10, 12))
    t0 = time.time()
    before = len(fleet)
    ok = solve_round(R)
    print(f"iter {it:3d} R={R:2d} {'IMPROVED' if ok else '-'} fleet={len(fleet)} mse={cur_mse:.5f} ({time.time()-t0:.1f}s)")
    if ok and len(fleet) < before:
        save()
save()
print("final fleet size:", len(fleet))