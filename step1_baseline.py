import sys, json
import numpy as np
sys.path.insert(0, "src")
from esa_problem import load_udp

def find_vec(o, n):
    if isinstance(o, list):
        if len(o) == n and all(isinstance(v, (int, float)) for v in o):
            return o
        for v in o:
            r = find_vec(v, n)
            if r is not None:
                return r
    elif isinstance(o, dict):
        for v in o.values():
            r = find_vec(v, n)
            if r is not None:
                return r
    return None

udp = load_udp("tie-breaker")
n = 779 * 6
data = json.load(open("results/submission_tie-breaker.json"))
x = find_vec(data, n)
print("vector found:", x is not None, "| expected length", n)
if x is not None:
    f, num, mse = udp.fitness(x, postprocess=True)
    print("official fitness:", f[0], "| spacecraft:", num, "| mse:", mse, "| feasible:", mse <= udp.mse_thresh)
    np.save("best_baseline.npy", np.array(x))