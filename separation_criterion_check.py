# Test of a general sufficient criterion: run the REAL pair under the explicit frozen-optimal Gaussian control.
# If the real read-out ends strictly inside the error set, then V_R < V_F (Theorem 2 + continuity).
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from graph_family_check import cycle_lengths

def test(f, gam, c, delta, weight="RR"):
    n = len(f); a = 1 - gam
    P = np.zeros((n, n)); P[np.arange(n), f] = 1
    M = np.eye(n) - gam * P
    D = np.block([[M, 0 * M], [0 * M, c * M]])
    B = np.vstack([np.eye(n), c * np.eye(n)])
    H = np.hstack([c * np.eye(n), -np.eye(n)]) / (c - 1) if weight == "RR" else np.hstack([np.eye(n), 0 * np.eye(n)])
    S = solve_continuous_lyapunov(-D, -B @ B.T)
    var = np.diag(H @ S @ H.T)
    i = int(np.argmin(delta ** 2 / (2 * var)))                    # worst state of the frozen problem
    VF = delta[i] ** 2 / (2 * var[i])
    T = 40 / a
    adj = solve_ivp(lambda s, y: D.T @ y, [0, -T], H.T[:, i], rtol=1e-10, atol=1e-13, dense_output=True)
    v = lambda s: -delta[i] / var[i] * (B.T @ adj.sol(s))       # v*(s) = -Delta_i k_i(s) / ||k_i||^2
    def rhs(s, x):
        x = x.reshape(2, n); vs = v(s)
        return np.concatenate([b * (delta - gam * delta[f] + vs - x[j] + gam * np.maximum(x[j][f], 0)) for j, b in enumerate((1.0, c))])
    def rhs_frozen(s, x):
        x = x.reshape(2, n); vs = v(s)
        return np.concatenate([b * (delta - gam * delta[f] + vs - x[j] + gam * x[j][f]) for j, b in enumerate((1.0, c))])
    x0 = np.concatenate([delta, delta])
    xr = solve_ivp(rhs, [-T, 0], x0, rtol=1e-9, atol=1e-11, method="LSODA").y[:, -1].reshape(2, n)
    xf = solve_ivp(rhs_frozen, [-T, 0], x0, rtol=1e-9, atol=1e-11, method="LSODA").y[:, -1].reshape(2, n)
    hr = (H @ np.concatenate(xr))[i]; hf = (H @ np.concatenate(xf))[i]
    return hr, hf, VF, i

rng = np.random.default_rng(7)
print("sanity: one-state, 3-cycle (RR, equal gaps)")
for f in ([0], [1, 2, 0]):
    for gam in (0.2, 0.5, 0.8, 0.95):
        hr, hf, VF, i = test(f, gam, 2.0, np.ones(len(f)))
        print(f"  f={f} gamma={gam}: frozen read-out {hf:+.2e} (should be 0), real read-out {hr:+.4f}")
print("random stopping graphs, equal gaps / random gaps; fraction where the criterion fires (real read-out < -1e-6)")
graphs = [[int(x) for x in rng.integers(0, n, n)] for n in rng.integers(3, 9, 40)]
gaps = [rng.uniform(0.6, 1.6, len(f)) for f in graphs]
for gam in (0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99):
    for label in ("equal", "random"):
        fire, worst_single, selfloop_fire = 0, np.inf, 0
        for f, d in zip(graphs, gaps):
            dd = np.ones(len(f)) if label == "equal" else d
            hr, hf, VF, i = test(f, gam, 2.0, dd)
            fire += hr < -1e-6
            hs, _, _, _ = test(f, gam, 2.0, dd, weight="single")
            worst_single = min(worst_single, hs)
        print(f"  gamma={gam} gaps={label}: criterion fires on {fire}/40; single learner: smallest real read-out {worst_single:+.2e} (never < 0 expected)")
