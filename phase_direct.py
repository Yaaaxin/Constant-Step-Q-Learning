# Cross-check of phase.py with another method: no Hamiltonian, no family of paths. The control is a
# vector (one value per time step on [-T, 0]), the two gaps are integrated from (1, 1), and I minimise
#     (1/2) int u^2   with the constraint   h(g(0)) <= 0
# replaced by a quadratic penalty on h(g(0)) > 0, with L-BFGS and the exact gradient of the discrete problem.
# Each step is exact for a constant control when no gap changes sign during the step.
# It only finds local minima of a discretized penalized problem. Positive terminal h and
# approximate treatment of within-step sign changes prevent calling its output an upper bound
# on the continuous constrained minimum (Gaussian noise, a = r = 1).
#
# python phase_direct.py

import json
import os

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))


def forward(u, eps, c, dt):
    n = len(u)
    g = np.empty((n + 1, 2))
    g[0] = 1.0
    b = (1.0, c)
    dec = np.empty((n, 2))
    gain = np.empty((n, 2))
    for k in range(n):
        for j in (0, 1):
            x = g[k, j]
            rho = b[j] * (1 + eps) if x < 0 else b[j]
            e = np.exp(-rho * dt)
            dec[k, j] = e
            gain[k, j] = b[j] * (1 - e) / rho
            g[k + 1, j] = x * e + gain[k, j] * (1 + u[k])
    return g, dec, gain


def penalised(u, P, eps, c, w, dt):
    """(1/2) int u^2 + (P/2) max(h(g(0)), 0)^2 and its exact gradient (backward recursion)"""
    g, dec, gain = forward(u, eps, c, dt)
    hv = np.array([1 + w, -w])
    h = max(hv @ g[-1], 0.0)
    val = 0.5 * dt * u @ u + 0.5 * P * h * h
    lam = hv.copy()
    grad = np.empty(len(u))
    for k in range(len(u) - 1, -1, -1):
        grad[k] = P * h * (lam @ gain[k])
        lam = lam * dec[k]
    return val, dt * u + grad


def solve(eps, c, w, u0, T=12.0, n=2400):
    """the weight of the penalty is increased step by step. With the last one the read-out ends at h = mu / P, about
    1e-5. The returned cost uses the diagnostic factor 1/(1-h)^2, exact for a linear
    system only. For the nonlinear flow it is not a feasible-control certificate."""
    dt = T / n
    hv = np.array([1 + w, -w])
    u = u0.copy()
    for P in (1e1, 1e2, 1e3, 1e4, 1e5):
        res = minimize(penalised, u, args=(P, eps, c, w, dt), jac=True, method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-16, "gtol": 1e-11})
        u = res.x
    g = forward(u, eps, c, dt)[0]
    h = hv @ g[-1]
    return 0.5 * dt * u @ u / (1 - h) ** 2, h, g, u


def frozen_control(c, w, T, n, scale=1.0):
    S = np.array([[0.5, c / (1 + c)], [c / (1 + c), c / 2]])
    hv = np.array([1 + w, -w])
    lam = scale / (hv @ S @ hv)
    tau = -T + (np.arange(n) + 0.5) * T / n
    return -lam * ((1 + w) * np.exp(tau) - w * c * np.exp(c * tau))


def replay(eps, c, w, dt=0.001, T=16.0):
    """the control of the best path found by phase.py, applied from exactly (1, 1) with the integrator of this file.
    Before the first point of the path the control is known in closed form (linear region): u = q_1 e^tau + c q_c e^(c tau)."""
    import phase
    m = phase.OneState(eps, c, w)
    v, sign, k = m.rate()
    cost, s = m.path(sign, k)
    th = s.t[-1]
    q = s.y[2:4, 0]
    n = int(T / dt)
    tau = th - T + (np.arange(n) + 0.5) * dt                     # time of phase.py: 0 = first point of the path, th = hit
    u = np.empty(n)
    early = tau < 0
    u[early] = q[0] * np.exp(tau[early]) + c * q[1] * np.exp(c * tau[early])
    P = s.sol(tau[~early])
    u[~early] = P[2] + c * P[3]
    g = forward(u, eps, c, dt)[0]
    hv = np.array([1 + w, -w])
    return v, 0.5 * dt * u @ u, float(hv @ g[-1]), g[-1], g.min(axis=0)


if __name__ == "__main__":
    import phase
    ref = json.load(open(os.path.join(HERE, "results", "phase_results.json"))).get("diagram", {})
    out = {}
    rng = np.random.default_rng(0)
    for gam, c, u in [(0.0, 2.0, 1.0), (0.8, 2.0, 1.0), (0.8, 2.0, 0.5), (0.5, 1.5, 1.75), (0.8, 1.5, 2.0), (0.95, 2.0, 2.0), (0.5, 3.0, 1.0), (0.8, 2.0, 2.5)]:
        eps, w = gam / (1 - gam), u / (c - 1)
        T, n = 12.0, 2400
        vals = []
        for start in ("frozen", "frozen x 0.7", "frozen + noise", "late pulse"):
            u0 = frozen_control(c, w, T, n, 0.7 if start == "frozen x 0.7" else 1.0)
            if start == "frozen + noise":
                u0 = u0 + 0.3 * np.cumsum(rng.normal(size=n)) * np.sqrt(T / n) * np.linspace(0, 1, n)
            if start == "late pulse":
                tau = -T + (np.arange(n) + 0.5) * T / n
                u0 = -3.0 * np.exp(-((tau + 1.0) / 0.5) ** 2)
            K, h, g, uu = solve(eps, c, w, u0, T, n)
            vals.append((K if abs(h) < 2e-3 else np.inf, start, float(g[:, 0].min()), float(g[:, 1].min()), g[-1].tolist(), float(h)))
        best = min(vals)
        fan = ref.get(f"{c}|{gam}|{u}", {}).get("KR")
        if fan is None:
            fan = phase.OneState(eps, c, w).rate()[0]
        v2, cost2, h2, _, _ = replay(eps, c, w)
        out[f"{c}|{gam}|{u}"] = {"direct": [[v[0], v[1], v[5]] for v in vals], "paths": fan, "replay_cost": cost2, "replay_h_end": h2}
        print(f"gamma = {gam}, c = {c}, u = {u}: direct " + ", ".join(f"{v[0]:.5f} ({v[1]})" for v in vals) + f" | family of paths {fan:.5f}, replayed from (1, 1): cost {cost2:.5f}, h at the end {h2:+.1e} | "
              f"best direct ends at {np.round(best[4], 3)}, lowest gaps {best[2]:+.3f} {best[3]:+.3f}", flush=True)
        d = json.load(open(os.path.join(HERE, "results", "phase_results.json")))
        d["direct"] = out
        json.dump(d, open(os.path.join(HERE, "results", "phase_results.json"), "w"), indent=1)

