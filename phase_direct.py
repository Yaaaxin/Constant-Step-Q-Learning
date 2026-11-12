# Cross-check of phase.py with another method: no Hamiltonian, no family of paths. The control is a
# vector (one value per time step on [-T, 0]), the two gaps are integrated from (1, 1), and I minimise
#     (1/2) int u^2  +  mu * h(g(0))
# with L-BFGS and the exact gradient of the discrete problem; mu is moved until h(g(0)) = 0.
# Each step is exact for a constant control when no gap changes sign during the step.
# It can only find local minima, so it gives upper bounds of K (Gaussian noise, a = r = 1).
#
# python phase_direct.py

import json
import os

import numpy as np
from scipy.optimize import brentq, minimize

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


def lagr(u, mu, eps, c, w, dt):
    g, dec, gain = forward(u, eps, c, dt)
    hv = np.array([1 + w, -w])
    val = 0.5 * dt * u @ u + mu * hv @ g[-1]
    lam = hv.copy()
    grad = np.empty(len(u))
    for k in range(len(u) - 1, -1, -1):
        grad[k] = mu * lam @ gain[k]
        lam = lam * dec[k]
    return val, dt * u + grad


def solve(eps, c, w, u0, T=12.0, n=2400):
    dt = T / n
    hv = np.array([1 + w, -w])
    state = {"u": u0.copy()}

    def hend(mu):
        res = minimize(lagr, state["u"], args=(mu, eps, c, w, dt), jac=True, method="L-BFGS-B", options={"maxiter": 4000, "ftol": 1e-15, "gtol": 1e-10})
        state["u"] = res.x
        return hv @ forward(res.x, eps, c, dt)[0][-1]

    lo, hi = 0.2, 6.0
    mu = brentq(hend, lo, hi, xtol=1e-9)
    hend(mu)
    u = state["u"]
    g = forward(u, eps, c, dt)[0]
    return 0.5 * dt * u @ u, hv @ g[-1], g, u


def frozen_control(c, w, T, n, scale=1.0):
    S = np.array([[0.5, c / (1 + c)], [c / (1 + c), c / 2]])
    hv = np.array([1 + w, -w])
    lam = scale / (hv @ S @ hv)
    tau = -T + (np.arange(n) + 0.5) * T / n
    return -lam * ((1 + w) * np.exp(tau) - w * c * np.exp(c * tau))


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
            try:
                K, h, g, uu = solve(eps, c, w, u0, T, n)
                vals.append((K, start, float(g[:, 0].min()), float(g[:, 1].min()), g[-1].tolist()))
            except ValueError as e:
                vals.append((np.inf, start + " (no multiplier in the bracket)", 0.0, 0.0, []))
        best = min(vals)
        fan = ref.get(f"{c}|{gam}|{u}", {}).get("KR")
        if fan is None:
            fan = phase.OneState(eps, c, w).rate()[0]
        out[f"{c}|{gam}|{u}"] = {"direct": [[v[0], v[1]] for v in vals], "paths": fan}
        print(f"gamma = {gam}, c = {c}, u = {u}: direct " + ", ".join(f"{v[0]:.5f} ({v[1]})" for v in vals) + f" | family of paths {fan:.5f} | "
              f"best direct ends at {np.round(best[4], 3)}, lowest gaps {best[2]:+.3f} {best[3]:+.3f}", flush=True)
        d = json.load(open(os.path.join(HERE, "results", "phase_results.json")))
        d["direct"] = out
        json.dump(d, open(os.path.join(HERE, "results", "phase_results.json"), "w"), indent=1)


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
