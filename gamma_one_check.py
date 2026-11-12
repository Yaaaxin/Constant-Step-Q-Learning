# Check of the bound "the RR exponent goes back to the slow learner's exponent when gamma -> 1"
# (Theorem 4 of the manuscript). Gaussian noise, normalised time tau, eps = gamma / (1 - gamma):
#     dg_b / dtau = b [1 - g_b + eps (-g_b)_+ + v],   b = 1, c,   cost (1/2) int v^2,   error: c g_1 - g_c <= 0.
# Control of the proof:  v(tau) = -m e^tau,  m = 2 exp(kappa_c / (1 + eps)),  kappa_c = log(2c / (c - 1)).
# Claims:  cost = m^2 / 4 = exp(2 kappa_c / (1 + eps)),  the end point is in the error set when
# 1 + eps >= kappa_c / log((c + 3) / 4),  and  1 <= K_R <= this cost.
#
# python gamma_one_check.py

import json
import os

import numpy as np
from scipy.integrate import quad, solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))


def bound(c, eps):
    kap = np.log(2 * c / (c - 1))
    return np.exp(2 * kap / (1 + eps)), kap, kap / np.log((c + 3) / 4) - 1


def replay(c, eps):
    """integrate the real dynamics under the control of the proof and return the end point, the read-out and the cost"""
    K, kap, eps_min = bound(c, eps)
    m = 2 * np.exp(kap / (1 + eps))
    v = lambda t: -m * np.exp(t)
    f = lambda t, g: np.array([1.0, c]) * (1 - g + eps * np.maximum(-g, 0) + v(t))
    T = 40.0
    g0 = [1 - m / 2 * np.exp(-T), 1 - m * c / (c + 1) * np.exp(-T)]
    s = solve_ivp(f, [-T, 0], g0, rtol=1e-11, atol=1e-13, max_step=0.01, method="Radau")
    g1, gc = s.y[:, -1]
    cost = quad(lambda t: 0.5 * v(t) ** 2, -T, 0)[0]
    return {"c": c, "eps": eps, "gamma": eps / (1 + eps), "eps_min": eps_min, "g1": g1, "gc": gc, "readout": c * g1 - gc,
            "cost": cost, "bound": K, "frozen": (c + 1) / c,
            "proof_g1_upper": -(1 - np.exp(-kap)) / (1 + eps), "proof_gc_lower": (1 - m) / (1 + eps)}


if __name__ == "__main__":
    rows = []
    print("replay of the control of the proof (the read-out c g_1 - g_c must be <= 0 as soon as eps >= eps_min)")
    for c in (1.5, 2.0, 3.0, 5.0):
        _, _, eps_min = bound(c, 1.0)
        for eps in (eps_min, 2 * eps_min + 1, 9.0, 19.0, 99.0, 999.0):
            if eps < eps_min:
                continue
            r = replay(c, eps)
            rows.append(r)
            ok = r["readout"] <= 1e-9 and r["g1"] <= r["proof_g1_upper"] + 1e-9 and r["gc"] >= r["proof_gc_lower"] - 1e-9
            print(f"c = {c}, gamma = {r['gamma']:.4f} (eps = {eps:.2f}, eps_min = {eps_min:.2f}): g = ({r['g1']:+.5f}, {r['gc']:+.5f}), "
                  f"c g_1 - g_c = {r['readout']:+.5f}, cost = {r['cost']:.5f} = bound {r['bound']:.5f}, frozen value {r['frozen']:.4f}  {'OK' if ok else 'PROBLEM'}")
    d = json.load(open(os.path.join(HERE, "results", "phase_results.json")))["diagram"]
    print("\nagainst the path search of phase.py at the RR weight:  1 <= K_R (computed) <= bound of the proof, when gamma is in the range of the proof")
    comp = []
    for c in (1.5, 2.0, 3.0):
        for gam in (0.2, 0.5, 0.8, 0.9, 0.95):
            KR = d[f"{c}|{gam}|1.0"]["KR"]
            eps = gam / (1 - gam)
            K, kap, eps_min = bound(c, eps)
            in_range = eps >= eps_min
            comp.append({"c": c, "gamma": gam, "KR": KR, "bound": K if in_range else None, "frozen": (c + 1) / c})
            print(f"c = {c}, gamma = {gam}: computed K_R = {KR:.4f}, (K_R - 1) / (1 - gamma) = {(KR - 1) / (1 - gam):.3f}, "
                  + (f"bound {K:.4f}" if in_range else f"bound not available (needs gamma >= {eps_min / (1 + eps_min):.3f})")
                  + f", 2 kappa_c = {2 * kap:.3f}, frozen {(c + 1) / c:.4f}")
    with open(os.path.join(HERE, "results", "gamma_one_check.json"), "w") as fh:
        json.dump({"replay": rows, "against_path_search": comp}, fh, indent=1)
