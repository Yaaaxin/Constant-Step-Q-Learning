# Checks for the cycle family (Theorem 5 of the manuscript) and a replay of the three-state certificate (Proposition 2).
#
# Cycle of n states, action A goes to the next state with reward noise, action B stops. Normalised gaps,
# equilibrium 1. Real pair:  g_b' = b [a 1 + v - g_b + gamma P (g_b)_+],  b = 1, c,  one control channel per state.
#
#   variance : the frozen plain variance against (1 + a S_n) / (2 a n r^2), and RR against plain at beta = c alpha/(c+1)
#   control  : the one-state control of Theorem 4, the same in all channels, sends every RR gap below 0; cost n m^2 / 4
#   replay   : the saved three-state control (gamma = 19/20, fair signs) replayed with another integrator
#
# python cycle_family_check.py

import json
import os
from fractions import Fraction as F

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))


def shift(n):
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i + 1) % n] = 1.0
    return P


def S_n(n, gam):
    return sum(1 / (1 - gam * np.cos(2 * np.pi * k / n)) for k in range(1, n))


def T_n(n, gam, c):
    out = 0.0
    for k in range(1, n):
        x, y = 1 - gam * np.cos(2 * np.pi * k / n), gam * np.sin(2 * np.pi * k / n)
        out += c * (c + 1) * (x * x + y * y) / (x * ((c + 1) ** 2 * x * x + (c - 1) ** 2 * y * y))
    return out


def rho_n(n, gam, c):
    """step ratio of the plain learner whose state gaps have exactly the leading variance of the RR state gaps"""
    a = 1 - gam
    return (c / (c + 1) + a * T_n(n, gam, c)) / (1 + a * S_n(n, gam))


def variances(n, gam, c):
    """leading stationary variances (per unit alpha, r = 1) of a state gap: plain learner, and the RR read-out of the pair"""
    M = np.eye(n) - gam * shift(n)
    plain = solve_continuous_lyapunov(-M, -np.eye(n))[0, 0]
    A = -np.block([[M, np.zeros((n, n))], [np.zeros((n, n)), c * M]])
    B = np.vstack([np.eye(n), c * np.eye(n)])
    Sig = solve_continuous_lyapunov(A, -B @ B.T)
    e = np.zeros(2 * n)
    e[0], e[n] = c / (c - 1), -1 / (c - 1)
    return plain, e @ Sig @ e


def synchronized(n, gam, c):
    """real n-state pair in the normalised time tau = a t, under v_i = -m e^tau for every state"""
    a = 1 - gam
    eps = gam / a
    kap = np.log(2 * c / (c - 1))
    m = 2 * np.exp(kap / (1 + eps))
    P = shift(n)
    v = lambda t: -m * np.exp(t)

    def f(t, y):
        g = y.reshape(2, n)
        out = np.empty((2, n))
        for j, b in enumerate((1.0, c)):
            # a 1 + v - g + gamma P g_+ in the time t is, in tau: 1 - g + eps (P g_+ - g) + (g - ... ) written directly:
            out[j] = b * ((a + gam * P @ np.maximum(g[j], 0) - g[j]) / a + v(t))
        return out.ravel()
    T = 40.0
    g0 = np.concatenate([np.full(n, 1 - m / 2 * np.exp(-T)), np.full(n, 1 - m * c / (c + 1) * np.exp(-T))])
    rng = np.random.default_rng(n)
    g0 = g0 + 1e-9 * rng.normal(size=2 * n)                   # a small asymmetry, to see that nothing depends on exact symmetry
    s = solve_ivp(f, [-T, 0], g0, rtol=1e-11, atol=1e-13, method="Radau", max_step=0.01)
    g = s.y[:, -1].reshape(2, n)
    return (c * g[0] - g[1]).max(), n * m * m / 4, np.exp(2 * kap * a), kap / np.log((c + 3) / 4) - 1 <= eps


def replay_three_state():
    ctl = json.load(open(os.path.join(HERE, "controls", "three_state_control.json")))
    cert = json.load(open(os.path.join(HERE, "results", "three_state_certificate.json")))
    gam, n, dt = float(F(ctl["gamma"])), ctl["states"], float(F(ctl["cell_dt"]))
    a = 1 - gam
    means = np.array(ctl["mean_numerators"], dtype=float) / ctl["mean_denominator"]
    P = shift(n)
    D = lambda m: 0.5 * ((1 + m) * np.log1p(m) + (1 - m) * np.log1p(-m))
    U = dt * D(means).sum()
    worst = -np.inf
    rng = np.random.default_rng(0)
    starts = [np.ones(6), np.zeros(6), 2 * np.ones(6), np.array([2, 2, 2, 0, 0, 0.0]), np.array([0, 0, 0, 2, 2, 2.0])] + [rng.uniform(0, 2, 6) for _ in range(20)]
    ends = []
    for g0 in starts:
        g = g0.copy()
        for mj in means:
            f = lambda t, y: np.concatenate([b * (a + mj - y[i * n:(i + 1) * n] + gam * P @ np.maximum(y[i * n:(i + 1) * n], 0)) for i, b in enumerate((1.0, 2.0))])
            g = solve_ivp(f, [0, dt], g, rtol=1e-10, atol=1e-12).y[:, -1]
        h = 2 * g[:n] - g[n:]
        ends.append(h)
        worst = max(worst, h[0])
    ends = np.array(ends)
    return {"cost": U, "certified_cost_upper": 0.1533248892390146, "largest_h0": worst, "certified_h0_upper": -0.013852331703960,
            "smallest_h1": ends[:, 1].min(), "smallest_h2": ends[:, 2].min(), "starts": len(starts), "ratio_bound": cert["ratio_exponent_liminf_lower_display"]}


if __name__ == "__main__":
    out = {"variance": [], "control": []}
    print("frozen variances of a state gap (per unit alpha, r = 1)")
    for c in (2.0, 3.0):
        for n in (1, 2, 3, 5, 8):
            for gam in (0.8, 0.95, 0.99, 0.999):
                a = 1 - gam
                plain, rr = variances(n, gam, c)
                formula = (1 + a * S_n(n, gam)) / (2 * a * n)
                beta_ratio = rr / plain                       # the step ratio beta / alpha that matches the variance exactly
                formula_rr = (c / (c + 1) + a * T_n(n, gam, c)) / (2 * a * n)
                assert abs(formula / plain - 1) < 1e-8 and abs(formula_rr / rr - 1) < 1e-8 and abs(rho_n(n, gam, c) / beta_ratio - 1) < 1e-8
                out["variance"].append({"c": c, "n": n, "gamma": gam, "plain": plain, "formula": formula, "RR": rr, "formula_RR": formula_rr,
                                        "exact_matching_ratio": beta_ratio})
                if c == 2.0:
                    print(f"n = {n}, gamma = {gam}: plain {plain:.6f} = formula {formula:.6f}; RR / plain = {beta_ratio:.6f} (c/(c+1) = {c / (c + 1):.6f}); "
                          f"1 + a S_n = {1 + a * S_n(n, gam):.5f}")
    print("\nthe one-state control in all channels: largest RR gap at the end (must be <= 0), cost, and the bound on the ratio of exponents")
    for c in (2.0, 3.0):
        for n in (1, 2, 3, 5, 8):
            for gam in (0.9, 0.95, 0.99, 0.999):
                worst, cost, e1, in_range = synchronized(n, gam, c)
                a = 1 - gam
                fixed_step_ratio_bound = c / (c + 1) * e1 * (1 + a * S_n(n, gam))
                out["control"].append({"c": c, "n": n, "gamma": gam, "largest_RR_gap": worst, "cost": cost, "in_range": bool(in_range), "fixed_step_ratio_bound": fixed_step_ratio_bound})
                print(f"c = {c}, n = {n}, gamma = {gam}: largest c g_1 - g_c = {worst:+.5f}, normalised cost {cost:.4f} = n x {cost / n:.4f}, "
                      f"bound on I_RR / I_plain(c/(c+1)) = {fixed_step_ratio_bound:.4f} (limit {c / (c + 1):.4f})" + ("" if in_range else "  [gamma below the range of Theorem 4]"))
    r = replay_three_state()
    out["three_state_replay"] = r
    print(f"\nthree-state certificate, replay from {r['starts']} starts in [0,2]^6: cost {r['cost']:.10f} (certified <= {r['certified_cost_upper']:.10f}); "
          f"largest h_0 = {r['largest_h0']:+.6f} (certified < {r['certified_h0_upper']:+.6f}); smallest h_1 = {r['smallest_h1']:+.5f}, h_2 = {r['smallest_h2']:+.5f}")
    # Proposition 2: the plain step that matches the leading variance of the RR state gaps, in exact fractions
    rho3 = F(3461020, 1434231) / F(210, 59)
    assert rho3 == F(346102, 510489) and abs(float(rho3) - rho_n(3, 0.95, 2.0)) < 1e-9
    out["three_state_matching_step"] = {"exact": str(rho3), "value": float(rho3)}
    print(f"three-state example: matching plain step = {rho3} alpha = {float(rho3):.6f} alpha; "
          f"synchronized Gaussian cost {3 * 0.05 * np.exp(2 * np.log(4) * 0.05):.4f} against the certified {r['certified_cost_upper']:.4f}")
    with open(os.path.join(HERE, "results", "cycle_family_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
