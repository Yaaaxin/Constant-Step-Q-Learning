# Checks for the note of 14 Nov: high-discount separation on any finite deterministic graph (optimal stopping).
#
# Each state i has a continue action A to f(i) (reward noise, variance 1/r^2 after normalisation) and a stop action B.
# Frozen pair: linear, M = I - gamma P with P[i, f(i)] = 1. Real pair: max inside, as in Section 2.3.
#
#   exact    : the ten-state graph f = (1,2,0,0,3,3,1,6,6,8), gamma = 99/100, c = 2, r = 1, solved in fractions
#   replay   : the control of Theorem 4 on the shortest cycle only, other channels untilted, on the real 20-dim pair
#   limits   : random graphs, gamma -> 1: frozen exponents against (c+1)/c a m_i r^2, and the gap version with B = min m_i Delta_i^2
#
# python graph_family_check.py

import json
import os
from fractions import Fraction as F
from math import exp, log

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))


def cycle_lengths(f):
    """m_i = length of the cycle that state i finally enters"""
    n, out = len(f), []
    for i in range(n):
        seen, j, t = {}, i, 0
        while j not in seen:
            seen[j] = t
            j, t = f[j], t + 1
        out.append(t - seen[j])
    return out


def on_cycle(f):
    n = len(f)
    return [any(j == i for j in _orbit(f, f[i], n)) for i in range(n)]


def _orbit(f, j, n):
    for _ in range(n):
        yield j
        j = f[j]


# ---------------------------------------------------------------- exact solution in fractions
def solve_exact(A, rhs):
    """Gauss-Jordan in fractions, A square list of lists"""
    n = len(A)
    M = [row[:] + [rhs[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        M[col] = [x / p for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                q = M[r][col]
                M[r] = [x - q * y for x, y in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def sylvester_exact(Mq, b, bp):
    """X with b M X + b' X M^T = b b' I, in fractions"""
    n = len(Mq)
    K = [[F(0)] * (n * n) for _ in range(n * n)]
    for i in range(n):
        for j in range(n):
            row = i * n + j
            for k in range(n):
                if Mq[i][k]:
                    K[row][k * n + j] += b * Mq[i][k]
                if Mq[j][k]:
                    K[row][i * n + k] += bp * Mq[j][k]
    rhs = [F(b * bp) if i == j else F(0) for i in range(n) for j in range(n)]
    x = solve_exact(K, rhs)
    return [[x[i * n + j] for j in range(n)] for i in range(n)]


def exact_variances(f, gam, c):
    n = len(f)
    Mq = [[F(int(i == j)) - (gam if f[i] == j else 0) for j in range(n)] for i in range(n)]
    X11 = sylvester_exact(Mq, F(1), F(1))
    X1c = sylvester_exact(Mq, F(1), F(c))
    Xcc = sylvester_exact(Mq, F(c), F(c))
    rr = [(c * c * X11[i][i] - 2 * c * X1c[i][i] + Xcc[i][i]) / (c - 1) ** 2 for i in range(n)]
    plain = [X11[i][i] for i in range(n)]
    return plain, rr


# ---------------------------------------------------------------- floating point, any gaps
def variances(f, gam, c):
    n = len(f)
    P = np.zeros((n, n))
    P[np.arange(n), f] = 1
    M = np.eye(n) - gam * P
    plain = np.diag(solve_continuous_lyapunov(-M, -np.eye(n)))
    A = -np.block([[M, 0 * M], [0 * M, c * M]])
    B = np.vstack([np.eye(n), c * np.eye(n)])
    S = solve_continuous_lyapunov(A, -B @ B.T)
    H = np.hstack([c * np.eye(n), -np.eye(n)]) / (c - 1)
    return plain, np.diag(H @ S @ H.T)


def replay(f, gam, c, cycle):
    """Theorem 4 control on the states of one cycle, zero tilt elsewhere; real pair, normalised time tau = a t"""
    n, a = len(f), 1 - gam
    eps, kap = gam / a, log(2 * c / (c - 1))
    m = 2 * exp(kap / (1 + eps))
    P = np.zeros((n, n))
    P[np.arange(n), f] = 1
    mask = np.zeros(n)
    mask[cycle] = 1

    def rhs(t, y):
        g = y.reshape(2, n)
        return np.concatenate([b * ((a + gam * P @ np.maximum(g[j], 0) - g[j]) / a - m * np.exp(t) * mask)
                               for j, b in enumerate((1.0, c))])
    T = 40.0
    g0 = np.concatenate([1 - mask * m / 2 * np.exp(-T), 1 - mask * m * c / (c + 1) * np.exp(-T)])
    s = solve_ivp(rhs, [-T, 0], g0, rtol=1e-11, atol=1e-13, method="Radau", max_step=0.01)
    g = s.y[:, -1].reshape(2, n)
    h = (c * g[0] - g[1]) / (c - 1)
    return h, len(cycle) * m * m / 4, exp(2 * kap * a)


def random_graph(n, rng):
    return [int(x) for x in rng.integers(0, n, n)]


if __name__ == "__main__":
    out = {}
    # ---------------- the ten-state example
    f10, c = [1, 2, 0, 0, 3, 3, 1, 6, 6, 8], 2
    gam = F(99, 100)
    m10 = cycle_lengths(f10)
    plain, rr = exact_variances(f10, gam, c)
    i_rr, i_pl = max(range(10), key=lambda i: rr[i]), max(range(10), key=lambda i: plain[i])
    frozen_rr = 1 / (2 * rr[i_rr])                          # r = 1, error set = union over states, Gaussian: min of 1/(2 var)
    a = F(1, 100)
    # real side: 3 a exp(2 log 4 a) = 3 a 4^(1/50) < 3 a (1 + 3/100) since (103/100)^50 > 4
    assert F(103, 100) ** 50 > 4
    real_upper = 3 * a * F(103, 100)
    gap = frozen_rr - real_upper
    print(f"ten-state graph, cycle lengths {m10}")
    print(f"  frozen RR exponent = 1/(2 max var) = {float(frozen_rr):.10f}, worst state {i_rr}; plain: largest variance at state {i_pl}")
    print(f"  RR variances x 2 a m:   " + " ".join(f"{float(v * 2 * a * 3):.4f}" for v in rr))
    print(f"  plain variances x 2 a m: " + " ".join(f"{float(v * 2 * a * 3):.4f}" for v in plain))
    print(f"  real RR exponent <= 3 a 4^(a) < {float(real_upper):.6f}  (exact value {3 * 0.01 * 4 ** 0.02:.8f}); difference > {float(gap):.6f}")
    fl_plain, fl_rr = variances(f10, 0.99, 2.0)
    assert max(abs(fl_rr - np.array([float(v) for v in rr]))) < 1e-8 * max(fl_rr)
    h, cost, e1 = replay(f10, 0.99, 2.0, [0, 1, 2])
    print(f"  replay, control on the cycle only: RR gaps at the end " + " ".join(f"{x:+.4f}" for x in h) + f"; cost {cost:.6f} = 3 x {e1:.6f} x a / a")
    assert max(h[:3]) <= 1e-7
    out["ten_state"] = {"f": f10, "gamma": "99/100", "c": 2, "frozen_RR_exponent_exact": str(frozen_rr), "frozen_RR_exponent": float(frozen_rr),
                        "worst_state_RR": i_rr, "worst_state_plain": i_pl, "real_upper": float(real_upper), "difference_lower": float(gap),
                        "replay_RR_gaps": h.tolist()}

    # ---------------- gamma -> 1 on random graphs, equal gaps and unequal gaps
    rng = np.random.default_rng(14)
    rows = []
    for trial in range(30):
        n = int(rng.integers(3, 13))
        f = random_graph(n, rng)
        mi = np.array(cycle_lengths(f))
        delta = rng.uniform(0.6, 1.6, n)
        for gam_f in (0.99, 0.999, 0.9999):
            a_f = 1 - gam_f
            for c_f in (1.5, 2.0, 3.0):
                pl, r_ = variances(f, gam_f, c_f)
                lead_pl = np.max(np.abs(pl * 2 * a_f * mi - 1))
                lead_rr = np.max(np.abs(r_ * 2 * a_f * mi * (c_f + 1) / c_f - 1))
                frozen_eq = np.min(1 / (2 * r_)) / (a_f * mi.min())
                frozen_gap = np.min(delta ** 2 / (2 * r_)) / (a_f * np.min(mi * delta ** 2))
                rows.append({"trial": trial, "n": n, "gamma": gam_f, "c": c_f, "rel_err_plain": float(lead_pl), "rel_err_RR": float(lead_rr),
                             "frozen_equal_gaps_over_a_mstar": float(frozen_eq), "frozen_gaps_over_aB": float(frozen_gap), "target": (c_f + 1) / c_f})
    for gam_f in (0.99, 0.999, 0.9999):
        sel = [r for r in rows if r["gamma"] == gam_f]
        print(f"gamma = {gam_f}: worst relative error of 2 a m_i var (plain) {max(r['rel_err_plain'] for r in sel):.4f}, "
              f"of the RR leading form {max(r['rel_err_RR'] for r in sel):.4f}; "
              f"frozen RR exponent / (a m_*) / ((c+1)/c) in [{min(r['frozen_equal_gaps_over_a_mstar'] / r['target'] for r in sel):.4f}, "
              f"{max(r['frozen_equal_gaps_over_a_mstar'] / r['target'] for r in sel):.4f}]; "
              f"gap version / (a B) / ((c+1)/c) in [{min(r['frozen_gaps_over_aB'] / r['target'] for r in sel):.4f}, {max(r['frozen_gaps_over_aB'] / r['target'] for r in sel):.4f}]")
    out["random_graphs"] = rows
    with open(os.path.join(HERE, "results", "graph_family_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
