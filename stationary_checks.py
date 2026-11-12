# Numerical checks of the lemmas of STATIONARY.md. They test the statements, they prove nothing.
#
#   control   Lemma 3.2: Kalman determinant a c (1 - c), Gramian, constant C_1 of the local control
#   contract  Lemma 2.1: slopes of the real and frozen maps on random pairs
#   tail      Lemma 2.2: kappa(R) for Gaussian inputs
#   sandwich  Proposition 2.3 at alpha = 0.1, binary example: the coupling step run by run, and the three probabilities
#   identity  Delta(u*) = -J: the correction terms on the frozen path, two ways
#   theoremB  Theorem B: (K_R - K_F (1 - 2 eps J)) / eps^2 stays bounded, against the explicit constants
#
# python stationary_checks.py [part ...]      (no argument: all parts; theoremB takes about 10 minutes)

import json
import os
import sys

import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "stationary_checks.json")


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, OUT)


def gramian(a, c, t1=1.0):
    """A = -a diag(1, c), B = (1, c): e^{As} is diagonal, so G_ij = b_i b_j (1 - e^{-a (b_i + b_j) t1}) / (a (b_i + b_j))"""
    b = np.array([1.0, c])
    A = -a * np.diag(b)
    B = b[:, None]
    S = b[:, None] + b[None, :]
    return A, B, np.outer(b, b) * (1 - np.exp(-a * S * t1)) / (a * S)


def control():
    out = []
    for a in (0.05, 0.2, 0.5, 1.0):
        for c in (1.0, 1.01, 1.5, 2.0, 5.0):
            A, B, G = gramian(a, c)
            det = np.linalg.det(np.hstack([B, A @ B]))
            ev = np.linalg.eigvalsh(G)
            # minimum energy to reach a unit vector in the worst direction, in time 1: 1 / smallest eigenvalue
            row = {"a": a, "c": c, "det": det, "formula": a * c * (1 - c), "gramian_eigs": ev.tolist(),
                   "worst_energy_per_unit_distance2": 1 / ev[0] if ev[0] > 1e-14 else None}
            out.append(row)
            print(f"a = {a}, c = {c}: det[B, AB] = {det:+.6f} (a c (1 - c) = {a * c * (1 - c):+.6f}), Gramian eigenvalues {ev[0]:.3e}, {ev[1]:.3e}"
                  + ("" if ev[0] > 1e-14 else "  <- singular, c = 1"))
    save("control", out)


def contract(n=200000, seed=0):
    rng = np.random.default_rng(seed)
    worst = {}
    for m in ("real", "frozen"):
        for a in (0.05, 0.2, 0.9):
            gam = 1 - a
            F = (lambda g: a * (1 - g) + gam * np.maximum(-g, 0)) if m == "real" else (lambda g: a * (1 - g))
            for c in (1.5, 2.0, 4.0):
                al = rng.uniform(0, 1 / c, n)
                b = np.where(rng.random(n) < 0.5, 1.0, c)
                g, gt, xi = rng.normal(0, 3, n), rng.normal(0, 3, n), rng.normal(0, 3, n)
                G = lambda x: x + b * al * (F(x) + xi)
                ratio = np.abs(G(g) - G(gt)) / np.abs(g - gt) / (1 - b * al * a)
                worst[f"{m}|{a}|{c}"] = float(ratio.max())
    print(f"largest |G(g) - G(g')| / (|g - g'| (1 - b alpha a)) over {n} random pairs x 18 settings: {max(worst.values()):.12f} (Lemma 2.1: <= 1)")
    save("contract", worst)


def tail(a=0.2, c=2.0, r=1.0):
    """Lemma 2.2 only needs kappa(R) -> infinity. Gaussian inputs xi = Z / r: Lambda_+(s) = log(2 e^{s^2 / 2 r^2} Phi(s / r)).
    The bound compares |X - 1| with a sum of |xi_j|, so it ignores cancellations and starts only at R > c E|xi| / a."""
    from scipy.optimize import minimize_scalar
    from scipy.special import log_ndtr
    Lp = lambda x: np.log(2.0) + x * x / (2 * r * r) + log_ndtr(x / r)
    out = []
    for R in (5.0, 8.0, 10.0, 15.0, 20.0, 40.0):
        res = minimize_scalar(lambda th: -(th * R - Lp(c * th) / a), bounds=(0, 100), method="bounded")
        out.append({"R": R, "kappa": -res.fun})
    start = c * np.sqrt(2 / np.pi) / (r * a)
    print(f"kappa(R) > 0 for R > c E|xi| / a = {start:.3f}; " + ", ".join(f"kappa({o['R']:.0f}) = {o['kappa']:.3f}" for o in out)
          + f"; for large R it grows like a r^2 R^2 / (2 c^2) = {a * r * r / (2 * c * c):.4f} R^2")
    save("tail", {"a": a, "c": c, "r": r, "kappa_positive_from": start, "rows": out})


def sandwich(alpha=0.1, T=50.0, runs=200000, burn=3000, seed=2):
    """binary example (gamma = 0.8, r = 1, c = 2, RR). The key step of Proposition 2.3, run by run: start one chain at an
    (almost) stationary point x and one at q*, same inputs for N = T / alpha steps; then |h(X_N(x)) - h(X_N(q*))| must be
    <= l e^a e^(-aT) |x - q*|. Also the three probabilities of the sandwich (Monte Carlo)."""
    a, gam, c, w = 0.2, 0.8, 2.0, 1.0
    l = abs(1 + w) + abs(w)
    N = int(T / alpha)
    rng = np.random.default_rng(seed)
    s = np.array([alpha, c * alpha])[:, None]
    F = lambda g: a * (1 - g) + gam * np.maximum(-g, 0)
    x = np.ones((2, runs))
    for _ in range(burn):
        x += s * (F(x) + rng.choice([-1.0, 1.0], size=runs))
    dist = np.abs(x - 1).max(axis=0)
    g, g0 = x.copy(), np.ones((2, runs))
    for _ in range(N):
        xi = rng.choice([-1.0, 1.0], size=runs)
        g += s * (F(g) + xi)
        g0 += s * (F(g0) + xi)
    h, h0 = (1 + w) * g[0] - w * g[1], (1 + w) * g0[0] - w * g0[1]
    ratio = np.abs(h - h0) / (l * np.exp(a) * np.exp(-a * T) * dist)
    R = 1 / a
    delta = l * np.exp(a) * np.exp(-a * T) * R
    out = {"alpha": alpha, "T": T, "largest_ratio_to_the_bound": float(ratio.max()), "largest_distance_to_q*": float(dist.max()),
           "delta": delta, "window_lower": float(np.mean(h0 < -delta)), "stationary_same_runs": float(np.mean(h < 0)),
           "window_upper": float(np.mean(h0 <= delta))}
    print(f"run by run: largest |h(X_N(x)) - h(X_N(q*))| / (l e^a e^(-aT) |x - q*|) = {ratio.max():.3e} (must be <= 1); largest |x - q*| = {dist.max():.2f} "
          f"(bounded noise: <= 1/a = 5)")
    print(f"probabilities, same runs: P(h(X_N(q*)) < -delta) = {out['window_lower']:.4e}, P(h(X_N(x)) < 0) = {out['stationary_same_runs']:.4e}, "
          f"P(h(X_N(q*)) <= delta) = {out['window_upper']:.4e}, delta = {delta:.1e}")
    save("sandwich", out)


def frozen_D(c, w):
    """D_b(u*) by direct quadrature of the frozen path g0_b(s) = 1 + int_{-inf}^s b e^{-b(s - x)} u*(x) dx"""
    V = (1 + w) ** 2 / 2 - 2 * w * (1 + w) * c / (1 + c) + w * w * c / 2
    k = lambda x: (1 + w) * np.exp(x) - w * c * np.exp(c * x)
    D = []
    for b in (1.0, c):
        g0 = lambda s: 1 + quad(lambda x: b * np.exp(-b * (s - x)) * (-k(x) / V), -60, s, limit=200)[0]
        D.append(quad(lambda s: b * np.exp(b * s) * max(-g0(s), 0.0), -30, 0, limit=200, points=[-3, -1, -0.3])[0])
    return D, V


def identity():
    import phase
    out = []
    for c, u in ((2.0, 1.0), (2.0, 0.5), (3.0, 1.5), (1.5, 1.0), (5.0, 0.3)):
        w = u / (c - 1)
        (D1, Dc), V = frozen_D(c, w)
        J, D1p, Dcp, _, _ = phase.D_first(c, w)
        out.append({"c": c, "u": u, "direct": [D1, Dc], "phase": [D1p, Dcp], "J": J})
        print(f"c = {c}, u = {u}: D_1, D_c on the frozen path {D1:.8f}, {Dc:.8f}; with z = e^s (phase.D_first) {D1p:.8f}, {Dcp:.8f}; J = {J:+.6f}")
    save("identity", out)


def theoremB(cases=((2.0, 1.0), (2.0, 0.5), (3.0, 1.5), (1.5, 1.9)), epss=(0.04, 0.02, 0.01, 0.005)):
    import phase
    out = json.load(open(OUT)).get("theoremB", {}) if os.path.exists(OUT) else {}
    for c, u in cases:
        w = u / (c - 1)
        J = phase.D_first(c, w)[0]
        V = (1 + w) ** 2 / 2 - 2 * w * (1 + w) * c / (1 + c) + w * w * c / 2
        KF = 1 / (2 * V)
        beta = np.sqrt(2 * KF + 2)
        L = abs(1 + w) / np.sqrt(2) + abs(w) * np.sqrt(c / 2)
        CR = (abs(1 + w) + abs(w)) * np.sqrt(c / 2) * beta
        Clow = L * L / (2 * V * V) + CR / V
        key = f"{c}|{u}"
        row = out.get(key, {"J": J, "KF": KF, "C_lower_bound_constant": Clow, "eps": {}})
        for eps in epss:
            if str(eps) in row["eps"]:
                continue
            KR = phase.OneState(eps, c, w).rate()[0]
            rem = KR - KF * (1 - 2 * eps * J)
            row["eps"][str(eps)] = {"KR": KR, "remainder": rem, "remainder_over_eps2": rem / eps ** 2}
            print(f"c = {c}, u = {u}, eps = {eps}: K_R = {KR:.8f}, K_F (1 - 2 eps J) = {KF * (1 - 2 * eps * J):.8f}, "
                  f"remainder / eps^2 = {rem / eps ** 2:+.4f} (lower-bound constant of the proof: -{Clow:.1f})", flush=True)
            out[key] = row
            save("theoremB", out)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["control", "contract", "identity", "tail", "sandwich", "theoremB"]
    for p in parts:
        print(f"== {p}")
        globals()[p]()
