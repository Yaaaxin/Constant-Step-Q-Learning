# Exact rates in the one-state model of SEPARATION.md, by following all the optimal paths that
# leave the equilibrium (2 learners -> 2 dimensions, so this can be done completely).
#
# Normalised gaps g_1, g_c (steps alpha and c alpha), time tau = a t with a = 1 - gamma, eps = gamma / a:
#     dg_b / dtau = b [ 1 - g_b + eps (-g_b)_+ ] + b * (tilted mean of Z) / (a r)        b = 1, c
# eps = 0 is the frozen model. Read-out h = (1 + w) g_1 - w g_c, error when h < 0.
# Hamiltonian (time tau):  H = sum_b p_b b [1 - g_b + eps (-g_b)_+] + Lambda(theta) / a,  theta = (p_1 + c p_c) / r
#     Lambda(theta) = theta^2 / 2 (Gaussian noise)   or   log cosh(theta) (fair signs)
#     dp_b / dtau = p_b b [1 + eps 1(g_b < 0)]
#     d cost / dtau = [theta Lambda'(theta) - Lambda(theta)] / a
# With Gaussian noise the rate is  a r^2 K(eps, c, w): I compute K with a = r = 1 (it is also the limit
# r -> 0 of the binary model, divided by a r^2).
#
# Near the equilibrium (both gaps positive) the system is linear and p_b(tau) = q_b exp(b tau), g - 1 = S p / (a r^2)
# with S_ij = b_i b_j / (b_i + b_j). Up to a time shift the paths are numbered by the sign of q_1 and
# kappa = q_c / |q_1|^c. I scan kappa, integrate each path until its first h = 0, keep the cheapest.
#
# python phase.py check | example | first | diagram | weights | fig

import json
import os
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PHASE_OUT", os.path.join(HERE, "results", "phase_results.json"))      # PHASE_OUT: to run two parts at the same time


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, OUT)


def load(key, default=None):
    return json.load(open(OUT)).get(key, default) if os.path.exists(OUT) else default


class _Cut:
    """a solution cut at an earlier time (same fields as what solve_ivp returns, only what I use)"""

    def __init__(self, s, th):
        keep = s.t < th
        self.t = np.append(s.t[keep], th)
        self.y = np.column_stack([s.y[:, keep], s.sol(th)])
        self.sol = s.sol


class OneState:
    def __init__(self, eps, c, w, a=1.0, r=1.0, noise="gauss"):
        self.eps, self.c, self.w, self.a, self.r, self.noise = eps, c, w, a, r, noise
        self.b = np.array([1.0, c])
        self.S = np.array([[0.5, c / (1 + c)], [c / (1 + c), c / 2]])
        self.hv = np.array([1 + w, -w])

    def frozen_gauss(self):
        """a r^2 / (2 V): the Gaussian exponent of the frozen read-out"""
        return self.a * self.r ** 2 / (2 * self.hv @ self.S @ self.hv)

    def rhs(self, tau, y):
        g, p = y[:2], y[2:4]
        th = (p[0] + self.c * p[1]) / self.r
        if self.noise == "gauss":
            m, cost = th, th * th / 2
        else:
            m = np.tanh(th)
            cost = th * m - np.logaddexp(th, -th) + np.log(2)
        dg = self.b * (1 - g + self.eps * np.maximum(-g, 0)) + self.b * m / (self.a * self.r)
        dp = p * self.b * (1 + self.eps * (g < 0))
        return np.concatenate([dg, dp, [cost / self.a]])

    def path(self, sign, kappa, rho=None, dense=False, tmax=60.0):
        """one optimal path. Returns (cost at the first h = 0, solution) or (inf, solution)"""
        if rho is None:
            rho = 0.02 * self.a * self.r ** 2 if self.noise == "gauss" else 1e-3 * self.r
            rho = rho / max(1.0, abs(kappa)) ** (1 / self.c)        # keeps q_c small too
        p0 = np.array([sign * rho, kappa * rho ** self.c])
        g0 = 1 + self.S @ p0 / (self.a * self.r ** 2)
        c0 = 0.5 * p0 @ self.S @ p0 / (self.a * self.r ** 2)
        hit = lambda tau, y: self.hv @ y[:2]
        hit.terminal, hit.direction = True, -1
        far = lambda tau, y: 60.0 - np.abs(y[:2]).max()
        far.terminal = True
        low = lambda tau, y: self.hv @ self.rhs(tau, y)[:2]         # a local minimum of h: a short dip below 0 inside one
        low.direction = 1                                           # step is not seen by the first event
        s = solve_ivp(self.rhs, [0, tmax], np.concatenate([g0, p0, [c0]]), events=[hit, far, low], rtol=1e-10, atol=1e-13,
                      method="DOP853", dense_output=True, max_step=0.1)
        hfun = lambda tau: self.hv @ s.sol(tau)[:2]
        for tm in s.t_events[2]:
            if hfun(tm) < 0:
                t0 = s.t[s.t < tm].max()
                if hfun(t0) > 0:
                    th = brentq(hfun, t0, tm, xtol=1e-14)
                    return float(s.sol(th)[4]), _Cut(s, th)
        if len(s.t_events[0]):
            return float(s.y_events[0][0][4]), s
        return np.inf, s

    def rate(self, n=90, full=False):
        """cheapest first hit over the whole family: kappa = +-10^x on a grid (and 0), both signs of q_1, then refined.
        The set of kappa whose path reaches h = 0 can stop at a path that only touches h = 0 (this is what happens for
        the frozen Richardson-Romberg read-out), so the edges of this set are located by bisection before the refinement."""
        scale = (self.a * self.r ** 2) ** (1 - self.c)              # kappa of a given path changes like this with a r^2
        best = (np.inf, None, None)
        scan = []
        for sign, m in ((-1.0, n), (1.0, n // 3)):
            xs = np.linspace(-4.5, 2.5, m)
            ks = scale * np.concatenate([-10 ** xs[::-1], [0.0], 10 ** xs])
            f = lambda k: self.path(sign, k)[0]
            vals = np.array([f(k) for k in ks])
            scan.append((sign, ks, vals))
            N = len(ks)
            for i in np.where(np.isfinite(vals))[0]:
                left = vals[i - 1] if i > 0 else np.inf
                right = vals[i + 1] if i < N - 1 else np.inf
                if vals[i] > left or vals[i] > right:
                    continue
                lo, hi = ks[max(i - 1, 0)], ks[min(i + 1, N - 1)]
                cands = [(vals[i], ks[i])]
                for side, edge in ((0, lo), (1, hi)):
                    if not np.isfinite(f(edge)):                     # bisection: edge = no hit, ks[i] = hit
                        bad, good = edge, ks[i]
                        for _ in range(45):
                            mid = 0.5 * (bad + good)
                            if np.isfinite(f(mid)):
                                good = mid
                            else:
                                bad = mid
                        cands.append((f(good), good))
                        if side == 0:
                            lo = good
                        else:
                            hi = good
                if hi > lo:
                    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13 * max(1.0, abs(lo), abs(hi))})
                    if np.isfinite(res.fun):
                        cands.append((res.fun, res.x))
                v, k = min(cands)
                if v < best[0]:
                    best = (float(v), float(sign), float(k))
        return (best, scan) if full else best


def D_first(c, w):
    """first-order coefficient: along the frozen optimal path of the weight w (eta = 1), D_b = b int_0^1 y^(b-1) (-P_b)_+ dy.
    The real end point moves by eps [(1 + w) D_1 - w D_c], so K_real = K_frozen (1 - 2 eps J) + o(eps), J = w D_c - (1 + w) D_1."""
    m = OneState(0.0, c, w)
    V = m.hv @ m.S @ m.hv
    lam = 1 / V                                             # u(z) = -lam [(1 + w) z - w c z^c], z = exp(tau)
    P = lambda z, b: 1 - b * lam * (1 + w) / (1 + b) * z + b * lam * w * c / (c + b) * z ** c
    D = [b * quad(lambda z: z ** (b - 1) * max(-P(z, b), 0.0), 0, 1, limit=400, points=[0.3, 0.6, 0.8, 0.95])[0] for b in (1.0, c)]
    zs = np.linspace(0, 1, 4001)
    return w * D[1] - (1 + w) * D[0], D[0], D[1], float(P(zs, 1.0).min()), float(P(zs, c).min())


def check():
    """the frozen model has a formula; the path search has to give it back"""
    out = []
    for c, w in [(2.0, 1.0), (2.0, 0.4), (1.5, 2.0), (3.0, 0.5), (2.0, 0.0), (2.0, 1.6)]:
        m = OneState(0.0, c, w)
        v, sign, k = m.rate()
        out.append({"c": c, "w": w, "search": v, "formula": m.frozen_gauss(), "kappa": k, "sign": sign})
        print(f"frozen, Gaussian, c = {c}, w = {w}: search {v:.8f}, formula {m.frozen_gauss():.8f}  (kappa {k:.4f}, sign {sign:+.0f})", flush=True)
    save("check", out)


def example():
    """the two bounded examples of Theorem 2 (gamma = 0.8, r = 1, c = 2, RR), binary noise: exact rates"""
    out = {}
    for name, eps in (("frozen", 0.0), ("real", 4.0)):
        m = OneState(eps, 2.0, 1.0, a=0.2, r=1.0, noise="binary")
        (v, sign, k), scan = m.rate(full=True)
        _, s = m.path(sign, k, dense=True)
        g = s.y[:2]
        out[name] = {"rate": v, "kappa": k, "sign": sign, "end": s.y[:2, -1].tolist(), "min_g1": float(g[0].min()), "min_g2": float(g[1].min()),
                     "tau": s.t[::20].tolist(), "g1": g[0, ::20].tolist(), "g2": g[1, ::20].tolist(), "theta": ((s.y[2] + 2 * s.y[3])[::20]).tolist()}
        print(f"{name}: rate {v:.6f}, end point g = {np.round(s.y[:2, -1], 4)}, lowest g1 {g[0].min():+.4f}, lowest g2 {g[1].min():+.4f}", flush=True)
        save("example", out)
    for name, eps in (("frozen", 0.0), ("real", 4.0)):
        m = OneState(eps, 2.0, 1.0)
        out[name + "_gauss_K"] = m.rate()[0]
        print(f"{name}, Gaussian noise: K = {out[name + '_gauss_K']:.6f}, times a r^2 = 0.2: {0.2 * out[name + '_gauss_K']:.6f}")
    out["proved"] = {"real_upper": 16155111 / 58801600, "frozen_lower": 0.3}
    save("example", out)


def first():
    """sign of the first-order coefficient J(c, w) and comparison with the search at small eps"""
    out = []
    for c in (1.2, 1.5, 2.0, 3.0, 5.0):
        for u in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
            w = u / (c - 1)
            J, D1, Dc, m1, mc = D_first(c, w)
            row = {"c": c, "u": u, "w": w, "J": J, "D1": D1, "Dc": Dc, "min_P1": m1, "min_Pc": mc}
            for eps in (0.02, 0.005):
                m = OneState(eps, c, w)
                KF = m.frozen_gauss()
                KR = m.rate()[0]
                row[f"slope_eps{eps}"] = (KF - KR) / (2 * eps * KF)
            out.append(row)
            print(f"c = {c}, u = w (c - 1) = {u}: J = {J:+.5f} (lowest frozen gaps {m1:+.3f}, {mc:+.3f}) | (K_F - K_R) / (2 eps K_F): "
                  f"{row['slope_eps0.02']:+.5f} at eps 0.02, {row['slope_eps0.005']:+.5f} at eps 0.005", flush=True)
            save("first", out)


def diagram(cs=(2.0, 1.5, 3.0, 1.2, 5.0)):
    """relative loss of exponent (K_F - K_R) / K_F on a grid of gamma, c, u = w (c - 1). Gaussian noise (= small gap/noise limit)"""
    out = load("diagram", {})
    for c in cs:
        for gam in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
            for u in (0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0):
                key = f"{c}|{gam}|{u}"
                if key in out:
                    continue
                m = OneState(gam / (1 - gam), c, u / (c - 1))
                KF = m.frozen_gauss()
                KR, sign, k = m.rate()
                _, s = m.path(sign, k)
                out[key] = {"KF": KF, "KR": KR, "kappa": k, "sign": sign, "end": s.y[:2, -1].tolist(), "min_g": s.y[:2].min(axis=1).tolist()}
                print(f"c = {c}, gamma = {gam}, u = {u}: K_F {KF:.5f}, K_R {KR:.5f}, loss {(KF - KR) / KF:+.4f}, end {np.round(s.y[:2, -1], 3)}, "
                      f"lowest {np.round(s.y[:2].min(axis=1), 3)}", flush=True)
                save("diagram", out)


if __name__ == "__main__":
    if sys.argv[1] == "diagram" and len(sys.argv) > 2:
        diagram([float(x) for x in sys.argv[2:]])
    else:
        {"check": check, "example": example, "first": first, "diagram": diagram}[sys.argv[1]]()
