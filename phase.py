# Numerical rate candidates in the one-state model of SEPARATION.md, by searching a
# one-parameter family of normal Hamiltonian paths. A finite scan is not a global certificate.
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
# python phase.py check | example | first | diagram [c ...] | threshold [c] | binary_rates | sim

import json
import math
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
        g1, g2, p1, p2 = y[0], y[1], y[2], y[3]                     # plain floats: this is called millions of times
        c, eps, ar = self.c, self.eps, self.a * self.r
        th = (p1 + c * p2) / self.r
        if self.noise == "gauss":
            m, cost = th, th * th / 2
        else:
            m = math.tanh(th)
            cost = th * m - abs(th) - math.log1p(math.exp(-2 * abs(th))) + math.log(2)
        return [1 - g1 + (-eps * g1 if g1 < 0 else 0.0) + m / ar,
                c * (1 - g2 + (-eps * g2 if g2 < 0 else 0.0) + m / ar),
                p1 * (1 + eps if g1 < 0 else 1.0),
                p2 * c * (1 + eps if g2 < 0 else 1.0),
                cost / self.a]

    def path(self, sign, kappa, rho=None, dense=False, tmax=60.0):
        """One Hamiltonian candidate: (cost at the first h = 0, solution), or (inf, solution)."""
        if rho is None:
            rho = 0.02 * self.a * self.r ** 2 if self.noise == "gauss" else 1e-3 * self.r
            rho = rho / max(1.0, abs(kappa)) ** (1 / self.c)        # keeps q_c small too
        p0 = np.array([sign * rho, kappa * rho ** self.c])
        g0 = 1 + self.S @ p0 / (self.a * self.r ** 2)
        c0 = 0.5 * p0 @ self.S @ p0 / (self.a * self.r ** 2)
        h1, h2 = self.hv
        hit = lambda tau, y: h1 * y[0] + h2 * y[1]
        hit.terminal, hit.direction = True, -1
        far = lambda tau, y: 60.0 - max(abs(y[0]), abs(y[1]))
        far.terminal = True
        low = lambda tau, y: (lambda d: h1 * d[0] + h2 * d[1])(self.rhs(tau, y))         # a local minimum of h: a short dip below 0 inside one
        low.direction = 1                                           # step is not seen by the first event
        s = solve_ivp(self.rhs, [0, tmax], np.concatenate([g0, p0, [c0]]), events=[hit, far, low], rtol=1e-10, atol=1e-13,
                      method="DOP853", dense_output=True, max_step=0.2)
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

    def kappa_frozen(self):
        """kappa of the optimal path of the frozen model with Gaussian noise (used as one more starting point)"""
        mu = self.a * self.r ** 2 / (self.hv @ self.S @ self.hv)
        return mu * self.w / (mu * (1 + self.w)) ** self.c

    def rate(self, n=40, full=False):
        """Lowest first-hit cost found on the scanned family: kappa = +-10^x on a grid (and 0), both signs of q_1, then refined.
        The cost is not a continuous function of kappa: the first hit can jump when a path only touches h = 0, and the
        best path can be at the edge of the set of kappa that hit at all (Richardson-Romberg read-out). So each good
        grid point is first zoomed with small grids (no assumption of smoothness), then bisection if the best is at an
        edge, then a 1-D minimisation. The frozen kappa is always one of the starting points."""
        scale = (self.a * self.r ** 2) ** (1 - self.c)              # kappa of a given path changes like this with a r^2
        best = (np.inf, None, None)
        scan = []
        for sign, m, keep in ((-1.0, n, 3), (1.0, n // 2, 1)):
            xs = np.linspace(-4.5, 2.5, m)
            ks = scale * np.concatenate([-10 ** xs[::-1], [0.0], 10 ** xs])
            f = lambda k: self.path(sign, k)[0]
            vals = np.array([f(k) for k in ks])
            scan.append((sign, ks, vals))
            N = len(ks)
            mins = [i for i in np.where(np.isfinite(vals))[0]
                    if vals[i] <= (vals[i - 1] if i > 0 else np.inf) and vals[i] <= (vals[i + 1] if i < N - 1 else np.inf)]
            windows = [(ks[max(i - 1, 0)], ks[min(i + 1, N - 1)]) for i in sorted(mins, key=lambda i: vals[i])[:keep]]
            if sign < 0 and self.w > 0:
                kf = self.kappa_frozen()
                windows.append((0.6 * kf, 1.6 * kf))
            for lo, hi in windows:
                for _ in range(3):                                   # zoom: 17 points, keep 2 intervals around the best
                    g = np.linspace(lo, hi, 17)
                    v = np.array([f(k) for k in g])
                    if not np.isfinite(v).any():
                        break
                    j = int(np.argmin(v))
                    lo, hi = g[max(j - 1, 0)], g[min(j + 1, 16)]
                else:
                    cands = [(v[j], g[j])]
                    for side, edge in ((0, lo), (1, hi)):
                        if edge != g[j] and not np.isfinite(f(edge)):
                            bad, good = edge, g[j]                   # bisection: bad = no hit, good = hit
                            for _ in range(40):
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
                        res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12 * max(abs(lo), abs(hi))})
                        if np.isfinite(res.fun):
                            cands.append((res.fun, res.x))
                    vv, kk = min(cands)
                    if vv < best[0]:
                        best = (float(vv), float(sign), float(kk))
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
    """Numerical binary rate candidates for Theorem 2 (gamma=.8, r=1, c=2, RR)."""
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
    """sign of the first-order coefficient J(c, w) and comparison with the search at a small eps"""
    out = []
    for c in (1.5, 2.0, 3.0):
        for u in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 3.0):
            w = u / (c - 1)
            J, D1, Dc, m1, mc = D_first(c, w)
            m = OneState(0.01, c, w)
            KF = m.frozen_gauss()
            KR = m.rate()[0]
            out.append({"c": c, "u": u, "w": w, "J": J, "D1": D1, "Dc": Dc, "min_P1": m1, "min_Pc": mc, "slope_eps0.01": (KF - KR) / (0.02 * KF)})
            print(f"c = {c}, u = w (c - 1) = {u}: J = {J:+.5f} (lowest frozen gaps {m1:+.3f}, {mc:+.3f}) | (K_F - K_R) / (2 eps K_F) at eps = 0.01: "
                  f"{out[-1]['slope_eps0.01']:+.5f}", flush=True)
            save("first", out)


def diagram(cs=(2.0, 1.5, 3.0)):
    """relative loss of exponent (K_F - K_R) / K_F on a grid of gamma, c, u = w (c - 1). Gaussian noise (= small gap/noise limit)"""
    out = load("diagram", {})
    for c in cs:
        for gam in (0.8, 0.5, 0.2, 0.9, 0.95):
            for u in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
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


def sim(alphas=(0.15, 0.1, 0.07, 0.05), us=(0.25, 0.5, 1.0, 1.5, 2.5, 3.0), runs=4000, T=240_000, burn=8000, seed=3):
    """real and frozen algorithm on the same noise, for several weights at once (gamma = 0.8, c = 2, r = 1, fair signs).
    Compare slopes to numerical I_frozen-I_real, including zero above the observed
    transition u* about 2.24; the geometric frozen-path threshold u_c=2 is different."""
    a, gam = 0.2, 0.8
    out = load("sim", {})
    for al in alphas:
        if str(al) in out:
            continue
        rng = np.random.default_rng(seed)
        s = np.array([al, 2 * al])[:, None]
        gr = np.ones((2, runs))
        gf = np.ones((2, runs))
        cnt = np.zeros((2, len(us)))
        n = 0
        for t in range(T):
            Z = rng.choice([-1.0, 1.0], size=runs)
            gr += s * (a + Z - gr + gam * np.maximum(gr, 0))
            gf += s * (a + Z - a * gf)
            if t >= burn and t % 4 == 0:
                for j, u in enumerate(us):
                    cnt[0, j] += np.sum((1 + u) * gr[0] - u * gr[1] < 0)
                    cnt[1, j] += np.sum((1 + u) * gf[0] - u * gf[1] < 0)
                n += runs
        out[str(al)] = {str(u): {"real": cnt[0, j] / n, "frozen": cnt[1, j] / n} for j, u in enumerate(us)}
        print(f"alpha = {al}: " + "  ".join(f"u={u}: {cnt[0, j] / n:.3e}/{cnt[1, j] / n:.3e} = {cnt[0, j] / max(cnt[1, j], 1):.3f}" for j, u in enumerate(us)), flush=True)
        save("sim", out)
    al = sorted([float(k) for k in out], reverse=True)
    for u in us:
        lr = [np.log(out[str(x)][str(u)]["real"] / out[str(x)][str(u)]["frozen"]) for x in al]
        print(f"u = {u}: slopes of log(P_real / P_frozen) in 1/alpha: " + ", ".join(f"{(lr[i + 1] - lr[i]) / (1 / al[i + 1] - 1 / al[i]):+.4f}" for i in range(len(al) - 1)))


def binary_rates(us=(0.25, 0.5, 1.0, 1.5, 2.5, 3.0)):
    """Numerical rate candidates for fair signs, gamma=.8, r=1, c=2 at the simulated weights."""
    out = load("binary_rates", {})
    for u in us:
        if str(u) in out:
            continue
        F = OneState(0.0, 2.0, u, a=0.2, noise="binary").rate()[0]
        R = OneState(4.0, 2.0, u, a=0.2, noise="binary").rate()[0]
        out[str(u)] = {"frozen": F, "real": R}
        print(f"u = {u}: frozen {F:.5f}, real {R:.5f}, difference {F - R:+.5f}", flush=True)
        save("binary_rates", out)


def threshold(c=2.0, gams=(0.2, 0.5, 0.8, 0.95)):
    """largest weight (in units of the RR weight) where the real exponent is below the frozen one, by bisection"""
    zs = np.linspace(0, 1, 20001)

    def dips(u):                                            # does the frozen optimal path leave the region ?
        return min(D_first(c, u / (c - 1))[3:]) < 0
    lo, hi = 1.0, 8.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dips(mid) else (lo, mid)
    out = {"u_c": 0.5 * (lo + hi)}
    print(f"c = {c}: u_c = {out['u_c']:.6f} (first order)", flush=True)
    for gam in gams:
        lo, hi = out["u_c"], out["u_c"] + 1.5
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            m = OneState(gam / (1 - gam), c, mid / (c - 1))
            if m.frozen_gauss() - m.rate()[0] > 1e-7:
                lo = mid
            else:
                hi = mid
        out[str(gam)] = [lo, hi]
        print(f"   gamma = {gam}: the difference stops between u = {lo:.4f} and {hi:.4f}", flush=True)
        save(f"threshold_c{c}", out)


if __name__ == "__main__":
    if sys.argv[1] == "diagram" and len(sys.argv) > 2:
        diagram([float(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "threshold":
        threshold(*[float(x) for x in sys.argv[2:3]])
    else:
        {"check": check, "example": example, "first": first, "diagram": diagram, "sim": sim, "binary_rates": binary_rates}[sys.argv[1]]()

