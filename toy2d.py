# The smallest model where the max changes the exponent (THEORY.md, section 5).
#
# One state, two actions.  A: stays with probability q (reward rL) or stops (reward rE).
#                          B: stops at once with reward b, so Q_B = b, no noise.
# Real update of Q_A when it stays:   rL + gamma * max(Q_A, b) - Q_A
# Frozen policy:                      rL + gamma * Q_A - Q_A
# Two learners (steps alpha and c alpha) on the same samples, read-out
#     (1 + w) (Q1 - b) - w (Q2 - b) <= 0   =  wrong decision.
# The joint system has only 2 dimensions, so the optimal paths that leave q* depend on one angle
# only, and I can scan all the angles and zoom on the best ones. It is a much wider search than a
# boundary value solver started from one guess, but it is not a certificate: finite number of
# angles, finite time, cut-offs. A path found this way gives a candidate for an upper bound, the
# lower bound for the frozen model needs something else (function `certify`).
#
# fan : I(w) for the frozen and the real model
# sim : the two algorithms with the same random numbers
#
# python toy2d.py fan | sim | plot

import json
import os
import sys
import time

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.join(HERE, "results", "toy2d_results.json")

Q, GAM, RL, RE, C = 0.5, 0.8, 0.0, 10.0, 2.0
QS = (Q * RL + (1 - Q) * RE) / (1 - GAM * Q)       # Q_A* = 8.333
DELTA = 1.5                                        # gap Q_A* - b
B = QS - DELTA
RHO_L, RHO_E = RL + GAM * QS - QS, RE - QS         # -1.667 (staying is bad), +1.667
UGRID = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]


def save(key, val):
    d = json.load(open(F)) if os.path.exists(F) else {}
    d[key] = val
    with open(F, "w") as fh:
        json.dump(d, fh, indent=1)


def zL(x, real, tau):
    """target minus Q when the learner stays, x = Q - Q*; and its derivative"""
    if not real:
        return RHO_L - (1 - GAM) * x, -(1 - GAM) + 0 * x
    sg = 1 / (1 + np.exp(-np.clip((x + DELTA) / tau, -60, 60)))        # 1 if Q > b
    m = -DELTA + tau * np.logaddexp(0.0, (x + DELTA) / tau)            # max(Q, b) - Q*
    return RHO_L - x + GAM * m, -1 + GAM * sg


def sigma():
    a = 0.5 * (1 - GAM * Q)
    s2 = Q * RHO_L ** 2 + (1 - Q) * RHO_E ** 2
    A = np.diag([a, C * a])
    G = 0.5 * s2 * np.array([[1, C], [C, C * C]])
    return solve_continuous_lyapunov(A, G)


def rhs_vec(y, real, tau):
    x1, x2, p1, p2 = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
    l1, d1 = zL(x1, real, tau)
    l2, d2 = zL(x2, real, tau)
    e1, e2 = RHO_E - x1, RHO_E - x2
    aL, aE = p1 * l1 + C * p2 * l2, p1 * e1 + C * p2 * e2
    mx = np.maximum(np.maximum(aL, aE), 0.0)
    wL, wE, w0 = 0.5 * Q * np.exp(aL - mx), 0.5 * (1 - Q) * np.exp(aE - mx), 0.5 * np.exp(-mx)
    Z = wL + wE + w0
    Hval = np.log(Z) + mx
    wL, wE = wL / Z, wE / Z
    Hp1, Hp2 = wL * l1 + wE * e1, C * (wL * l2 + wE * e2)
    Hx1, Hx2 = wL * p1 * d1 - wE * p1, C * (wL * p2 * d2 - wE * p2)
    # cost: dS = p.dx - H dt. H is constant along a path and it is not exactly 0, because the start
    # p = Sigma^-1 x is only the Gaussian approximation of the unstable manifold (H ~ 1e-5 there)
    return np.stack([Hp1, Hp2, -Hx1, -Hx2, p1 * Hp1 + p2 * Hp2 - Hval], axis=1)


def fan(real, tau=0.01, n_angles=2880, eps=0.02, tmax=150.0, dt=0.004):
    """all the optimal paths from q* (one angle on a small ellipse), RK4 for all of them together.
    Returns the points (x1, x2, cost). A path is stopped when it leaves the box or when p explodes."""
    S = sigma()
    L = np.linalg.cholesky(S)
    Si = np.linalg.inv(S)
    th = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    x0 = eps * (L @ np.stack([np.cos(th), np.sin(th)])).T
    y = np.concatenate([x0, x0 @ Si.T, np.full((n_angles, 1), eps ** 2 / 2)], axis=1)
    alive = np.ones(n_angles, bool)
    pts = []
    for k in range(int(tmax / dt)):
        ya = y[alive]
        k1 = rhs_vec(ya, real, tau)
        k2 = rhs_vec(ya + 0.5 * dt * k1, real, tau)
        k3 = rhs_vec(ya + 0.5 * dt * k2, real, tau)
        k4 = rhs_vec(ya + dt * k3, real, tau)
        y[alive] = ya + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        alive &= (np.abs(y[:, 0]) < 6 * DELTA) & (np.abs(y[:, 1]) < 6 * DELTA) & (np.abs(y[:, 2:4]).max(axis=1) < 50)
        if k % 2 == 0:
            pts.append(y[alive][:, [0, 1, 4]].copy())
        if not alive.any():
            break
    return np.concatenate(pts)


def cross_cost(th, w, real, tau=0.01, eps=0.02, tmax=200.0, dt=0.004):
    """for each start angle: cost of the optimal path when it first enters the error set of the
    weight w (inf if it never does)"""
    S = sigma()
    L = np.linalg.cholesky(S)
    Si = np.linalg.inv(S)
    th = np.atleast_1d(th)
    x0 = eps * (L @ np.stack([np.cos(th), np.sin(th)])).T
    y = np.concatenate([x0, x0 @ Si.T, np.full((len(th), 1), eps ** 2 / 2)], axis=1)
    cost = np.full(len(th), np.inf)
    alive = np.ones(len(th), bool)
    h = lambda yy: (1 + w) * (DELTA + yy[:, 0]) - w * (DELTA + yy[:, 1])
    for k in range(int(tmax / dt)):
        ya = y[alive]
        k1 = rhs_vec(ya, real, tau)
        k2 = rhs_vec(ya + 0.5 * dt * k1, real, tau)
        k3 = rhs_vec(ya + 0.5 * dt * k2, real, tau)
        k4 = rhs_vec(ya + dt * k3, real, tau)
        yn = ya + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        h0, h1 = h(ya), h(yn)
        hit = h1 <= 0
        idx = np.where(alive)[0]
        fr = np.where(hit, h0 / np.where(hit, h0 - h1, 1.0), 0.0)        # linear interpolation inside the step
        cost[idx[hit]] = (ya[:, 4] + fr * (yn[:, 4] - ya[:, 4]))[hit]
        y[alive] = yn
        dead = hit | (np.abs(yn[:, 0]) > 8 * DELTA) | (np.abs(yn[:, 1]) > 8 * DELTA) | (np.abs(yn[:, 2:4]).max(axis=1) > 200)
        alive[idx[dead]] = False
        if not alive.any():
            break
    return cost


def rate_shoot(w, real, n=3000, zooms=7, full=False, **kw):
    """smallest cost over the start angle: coarse scan, then zoom on the 6 best local minima.
    It is a wide search, not a certificate: a very narrow branch can still be missed."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = cross_cost(th, w, real, **kw)
    order = [i for i in np.argsort(c) if np.isfinite(c[i]) and c[i] <= c[(i - 1) % n] and c[i] <= c[(i + 1) % n]][:6]
    best = np.inf
    for i in order:
        lo, hi, cb, tb = th[i] - 2 * np.pi / n, th[i] + 2 * np.pi / n, c[i], th[i]
        for _ in range(zooms):
            tt = np.linspace(lo, hi, 81)
            cc = cross_cost(tt, w, real, **kw)
            j = int(np.argmin(cc))
            if cc[j] < cb:
                cb, tb = cc[j], tt[j]
            lo, hi = tt[max(j - 1, 0)], tt[min(j + 1, 80)]
        if cb < best:
            best, best_th = cb, tb
    return (float(best), float(best_th), len(order)) if full else float(best)


def run_fan():
    S = sigma()
    res = {"delta": DELTA, "c": C, "u": UGRID, "sigma": S.tolist(), "frozen": [], "real": [], "gauss": []}
    t0 = time.time()
    for u in UGRID:
        w = u / (C - 1)
        a = np.array([1 + w, -w])
        res["gauss"].append(float(DELTA ** 2 / (2 * a @ S @ a)))
        for name, real in (("frozen", False), ("real", True)):
            res[name].append(rate_shoot(w, real))
        print(f"u = {u}: Gaussian {res['gauss'][-1]:.4f}  frozen {res['frozen'][-1]:.4f}  real {res['real'][-1]:.4f}   "
              f"({time.time() - t0:.0f}s)", flush=True)
        save("fan", res)


def sim(alphas=(0.2, 0.15, 0.1, 0.07, 0.05), runs=20000, T=400_000, seed=3):
    """real and frozen two-learner Q-learning on the same samples"""
    U = np.array(UGRID)
    out = {"u": UGRID, "alphas": list(alphas), "runs": runs, "T": T}
    for a in alphas:
        rng = np.random.default_rng(seed)
        Qr = np.full((2, runs), QS)      # real: learner 1, learner 2
        Qf = np.full((2, runs), QS)      # frozen
        st = np.array([a, C * a])[:, None]
        wr, wf = np.zeros(len(U)), np.zeros(len(U))
        cnt = 0
        for t in range(T):
            r = rng.random(runs)
            isA = r < 0.5
            loop = r < 0.5 * Q
            tr = np.where(loop, RL + GAM * np.maximum(Qr, B), RE)
            tf = np.where(loop, RL + GAM * Qf, RE)
            Qr += np.where(isA, st * (tr - Qr), 0.0)
            Qf += np.where(isA, st * (tf - Qf), 0.0)
            if t >= 2000 and t % 5 == 0:
                for Qm, acc in ((Qr, wr), (Qf, wf)):
                    g1, g2 = Qm[0] - B, Qm[1] - B
                    acc += ((g1[:, None] + (U / (C - 1))[None, :] * (g1 - g2)[:, None]) <= 0).sum(axis=0)
                cnt += runs
        out[str(a)] = {"real": (wr / cnt).tolist(), "frozen": (wf / cnt).tolist()}
        print(a, "real  ", [f"{v:.2e}" for v in wr / cnt], flush=True)
        print(a, "frozen", [f"{v:.2e}" for v in wf / cnt], flush=True)
        save("sim", out)



def converge():
    """does the rate move when eps, dt, tau or the number of angles change?"""
    out = {}
    cfgs = {"default": {}, "eps 0.01": {"eps": 0.01}, "dt 0.002": {"dt": 0.002}, "tau 0.003": {"tau": 0.003}}
    for u in (0.0, 0.5, 1.0):
        w = u / (C - 1)
        for name, real in (("frozen", False), ("real", True)):
            row = {k: rate_shoot(w, real, **kw) for k, kw in cfgs.items()}
            I, th, nloc = rate_shoot(w, real, n=9000, full=True)
            row["9000 angles"], row["local minima kept"] = I, nloc
            out[f"u={u} {name}"] = row
            print(f"u = {u} {name}:", {k: round(v, 5) for k, v in row.items()}, flush=True)
            save("converge", out)



# ---------------------------------------------------------------------------------------------
# certificate of a strict gap  I_real(w) < I_frozen(w)   (THEORY.md, section 5)

P0 = np.array([0.5 * Q, 0.5 * (1 - Q), 0.5])       # loop, exit, the other pair is sampled


def control_of_path(th, w, tau=0.003, eps=0.02, dt=0.002, tmax=200.0, margin=0.03):
    """the tilted probabilities (loop, exit) along the optimal path of the REAL model started at angle th.
    The path is followed a little after the error line (margin), so that the replay with the exact
    dynamics, which is not exactly on the same path, still crosses the line."""
    S = sigma()
    L = np.linalg.cholesky(S)
    x0 = eps * L @ np.array([np.cos(th), np.sin(th)])
    y = np.concatenate([x0, np.linalg.solve(S, x0), [eps ** 2 / 2]])[None]
    ts, pis = [], []
    for k in range(int(tmax / dt)):
        x1, x2, p1, p2 = y[0, :4]
        l1, l2 = zL(x1, True, tau)[0], zL(x2, True, tau)[0]
        e1, e2 = RHO_E - x1, RHO_E - x2
        a = np.array([p1 * l1 + C * p2 * l2, p1 * e1 + C * p2 * e2, 0.0])
        pi = P0 * np.exp(a - a.max())
        pi /= pi.sum()
        ts.append(k * dt)
        pis.append(pi[:2])
        if (1 + w) * (DELTA + x1) - w * (DELTA + x2) <= -margin:
            break
        k1 = rhs_vec(y, True, tau)
        k2 = rhs_vec(y + 0.5 * dt * k1, True, tau)
        k3 = rhs_vec(y + 0.5 * dt * k2, True, tau)
        k4 = rhs_vec(y + dt * k3, True, tau)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(pis)


def upper_bound_real(w, ts, pis, dt=0.001, extra=30.0):
    """Follow the control (ts, pis) with the EXACT real dynamics (true max, no smoothing), starting
    exactly at q*. The cost of a controlled path is the integral of KL(pi_t | p0). If the path enters
    the error set, this is an upper bound of I_real(w), whatever the control is."""
    def f(x, t):
        pL, pE = np.interp(t, ts, pis[:, 0]), np.interp(t, ts, pis[:, 1])
        lz = RL + GAM * np.maximum(QS + x, B) - (QS + x)
        ez = RE - (QS + x)
        v = pL * lz + pE * ez
        p3 = np.array([pL, pE, 1 - pL - pE])
        return np.array([v[0], C * v[1]]), float(np.sum(p3 * np.log(p3 / P0)))

    x, cost, t = np.zeros(2), 0.0, 0.0
    h = lambda xx: (1 + w) * (DELTA + xx[0]) - w * (DELTA + xx[1])
    while t < ts[-1] + extra:
        v1, c1 = f(x, t)
        v2, c2 = f(x + 0.5 * dt * v1, t + 0.5 * dt)
        v3, c3 = f(x + 0.5 * dt * v2, t + 0.5 * dt)
        v4, c4 = f(x + dt * v3, t + dt)
        xn = x + dt / 6 * (v1 + 2 * v2 + 2 * v3 + v4)
        cn = cost + dt / 6 * (c1 + 2 * c2 + 2 * c3 + c4)
        if h(xn) <= 0:
            return cn, xn, t + dt          # the whole last step is counted, so it is on the safe side
        x, cost, t = xn, cn, t + dt
    return None, x, t


def H_frozen(x, p):
    l1, l2 = RHO_L - (1 - GAM) * x[..., 0], RHO_L - (1 - GAM) * x[..., 1]
    e1, e2 = RHO_E - x[..., 0], RHO_E - x[..., 1]
    aL = p[..., 0] * l1 + C * p[..., 1] * l2
    aE = p[..., 0] * e1 + C * p[..., 1] * e2
    return np.logaddexp(np.log(0.5), np.logaddexp(np.log(0.5 * Q) + aL, np.log(0.5 * (1 - Q)) + aE))


def _grid(R, m):
    g = np.linspace(-R, R, m)
    return np.meshgrid(g, g, indexing="ij")


def _W(par, X1, X2):
    """W = quadratic + cubic, and its gradient"""
    m11, m12, m22, c1, c2, c3, c4 = par
    W = 0.5 * (m11 * X1 ** 2 + 2 * m12 * X1 * X2 + m22 * X2 ** 2) + c1 * X1 ** 3 + c2 * X1 ** 2 * X2 + c3 * X1 * X2 ** 2 + c4 * X2 ** 3
    d1 = m11 * X1 + m12 * X2 + 3 * c1 * X1 ** 2 + 2 * c2 * X1 * X2 + c3 * X2 ** 2
    d2 = m12 * X1 + m22 * X2 + c2 * X1 ** 2 + 2 * c3 * X1 * X2 + 3 * c4 * X2 ** 2
    return W, d1, d2


def _check(par, w, X1, X2, r_in=0.0):
    """ell = min of W on the error set and on the border of the box; sup of H(x, grad W) on {W < ell}"""
    W, d1, d2 = _W(par, X1, X2)
    h = (1 + w) * (DELTA + X1) - w * (DELTA + X2)
    bd = np.zeros_like(W, bool)
    bd[0, :] = bd[-1, :] = bd[:, 0] = bd[:, -1] = True
    ell = min(W[h <= 0].min(), W[bd].min())
    reg = (W < ell) & (X1 ** 2 + X2 ** 2 >= r_in ** 2)
    H = H_frozen(np.stack([X1, X2], -1), np.stack([d1, d2], -1))
    return float(ell), float(H[reg].max()), float(W[W < ell].min())


def lower_bound_frozen(w, R=4.0, scale=0.98):
    """A lower bound for the frozen rate that does not depend on finding the optimal path.
    If W(q*) = 0, W >= 0 and H_frozen(x, grad W(x)) <= 0 on the region {W < ell} inside a box, where
    ell = min(W on the error set, W on the border of the box), then L_frozen(x, v) >= grad W . v on
    this region, and every path from q* to the error set costs at least ell.
    W is a polynomial of degree 3 found by a search (Nelder-Mead), then scaled by 0.98 (this keeps
    H <= 0 because H is convex in p and H(x, 0) = 0) and checked on a 1001 x 1001 grid.
    The check on a grid is not a proof, see `margin` in the output."""
    from scipy.optimize import minimize
    S = sigma()
    Si = np.linalg.inv(S)
    X1, X2 = _grid(R, 161)
    best = None
    for th0 in (0.45, 0.6):
        x0 = np.array([th0 * Si[0, 0], th0 * Si[0, 1], th0 * Si[1, 1], 0, 0, 0, 0])

        def obj(par):
            ell, sH, wmin = _check(par, w, X1, X2)
            return -ell + 200 * max(sH, 0) + 200 * max(-wmin, 0)
        r = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-8, "adaptive": True})
        r = minimize(obj, r.x, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-9, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    par = scale * best.x
    X1f, X2f = _grid(R, 1001)
    ell, sH, wmin = _check(par, w, X1f, X2f)
    _, sH_out, _ = _check(par, w, X1f, X2f, r_in=0.3)
    # near q*: H(x, M x) ~ x' Qf x with Qf = -M A + M G M / 2, it has to be negative definite
    a = 0.5 * (1 - GAM * Q)
    A = np.diag([a, C * a])
    s2 = Q * RHO_L ** 2 + (1 - Q) * RHO_E ** 2
    Gm = 0.5 * s2 * np.array([[1, C], [C, C * C]])
    M = np.array([[par[0], par[1]], [par[1], par[2]]])
    Qf = -M @ A + 0.5 * M @ Gm @ M
    ev = np.linalg.eigvalsh(0.5 * (Qf + Qf.T))
    return {"W": par.tolist(), "box": R, "bound": ell, "sup_H_region": sH, "sup_H_outside_radius_0.3": sH_out,
            "min_W_region": wmin, "quadratic_form_at_0_eigenvalues": ev.tolist(), "mesh": 2 * R / 1000}


def certify(us=(1.0, 0.8, 0.6, 0.4, 0.2)):
    """lower bound of the frozen rate (subsolution checked on a grid) against the rate found by the
    search for the real model. The real number is a candidate upper bound, not a certified one: I
    tried to replay the path with the exact dynamics starting exactly at q* (functions
    control_of_path and upper_bound_real) and the replayed path did not reach the error set, so this
    part is not done. The clean strict separation is in separation_check.py (another construction)."""
    out = {}
    for u in us:
        w = u / (C - 1)
        I_real = rate_shoot(w, True, tau=0.003)
        I_frozen = rate_shoot(w, False)
        lb = lower_bound_frozen(w)
        out[str(u)] = {"I_real_search": I_real, "I_frozen_search": I_frozen, "lower_bound_frozen": lb}
        print(f"u = {u}: real (search) {I_real:.4f} | frozen: search {I_frozen:.4f}, lower bound {lb['bound']:.4f} "
              f"(sup H on the region {lb['sup_H_region']:.1e}, away from q* {lb['sup_H_outside_radius_0.3']:.1e}, quadratic form at q* "
              f"{np.round(lb['quadratic_form_at_0_eigenvalues'], 4)})", flush=True)
        save("certify", out)


if __name__ == "__main__":
    {"fan": run_fan, "sim": sim, "converge": converge, "certify": certify}[sys.argv[1]]()
