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
# python toy2d.py fan | sim | converge | certify | replay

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
    best, best_th = np.inf, None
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
    if full and best_th is None:
        raise RuntimeError("no crossing found in the shooting search; increase the search domain")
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
# Numerical evidence for a strict gap (not an interval certificate; THEORY.md, section 5).

P0 = np.array([0.5 * Q, 0.5 * (1 - Q), 0.5])       # loop, exit, the other pair is sampled


def control_of_path(th, w, tau=0.003, eps=0.02, dt=0.002, tmax=120.0, margin=0.0):
    """Extract a candidate control, stopping at crossing or a near-boundary grazing minimum.

    Extending the Hamiltonian path until a fixed negative margin fails at a tangency: it can
    turn back and eventually diverge. Exact-q* feasibility is checked separately by replay.
    """
    S = sigma()
    L = np.linalg.cholesky(S)
    x0 = eps * L @ np.array([np.cos(th), np.sin(th)])
    y = np.concatenate([x0, np.linalg.solve(S, x0), [eps ** 2 / 2]])[None]
    ts, pis, gaps = [], [], []
    for k in range(int(tmax / dt)):
        x1, x2, p1, p2 = y[0, :4]
        l1, l2 = zL(x1, True, tau)[0], zL(x2, True, tau)[0]
        e1, e2 = RHO_E - x1, RHO_E - x2
        a = np.array([p1 * l1 + C * p2 * l2, p1 * e1 + C * p2 * e2, 0.0])
        pi = P0 * np.exp(a - a.max())
        pi /= pi.sum()
        ts.append(k * dt)
        pis.append(pi[:2])
        h = (1 + w) * (DELTA + x1) - w * (DELTA + x2)
        gaps.append(h)
        if h <= -margin:
            break
        if len(gaps)>3 and min(gaps)<.05 and h>min(gaps)+1e-5:
            # Keep only the near-boundary prefix; baseline recovery is handled by the replay.
            end=int(np.argmin(gaps))+1
            ts,pis=ts[:end],pis[:end]
            break
        if max(abs(x1),abs(x2))>8*DELTA or max(abs(p1),abs(p2))>100:
            raise RuntimeError("candidate Hamiltonian path diverged before approaching the error set")
        k1 = rhs_vec(y, True, tau)
        k2 = rhs_vec(y + 0.5 * dt * k1, True, tau)
        k3 = rhs_vec(y + 0.5 * dt * k2, True, tau)
        k4 = rhs_vec(y + dt * k3, True, tau)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(pis)


def upper_bound_real(w, ts, pis, dt=0.001, extra=30.0):
    """Compatibility wrapper for numerical exact-max replay; not an interval-certified bound."""
    from replay_controls import replay_control
    row=replay_control(w,ts,pis,margin=1e-6,extra=extra,max_step=dt)
    cost=row["cost"] if row["status"]=="numerical_feasible_path" else None
    return cost,np.array(row["learner_gaps"])-DELTA,row["time"]


def repair_replay(w, th, margin=.005, strengths=(1.,1.002,1.005,1.01,1.02,1.05), **kw):
    """Strengthen a finite candidate's log tilt; charge its actual KL cost from exact q*."""
    from replay_controls import amplify_control, fixed_step_endpoint, replay_control
    ts,pis=control_of_path(th,w,**kw)
    # Save/replay the same manageable knot sequence, rather than a hidden higher-resolution one.
    keep=np.unique(np.r_[np.arange(0,len(ts),5),len(ts)-1])
    ts,pis=ts[keep],pis[keep]
    attempts=[]
    for strength in strengths:
        p=amplify_control(ts,pis,P0,strength)
        row=replay_control(w,ts,p,margin=margin)
        attempts.append({"strength":strength,**row})
        if row["status"]=="numerical_feasible_path":
            checks=[fixed_step_endpoint(w,ts,p,row["time"],dt) for dt in (.004,.002,.001)]
            if not all(c["terminal_gap"] < -margin/2 for c in checks):
                raise RuntimeError("independent RK4 replay did not confirm the strict negative margin")
            return {"scope":"numerical feasible action, not a certified frozen-model separation",
                    "w":w,"u":w*(C-1),"angle":th,"extraction":kw,"initial_point":"exact q*",
                    "selected_strength":strength,"attempts":attempts,"verification":checks,
                    "control_knots":np.column_stack((ts,p)).tolist()}
    raise RuntimeError("control strengthening failed to reach a strict error margin")


def run_replay_cli(args):
    import argparse
    from result_io import atomic_json
    parser=argparse.ArgumentParser(description="Exact-q* control repair for the random-transition toy")
    parser.add_argument("--u",type=float,default=1.)
    parser.add_argument("--angle",type=float)
    parser.add_argument("--output",default="results/toy2d_replay.json")
    options=parser.parse_args(args);w=options.u/(C-1)
    search={"n":480,"zooms":4,"tau":.003,"dt":.004,"tmax":150.}
    if options.angle is None:
        action,angle,nlocal=rate_shoot(w,True,full=True,**search)
    else:
        angle=options.angle;action=None;nlocal=None
    result=repair_replay(w,angle,tau=.003,dt=.002,tmax=120.)
    result["search"]={"config":search,"action":action,"local_minima":nlocal}
    atomic_json(options.output,result)
    last=result["attempts"][-1]
    print(f"u={options.u}: strength={result['selected_strength']}, actual replay cost={last['cost']:.9f}, "
          f"terminal gap={last['terminal_gap']:.6f}; saved {options.output}")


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
    search for the real model, plus a feasible strengthened exact-q* replay. These are numerical
    checks, not a certificate: in particular the frozen subsolution is checked only on a grid.
    The algebraically certified strict separation is in separation_check.py (another model)."""
    out = {}
    for u in us:
        w = u / (C - 1)
        I_real,th,_ = rate_shoot(w, True, tau=0.003,full=True)
        I_frozen = rate_shoot(w, False)
        lb = lower_bound_frozen(w)
        try:
            replay=repair_replay(w,th,tau=.003,dt=.002)
        except RuntimeError as error:
            replay={"status":"failed","reason":str(error)}
        out[str(u)] = {"I_real_search": I_real, "I_frozen_search": I_frozen,
                       "lower_bound_frozen": lb,"replay":replay,"certified":False}
        print(f"u = {u}: real (search) {I_real:.4f} | frozen: search {I_frozen:.4f}, lower bound {lb['bound']:.4f} "
              f"(sup H on the region {lb['sup_H_region']:.1e}, away from q* {lb['sup_H_outside_radius_0.3']:.1e}, quadratic form at q* "
              f"{np.round(lb['quadratic_form_at_0_eigenvalues'], 4)})", flush=True)
        save("certify", out)


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="replay":
        run_replay_cli(sys.argv[2:])
    else:
        {"fan": run_fan, "sim": sim, "converge": converge, "certify": certify}[sys.argv[1]]()

