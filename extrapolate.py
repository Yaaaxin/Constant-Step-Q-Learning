# Extrapolation designed for decisions.
#
# Richardson-Romberg takes 2 Q_alpha - Q_2alpha because this cancels the bias of the VALUES.
# But the decision error is exp(-I / alpha), so for decisions the natural thing is to choose the
# combination that makes the rate I as big as possible:
#       Q_w = Q_alpha + w (Q_alpha - Q_2alpha)          w = 0: plain,  w = 1: Richardson-Romberg
# Q_2alpha is run on the same trajectory, so it costs no extra sample. It works like a control
# variate for the bad luck of Q_alpha.
#
# rate : exact rate I(w) and Gaussian rate for a grid of w (one trajectory, uniform actions,
#        student dilemma, 14-dim model of rr.py)
# sim  : real Q-learning, P(wrong decision in state 1) for all the w at the same time
# pred : prediction at finite alpha (exact mean and variance + exact rate) for a few w
#
# python extrapolate.py rate | sim | pred | plot

import json
import os
import sys
import time

import numpy as np
from scipy.stats import norm

import pilot as P
import rate as R
import rate_markov as RM
import rr as RR

F = os.path.join(P.RES, "extrapolate_results.json")
WGRID = [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]   # first simulation (c = 2)
UGRID = [0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5]                   # u = w (c - 1)
I1W, I1R = P.idx(1, "W"), P.idx(1, "R")


def load():
    return json.load(open(F)) if os.path.exists(F) else {}


def save(key, val):
    d = load()
    d[key] = val
    with open(F, "w") as fh:
        json.dump(d, fh, indent=1)


def direction(w):
    return np.concatenate([(1 + w) * R.D, -w * R.D])


def rate(ratios=(2.0, 1.5, 1.2)):
    """exact rate on a grid of w for each step ratio c. The grid is in units of the bias-cancelling
    weight 1 / (c - 1), so u = w (c - 1) = 1 is always Richardson-Romberg."""
    out = load().get("rate", {})
    t0 = time.time()
    for c in ratios:
        jm = RR.JointModel(c)
        key = str(c)
        out.setdefault(key, {})
        a, b = np.concatenate([R.D, 0 * R.D]), np.concatenate([R.D, -R.D])
        out[key]["w_gauss_opt"] = float(-(a @ jm.SIG @ b) / (b @ jm.SIG @ b))
        for u in UGRID:
            if str(u) in out[key]:
                continue
            w = u / (c - 1)
            Dv = direction(w)
            c2 = float(Dv @ jm.SIG @ Dv)
            try:
                I = jm.instanton(Dv, -R.GAP)[0]
            except Exception as ex:   # noqa
                print(c, u, "failed", ex, flush=True)
                I = None
            out[key][str(u)] = {"w": w, "c2": c2, "I_gauss": R.GAP ** 2 / (2 * c2), "I": I}
            print(f"c = {c}, u = {u:5.2f} (w = {w:6.3f}): Gaussian rate {R.GAP ** 2 / (2 * c2):.4f}   exact rate {I}   "
                  f"({time.time() - t0:.0f}s)", flush=True)
            save("rate", out)


def sim(alphas=(0.2, 0.1, 0.07, 0.05), runs=400, T=2_500_000, burn=100_000, seed=7):
    """one trajectory (uniform actions) drives Q_alpha and Q_2alpha, real Q-learning with the max"""
    rng = np.random.default_rng(seed)
    al = np.repeat(np.asarray(alphas, float), runs)
    nr = len(al)
    rows = np.arange(nr)
    Qa = np.tile(P.q_star, (nr, 1))
    Qb = Qa.copy()
    W = np.array(WGRID)
    wrong = np.zeros((nr, len(W)))
    mom = np.zeros((nr, 5))      # gA, gB, gA^2, gB^2, gA gB
    s = rng.integers(1, 5, size=nr)
    cnt = 0
    t0 = time.time()
    for t in range(T):
        x = (s - 1) * 2 + rng.integers(2, size=nr)
        k = (rng.random(nr) >= P.P1[x]).astype(int)
        s2 = P.NEXT[x, k]
        r = P.REW[x, k]
        base = np.clip((s2 - 1) * 2, 0, 6)
        ab = P.ABS[s2]
        for Q, step in ((Qa, al), (Qb, 2 * al)):
            vmax = np.where(ab, 0.0, np.maximum(Q[rows, base], Q[rows, base + 1]))
            Q[rows, x] += step * (r + P.GAMMA * vmax - Q[rows, x])
        s = np.where(ab, rng.integers(1, 5, size=nr), s2)
        if t >= burn and t % 10 == 0:
            gA = Qa[:, I1W] - Qa[:, I1R]
            gB = Qb[:, I1W] - Qb[:, I1R]
            wrong += (gA[:, None] + W[None, :] * (gA - gB)[:, None]) < 0
            mom += np.stack([gA, gB, gA * gA, gB * gB, gA * gB], axis=1)
            cnt += 1
        if t % 500_000 == 0:
            print(t, f"{time.time() - t0:.0f}s", flush=True)
    out = {}
    for j, a in enumerate(alphas):
        sl = slice(j * runs, (j + 1) * runs)
        p = wrong[sl] / cnt
        m = mom[sl].mean(axis=0) / cnt
        out[str(a)] = {"p_wrong": p.mean(axis=0).tolist(), "se": (p.std(axis=0, ddof=1) / np.sqrt(runs)).tolist(),
                       "mean_gA": m[0], "mean_gB": m[1], "var_gA": m[2] - m[0] ** 2, "var_gB": m[3] - m[1] ** 2,
                       "cov": m[4] - m[0] * m[1]}
        print(a, [f"{v:.2e}" for v in out[str(a)]["p_wrong"]], flush=True)
    save("sim", {"w": WGRID, "runs": runs, "T": T, "res": out})


def sim2(alphas=(0.15, 0.1, 0.07, 0.05), ratios=(1.2, 1.5, 2.0), runs=400, T=2_500_000, burn=100_000, seed=8, frozen=False):
    """same as sim, but with several second learners (steps c * alpha) on the same trajectory,
    and the weights on the grid u = w (c - 1).
    frozen=True: the learners bootstrap on Q(s', pi*(s')) instead of the max (the linearised
    recursion). Same seed, so exactly the same trajectory and the same noise as the real one."""
    rng = np.random.default_rng(seed)
    ystar = np.clip((P.NEXT - 1) * 2, 0, 6) + np.array(P.opt)[np.clip(P.NEXT - 1, 0, 3)]   # pair (s', pi*(s'))
    al = np.repeat(np.asarray(alphas, float), runs)
    nr = len(al)
    rows = np.arange(nr)
    Q0 = np.tile(P.q_star, (nr, 1))
    Qc = [Q0.copy() for _ in ratios]
    U = np.array(UGRID)
    wrong = np.zeros((len(ratios), nr, len(U)))
    s = rng.integers(1, 5, size=nr)
    cnt = 0
    t0 = time.time()
    learners = [(Q0, al)] + [(Q, c * al) for Q, c in zip(Qc, ratios)]
    for t in range(T):
        x = (s - 1) * 2 + rng.integers(2, size=nr)
        k = (rng.random(nr) >= P.P1[x]).astype(int)
        s2 = P.NEXT[x, k]
        r = P.REW[x, k]
        base = np.clip((s2 - 1) * 2, 0, 6)
        ab = P.ABS[s2]
        yy = ystar[x, k]
        for Q, step in learners:
            if frozen:
                vmax = np.where(ab, 0.0, Q[rows, yy])
            else:
                vmax = np.where(ab, 0.0, np.maximum(Q[rows, base], Q[rows, base + 1]))
            Q[rows, x] += step * (r + P.GAMMA * vmax - Q[rows, x])
        s = np.where(ab, rng.integers(1, 5, size=nr), s2)
        if t >= burn and t % 10 == 0:
            g0 = Q0[:, I1W] - Q0[:, I1R]
            for i, (Q, c) in enumerate(zip(Qc, ratios)):
                gc = Q[:, I1W] - Q[:, I1R]
                wrong[i] += (g0[:, None] + (U / (c - 1))[None, :] * (g0 - gc)[:, None]) < 0
            cnt += 1
        if t % 500_000 == 0:
            print(t, f"{time.time() - t0:.0f}s", flush=True)
    out = {}
    for i, c in enumerate(ratios):
        out[str(c)] = {}
        for j, a in enumerate(alphas):
            p = wrong[i, j * runs:(j + 1) * runs] / cnt
            out[str(c)][str(a)] = {"p_wrong": p.mean(axis=0).tolist(), "se": (p.std(axis=0, ddof=1) / np.sqrt(runs)).tolist()}
            print(c, a, [f"{v:.2e}" for v in out[str(c)][str(a)]["p_wrong"]], flush=True)
    save("sim2_frozen" if frozen else "sim2", {"u": UGRID, "runs": runs, "T": T, "res": out})


def pred(ws=(0.0, 0.5, 1.0, 1.5), alphas=(0.2, 0.1, 0.07, 0.05, 0.03)):
    """finite alpha: exact mean and variance of the combined gap + exact rate (hybrid2 of rate_markov.py)"""
    jm = RR.JointModel()
    Dfull = np.zeros(P.NX)
    Dfull[I1W], Dfull[I1R] = 1, -1
    out = load().get("pred", {})
    levels = -np.array([1, 2, 3, 4, 5, 6, 7])
    moments = {a: RR.exact_joint(a) for a in alphas}
    for w in ws:
        if str(w) in out:
            continue
        Dv = direction(w)
        c2 = float(Dv @ jm.SIG @ Dv)
        curve = jm.rate_curve(Dv, levels)
        cgf = R.CGF(curve, (c2, 0, 0))
        vf = np.concatenate([(1 + w) * Dfull, -w * Dfull])
        out[str(w)] = {}
        for a in alphas:
            mean, C = moments[a]
            k1, k2 = float(vf @ mean), float(vf @ C @ vf)
            try:
                h = RM.hybrid2(a, cgf, c2, k1, k2)
            except Exception:   # noqa
                h = None
            out[str(w)][str(a)] = {"k1": k1, "k2": k2, "gauss": float(norm.cdf(-(R.GAP + k1) / np.sqrt(k2))), "hybrid2": h}
            print(f"w = {w}, alpha = {a}: mean {k1:+.3f} sd {np.sqrt(k2):.3f}  Gaussian {out[str(w)][str(a)]['gauss']:.2e}  "
                  f"with exact rate {h}", flush=True)
        save("pred", out)


if __name__ == "__main__":
    {"rate": rate, "sim": sim, "sim2": sim2, "sim2_frozen": lambda: sim2(frozen=True), "pred": pred}[sys.argv[1]]()
