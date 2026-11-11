# Pilot, third part (RQ1). The Gaussian gets the variance right but not the decision error.
# Is it the non-Gaussian shape of the stationary law? Plan:
#   1) simulate the LINEARISED recursion (target uses Q(s', pi*(s')) instead of the max).
#      If it gives the same P(wrong) as real Q-learning, the max is not the issue near q*.
#   2) compute EXACTLY the moments of order 2, 3, 4 of the stationary law of the linearised
#      recursion (iid sampling: moment equations are closed and linear), so skewness and kurtosis
#      of the gap come out without any simulation.
#   3) plug the cumulants in a saddlepoint (Lugannani-Rice) approximation and compare.
#
# python pilot3.py        (~8 min, then makes the figure)
# python pilot3.py plot   (only the figure, from results/pilot3_results.json)

import json
import os
import time

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

import pilot as P

NX = P.NX
G = P.GAMMA
I1W, I1R = P.idx(1, "W"), P.idx(1, "R")
D = np.zeros(NX)
D[I1W], D[I1R] = 1.0, -1.0
GAP = P.gaps[0]


def outcomes_iid():
    """list of (weight, x, y, rho): pair x drawn uniformly, next state s' with prob p,
    y = coordinate of (s', pi*(s')) (-1 if absorbing), rho = centred target noise at q*"""
    v_ext = np.zeros(8)
    for s in P.STATES:
        v_ext[s] = P.v_star[s]
    out = []
    for x in range(NX):
        for k in range(2 if P.P1[x] < 1 else 1):
            p = P.P1[x] if k == 0 else 1 - P.P1[x]
            s2 = P.NEXT[x, k]
            rho = P.REW[x, k] + G * v_ext[s2] - P.q_star[x]
            y = -1 if P.ABS[s2] else P.idx(s2, P.ACTS[P.opt[s2 - 1]])
            out.append((p / NX, x, y, rho))
    return out


def exact_moments(alpha, outs):
    """stationary E[delta^(x)k], k = 2, 3, 4, for delta' = B delta + c (iid (B, c)), using E[delta] = 0"""
    n = NX
    Bs, cs, ws = [], [], []
    for (w, x, y, rho) in outs:
        u = np.zeros(n)
        u[x] = 1.0
        if y >= 0:
            u[y] -= G
        B = np.eye(n)
        B[x] -= alpha * u
        c = np.zeros(n)
        c[x] = alpha * rho
        Bs.append(B)
        cs.append(c)
        ws.append(w)

    # order 2
    T2 = sum(w * np.kron(B, B) for w, B in zip(ws, Bs))
    r2 = sum(w * np.kron(c, c) for w, c in zip(ws, cs))
    M2 = np.linalg.solve(np.eye(n ** 2) - T2, r2)
    M2t = M2.reshape(n, n)

    # order 3
    T3 = sum(w * np.kron(np.kron(B, B), B) for w, B in zip(ws, Bs))
    r3 = np.zeros(n ** 3)
    for w, B, c in zip(ws, Bs, cs):
        BB = np.einsum("ia,jb,ab->ij", B, B, M2t)   # B M2 B^T
        r3 += w * (np.einsum("ij,k->ijk", BB, c) + np.einsum("ik,j->ijk", BB, c)
                   + np.einsum("jk,i->ijk", BB, c) + np.einsum("i,j,k->ijk", c, c, c)).ravel()
    M3 = np.linalg.solve(np.eye(n ** 3) - T3, r3)
    M3t = M3.reshape(n, n, n)

    # order 4: only the projection on the gap direction is needed, so use the adjoint
    # d4 . M4 = d4 . (I - T4)^-1 r4 = [(I - T4)^-T d4] . r4
    T4 = np.zeros((n ** 4, n ** 4))
    for w, B in zip(ws, Bs):
        BB = np.kron(B, B)
        T4 += w * np.kron(BB, BB)
    d4 = np.einsum("i,j,k,l->ijkl", D, D, D, D).ravel()
    lam = np.linalg.solve((np.eye(n ** 4) - T4).T, d4).reshape(n, n, n, n)
    del T4
    r4 = 0.0
    for w, B, c in zip(ws, Bs, cs):
        BBB = np.einsum("ia,jb,kc,abc->ijk", B, B, B, M3t)
        BB = np.einsum("ia,jb,ab->ij", B, B, M2t)
        cc = np.outer(c, c)
        t = (np.einsum("ijk,l->ijkl", BBB, c) + np.einsum("ijl,k->ijkl", BBB, c)
             + np.einsum("ikl,j->ijkl", BBB, c) + np.einsum("jkl,i->ijkl", BBB, c))
        t += (np.einsum("ij,kl->ijkl", BB, cc) + np.einsum("ik,jl->ijkl", BB, cc) + np.einsum("il,jk->ijkl", BB, cc)
              + np.einsum("jk,il->ijkl", BB, cc) + np.einsum("jl,ik->ijkl", BB, cc) + np.einsum("kl,ij->ijkl", BB, cc))
        t += np.einsum("i,j,k,l->ijkl", c, c, c, c)
        r4 += w * np.sum(lam * t)
    k2 = D @ M2t @ D
    m3 = np.einsum("ijk,i,j,k->", M3t, D, D, D)
    k4 = r4 - 3 * k2 ** 2
    return float(k2), float(m3), float(k4)


def lugannani_rice(x, k2, k3, k4=0.0):
    """P(X <= x) for a centred X with CGF K(t) = k2 t^2/2 + k3 t^3/6 + k4 t^4/24 (saddlepoint)"""
    K = lambda t: k2 * t ** 2 / 2 + k3 * t ** 3 / 6 + k4 * t ** 4 / 24
    K1 = lambda t: k2 * t + k3 * t ** 2 / 2 + k4 * t ** 3 / 6
    K2 = lambda t: k2 + k3 * t + k4 * t ** 2 / 2
    # saddlepoint t < 0 for x < 0, search on the branch where K2 > 0
    lo = -1e-9
    hi = lo
    while K1(hi) > x and K2(hi) > 0:
        hi *= 2 if hi < -1e-6 else 1e3
        if hi < -1e6:
            return float("nan")
    if K2(hi) <= 0:
        return float("nan")
    t = brentq(lambda s: K1(s) - x, hi, lo)
    w = np.sign(t) * np.sqrt(2 * (t * x - K(t)))
    u = t * np.sqrt(K2(t))
    return float(norm.cdf(w) + norm.pdf(w) * (1 / w - 1 / u))


def simulate_linear(alphas, runs=150, T=1_000_000, burn=100_000, seed=3):
    rng = np.random.default_rng(seed)
    al = np.repeat(np.asarray(alphas, float), runs)
    nr = len(al)
    rows = np.arange(nr)
    Q = np.tile(P.q_star, (nr, 1))
    ycol = np.full((NX, 2), -1)
    for x in range(NX):
        for k in range(2):
            s2 = P.NEXT[x, k]
            if not P.ABS[s2]:
                ycol[x, k] = P.idx(s2, P.ACTS[P.opt[s2 - 1]])
    wrong = np.zeros(nr)
    mom = np.zeros((nr, 4))
    cnt = 0
    for t in range(T):
        x = rng.integers(NX, size=nr)
        k = (rng.random(nr) >= P.P1[x]).astype(int)
        y = ycol[x, k]
        nextv = np.where(y >= 0, Q[rows, np.maximum(y, 0)], 0.0)
        Q[rows, x] += al * (P.REW[x, k] + G * nextv - Q[rows, x])
        if t >= burn and t % 10 == 0:
            g = Q[:, I1W] - Q[:, I1R] - GAP
            wrong += g < -GAP
            mom += np.stack([g, g ** 2, g ** 3, g ** 4], axis=1)
            cnt += 1
    out = {}
    for j, a in enumerate(alphas):
        sl = slice(j * runs, (j + 1) * runs)
        w = wrong[sl] / cnt
        m = mom[sl].mean(axis=0) / cnt
        k2 = m[1] - m[0] ** 2
        k3 = m[2] - 3 * m[1] * m[0] + 2 * m[0] ** 3
        k4 = m[3] - 4 * m[2] * m[0] - 3 * m[1] ** 2 + 12 * m[1] * m[0] ** 2 - 6 * m[0] ** 4
        out[str(a)] = {"p_wrong": float(w.mean()), "se": float(w.std(ddof=1) / np.sqrt(runs)),
                       "mean": float(m[0]), "k2": float(k2), "k3": float(k3), "k4": float(k4)}
    return out


def main():
    alphas = [0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05]
    nonlin = json.load(open(os.path.join(P.RES, "pilot_results.json")))["schemes"]["iid"]["sim"]
    outs = outcomes_iid()
    res = {"alphas": alphas, "exact": {}, "pred": {}}
    for a in alphas:
        t0 = time.time()
        k2, k3, k4 = exact_moments(a, outs)
        res["exact"][str(a)] = {"k2": k2, "k3": k3, "k4": k4, "skew": k3 / k2 ** 1.5, "exkurt": k4 / k2 ** 2}
        res["pred"][str(a)] = {"gauss": float(norm.cdf(-GAP / np.sqrt(k2))),
                               "saddle3": lugannani_rice(-GAP, k2, k3),
                               "saddle4": lugannani_rice(-GAP, k2, k3, k4)}
        print(a, res["exact"][str(a)], res["pred"][str(a)], f"{time.time() - t0:.0f}s", flush=True)
    res["sim_linear"] = simulate_linear(alphas)
    res["sim_nonlinear"] = {str(a): nonlin[str(a)]["p_wrong_state1"] for a in alphas}
    for a in alphas:
        sl = res["sim_linear"][str(a)]
        print(f"alpha={a}: nonlinear {res['sim_nonlinear'][str(a)]:.2e}  linear {sl['p_wrong']:.2e}  "
              f"gauss {res['pred'][str(a)]['gauss']:.2e}  saddle3 {res['pred'][str(a)]['saddle3']:.2e}  "
              f"saddle4 {res['pred'][str(a)]['saddle4']:.2e} | skew sim {sl['k3'] / sl['k2'] ** 1.5:.3f} "
              f"exact {res['exact'][str(a)]['skew']:.3f} | exkurt sim {sl['k4'] / sl['k2'] ** 2:.3f} "
              f"exact {res['exact'][str(a)]['exkurt']:.3f}", flush=True)
    with open(os.path.join(P.RES, "pilot3_results.json"), "w") as f:
        json.dump(res, f, indent=2)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(P.RES, "pilot3_results.json")))
    alphas = res["alphas"]
    sim = json.load(open(os.path.join(P.RES, "pilot_results.json")))["schemes"]["iid"]["sim"]
    inv = 1 / np.array(alphas)
    meas = np.array([sim[str(a)]["p_wrong_state1"] for a in alphas])
    se = np.array([sim[str(a)]["se_state1"] for a in alphas])
    lin = np.array([res["sim_linear"][str(a)]["p_wrong"] for a in alphas])
    lse = np.array([res["sim_linear"][str(a)]["se"] for a in alphas])
    pr = {k: np.array([res["pred"][str(a)][k] for a in alphas]) for k in ("gauss", "saddle3", "saddle4")}

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].errorbar(inv, meas, yerr=2 * se, fmt="o", color="k", label="Q-learning (measured)")
    ax[0].errorbar(inv + 0.25, lin, yerr=2 * lse, fmt="s", mfc="none", color="tab:gray",
                   label="linearised recursion (measured)")
    ax[0].plot(inv, pr["gauss"], "--", color="tab:blue", label="Gaussian, exact variance")
    ax[0].plot(inv, pr["saddle3"], ":", color="tab:orange", label="saddlepoint, exact k2 k3")
    ax[0].plot(inv, pr["saddle4"], "-", color="tab:red", label="saddlepoint, exact k2 k3 k4")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("1 / alpha")
    ax[0].set_ylabel("P(greedy action wrong in state 1)")
    ax[0].set_title("iid sampling: no simulation needed for the red line", fontsize=10)
    ax[0].legend(fontsize=8)
    for k, st, c in (("gauss", "--", "tab:blue"), ("saddle3", ":", "tab:orange"), ("saddle4", "-", "tab:red")):
        ax[1].plot(inv, pr[k] / meas, st, marker="o", color=c, label=k)
    ax[1].axhline(1, color="k", lw=0.8)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("1 / alpha")
    ax[1].set_ylabel("predicted / measured")
    ax[1].set_title("ratio to the measured error", fontsize=10)
    ax[1].legend(fontsize=8)
    for a_ in ax:
        a_.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIG, "pilot3_saddlepoint.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "plot" not in sys.argv[1:]:
        main()
    plot()
