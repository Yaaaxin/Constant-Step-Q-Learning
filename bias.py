# RQ2: the bias of the gap with Markovian sampling (one trajectory).
#
# In the pilot the mean gap in state 1 was about 5.56 + 5.5 alpha with one trajectory and uniform
# actions, and exactly 5.56 with iid sampling. For the linearised recursion the first moment is
# closed if we keep track of where the chain is: with m(z) = E[delta ; x = z] (z = current pair),
#     m'(z') = sum_{z,k} P(k|z) T(z'|z,k) [ (I - alpha e_z u_zk^T) m(z) + alpha rho_zk e_z pi(z) ]
# so the stationary mean is the solution of a 64 x 64 linear system, for any alpha. No simulation.
#
# With eps-greedy the actions depend on Q, so it is not closed anymore. But near q* the greedy
# action is pi* almost all the time, so I also do the same computation with the behaviour fixed
# to eps-greedy around pi*. What is left is the effect of the moments where the greedy action is
# wrong (the "selection effect" of the proposal).
#
# python bias.py

import json
import os

import numpy as np

import pilot as P
import pilot3 as P3

G = P.GAMMA
NX = P.NX
I1W, I1R = P.idx(1, "W"), P.idx(1, "R")


def behaviour(scheme):
    """b[s-1, a] for the two schemes of the pilot; eps-greedy is taken around pi* (fixed)"""
    b = np.full((4, 2), 0.5)
    if scheme == "egreedy":
        b[:] = P.EPS / 2
        b[np.arange(4), P.opt] += 1 - P.EPS
    return b


def chain(scheme="markov"):
    """outcomes (z, k, prob, y, rho) and T[z, k, z'] for one trajectory"""
    b = behaviour(scheme)
    outs = P3.outcomes_iid()                  # weights are p / NX, we want p
    T = np.zeros((NX, 2, NX))
    rows = []
    kk = {}
    for (w, z, y, rho) in outs:
        k = kk.get(z, 0)
        kk[z] = k + 1
        s2 = P.NEXT[z, k]
        if P.ABS[s2]:
            T[z, k, :] = (b / 4).ravel()   # restart uniformly in {1..4}, then the behaviour
        else:
            T[z, k, P.idx(s2, "R")], T[z, k, P.idx(s2, "W")] = b[s2 - 1]
        rows.append((z, k, w * NX, y, rho))
    return rows, T


def stationary_mean(alpha, scheme="markov"):
    rows, T = chain(scheme)
    # stationary law of the pair chain
    M = np.zeros((NX, NX))
    for (z, k, p, y, rho) in rows:
        M[z] += p * T[z, k]
    w, v = np.linalg.eig(M.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))])
    pi /= pi.sum()
    # unknowns m[z, :] (NX x NX), equation m = Phi(m)
    L = np.eye(NX * NX)
    rhs = np.zeros(NX * NX)
    for (z, k, p, y, rho) in rows:
        u = np.zeros(NX)
        u[z] = 1.0
        if y >= 0:
            u[y] -= G
        B = np.eye(NX) - alpha * np.outer(np.eye(NX)[z], u)
        for z2 in range(NX):
            if T[z, k, z2] == 0:
                continue
            c = p * T[z, k, z2]
            L[z2 * NX:(z2 + 1) * NX, z * NX:(z + 1) * NX] -= c * B
            rhs[z2 * NX + z] += c * alpha * rho * pi[z]
    m = np.linalg.solve(L, rhs).reshape(NX, NX)
    return m.sum(axis=0), pi


def main():
    allsim = json.load(open(os.path.join(P.RES, "pilot_results.json")))["schemes"]
    out = {}
    for scheme in ("markov", "egreedy"):
        sim = allsim[scheme]["sim"]
        out[scheme] = {}
        print(scheme)
        for a in [1e-4, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05]:
            mean, pi = stationary_mean(a, scheme)
            gap = mean[I1W] - mean[I1R]
            meas = sim.get(str(a), {}).get("mean_gap_state1")
            out[scheme][str(a)] = {"mean_delta": mean.tolist(), "gap_bias": float(gap), "B": float(gap / a),
                                   "measured_gap_bias": None if meas is None else float(meas - P.gaps[0])}
            txt = f"  measured (Q-learning) {meas - P.gaps[0]:+.4f}  -> B = {(meas - P.gaps[0]) / a:.2f}" if meas else ""
            print(f"  alpha {a:<7}: exact bias of the gap {gap:+.4f}  B = {gap / a:.3f}{txt}")
    with open(os.path.join(P.RES, "bias_results.json"), "w") as f:
        json.dump(out, f, indent=1)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(P.RES, "bias_results.json")))
    sim = json.load(open(os.path.join(P.RES, "pilot_results.json")))["schemes"]["egreedy"]["sim"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for scheme, col, lab in (("markov", "tab:blue", "uniform actions"), ("egreedy", "tab:green", "eps-greedy")):
        al = sorted(float(a) for a in res[scheme] if float(a) > 1e-3)
        ax[0].plot(al, [res[scheme][str(a)]["B"] for a in al], "-", color=col, label=f"{lab}: exact (linearised)")
        ax[0].plot(al, [res[scheme][str(a)]["measured_gap_bias"] / a for a in al], "o", color=col,
                   label=f"{lab}: Q-learning (measured)")
    ax[0].set_xlabel("alpha")
    ax[0].set_ylabel("bias of the gap / alpha")
    ax[0].set_title("(a) bias of the gap in state 1, one trajectory", fontsize=10)
    ax[0].legend(fontsize=8)
    al = sorted(float(a) for a in sim)
    pw = [sim[str(a)]["p_wrong_state1"] for a in al]
    ex = [res["egreedy"][str(a)]["measured_gap_bias"] - res["egreedy"][str(a)]["gap_bias"] for a in al]
    ax[1].loglog(pw, ex, "o-", color="tab:green")
    for a, x_, y_ in zip(al, pw, ex):
        ax[1].annotate(f"alpha={a}", (x_, y_), fontsize=7, xytext=(4, -10), textcoords="offset points")
    ax[1].set_xlabel("P(greedy action wrong in state 1), eps-greedy")
    ax[1].set_ylabel("extra bias (measured - fixed behaviour)")
    ax[1].set_title("(b) the extra bias of eps-greedy follows the wrong decisions", fontsize=10)
    for a_ in ax:
        a_.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIG, "bias.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "plot" not in sys.argv[1:]:
        main()
    plot()
