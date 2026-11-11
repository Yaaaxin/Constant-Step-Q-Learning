# Pilot, second part. Two things the first part suggested:
#  (a) at small alpha the Gaussian prediction underestimates the decision error (iid case, where
#      there is no bias). Is the variance wrong, or is it the shape of the tail?
#  (b) with one trajectory, the action gap gets a positive bias ~ alpha * B, which HELPS decisions.
#      Richardson-Romberg (2 Q_alpha - Q_2alpha) removes that bias. Does it make decisions worse?
#
# python pilot2.py   (~4 min)

import json
import os

import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pilot as P

HERE = os.path.dirname(os.path.abspath(__file__))
I1W = P.idx(1, "W")
I1R = P.idx(1, "R")


def gap_samples(alphas=(0.1, 0.05), runs=300, T=400_000, burn=50_000, seed=1):
    """iid sampling: record the gap Q(1,W) - Q(1,R) every 10 steps"""
    rng = np.random.default_rng(seed)
    out = {}
    for alpha in alphas:
        Q = np.tile(P.q_star, (runs, 1))
        rows = np.arange(runs)
        g = []
        for t in range(T):
            x = rng.integers(P.NX, size=runs)
            k = (rng.random(runs) >= P.P1[x]).astype(int)
            s2 = P.NEXT[x, k]
            r = P.REW[x, k]
            base = np.clip((s2 - 1) * 2, 0, 6)
            vmax = np.where(P.ABS[s2], 0.0, np.maximum(Q[rows, base], Q[rows, base + 1]))
            Q[rows, x] += alpha * (r + P.GAMMA * vmax - Q[rows, x])
            if t >= burn and t % 10 == 0:
                g.append(Q[:, I1W] - Q[:, I1R])
        out[alpha] = np.concatenate(g)
    return out


def rr_test(alphas=(0.2, 0.1, 0.05), runs=150, T=600_000, burn=60_000, seed=2):
    """one trajectory with uniform actions drives three learners: alpha, 2 alpha, and we look at
    the greedy policy of Q_alpha, of Q_2alpha and of the extrapolation 2 Q_alpha - Q_2alpha"""
    rng = np.random.default_rng(seed)
    res = {}
    for alpha in alphas:
        Qa = np.tile(P.q_star, (runs, 1))
        Qb = Qa.copy()
        rows = np.arange(runs)
        s = rng.integers(1, 5, size=runs)
        wa = wb = wr = 0.0
        ga = gb = 0.0
        cnt = 0
        for t in range(T):
            x = (s - 1) * 2 + rng.integers(2, size=runs)
            k = (rng.random(runs) >= P.P1[x]).astype(int)
            s2 = P.NEXT[x, k]
            r = P.REW[x, k]
            base = np.clip((s2 - 1) * 2, 0, 6)
            for Q, al in ((Qa, alpha), (Qb, 2 * alpha)):
                vmax = np.where(P.ABS[s2], 0.0, np.maximum(Q[rows, base], Q[rows, base + 1]))
                Q[rows, x] += al * (r + P.GAMMA * vmax - Q[rows, x])
            s = np.where(P.ABS[s2], rng.integers(1, 5, size=runs), s2)
            if t >= burn and t % 10 == 0:
                gA = Qa[:, I1W] - Qa[:, I1R]
                gB = Qb[:, I1W] - Qb[:, I1R]
                gR = 2 * gA - gB
                wa += np.mean(gA < 0)
                wb += np.mean(gB < 0)
                wr += np.mean(gR < 0)
                ga += gA.mean()
                gb += gB.mean()
                cnt += 1
        res[str(alpha)] = {"p_wrong_alpha": wa / cnt, "p_wrong_2alpha": wb / cnt, "p_wrong_RR": wr / cnt,
                           "mean_gap_alpha": ga / cnt, "mean_gap_2alpha": gb / cnt,
                           "mean_gap_RR": 2 * ga / cnt - gb / cnt}
        print(alpha, res[str(alpha)], flush=True)
    return res


def main():
    out = {}
    mu = P.visit_distribution("iid")
    gs = gap_samples()
    fig, ax = plt.subplots(1, len(gs), figsize=(11, 4))
    out["gap_iid"] = {}
    for a_, (alpha, g) in zip(ax, gs.items()):
        V = P.cov_second_moment(alpha, mu)
        d = np.zeros(P.NX)
        d[I1W], d[I1R] = 1, -1
        sd_pred = float(np.sqrt(d @ V @ d))
        m, sd = float(g.mean()), float(g.std())
        z = (g - m) / sd
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3)
        out["gap_iid"][str(alpha)] = {"mean": m, "sd_measured": sd, "sd_predicted": sd_pred, "skew": skew,
                                      "excess_kurtosis": kurt, "p_wrong": float(np.mean(g < 0)),
                                      "p_gauss_measured_sd": float(norm.cdf(-m / sd)),
                                      "p_gauss_predicted_sd": float(norm.cdf(-P.gaps[0] / sd_pred))}
        print(alpha, out["gap_iid"][str(alpha)], flush=True)
        bins = np.linspace(g.min(), g.max(), 120)
        a_.hist(g, bins=bins, density=True, color="tab:blue", alpha=0.6, label="measured")
        xs = np.linspace(g.min(), g.max(), 400)
        a_.plot(xs, norm.pdf(xs, m, sd), "k--", label="Gaussian, same mean and sd")
        a_.axvline(0, color="tab:red", lw=1)
        a_.set_yscale("log")
        a_.set_ylim(1e-6, None)
        a_.set_title(f"iid sampling, alpha = {alpha}", fontsize=10)
        a_.set_xlabel("Q(1,W) - Q(1,R)   (wrong decision left of the red line)")
        a_.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIG, "pilot_gap_tails.png"), dpi=200)
    plt.close(fig)

    out["rr"] = rr_test()
    with open(os.path.join(P.RES, "pilot2_results.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
