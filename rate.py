# RQ1: the exponential rate of the decision error.
#
# The saddlepoint with 4 exact cumulants works down to alpha ~ 0.07 and then underestimates.
# Here I try to get the real thing. For the linearised recursion (iid sampling)
#     delta' = delta + alpha * e_x (rho - delta_x + gamma delta_y)
# the stationary law should satisfy a large deviation principle with speed 1/alpha:
#     P(delta in B) ~ exp(-inf_B V / alpha),
# where V is the quasi-potential of the Hamiltonian (Freidlin-Wentzell)
#     H(phi, p) = log E[ exp(p_x (rho - phi_x + gamma phi_y)) ].
# The rate of a wrong decision in state 1 is I = J(-gap), with J(x) = inf { V(phi) : D.phi = x }
# and D.phi = phi_1W - phi_1R.
#
# How: the optimal path (instanton) solves Hamilton's equations, it leaves 0 along the unstable
# manifold (p = Sigma^-1 phi near 0) and ends on the hyperplane with p parallel to D. That's a
# boundary value problem, scipy's solve_bvp does it in less than a second. (I first tried the
# minimum action method with L-BFGS, it was very slow and not precise, so I dropped it.)
# The pair (4, W) is left out: its target is always -1000, there is no noise, it never moves.
#
# Then three predictions of P(wrong) at finite alpha, all without simulation:
#   saddle4 : Lugannani-Rice with the 4 exact cumulants (pilot3)
#   ldp     : Lugannani-Rice with the leading order CGF Lambda_0(alpha t) / alpha from the instantons
#   hybrid  : exact cumulants up to order 4 + Lambda_0 for all the orders above
#
# python rate.py        (~5 min, then the figure)
# python rate.py plot   (only the figure)

import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm

import pilot as P
import pilot3 as P3

G = P.GAMMA
KEEP = [x for x in range(P.NX) if x != P.idx(4, "W")]
n = len(KEEP)
pos = {x: i for i, x in enumerate(KEEP)}
GAP = float(P.gaps[0])
D = np.zeros(n)
D[pos[P.idx(1, "W")]], D[pos[P.idx(1, "R")]] = 1.0, -1.0
Pd = np.eye(n) - np.outer(D, D) / (D @ D)

# outcomes (weight, x, y, rho) with x in KEEP; the (4, W) outcome is just a constant in the sum
_outs = P3.outcomes_iid()
W_CONST = sum(w for (w, x, y, rho) in _outs if x not in pos)
w_k = np.array([w for (w, x, y, rho) in _outs if x in pos])
x_k = np.array([pos[x] for (w, x, y, rho) in _outs if x in pos])
y_k = np.array([pos[y] if y >= 0 else -1 for (w, x, y, rho) in _outs if x in pos])
rho_k = np.array([rho for (w, x, y, rho) in _outs if x in pos])
K = len(w_k)
EX = np.zeros((K, n))
EX[np.arange(K), x_k] = 1.0
EY = np.zeros((K, n))
for k in range(K):
    if y_k[k] >= 0:
        EY[k, y_k[k]] = 1.0
DZ = -EX + G * EY          # dz_k / dphi
LOGW = np.log(np.append(w_k, W_CONST))

A_LIN = np.einsum("k,ki,kj->ij", w_k, EX, -DZ)               # E[e_x u^T]
G_LIN = np.diag(np.einsum("k,ki->i", w_k * rho_k ** 2, EX))  # noise covariance at q*
SIG = solve_continuous_lyapunov(A_LIN, G_LIN)                 # covariance / alpha when alpha -> 0
SIG_I = np.linalg.inv(SIG)
C2 = float(D @ SIG @ D)


def hamiltonian(phi, p, quad=False):
    """H, grad_p H, grad_phi H for a batch of points (N, n)"""
    if quad:   # the Gaussian Hamiltonian, only to check the code
        H = -np.einsum("ni,ij,nj->n", p, A_LIN, phi) + 0.5 * np.einsum("ni,ij,nj->n", p, G_LIN, p)
        return H, -phi @ A_LIN.T + p @ G_LIN, -p @ A_LIN
    z = rho_k + phi @ DZ.T                                  # (N, K)
    e = np.concatenate([p[:, x_k] * z, np.zeros((len(p), 1))], axis=1) + LOGW
    H = logsumexp(e, axis=1)
    pi = np.exp(e[:, :K] - H[:, None])
    return H, (pi * z) @ EX, (pi * p[:, x_k]) @ DZ


def instanton(level, eps=0.02, quad=False, guess=None, tol=1e-8):
    """optimal path from 0 to {D.phi = level}; returns (J(level), J'(level), solution)"""
    def f(s, y, par):
        phi, p = y[:n].T, y[n:2 * n].T
        H, gp, gphi = hamiltonian(phi, p, quad)
        return par[0] * np.vstack([gp.T, -gphi.T, np.einsum("ni,ni->n", p, gp)[None]])

    def bc(ya, yb, par):
        phi0, p0, V0 = ya[:n], ya[n:2 * n], ya[2 * n]
        return np.concatenate([p0 - SIG_I @ phi0, [phi0 @ SIG_I @ phi0 - eps ** 2, V0 - eps ** 2 / 2],
                               [D @ yb[:n] - level], (Pd @ yb[n:2 * n])[1:]])

    if guess is None:   # Gaussian instanton phi(t) = exp(M (t - T)) phi*
        M = SIG @ A_LIN.T @ SIG_I
        phis = level * SIG @ D / C2
        w, V = np.linalg.eig(M)
        T = np.log(np.sqrt(phis @ SIG_I @ phis) / eps) / np.min(w.real)
        s = np.linspace(0, 1, 400)
        ph = np.real(np.einsum("ij,nj,jk,k->ni", V, np.exp(np.outer(s * T - T, w)), np.linalg.inv(V), phis))
        y = np.vstack([ph.T, (ph @ SIG_I.T).T, 0.5 * np.einsum("ni,ij,nj->n", ph, SIG_I, ph)[None]])
    else:
        s, y, T = guess
    sol = solve_bvp(f, bc, s, y, p=[T], tol=tol, max_nodes=30000)
    if sol.status != 0:
        raise RuntimeError(f"level {level}: {sol.message}")
    return float(sol.y[2 * n, -1]), float(sol.y[n:2 * n, -1] @ D / (D @ D)), sol


def rate_curve(levels, eps=0.02):
    """J and J' on a list of levels (same sign, sorted by |level|), with continuation"""
    out = []
    guess = None
    prev = None
    for lev in levels:
        e = min(eps, 0.02 * abs(lev) / np.sqrt(C2))   # the start sphere has to stay well inside
        if guess is not None:
            s, y, T = guess
            y = y.copy()
            y[:2 * n] *= lev / prev
            guess = (s, y, T)
        try:
            J, dJ, sol = instanton(lev, e, guess=guess, tol=1e-10)
        except (RuntimeError, MemoryError):
            J, dJ, sol = instanton(lev, e, tol=1e-10)
        out.append((lev, J, dJ))
        guess, prev = (sol.x, sol.y, sol.p[0]), lev
    return np.array(out)


def leading_cumulants():
    """c_k = lim kappa_k / alpha^(k-1), from the exact moments at small alpha (Richardson)"""
    outs = P3.outcomes_iid()
    r = []
    for a in (2e-3, 1e-3):
        k2, k3, k4 = P3.exact_moments(a, outs)
        r.append(np.array([k2 / a, k3 / a ** 2, k4 / a ** 3]))
    return 2 * r[1] - r[0]


class CGF:
    """Lambda_0 along D (left side), from the parametric curve s = J'(x), Lambda_0 = s x - J(x)"""
    def __init__(self, curve, c):
        lev, J, dJ = curve.T
        s = np.concatenate([dJ[::-1], [0.0]])
        L0 = np.concatenate([(dJ * lev - J)[::-1], [0.0]])
        x = np.concatenate([lev[::-1], [0.0]])
        self.smin = s[0]
        # Lambda_0' = x, so a Hermite spline is the natural choice
        from scipy.interpolate import CubicHermiteSpline
        self.sp = CubicHermiteSpline(s, L0, x)
        self.c = c

    def __call__(self, s, d=0):
        return self.sp(s, d)

    def rest(self, s, d=0):
        """Lambda_0 minus its Taylor polynomial of order 4"""
        c2, c3, c4 = self.c
        poly = [c2 * s ** 2 / 2 + c3 * s ** 3 / 6 + c4 * s ** 4 / 24,
                c2 * s + c3 * s ** 2 / 2 + c4 * s ** 3 / 6,
                c2 + c3 * s + c4 * s ** 2 / 2][d]
        return self.sp(s, d) - poly


def lugannani_rice(x, K, K1, K2, tmin):
    """P(X <= x) for X centred with CGF K, x < 0"""
    t = brentq(lambda t: K1(t) - x, tmin, -1e-12)
    w = -np.sqrt(2 * (t * x - K(t)))
    u = t * np.sqrt(K2(t))
    return float(norm.cdf(w) + norm.pdf(w) * (1 / w - 1 / u))


def predict(alpha, cgf, kappa):
    """P(wrong in state 1) at step alpha: ldp (Lambda_0 only) and hybrid"""
    tmin = 0.999 * cgf.smin / alpha
    ldp = lugannani_rice(-GAP, lambda t: cgf(alpha * t) / alpha, lambda t: cgf(alpha * t, 1),
                         lambda t: alpha * cgf(alpha * t, 2), tmin)
    k2, k3, k4 = kappa
    Kh = lambda t: k2 * t ** 2 / 2 + k3 * t ** 3 / 6 + k4 * t ** 4 / 24 + cgf.rest(alpha * t) / alpha
    K1h = lambda t: k2 * t + k3 * t ** 2 / 2 + k4 * t ** 3 / 6 + cgf.rest(alpha * t, 1)
    K2h = lambda t: k2 + k3 * t + k4 * t ** 2 / 2 + alpha * cgf.rest(alpha * t, 2)
    hyb = lugannani_rice(-GAP, Kh, K1h, K2h, tmin)
    return ldp, hyb


def describe(sol):
    """end point of the path and the tilted probability of each outcome along it"""
    phi, p = sol.y[:n].T, sol.y[n:2 * n].T
    z = rho_k + phi @ DZ.T
    e = np.concatenate([p[:, x_k] * z, np.zeros((len(p), 1))], axis=1) + LOGW
    pi = np.exp(e - logsumexp(e, axis=1)[:, None])[:, :K]
    cond = np.stack([pi[:, k] / pi[:, x_k == x_k[k]].sum(axis=1) for k in range(K)], axis=1)
    names = [f"({s},{a})" for s in P.STATES for a in P.ACTS]
    lab = []
    for x in KEEP:
        for k in range(2 if P.P1[x] < 1 else 1):
            lab.append(f"{names[x]} -> {P.NEXT[x, k]}")
    t = sol.x * sol.p[0]
    return {"pairs": [names[x] for x in KEEP], "phi_end": phi[-1].tolist(), "t": (t - t[-1]).tolist(),
            "outcomes": lab, "p_base": [float(w_k[k] / w_k[x_k == x_k[k]].sum()) for k in range(K)],
            "p_tilted": cond.tolist(), "phi": phi.tolist()}


def main():
    t0 = time.time()
    res = {}
    # 1) the quadratic Hamiltonian must give back the Gaussian rate
    Jq, _, _ = instanton(-GAP, quad=True)
    res["check_quadratic"] = {"bvp": Jq, "exact": GAP ** 2 / (2 * C2)}
    print("check, quadratic H:", Jq, GAP ** 2 / (2 * C2), flush=True)
    # 2) the rate, and how much it depends on the small sphere where the path starts
    res["I_eps"] = {str(e): instanton(-GAP, eps=e)[0] for e in (0.05, 0.02, 0.01, 0.005)}
    print("I for eps = 0.05 0.02 0.01 0.005:", res["I_eps"], flush=True)
    I = res["I_eps"]["0.005"]
    res["I"], res["I_gauss"] = I, GAP ** 2 / (2 * C2)
    # what does the optimal path look like? end point, and the tilted transition probabilities
    _, _, sol = instanton(-GAP, eps=0.005)
    res["instanton"] = describe(sol)
    res["gauss_end"] = (-GAP * SIG @ D / C2).tolist()
    # 3) the whole rate function J(x) on the left side
    levels = -np.concatenate([np.linspace(0.05, 1, 20), np.linspace(1.1, 9, 80)])
    curve = rate_curve(levels, eps=0.01)
    res["curve"] = curve.tolist()
    c = leading_cumulants()
    res["c_exact_moments"] = c.tolist()
    # Taylor coefficients of Lambda_0 from the instantons, to compare with the exact moments
    s, L0 = curve[:20, 2], curve[:20, 2] * curve[:20, 0] - curve[:20, 1]
    V = np.stack([s ** 2 / 2, s ** 3 / 6, s ** 4 / 24, s ** 5 / 120, s ** 6 / 720], axis=1)
    res["c_instantons"] = np.linalg.lstsq(V, L0, rcond=None)[0][:3].tolist()
    print("c2 c3 c4 from exact moments:", c, " from the instantons:", res["c_instantons"], flush=True)
    cgf = CGF(curve, c)
    # 4) predictions
    ex = json.load(open(os.path.join(P.RES, "pilot3_results.json")))
    alphas = [0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.04, 0.035, 0.03, 0.02]
    outs = P3.outcomes_iid()
    res["pred"] = {}
    for a in alphas:
        kap = P3.exact_moments(a, outs)
        ldp, hyb = predict(a, cgf, kap)
        s4 = P3.lugannani_rice(-GAP, *kap)
        res["pred"][str(a)] = {"kappa": list(kap), "ldp": ldp, "hybrid": hyb, "saddle4": s4,
                               "gauss": float(norm.cdf(-GAP / np.sqrt(kap[0])))}
        print(f"alpha {a}: gauss {res['pred'][str(a)]['gauss']:.3e}  saddle4 {s4:.3e}  ldp {ldp:.3e}  hybrid {hyb:.3e}",
              flush=True)
    with open(os.path.join(P.RES, "rate_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(P.RES, "rate_results.json")))
    sim = json.load(open(os.path.join(P.RES, "pilot_results.json")))["schemes"]["iid"]["sim"]
    lin = json.load(open(os.path.join(P.RES, "pilot3_results.json")))["sim_linear"]
    f = os.path.join(P.RES, "smallalpha_results.json")
    small = json.load(open(f)) if os.path.exists(f) else {}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.7))

    # (a) rate function of the gap
    cur = np.array(res["curve"])
    c2, c3, c4 = res["c_exact_moments"]
    xs = np.concatenate([[0.0], cur[:, 0]])
    ax[0].plot(-xs, np.concatenate([[0.0], cur[:, 1]]), "-", color="tab:red", lw=2, label="exact rate J (instantons)")
    ax[0].plot(-xs, xs ** 2 / (2 * c2), "--", color="tab:blue", label="Gaussian")
    s = np.linspace(-0.6, 0, 4000)
    L4 = c2 * s ** 2 / 2 + c3 * s ** 3 / 6 + c4 * s ** 4 / 24
    ax[0].plot(-xs, [np.max(s * x - L4) for x in xs], ":", color="tab:orange", lw=2, label="4 cumulants only")
    ax[0].axvline(GAP, color="k", lw=0.8)
    ax[0].text(GAP + 0.15, 0.05, f"wrong decision\nI = {res['I']:.3f}\n(Gaussian {res['I_gauss']:.3f})", fontsize=9)
    ax[0].set_xlabel("how much the gap Q(1,W) - Q(1,R) goes down")
    ax[0].set_ylabel("rate J,  P ~ exp(-J / alpha)")
    ax[0].set_title("(a) the tail is heavier than Gaussian", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_xlim(0, 9)
    ax[0].set_ylim(0, 1.3)

    # (b) predictions vs simulations
    alphas = [float(a) for a in res["pred"]]
    inv = 1 / np.array(alphas)
    for key, st, col, lab in (("gauss", "--", "tab:blue", "Gaussian"), ("saddle4", ":", "tab:orange", "saddlepoint, 4 cumulants"),
                              ("hybrid", "-", "tab:red", "saddlepoint, 4 cumulants + exact rate")):
        ax[1].plot(inv, [res["pred"][str(a)][key] for a in alphas], st, color=col, lw=1.8, label=lab)
    qa = {**{float(a): v["p_wrong_state1"] for a, v in sim.items()},
          **{float(a): v["p_wrong_state1"] for a, v in small.get("qlearning", {}).items()}}
    qse = {**{float(a): v["se_state1"] for a, v in sim.items()},
           **{float(a): v["se_state1"] for a, v in small.get("qlearning", {}).items()}}
    la = {**{float(a): v["p_wrong"] for a, v in lin.items()}, **{float(a): v["p_wrong"] for a, v in small.get("linear", {}).items()}}
    lse = {**{float(a): v["se"] for a, v in lin.items()}, **{float(a): v["se"] for a, v in small.get("linear", {}).items()}}
    ka = sorted(qa)
    ax[1].errorbar(1 / np.array(ka), [qa[a] for a in ka], yerr=[2 * qse[a] for a in ka], fmt="o", color="k", ms=4,
                   label="Q-learning (measured)")
    kl = sorted(la)
    ax[1].errorbar(1 / np.array(kl) + 0.3, [la[a] for a in kl], yerr=[2 * lse[a] for a in kl], fmt="s", mfc="none",
                   color="tab:gray", ms=5, label="linearised (measured)")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("1 / alpha")
    ax[1].set_ylabel("P(greedy action wrong in state 1)")
    ax[1].set_title("(b) no simulation in the lines", fontsize=10)
    ax[1].legend(fontsize=8)

    # (c) what the optimal path does: tilted transition probabilities before the error
    ins = res["instanton"]
    t = np.array(ins["t"])
    pt = np.array(ins["p_tilted"])
    for k, lab in enumerate(ins["outcomes"]):
        if np.max(np.abs(pt[:, k] - ins["p_base"][k])) > 0.05 and lab.endswith("-> 1"):
            ax[2].plot(t, pt[:, k], lw=2, label=f"P({lab.replace(' -> ', ' goes to state ')})")
    ax[2].axhline(0.5, color="k", lw=0.6)
    ax[2].set_xlim(-40, 0)
    ax[2].set_ylim(0, 1)
    ax[2].set_xlabel("time before the wrong decision  (unit = 1/alpha steps)")
    ax[2].set_ylabel("probability along the most likely path")
    ax[2].set_title("(c) how it happens: (1,W) keeps looping back to state 1", fontsize=10)
    ax[2].legend(fontsize=8, loc="upper left")
    for a_ in ax:
        a_.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIG, "rate.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        main()
    plot()
