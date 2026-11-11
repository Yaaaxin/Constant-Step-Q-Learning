# Pilot: how often is the greedy policy of constant-step Q-learning wrong,
# and can we predict it before running anything?
#
# Problem: student dilemma of the course project (gamma = 0.8, 4 states x 2 actions, exact q* known).
# Idea: near q*, Q-learning behaves like a linear stochastic approximation (the max picks pi*(s')),
# so its stationary fluctuations are ~ Gaussian with covariance V given by a Lyapunov equation.
# Then P(greedy wrong in s) ~ Phi(-gap_s / sd(Q(s,a*) - Q(s,a'))).
#
# Three sampling schemes:
#   iid     : each step a pair (s,a) is drawn uniformly (generative model)
#   markov  : one trajectory, uniform random actions, restart uniformly in {1..4} after absorption
#   egreedy : one trajectory, eps-greedy (eps = 0.1) on the current Q, restart like above (= the project)
#
# python pilot.py   (~5 min)

import json
import os

import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

import student_mdp as etu  # noqa: E402  (the MDP of the course project)

GAMMA = etu.GAMMA
STATES = etu.NON_ABS            # [1, 2, 3, 4]
ACTS = etu.ACTIONS              # ["R", "W"]
NX = len(STATES) * 2
EPS = 0.1


def idx(s, a):
    return (s - 1) * 2 + ACTS.index(a)


pol, v_star, q_dict = etu.iteration_politique({s: "W" for s in STATES})
q_star = np.array([q_dict[(s, a)] for s in STATES for a in ACTS])
opt = np.array([ACTS.index(pol[s]) for s in STATES])        # optimal action index per state
gaps = np.array([abs(q_dict[(s, "W")] - q_dict[(s, "R")]) for s in STATES])

# transitions as arrays over the 8 pairs (2 outcomes max)
P1 = np.ones(NX)
NEXT = np.zeros((NX, 2), dtype=int)
REW = np.zeros((NX, 2))
for s in STATES:
    for a in ACTS:
        x = idx(s, a)
        outs = list(etu.P[(s, a)].items())
        P1[x] = outs[0][1]
        for k, (s2, p) in enumerate(outs):
            NEXT[x, k], REW[x, k] = s2, etu.r[s2]
        if len(outs) == 1:
            NEXT[x, 1], REW[x, 1] = NEXT[x, 0], REW[x, 0]
ABS = np.zeros(8, dtype=bool)
ABS[list(etu.ABSORBANTS)] = True


def visit_distribution(scheme):
    """stationary distribution mu over the 8 pairs for each sampling scheme"""
    if scheme == "iid":
        return np.full(NX, 1 / NX)
    # behaviour probabilities b(a|s)
    b = np.zeros((len(STATES), 2))
    for i, s in enumerate(STATES):
        if scheme == "markov":
            b[i] = 0.5
        else:  # eps-greedy around pi*
            b[i] = EPS / 2
            b[i, opt[i]] += 1 - EPS
    # chain on states 1..4 with restart after absorption
    M = np.zeros((4, 4))
    for i, s in enumerate(STATES):
        for ia, a in enumerate(ACTS):
            for s2, p in etu.P[(s, a)].items():
                if s2 in etu.ABSORBANTS:
                    M[i] += b[i, ia] * p * 0.25
                else:
                    M[i, s2 - 1] += b[i, ia] * p
    w, vec = np.linalg.eig(M.T)
    pi = np.real(vec[:, np.argmin(abs(w - 1))])
    pi /= pi.sum()
    return (pi[:, None] * b).ravel()


def linear_model(mu):
    """mean matrix A, noise covariance G, and the pieces needed for the second-moment correction"""
    v_ext = np.zeros(8)
    for s in STATES:
        v_ext[s] = v_star[s]
    var = np.zeros(NX)
    Ppi = np.zeros((NX, NX))
    outcomes = []  # (x, p, y) with y = coordinate of (s', pi*(s')) or -1
    for x in range(NX):
        ys = []
        for k in range(2 if P1[x] < 1 else 1):
            p = P1[x] if k == 0 else 1 - P1[x]
            s2 = NEXT[x, k]
            tgt = REW[x, k] + GAMMA * v_ext[s2]
            ys.append((p, tgt))
            y = -1 if ABS[s2] else idx(s2, ACTS[opt[s2 - 1]])
            if y >= 0:
                Ppi[x, y] += p
            outcomes.append((x, p, y))
        m = sum(p * t for p, t in ys)
        var[x] = sum(p * t * t for p, t in ys) - m * m
    A = np.diag(mu) @ (np.eye(NX) - GAMMA * Ppi)
    G = np.diag(mu * var)
    return A, G, outcomes


def cov_small_alpha(alpha, mu):
    A, G, _ = linear_model(mu)
    return alpha * solve_continuous_lyapunov(A, G)


def cov_second_moment(alpha, mu):
    """exact stationary covariance of the linearised recursion with iid sampling:
    A V + V A^T - alpha E[A_k V A_k^T] = alpha G  (solved as a 64 x 64 linear system)"""
    A, G, outcomes = linear_model(mu)
    n = NX
    L = np.kron(np.eye(n), A) + np.kron(A, np.eye(n))  # vec(AV + VA^T) with column-major vec
    for (x, p, y) in outcomes:
        u = np.zeros(n)
        u[x] = 1
        if y >= 0:
            u[y] -= GAMMA
        # contribution mu_x p (u^T V u) e_x e_x^T
        ex = np.zeros(n)
        ex[x] = 1
        L -= alpha * mu[x] * p * np.outer(np.kron(ex, ex), np.kron(u, u))
    V = np.linalg.solve(L, alpha * G.reshape(-1, order="F")).reshape(n, n, order="F")
    return (V + V.T) / 2


def predict(V, n_mc=400_000, rng=None):
    """P(wrong) per state from the Gaussian N(q*, V), and P(at least one state wrong) by sampling"""
    per_state = []
    for i, s in enumerate(STATES):
        d = np.zeros(NX)
        d[idx(s, ACTS[opt[i]])] = 1
        d[idx(s, ACTS[1 - opt[i]])] = -1
        sd = np.sqrt(max(d @ V @ d, 1e-300))
        per_state.append(float(norm.cdf(-gaps[i] / sd)))
    rng = rng or np.random.default_rng(0)
    z = rng.multivariate_normal(q_star, V, size=n_mc, method="eigh").reshape(n_mc, 4, 2)
    anyw = float(np.mean((z.argmax(axis=2) != opt).any(axis=1)))
    return per_state, anyw


def simulate(scheme, alphas, runs=150, T=1_000_000, burn=100_000, seed=0):
    rng = np.random.default_rng(seed)
    alphas = np.asarray(alphas, dtype=float)
    al = np.repeat(alphas, runs)
    nr = len(al)
    rows = np.arange(nr)
    Q = np.tile(np.append(q_star, 0.0), (nr, 1))  # start at q*; last column = absorbing (always 0)
    # map (state, action) -> column, absorbing states -> last column
    wrong = np.zeros((nr, 4))
    anyw = np.zeros(nr)
    gap1 = np.zeros(nr)
    s = rng.integers(1, 5, size=nr)
    cnt = 0
    for t in range(T):
        if scheme == "iid":
            x = rng.integers(NX, size=nr)
        else:
            base = (s - 1) * 2
            if scheme == "markov":
                a = rng.integers(2, size=nr)
            else:
                qs = Q[rows[:, None], base[:, None] + np.arange(2)]
                g = np.argmax(qs + 1e-9 * rng.random(qs.shape), axis=1)
                a = np.where(rng.random(nr) < EPS, rng.integers(2, size=nr), g)
            x = base + a
        k = (rng.random(nr) >= P1[x]).astype(int)
        s2 = NEXT[x, k]
        r = REW[x, k]
        nxt = np.where(ABS[s2], NX, (s2 - 1) * 2)
        vmax = np.where(ABS[s2], 0.0, np.maximum(Q[rows, np.minimum(nxt, NX - 2)], Q[rows, np.minimum(nxt + 1, NX - 1)]))
        Q[rows, x] += al * (r + GAMMA * vmax - Q[rows, x])
        if scheme != "iid":
            s = np.where(ABS[s2], rng.integers(1, 5, size=nr), s2)
        if t >= burn and t % 10 == 0:  # look at the greedy policy every 10 steps
            gp = Q[:, :NX].reshape(nr, 4, 2).argmax(axis=2)
            w = gp != opt
            wrong += w
            anyw += w.any(axis=1)
            gap1 += Q[:, idx(1, ACTS[opt[0]])] - Q[:, idx(1, ACTS[1 - opt[0]])]
            cnt += 1
    out = {}
    for j, alpha in enumerate(alphas):
        sl = slice(j * runs, (j + 1) * runs)
        w1 = wrong[sl, 0] / cnt
        wa = anyw[sl] / cnt
        out[str(alpha)] = {"p_wrong_state1": float(w1.mean()), "se_state1": float(w1.std(ddof=1) / np.sqrt(runs)),
                           "p_wrong_any": float(wa.mean()), "se_any": float(wa.std(ddof=1) / np.sqrt(runs)),
                           "p_wrong_by_state": (wrong[sl] / cnt).mean(axis=0).tolist(),
                           "mean_gap_state1": float(gap1[sl].mean() / cnt)}
    return out


def main():
    alphas = [0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05]
    res = {"q_star": q_star.tolist(), "gaps": gaps.tolist(), "alphas": alphas, "schemes": {}}
    for i, scheme in enumerate(["iid", "markov", "egreedy"]):
        mu = visit_distribution(scheme)
        pred = {}
        for alpha in alphas:
            p_small, any_small = predict(cov_small_alpha(alpha, mu))
            p_2m, any_2m = predict(cov_second_moment(alpha, mu))
            pred[str(alpha)] = {"small_alpha": {"state1": p_small[0], "by_state": p_small, "any": any_small},
                                "second_moment": {"state1": p_2m[0], "by_state": p_2m, "any": any_2m}}
        sim = simulate(scheme, alphas, seed=10 + i)
        res["schemes"][scheme] = {"mu": mu.tolist(), "pred": pred, "sim": sim}
        print(scheme, flush=True)
        for a in alphas:
            print(f"  alpha={a:<5} measured {sim[str(a)]['p_wrong_state1']:.2e} (se {sim[str(a)]['se_state1']:.1e})"
                  f"  pred small {pred[str(a)]['small_alpha']['state1']:.2e}"
                  f"  pred 2nd-moment {pred[str(a)]['second_moment']['state1']:.2e}"
                  f"  mean gap {sim[str(a)]['mean_gap_state1']:.2f} (true {gaps[0]:.2f})", flush=True)
        with open(os.path.join(RES, "pilot_results.json"), "w") as f:
            json.dump(res, f, indent=2)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    inv = 1 / np.array(alphas)
    for a_, scheme in zip(ax, ["iid", "markov", "egreedy"]):
        d = res["schemes"][scheme]
        m = np.array([d["sim"][str(a)]["p_wrong_state1"] for a in alphas])
        se = np.array([d["sim"][str(a)]["se_state1"] for a in alphas])
        ps = [d["pred"][str(a)]["small_alpha"]["state1"] for a in alphas]
        p2 = [d["pred"][str(a)]["second_moment"]["state1"] for a in alphas]
        a_.errorbar(inv, m, yerr=2 * se, fmt="o", color="k", label="measured (150 runs)")
        a_.plot(inv, ps, "--", color="tab:blue", label="Gaussian, small-alpha Lyapunov")
        a_.plot(inv, p2, "-", color="tab:red", label="Gaussian, second-moment correction")
        a_.set_yscale("log")
        a_.set_xlabel("1 / alpha")
        a_.set_title({"iid": "iid sampling", "markov": "one trajectory, uniform actions",
                      "egreedy": "one trajectory, eps-greedy (the project)"}[scheme], fontsize=10)
        a_.grid(alpha=0.3, which="both")
    ax[0].set_ylabel("P(greedy action wrong in state 1)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pilot_state1.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
