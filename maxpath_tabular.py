# The same question as maxpath.py on another MDP: does the max change the RATE of the combined
# learner Q_alpha + w (Q_alpha - Q_c.alpha)?  Here: any tabular MDP, iid sampling of the pairs,
# the two learners see the same samples.
#
#   frozen : the bootstrap uses pi*(s') (linearised recursion)
#   real   : the bootstrap uses max_a Q(s', a), smoothed with a temperature tau -> 0
#
# For each model: rate of Richardson-Romberg, rate of the smallest-variance weight, and the cost
# J(0, 0) of the two gaps at zero together with the weight given by its multipliers.
# And a simulation of the two algorithms (real and frozen) with the same random numbers.
#
# python maxpath_tabular.py rates garnet72
# python maxpath_tabular.py sim garnet72

import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import null_space, solve_continuous_lyapunov
from scipy.special import logsumexp

import generality as GE
import tabular as TB

F = os.path.join(GE.RES, "maxpath_tabular_results.json")


def load():
    return json.load(open(F)) if os.path.exists(F) else {}


def save(name, key, val):
    d = load()
    d.setdefault(name, {})[key] = val
    with open(F, "w") as fh:
        json.dump(d, fh, indent=1)


def get_mdp(name):
    d = json.load(open(os.path.join(GE.RES, "generality_sim_plan.json")))[name]
    S, A, b, g = GE.CONFIGS[d["cfg"]]
    return TB.garnet(S, A, b, g, np.random.default_rng(d["seed"]))


class Joint:
    """two learners (steps alpha and c alpha) on the same iid samples. tau = None: frozen policy"""
    def __init__(self, mdp, c, tau=None):
        self.m, self.c, self.tau = mdp, c, tau
        m = mdp
        n = self.n = m.n
        lm = TB.LinModel(m)
        assert lm.nk == n, "this file assumes that every pair is noisy"
        self.lm = lm
        outs = []
        for s in m.states:
            for a in range(m.A):
                for s2 in np.where(m.P[s, a] > 0)[0]:
                    outs.append((m.idx(s, a), m.P[s, a, s2] / n, s2, m.R[s, a, s2]))
        O = len(outs)
        self.w = np.array([o[1] for o in outs])
        self.xo = np.array([o[0] for o in outs])
        self.EX = np.zeros((O, n))
        self.EX[np.arange(O), self.xo] = 1.0
        self.term = np.array([m.terminal[o[2]] for o in outs])
        self.r = np.array([o[3] for o in outs])
        self.qx = m.q_vec()[self.xo]
        self.NB = np.array([[m.idx(o[2], a) if not m.terminal[o[2]] else 0 for a in range(m.A)] for o in outs])
        self.QN = np.array([[m.q[o[2], a] for a in range(m.A)] for o in outs])
        self.star = np.array([m.pi[o[2]] for o in outs])
        self.EA = np.zeros((m.A, O, n))
        for a in range(m.A):
            self.EA[a, np.arange(O), self.NB[:, a]] = 1.0
        self.LOGW = np.log(self.w)
        Z = np.zeros((n, n))
        self.A = np.block([[lm.A, Z], [Z, c * lm.A]])
        self.G = np.block([[lm.G, c * lm.G], [c * lm.G, c * c * lm.G]])
        self.SIG = solve_continuous_lyapunov(self.A, self.G)
        self.SIG_I = np.linalg.inv(self.SIG)

    def target(self, phi):
        vals = self.QN[None] + phi[:, self.NB]                    # (N, O, A)
        if self.tau is None:
            sg = np.zeros_like(vals)
            sg[:, np.arange(len(self.w)), self.star] = 1.0
            mval = (vals * sg).sum(axis=2)
        else:
            mval = self.tau * logsumexp(vals / self.tau, axis=2)
            sg = np.exp((vals - mval[:, :, None]) / self.tau)
        nt = ~self.term
        z = self.r + np.where(nt, self.m.gamma * mval, 0.0) - self.qx - phi[:, self.xo]
        return z, sg * nt[None, :, None]

    def H(self, y, p):
        n, c = self.n, self.c
        y = np.clip(np.nan_to_num(y), -1e4, 1e4)
        p = np.clip(np.nan_to_num(p), -200, 200)
        z1, s1 = self.target(y[:, :n])
        z2, s2 = self.target(y[:, n:])
        p1, p2 = p[:, :n][:, self.xo], p[:, n:][:, self.xo]
        e = p1 * z1 + c * p2 * z2 + self.LOGW
        Hv = logsumexp(e, axis=1)
        pi = np.exp(e - Hv[:, None])
        gp = np.concatenate([(pi * z1) @ self.EX, c * (pi * z2) @ self.EX], axis=1)
        g = []
        for pk, sk in ((p1, s1), (p2, s2)):
            gk = -(pi * pk) @ self.EX
            for a in range(self.m.A):
                gk = gk + self.m.gamma * (pi * pk * sk[:, :, a]) @ self.EA[a]
            g.append(gk)
        return Hv, gp, np.concatenate([g[0], c * g[1]], axis=1)

    def solve(self, C, levels, guess=None, eps=0.01, tol=1e-7):
        """optimal path from 0 to {C phi = levels}; returns cost, multipliers, solution"""
        N2 = 2 * self.n
        C = np.atleast_2d(np.asarray(C, float))
        levels = np.atleast_1d(np.asarray(levels, float))
        Nn = null_space(C).T

        def f(s, y, par):
            Hv, gp, gy = self.H(y[:N2].T, y[N2:2 * N2].T)
            return par[0] * np.vstack([gp.T, -gy.T, np.einsum("ni,ni->n", y[N2:2 * N2].T, gp)[None]])

        def bc(ya, yb, par):
            ph0, p0 = ya[:N2], ya[N2:2 * N2]
            return np.concatenate([p0 - self.SIG_I @ ph0, [ph0 @ self.SIG_I @ ph0 - eps ** 2, ya[2 * N2] - eps ** 2 / 2],
                                   C @ yb[:N2] - levels, Nn @ yb[N2:2 * N2]])

        if guess is None:      # Gaussian path to the most likely point of the target set
            M = self.SIG @ self.A.T @ self.SIG_I
            phis = self.SIG @ C.T @ np.linalg.solve(C @ self.SIG @ C.T, levels)
            w, V = np.linalg.eig(M)
            T = np.log(np.sqrt(phis @ self.SIG_I @ phis) / eps) / np.median(w.real)
            s = np.append(1 - np.geomspace(1, 1e-3, 500), 1.0)
            ph = np.real(np.einsum("ij,nj,jk,k->ni", V, np.exp(np.outer(s * T - T, w)), np.linalg.inv(V), phis))
            y = np.vstack([ph.T, (ph @ self.SIG_I.T).T, 0.5 * np.einsum("ni,ij,nj->n", ph, self.SIG_I, ph)[None]])
        else:
            s, y, T = guess
        with np.errstate(all="ignore"):
            sol = solve_bvp(f, bc, s, y, p=[T], tol=tol, max_nodes=5000)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        lam = np.linalg.solve(C @ C.T, C @ sol.y[N2:2 * N2, -1])
        return float(sol.y[2 * N2, -1]), lam, sol


def rates(name, c=2.0, taus=(0.1, 0.04, 0.015, 0.005, 0.002)):
    """taus are in units of the gap (the smoothing has to be small compared to the gap)"""
    mdp = get_mdp(name)
    fr = Joint(mdp, c)
    IG, s, a, gap = fr.lm.events()[0]
    D = fr.lm.D(s, a)
    Z = 0 * D
    a1, dd = np.concatenate([D, Z]), np.concatenate([D, -D])
    w_var = float(-(a1 @ fr.SIG @ dd) / (dd @ fr.SIG @ dd))
    eps = 0.01 * gap / np.sqrt(D @ fr.lm.SIG @ D)
    Ccorner = np.stack([a1, np.concatenate([Z, D])])
    dirs = {"plain": a1, "RR": a1 + dd / (c - 1), "variance": a1 + w_var * dd}
    print(f"{name}: state {s}, wrong action {a}, gap {gap:.4f}, smallest-variance u = {w_var * (c - 1):.3f}", flush=True)
    res = {"gap": gap, "u_var": w_var * (c - 1), "c": c, "frozen": {}, "real": {}}
    guesses = {}
    t0 = time.time()
    for k, v in dirs.items():
        I, lam, sol = fr.solve(v, -gap, eps=eps)
        guesses[k] = (sol.x, sol.y, sol.p[0])
        res["frozen"][k] = I
    J, lam, sol = fr.solve(Ccorner, [-gap, -gap], guess=guesses["variance"], eps=eps)
    guesses["corner"] = (sol.x, sol.y, sol.p[0])
    w = -lam[1] / (lam[0] + lam[1])
    res["frozen"]["J00"], res["frozen"]["u_corner"] = J, float(w * (c - 1))
    print("frozen:", {k: round(v, 5) for k, v in res["frozen"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    save(name, "rates", res)
    for tau in taus:
        rm = Joint(mdp, c, tau * gap)
        row = {}
        for k, v in list(dirs.items()) + [("corner", None)]:
            try:
                if k == "corner":
                    J, lam, sol = rm.solve(Ccorner, [-gap, -gap], guess=guesses[k], eps=eps)
                    w = -lam[1] / (lam[0] + lam[1])
                    row["J00"], row["u_corner"] = J, float(w * (c - 1))
                else:
                    I, lam, sol = rm.solve(v, -gap, guess=guesses[k], eps=eps)
                    row[k] = I
                guesses[k] = (sol.x, sol.y, sol.p[0])
            except Exception as ex:   # noqa
                row[k] = None
        res["real"][str(tau)] = row
        print(f"real max, tau = {tau} x gap:", {k: (round(v, 5) if v is not None else None) for k, v in row.items()},
              f"{time.time() - t0:.0f}s", flush=True)
        save(name, "rates", res)


def sim(name, c=2.0, alphas=(0.3, 0.2, 0.15, 0.1), us=(0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25), runs=300, T=2_000_000,
        seed=5):
    """real and frozen two-learner Q-learning with the same random numbers"""
    m = get_mdp(name)
    lm = TB.LinModel(m)
    _, s_ev, a_bad, gap = lm.events()[0]
    U = np.array(us)
    out = {"u": list(us), "alphas": list(alphas), "runs": runs, "T": T}
    Sn = len(m.states)
    cum = np.cumsum(m.P[m.states].reshape(m.n, m.S), axis=1)
    Rx = m.R[m.states].reshape(m.n, m.S)
    star = np.array([m.idx(s2, m.pi[s2]) if not m.terminal[s2] else 0 for s2 in range(m.S)])
    i_opt, i_bad = m.idx(s_ev, m.pi[s_ev]), m.idx(s_ev, a_bad)
    for mode in ("real", "frozen"):
        rng = np.random.default_rng(seed)
        al = np.repeat(np.asarray(alphas, float), runs)
        nr = len(al)
        rows = np.arange(nr)
        Qs = [np.tile(m.q_vec(), (nr, 1)), np.tile(m.q_vec(), (nr, 1))]
        steps = [al, c * al]
        wrong = np.zeros((nr, len(U)))
        cnt = 0
        t0 = time.time()
        for t in range(T):
            x = rng.integers(m.n, size=nr)
            u = rng.random(nr)
            s2 = np.minimum((u[:, None] > cum[x]).sum(axis=1), m.S - 1)
            for Q, st in zip(Qs, steps):
                if mode == "real":
                    vn = Q.reshape(nr, Sn, m.A).max(axis=2)[rows, np.maximum(m.row[s2], 0)]
                else:
                    vn = Q[rows, star[s2]]
                vn = np.where(m.terminal[s2], 0.0, vn)
                Q[rows, x] += st * (Rx[x, s2] + m.gamma * vn - Q[rows, x])
            if t >= T // 10 and t % 10 == 0:
                g1 = Qs[0][:, i_opt] - Qs[0][:, i_bad]
                g2 = Qs[1][:, i_opt] - Qs[1][:, i_bad]
                wrong += (g1[:, None] + (U / (c - 1))[None, :] * (g1 - g2)[:, None]) < 0
                cnt += 1
        res = {}
        for j, a in enumerate(alphas):
            p = wrong[j * runs:(j + 1) * runs] / cnt
            res[str(a)] = {"p": p.mean(axis=0).tolist(), "se": (p.std(axis=0, ddof=1) / np.sqrt(runs)).tolist()}
            print(mode, a, [f"{v:.2e}" for v in res[str(a)]["p"]], flush=True)
        out[mode] = res
        print(mode, f"{time.time() - t0:.0f}s", flush=True)
        save(name, "sim", out)


if __name__ == "__main__":
    {"rates": rates, "sim": sim}[sys.argv[1]](sys.argv[2])
