# Small checks that go with THEORY.md (nothing heavy).
#   counter : the two-branch counter-example for the corner characterisation
#   concave : quasi-concavity of I(w) on all the scans saved so far
#   scope   : for one learner, is "state 1 wrong" really the cheapest exit from the region where the
#             whole greedy policy is right? Exact rates of the other wrong decisions, and the smallest
#             gap of every other state along the optimal path.
#
# python theory_checks.py counter | concave | scope | scope_markov

import json
import os
import sys

import numpy as np

import pilot as P
import tabular as TB


def counter():
    S1 = np.array([[1.0, 1.0], [1.0, 2.0]])
    S2 = np.array([[5.0, 7.0], [7.0, 10.0]])
    m = np.array([1.0, 1.0])
    J = lambda g: min(0.5 * (g - m) @ np.linalg.solve(S, g - m) for S in (S1, S2))
    print("J(0,0) =", J(np.zeros(2)))
    ws = np.linspace(0, 3, 3001)
    I = []
    for w in ws:
        a = np.array([1 + w, -w])
        I.append(min((a @ m) ** 2 / (2 * a @ S @ a) for S in (S1, S2)))     # distance to the half plane a.g <= 0
    I = np.array(I)
    print("max over w of I(w) =", I.max(), "at w =", ws[I.argmax()], "  (formula: 1/4 at w = 1)")
    for S in (S1, S2):
        a = np.array([2.0, -1.0])
        print("   end point of this branch at w = 1:", m - S @ a * (a @ m) / (a @ S @ a))
    # smoothed version: brute force on a grid
    eps = 0.05
    g1, g2 = np.meshgrid(np.linspace(-6, 6, 1201), np.linspace(-6, 6, 1201), indexing="ij")
    G = np.stack([g1, g2], axis=-1) - m
    Jk = [0.5 * np.einsum("...i,ij,...j->...", G, np.linalg.inv(S), G) for S in (S1, S2)]
    Je = -eps * np.log(0.5 * (np.exp(-Jk[0] / eps) + np.exp(-Jk[1] / eps)))
    best = max(Je[(1 + w) * g1 - w * g2 <= 0].min() for w in np.linspace(0, 3, 301))
    print(f"smooth version (eps = {eps}): max over w of I(w) = {best:.4f},  J(0,0) = {Je[600, 600]:.4f}")


def concave():
    d = json.load(open(os.path.join(P.RES, "extrapolate_results.json")))
    scans = {}
    for c, r in d["rate"].items():
        scans[f"frozen c={c}"] = sorted((float(u), v["I"]) for u, v in r.items() if u != "w_gauss_opt" and v["I"] is not None)
    real = {0.0: d["maxpath"]["2.0"]["plain"]["I_max_tau0.03"]}
    for u, row in d["tau_check"]["2.0"].items():
        v = [row.get(f"tau{t}") for t in (0.01, 0.03, 0.1)]
        v = [x for x in v if x is not None]
        if v:
            real[float(u)] = v[0]
    for u, row in d["maxpath_scan"]["2.0"].items():
        real.setdefault(float(u), row["I_max_tau0.1"])
    scans["real max c=2.0 (mixed temperatures 0.01 / 0.1)"] = sorted(real.items())
    for name, pts in scans.items():
        I = np.array([p[1] for p in pts])
        k = I.argmax()
        ok = np.all(np.diff(I[:k + 1]) >= -1e-4) and np.all(np.diff(I[k:]) <= 1e-4)
        print(f"{name}: {len(pts)} weights, goes up then down (no valley): {ok}")


def scope():
    import generality as GE
    for name, mdp in (("student dilemma", TB.student()), ("Garnet 72", TB.garnet(*GE.CONFIGS["S6_A2_b3_g0.9"], np.random.default_rng(72)))):
        lm = TB.LinModel(mdp)
        ev = lm.events()
        print(name)
        for (IG, s, a, gap) in ev:
            Dv = lm.D(s, a)
            try:
                I, _, sol = lm.instanton(Dv, -gap, eps=0.01 * gap / np.sqrt(Dv @ lm.SIG @ Dv))
            except Exception:   # noqa
                print(f"   state {s}, action {a}: Gaussian rate {IG:.4f}, exact rate not solved")
                continue
            # smallest value, along the path, of every other gap Q(s', pi*) - Q(s', a')
            phi = np.zeros((sol.y.shape[1], mdp.n))
            phi[:, lm.keep] = sol.y[:lm.nk].T
            worst = None
            for s2 in mdp.states:
                for a2 in range(mdp.A):
                    if a2 == mdp.pi[s2] or (s2 == s and a2 == a):
                        continue
                    g = mdp.q[s2, mdp.pi[s2]] - mdp.q[s2, a2] + phi[:, mdp.idx(s2, mdp.pi[s2])] - phi[:, mdp.idx(s2, a2)]
                    if worst is None or g.min() < worst[0]:
                        worst = (float(g.min()), int(s2), int(a2), float(mdp.q[s2, mdp.pi[s2]] - mdp.q[s2, a2]))
            print(f"   state {s}, action {a}: Gaussian rate {IG:.4f}, exact rate {I:.4f} | on this path the closest other "
                  f"decision is (state {worst[1]}, action {worst[2]}): its gap goes from {worst[3]:.3f} down to {worst[0]:.3f}")



def scope_markov():
    """the same check for the model of the main line: student dilemma, ONE trajectory, uniform actions"""
    import rate as R
    import rate_markov as RM
    mm = RM.MarkovModel("markov")
    names = [f"({s},{a})" for s in P.STATES for a in P.ACTS]
    D0, Pd0, C20 = R.D.copy(), R.Pd.copy(), mm.C2
    print("student dilemma, one trajectory")
    for s in (1, 2, 3):
        a_opt, a_bad = P.ACTS[P.opt[s - 1]], P.ACTS[1 - P.opt[s - 1]]
        D = np.zeros(R.n)
        D[R.pos[P.idx(s, a_opt)]], D[R.pos[P.idx(s, a_bad)]] = 1.0, -1.0
        gap = float(P.gaps[s - 1])
        R.D, R.Pd, mm.C2 = D, np.eye(R.n) - np.outer(D, D) / (D @ D), float(D @ mm.SIG @ D)
        IG = gap ** 2 / (2 * mm.C2)
        try:
            I, _, sol = mm.instanton(-gap, eps=0.01 * gap / np.sqrt(mm.C2))
        except Exception:   # noqa
            print(f"   state {s}: Gaussian rate {IG:.4f}, exact rate not solved")
            continue
        phi = sol.y[:R.n].T
        worst = None
        for s2 in (1, 2, 3):
            if s2 == s:
                continue
            o, b = P.ACTS[P.opt[s2 - 1]], P.ACTS[1 - P.opt[s2 - 1]]
            g = P.gaps[s2 - 1] + phi[:, R.pos[P.idx(s2, o)]] - phi[:, R.pos[P.idx(s2, b)]]
            if worst is None or g.min() < worst[0]:
                worst = (float(g.min()), s2, float(P.gaps[s2 - 1]))
        g4 = P.gaps[3] + phi[:, R.pos[P.idx(4, "R")]]       # Q(4, W) never moves
        print(f"   state {s}: Gaussian rate {IG:.4f}, exact rate {I:.4f} | closest other decision: state {worst[1]}, gap from "
              f"{worst[2]:.3f} down to {worst[0]:.3f} (state 4: from {P.gaps[3]:.0f} down to {g4.min():.0f})")
    R.D, R.Pd, mm.C2 = D0, Pd0, C20


if __name__ == "__main__":
    {"counter": counter, "concave": concave, "scope": scope, "scope_markov": scope_markov}[sys.argv[1]]()
