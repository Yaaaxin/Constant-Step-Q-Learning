# The smallest model where the max changes the exponent (THEORY.md, section 5).
#
# One state, two actions.  A: stays with probability q (reward rL) or stops (reward rE).
#                          B: stops at once with reward b, so Q_B = b, no noise.
# Real update of Q_A when it stays:   rL + gamma * max(Q_A, b) - Q_A
# Frozen policy:                      rL + gamma * Q_A - Q_A
# Two learners (steps alpha and c alpha) on the same samples, read-out
#     (1 + w) (Q1 - b) - w (Q2 - b) <= 0   =  wrong decision.
# The joint system has only 2 dimensions, so the rate can be computed GLOBALLY: I shoot the whole
# fan of optimal paths that leave q* (one angle) and take the cheapest point of the error set.
# No path can be missed like with a boundary value solver. This is still numerics, not a proof.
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


def rhs(t, y, real, tau):
    x1, x2, p1, p2 = y[0], y[1], y[2], y[3]
    l1, d1 = zL(x1, real, tau)
    l2, d2 = zL(x2, real, tau)
    e1, e2 = RHO_E - x1, RHO_E - x2
    aL, aE = p1 * l1 + C * p2 * l2, p1 * e1 + C * p2 * e2
    mx = max(aL, aE, 0.0)
    wL, wE, w0 = 0.5 * Q * np.exp(aL - mx), 0.5 * (1 - Q) * np.exp(aE - mx), 0.5 * np.exp(-mx)
    Z = wL + wE + w0
    wL, wE = wL / Z, wE / Z
    Hp1, Hp2 = wL * l1 + wE * e1, C * (wL * l2 + wE * e2)
    Hx1, Hx2 = wL * p1 * d1 - wE * p1, C * (wL * p2 * d2 - wE * p2)
    return [Hp1, Hp2, -Hx1, -Hx2, p1 * Hp1 + p2 * Hp2]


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
    wL, wE = wL / Z, wE / Z
    Hp1, Hp2 = wL * l1 + wE * e1, C * (wL * l2 + wE * e2)
    Hx1, Hx2 = wL * p1 * d1 - wE * p1, C * (wL * p2 * d2 - wE * p2)
    return np.stack([Hp1, Hp2, -Hx1, -Hx2, p1 * Hp1 + p2 * Hp2], axis=1)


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


def run_fan():
    S = sigma()
    res = {"delta": DELTA, "c": C, "u": UGRID, "sigma": S.tolist()}
    for name, real in (("frozen", False), ("real", True)):
        t0 = time.time()
        P = fan(real)
        g1, g2 = DELTA + P[:, 0], DELTA + P[:, 1]
        I = []
        for u in UGRID:
            w = u / (C - 1)
            m = (1 + w) * g1 - w * g2 <= 0
            I.append(float(P[m, 2].min()) if m.any() else None)
        res[name] = I
        near = (np.abs(g1) < 0.01) & (np.abs(g2) < 0.01)
        res[name + "_J00"] = float(P[near, 2].min()) if near.any() else None
        print(name, [None if v is None else round(v, 4) for v in I], "J(0,0) ~", res[name + "_J00"], f"{time.time() - t0:.0f}s",
              flush=True)
        save("fan", res)
    a = np.array([1.0, 0.0])
    print("Gaussian rate of the plain learner:", DELTA ** 2 / (2 * a @ S @ a))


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


if __name__ == "__main__":
    {"fan": run_fan, "sim": sim}[sys.argv[1]]()
