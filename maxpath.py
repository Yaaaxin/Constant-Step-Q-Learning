# Does the max matter on the rare paths of the two-learner system?
#
# All my rates are computed for the linearised recursion, where the bootstrap term of every pair
# uses pi*(s'). For one learner this is exact for the rate: before the gap of state 1 reaches 0
# the greedy action IS pi*, so the max does nothing on the way to the event. With two learners
# on the same trajectory it is not true anymore: compare_weights.py shows that on the optimal
# path of the combined event one learner (or both) is already wrong in state 1 before the
# combination is. On that part of the path the real learner bootstraps on Q(1,R), not Q(1,W).
#
# Here the Hamiltonian keeps the real max:
#     z = r + gamma * max_a Q(s', a) - Q(s, a),     Q = q* + phi
# (the max is smoothed with a small temperature tau so that Hamilton's equations have a
# derivative; tau -> 0 is checked). Everything else is the same as rr.py.
#
# python maxpath.py

import json
import os
import sys

import numpy as np

import bias as BI
import pilot as P
import rate as R
import rr as RR
from extrapolate import direction, load, save

n = R.n
G = P.GAMMA


class TrueMaxJoint(RR.JointModel):
    def __init__(self, ratio=2.0, tau=0.1):
        super().__init__(ratio)
        self.tau = tau
        rows, _ = BI.chain("markov")
        O = len(rows)
        self.nonterm = np.zeros(O, bool)
        self.vnext = np.zeros(O)
        self.qR, self.qW = np.zeros(O), np.zeros(O)
        self.ER, self.EW = np.zeros((O, n)), np.zeros((O, n))
        for o, (z, k, p, y, rho) in enumerate(rows):
            s2 = P.NEXT[z, k]
            if P.ABS[s2] or z not in R.pos:
                continue
            self.nonterm[o] = True
            iR, iW = P.idx(s2, "R"), P.idx(s2, "W")
            self.qR[o], self.qW[o] = P.q_star[iR], P.q_star[iW]
            self.vnext[o] = max(self.qR[o], self.qW[o])
            if iR in R.pos:
                self.ER[o, R.pos[iR]] = 1.0
            if iW in R.pos:
                self.EW[o, R.pos[iW]] = 1.0
        self.EXo = np.zeros((O, n))
        self.EXo[self.b.active, self.b.zr[self.b.active]] = 1.0

    def target(self, phi):
        """z for every outcome with the real max, and the weights of the two actions in the max"""
        aR = self.qR + phi @ self.ER.T
        aW = self.qW + phi @ self.EW.T
        mx = np.maximum(aR, aW)
        m = mx + self.tau * np.log(np.exp((aR - mx) / self.tau) + np.exp((aW - mx) / self.tau))
        sR = 1.0 / (1.0 + np.exp(np.clip((aW - aR) / self.tau, -700, 700)))
        z = self.b.rho - phi @ self.EXo.T + np.where(self.nonterm, G * (m - self.vnext), 0.0)
        return z, np.where(self.nonterm, sR, 0.0), np.where(self.nonterm, 1.0 - sR, 0.0)

    def H(self, y, p):
        b = self.b
        N = len(p)
        y = np.clip(np.nan_to_num(y), -1e4, 1e4)
        p = np.clip(np.nan_to_num(p), -50, 50)
        z1, r1, w1 = self.target(y[:, :n])
        z2, r2, w2 = self.target(y[:, n:])
        idx = np.maximum(b.zr, 0)
        p1 = np.where(b.active, p[:, :n][:, idx], 0.0)
        p2 = np.where(b.active, p[:, n:][:, idx], 0.0)
        ex = p1 * z1 + self.c * p2 * z2
        mx = ex.max(axis=1, keepdims=True)
        E = np.exp(ex - mx)
        Kt = np.einsum("no,ozw->nzw", E, b.W)
        w, vr = np.linalg.eig(Kt)
        i = np.argmax(np.real(w), axis=1)
        lam = np.real(w[np.arange(N), i])
        r = np.abs(np.real(vr[np.arange(N), :, i]))
        wl, vl = np.linalg.eig(np.swapaxes(Kt, 1, 2))
        il = np.argmax(np.real(wl), axis=1)
        l = np.abs(np.real(vl[np.arange(N), :, il]))
        Wr = np.einsum("ozw,nw->noz", b.W, r)
        q = l[:, b.zo] * Wr[:, np.arange(len(b.zo)), b.zo]
        q = q * E / (lam[:, None] * np.einsum("nz,nz->n", l, r)[:, None])
        gp = np.concatenate([(q * z1) @ self.EXo, self.c * (q * z2) @ self.EXo], axis=1)
        g1 = -(q * p1) @ self.EXo + G * ((q * p1 * r1) @ self.ER + (q * p1 * w1) @ self.EW)
        g2 = -(q * p2) @ self.EXo + G * ((q * p2 * r2) @ self.ER + (q * p2 * w2) @ self.EW)
        return np.log(lam) + mx[:, 0], gp, np.concatenate([g1, self.c * g2], axis=1)


def main(c=2.0):
    cmp_ = load()["compare"][str(c)]
    out = load().get("maxpath", {})
    out.setdefault(str(c), {})
    lin = RR.JointModel(c)
    for name in ("plain", "RR", "variance", "rate"):
        w = cmp_["points"][name]["w"]
        Dv = direction(w)
        row = {"w": w, "I_linear": cmp_["points"][name]["I"]}
        guess = None
        Il, _, sol = lin.instanton(Dv, -R.GAP)
        guess = (sol.x, sol.y, sol.p[0])
        for tau in (1.0, 0.3, 0.1, 0.03):       # continuation in tau, starting from the linear path
            tm = TrueMaxJoint(c, tau)
            try:
                I, _, sol = tm.instanton(Dv, -R.GAP, guess=guess)
                guess = (sol.x, sol.y, sol.p[0])
                g1, g2 = R.D @ sol.y[:n, -1], R.D @ sol.y[n:2 * n, -1]
                row[f"I_max_tau{tau}"] = I
                row[f"end_tau{tau}"] = [float(g1), float(g2)]
            except Exception as ex:   # noqa
                row[f"I_max_tau{tau}"] = None
                print("   failed", name, tau, ex, flush=True)
        out[str(c)][name] = row
        print(f"c = {c} {name:9s} w = {w:.3f}: linear {row['I_linear']:.4f} | with the real max: " +
              "  ".join(f"tau={t}: {row.get(f'I_max_tau{t}')}" for t in (1.0, 0.3, 0.1, 0.03)), flush=True)
        save("maxpath", out)


def scan(c=2.0, us=(0.5, 0.8, 0.9)):
    """real-max rate on more weights, to find where its maximum is"""
    out = load().get("maxpath_scan", {})
    out.setdefault(str(c), {})
    lin = RR.JointModel(c)
    for u in us:
        w = u / (c - 1)
        Dv = direction(w)
        Il, _, sol = lin.instanton(Dv, -R.GAP)
        guess = (sol.x, sol.y, sol.p[0])
        row = {"w": w, "I_linear": Il}
        for tau in (1.0, 0.3, 0.1):
            try:
                I, _, sol = TrueMaxJoint(c, tau).instanton(Dv, -R.GAP, guess=guess)
                guess = (sol.x, sol.y, sol.p[0])
                row[f"I_max_tau{tau}"] = I
                row[f"end_tau{tau}"] = [float(R.D @ sol.y[:n, -1]), float(R.D @ sol.y[n:2 * n, -1])]
            except Exception as ex:   # noqa
                row[f"I_max_tau{tau}"] = None
        out[str(c)][str(u)] = row
        print(f"c = {c} u = {u}: linear {Il:.4f} | real max: " + "  ".join(f"tau={t}: {row.get(f'I_max_tau{t}')}" for t in (1.0, 0.3, 0.1)),
              flush=True)
        save("maxpath_scan", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "scan":
        scan(float(sys.argv[2]) if len(sys.argv) > 2 else 2.0)
    else:
        main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
