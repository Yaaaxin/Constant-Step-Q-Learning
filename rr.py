# RQ3: why does Richardson-Romberg (2 Q_alpha - Q_2alpha) make decisions worse at alpha = 0.2
# and better at alpha = 0.05 (pilot2)?
#
# Same tools as rate_markov.py, but for the pair (Q_alpha, Q_2alpha) driven by the SAME trajectory
# (uniform random actions). In the time unit of alpha, the pair moves with
#     phi1' = Y(phi1),   phi2' = 2 Y(phi2)        (same noise for both)
# so the Hamiltonian is log Perron root of  sum_k P(k|z) T(z'|z,k) exp(p1_z z(phi1) + 2 p2_z z(phi2)).
# The wrong decision of RR is the event D.(2 phi1 - phi2) <= -gap, its rate is I_RR.
# Mean and variance of the RR gap are exact (moment equations of the 16-dim linear system).
#
# My guess before running it: RR has a bigger variance (so worse when alpha is big) but a better
# exponential rate, because the streak of bad luck that pushes Q_alpha down pushes Q_2alpha down
# even more, and 2 Q_alpha - Q_2alpha cancels a part of it.
#
# python rr.py   (~10 min, the 14-dim instantons are slower)

import json
import os
import time

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_continuous_lyapunov
from scipy.stats import norm

import bias as BI
import pilot as P
import rate as R
import rate_markov as RM

G = P.GAMMA
NX = P.NX
n = R.n
m2 = 2 * n


class JointModel:
    def __init__(self, ratio=2.0):
        """the pair (Q_alpha, Q_{ratio * alpha}) on the same trajectory"""
        self.c = c = ratio
        base = RM.MarkovModel("markov")
        self.b = base
        self.A = np.block([[base.A, np.zeros((n, n))], [np.zeros((n, n)), c * base.A]])
        self.G = np.block([[base.G, c * base.G], [c * base.G, c * c * base.G]])
        self.SIG = solve_continuous_lyapunov(self.A, self.G)
        self.SIG_I = np.linalg.inv(self.SIG)
        self.Dr = np.concatenate([2 * R.D, -R.D])          # the RR gap
        self.Pd = np.eye(m2) - np.outer(self.Dr, self.Dr) / (self.Dr @ self.Dr)

    def H(self, y, p):
        b = self.b
        N = len(p)
        y = np.clip(np.nan_to_num(y), -1e4, 1e4)
        p = np.clip(np.nan_to_num(p), -50, 50)
        z1 = b.rho + y[:, :n] @ b.DZ.T
        z2 = b.rho + y[:, n:] @ b.DZ.T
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
        EXo = np.zeros((len(b.zo), n))
        EXo[b.active, b.zr[b.active]] = 1.0
        gp = np.concatenate([(q * z1) @ EXo, self.c * (q * z2) @ EXo], axis=1)
        gy = np.concatenate([(q * p1) @ b.DZ, self.c * (q * p2) @ b.DZ], axis=1)
        return np.log(lam) + mx[:, 0], gp, gy

    def instanton(self, Dv, level, eps=0.01, tol=1e-8, guess=None, max_nodes=40000):
        """optimal path from 0 to {Dv . phi = level} (Dv in R^14)"""
        Pd = np.eye(m2) - np.outer(Dv, Dv) / (Dv @ Dv)
        j = int(np.argmax(np.abs(Dv)))
        keep = [i for i in range(m2) if i != j]      # drop one dependent equation of Pd p = 0

        def f(s, y, par):
            ph, p = y[:m2].T, y[m2:2 * m2].T
            H, gp, gy = self.H(ph, p)
            return par[0] * np.vstack([gp.T, -gy.T, np.einsum("ni,ni->n", p, gp)[None]])

        def bc(ya, yb, par):
            ph0, p0, V0 = ya[:m2], ya[m2:2 * m2], ya[2 * m2]
            return np.concatenate([p0 - self.SIG_I @ ph0, [ph0 @ self.SIG_I @ ph0 - eps ** 2, V0 - eps ** 2 / 2],
                                   [Dv @ yb[:m2] - level], (Pd @ yb[m2:2 * m2])[keep]])

        if guess is None:
            M = self.SIG @ self.A.T @ self.SIG_I
            phis = level * self.SIG @ Dv / (Dv @ self.SIG @ Dv)
            w, V = np.linalg.eig(M)
            T = np.log(np.sqrt(phis @ self.SIG_I @ phis) / eps) / np.min(w.real)
            s = np.linspace(0, 1, 500)
            ph = np.real(np.einsum("ij,nj,jk,k->ni", V, np.exp(np.outer(s * T - T, w)), np.linalg.inv(V), phis))
            y = np.vstack([ph.T, (ph @ self.SIG_I.T).T, 0.5 * np.einsum("ni,ij,nj->n", ph, self.SIG_I, ph)[None]])
        else:
            s, y, T = guess
        with np.errstate(all="ignore"):
            sol = solve_bvp(f, bc, s, y, p=[T], tol=tol, max_nodes=max_nodes)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        return float(sol.y[2 * m2, -1]), float(sol.y[m2:2 * m2, -1] @ Dv / (Dv @ Dv)), sol

    def instanton_multi(self, C, levels, guess, eps=0.01, tol=1e-8):
        """optimal path from 0 to the set {C phi = levels} (several linear conditions at the end).
        At the end p must be a combination of the rows of C; the coefficients (returned) are the
        derivatives of the cost with respect to the levels."""
        C = np.atleast_2d(np.asarray(C, float))
        levels = np.asarray(levels, float)
        from scipy.linalg import null_space
        N = null_space(C).T                      # (m2 - k, m2), N p(T) = 0

        def f(s, y, par):
            ph, p = y[:m2].T, y[m2:2 * m2].T
            H, gp, gy = self.H(ph, p)
            return par[0] * np.vstack([gp.T, -gy.T, np.einsum("ni,ni->n", p, gp)[None]])

        def bc(ya, yb, par):
            ph0, p0, V0 = ya[:m2], ya[m2:2 * m2], ya[2 * m2]
            return np.concatenate([p0 - self.SIG_I @ ph0, [ph0 @ self.SIG_I @ ph0 - eps ** 2, V0 - eps ** 2 / 2],
                                   C @ yb[:m2] - levels, N @ yb[m2:2 * m2]])

        s, y, T = guess
        with np.errstate(all="ignore"):
            sol = solve_bvp(f, bc, s, y, p=[T], tol=tol, max_nodes=40000)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        lam = np.linalg.solve(C @ C.T, C @ sol.y[m2:2 * m2, -1])
        return float(sol.y[2 * m2, -1]), lam, sol

    def rate_curve(self, Dv, levels, eps=0.01):
        """from the smallest level up, each one starting from the path of the previous one"""
        out, guess, prev = [], None, None
        c2 = Dv @ self.SIG @ Dv
        for lev in sorted(levels, key=abs):
            e = min(eps, 0.1 * abs(lev) / np.sqrt(c2))
            if guess is not None:
                s, y, T = guess
                y = y.copy()
                y[:2 * m2] *= lev / prev
                guess = (s, y, T)
            try:
                J, dJ, sol = self.instanton(Dv, lev, e, guess=guess)
            except (RuntimeError, np.linalg.LinAlgError):
                try:
                    J, dJ, sol = self.instanton(Dv, lev, e)
                except (RuntimeError, np.linalg.LinAlgError) as ex:
                    print(f"   level {lev}: no solution ({ex}), skipped", flush=True)
                    continue
            out.append((lev, J, dJ))
            guess, prev = (sol.x, sol.y, sol.p[0]), lev
        return np.array(out)


def exact_joint(alpha, ratio=2.0):
    """exact mean and covariance of (delta_alpha, delta_2alpha) (16 dims), same trajectory"""
    rows, T = BI.chain("markov")
    Mc = np.zeros((NX, NX))
    for (z, k, p, y, rho) in rows:
        Mc[z] += p * T[z, k]
    w, v = np.linalg.eig(Mc.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))])
    pi /= pi.sum()
    d = 2 * NX
    L = np.eye(NX * d)
    rhs = np.zeros(NX * d)
    Bs = {}
    for (z, k, p, y, rho) in rows:
        u = np.zeros(NX)
        u[z] = 1
        if y >= 0:
            u[y] -= G
        E = np.outer(np.eye(NX)[z], u)
        B = np.block([[np.eye(NX) - alpha * E, np.zeros((NX, NX))], [np.zeros((NX, NX)), np.eye(NX) - ratio * alpha * E]])
        c = np.zeros(d)
        c[z], c[NX + z] = alpha * rho, ratio * alpha * rho
        Bs[(z, k)] = (B, c)
        for z2 in range(NX):
            if T[z, k, z2]:
                cc = p * T[z, k, z2]
                L[z2 * d:(z2 + 1) * d, z * d:(z + 1) * d] -= cc * B
                rhs[z2 * d:(z2 + 1) * d] += cc * c * pi[z]
    m = np.linalg.solve(L, rhs).reshape(NX, d)
    d2 = d * d
    L2 = np.eye(NX * d2)
    r2 = np.zeros(NX * d2)
    for (z, k, p, y, rho) in rows:
        B, c = Bs[(z, k)]
        BB = np.kron(B, B)
        src = (np.outer(B @ m[z], c) + np.outer(c, B @ m[z]) + np.outer(c, c) * pi[z]).ravel()
        for z2 in range(NX):
            if T[z, k, z2]:
                cc = p * T[z, k, z2]
                L2[z2 * d2:(z2 + 1) * d2, z * d2:(z + 1) * d2] -= cc * BB
                r2[z2 * d2:(z2 + 1) * d2] += cc * src
    S = np.linalg.solve(L2, r2).reshape(NX, d, d).sum(axis=0)
    mean = m.sum(axis=0)
    return mean, S - np.outer(mean, mean)


def main():
    t0 = time.time()
    jm = JointModel()
    Dfull = np.zeros(NX)
    Dfull[P.idx(1, "W")], Dfull[P.idx(1, "R")] = 1, -1
    vecs = {"alpha": np.concatenate([R.D, 0 * R.D]), "2alpha": np.concatenate([0 * R.D, R.D]), "RR": jm.Dr}
    vfull = {"alpha": np.concatenate([Dfull, 0 * Dfull]), "2alpha": np.concatenate([0 * Dfull, Dfull]),
             "RR": np.concatenate([2 * Dfull, -Dfull])}
    res = {"I": {}, "c2": {}}
    levels = -np.array([1, 2, 3, 4, 5, 6, 7])   # the 14-dim paths are slow, the spline uses the slopes too
    cgfs = {}
    rm = os.path.join(P.RES, "rate_markov_results.json")
    for name in ("alpha", "RR"):
        Dv = vecs[name]
        J, _, _ = jm.instanton(Dv, -R.GAP)
        c2 = float(Dv @ jm.SIG @ Dv)
        res["I"][name], res["c2"][name] = J, c2
        print(f"{name}: rate I = {J:.5f}, Gaussian rate {R.GAP ** 2 / (2 * c2):.5f}, c2 = {c2:.3f}  ({time.time() - t0:.0f}s)",
              flush=True)
        if name == "alpha" and os.path.exists(rm):
            # Q_alpha alone is exactly the one-trajectory model of rate_markov.py, no need to redo it
            curve = np.array(json.load(open(rm))["markov"]["curve"])
        else:
            curve = jm.rate_curve(Dv, levels)
        cgfs[name] = (R.CGF(curve, (c2, 0, 0)), c2)
        res[f"curve_{name}"] = curve.tolist()
    sim = json.load(open(os.path.join(P.RES, "pilot2_results.json")))["rr"]
    res["pred"] = {}
    for a in (0.2, 0.1, 0.05, 0.03):
        mean, C = exact_joint(a)
        out = {}
        for name in ("alpha", "RR"):
            k1 = float(vfull[name] @ mean)
            k2 = float(vfull[name] @ C @ vfull[name])
            cgf, c2 = cgfs[name]
            out[name] = {"k1": k1, "k2": k2, "gauss": float(norm.cdf(-(R.GAP + k1) / np.sqrt(k2))),
                         "hybrid2": RM.hybrid2(a, cgf, c2, k1, k2)}
        s = sim.get(str(a))
        if s:
            out["alpha"]["measured"], out["RR"]["measured"] = s["p_wrong_alpha"], s["p_wrong_RR"]
        res["pred"][str(a)] = out
        print(f"alpha {a}: plain  mean {out['alpha']['k1']:+.3f} sd {np.sqrt(out['alpha']['k2']):.3f}  gauss {out['alpha']['gauss']:.2e}"
              f"  hybrid2 {out['alpha']['hybrid2']:.2e}  measured {s['p_wrong_alpha'] if s else float('nan'):.2e}", flush=True)
        print(f"            RR     mean {out['RR']['k1']:+.3f} sd {np.sqrt(out['RR']['k2']):.3f}  gauss {out['RR']['gauss']:.2e}"
              f"  hybrid2 {out['RR']['hybrid2']:.2e}  measured {s['p_wrong_RR'] if s else float('nan'):.2e}", flush=True)
    with open(os.path.join(P.RES, "rr_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
