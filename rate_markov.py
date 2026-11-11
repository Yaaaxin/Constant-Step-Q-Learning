# RQ1 again, but with ONE trajectory (this is what people actually do, and what we did in the
# course project). The pairs (s, a) are not iid anymore, they follow a Markov chain, so:
#  - the Hamiltonian is the log of the principal eigenvalue of the tilted transition matrix
#        K(phi, p)[z, z'] = sum_k P(k|z) T(z'|z, k) exp(p_z (rho_zk - phi_z + gamma phi_y))
#    (standard for stochastic approximation with Markov noise, the noise is averaged by the chain)
#  - mean and variance of the gap are computed exactly with moment equations that keep track of
#    the position of the chain (first moments: 64 unknowns, second moments: 512)
# Then the prediction is the same idea as in rate.py: Lugannani-Rice with the exact mean and
# variance, plus the exact rate for all the cumulants of order >= 3 ("hybrid2").
# For iid sampling I also compute hybrid2, to see how much we lose compared to hybrid (4 cumulants).
#
# Schemes: "markov" = uniform random actions, "egreedy" = eps-greedy with the behaviour fixed
# around pi* (so the extra bias of the real eps-greedy is not in it, see bias.py).
#
# python rate_markov.py iid markov      (~20 min)
# python rate_markov.py egreedy         (very slow for now, did not finish in 45 min)

import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_continuous_lyapunov
from scipy.stats import norm

import bias as BI
import pilot as P
import rate as R

G = P.GAMMA
NX = P.NX
n = R.n
DFULL = np.zeros(NX)
DFULL[P.idx(1, "W")], DFULL[P.idx(1, "R")] = 1.0, -1.0


class MarkovModel:
    def __init__(self, scheme):
        self.scheme = scheme
        rows, T = BI.chain(scheme)
        O = len(rows)
        self.zo = np.array([z for (z, k, p, y, rho) in rows])                        # pair of the outcome
        self.zr = np.array([R.pos.get(z, -1) for (z, k, p, y, rho) in rows])         # reduced coordinate
        self.rho = np.array([rho for (z, k, p, y, rho) in rows])
        self.W = np.zeros((O, NX, NX))
        for o, (z, k, p, y, rho) in enumerate(rows):
            self.W[o, z, :] = p * T[z, k]
        self.DZ = np.zeros((O, n))
        for o, (z, k, p, y, rho) in enumerate(rows):
            if z in R.pos:
                self.DZ[o, R.pos[z]] -= 1.0
                if y >= 0:
                    self.DZ[o, R.pos[y]] += G
        self.active = self.zr >= 0
        Kc = self.W.sum(axis=0)
        w, v = np.linalg.eig(Kc.T)
        self.pi = np.real(v[:, np.argmax(np.real(w))])
        self.pi /= self.pi.sum()
        # linearisation at 0: drift matrix, and noise covariance = Hessian of H in p
        pz = np.array([self.pi[z] * self.W[o, z].sum() for o, z in enumerate(self.zo)])   # P(outcome o)
        EXo = np.zeros((O, n))
        EXo[self.active, self.zr[self.active]] = 1.0
        self.A = np.einsum("o,oi,oj->ij", pz, EXo, -self.DZ)
        h = 1e-4
        Gm = np.zeros((n, n))
        H0 = lambda p: self.H(np.zeros((1, n)), p[None])[0][0]
        for i in range(n):
            for j in range(i, n):
                ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
                Gm[i, j] = Gm[j, i] = (H0(ei + ej) - H0(ei - ej) - H0(-ei + ej) + H0(-ei - ej)) / (4 * h * h)
        self.G = Gm
        self.SIG = solve_continuous_lyapunov(self.A, Gm)
        self.SIG_I = np.linalg.inv(self.SIG)
        self.C2 = float(R.D @ self.SIG @ R.D)
        # time scale for the first guess of the path. With eps-greedy some pairs are visited very
        # rarely (slowest eigenvalue 0.004), and a guess built on that time scale makes solve_bvp fail
        self.lam_guess = 0.08 if scheme == "egreedy" else float(np.min(np.linalg.eigvals(self.A).real))
        self.n_guess = 2000 if scheme == "egreedy" else 400

    def H(self, phi, p, grads=False):
        """log Perron root of K(phi, p) and its gradients, for a batch (N, n)"""
        N = len(p)
        # the Newton iterations of solve_bvp sometimes try crazy points, keep them finite
        phi = np.clip(np.nan_to_num(phi), -1e4, 1e4)
        p = np.clip(np.nan_to_num(p), -50, 50)
        zval = self.rho + phi @ self.DZ.T                                   # (N, O)
        pz = np.where(self.active, p[:, np.maximum(self.zr, 0)], 0.0)       # (N, O)
        # scale out the biggest exponent per row to avoid overflow
        ex = pz * zval
        mx = ex.max(axis=1, keepdims=True)
        E = np.exp(ex - mx)
        Kt = np.einsum("no,ozw->nzw", E, self.W)
        w, vr = np.linalg.eig(Kt)
        i = np.argmax(np.real(w), axis=1)
        lam = np.real(w[np.arange(N), i])
        H = np.log(lam) + mx[:, 0]
        if not grads:
            return H, None, None
        r = np.abs(np.real(vr[np.arange(N), :, i]))
        wl, vl = np.linalg.eig(np.swapaxes(Kt, 1, 2))
        il = np.argmax(np.real(wl), axis=1)
        l = np.abs(np.real(vl[np.arange(N), :, il]))
        Wr = np.einsum("ozw,nw->noz", self.W, r)                            # (N, O, NX)
        q = l[:, self.zo] * Wr[:, np.arange(len(self.zo)), self.zo]         # (N, O)
        q = q * E / (lam[:, None] * np.einsum("nz,nz->n", l, r)[:, None])   # tilted occupation, sums to 1
        EXo = np.zeros((len(self.zo), n))
        EXo[self.active, self.zr[self.active]] = 1.0
        gp = (q * zval) @ EXo
        gphi = (q * pz) @ self.DZ
        return H, gp, gphi

    def instanton(self, level, eps=0.01, guess=None, tol=1e-8):
        D = R.D

        def f(s, y, par):
            phi, p = y[:n].T, y[n:2 * n].T
            H, gp, gphi = self.H(phi, p, grads=True)
            return par[0] * np.vstack([gp.T, -gphi.T, np.einsum("ni,ni->n", p, gp)[None]])

        def bc(ya, yb, par):
            phi0, p0, V0 = ya[:n], ya[n:2 * n], ya[2 * n]
            return np.concatenate([p0 - self.SIG_I @ phi0, [phi0 @ self.SIG_I @ phi0 - eps ** 2, V0 - eps ** 2 / 2],
                                   [D @ yb[:n] - level], (R.Pd @ yb[n:2 * n])[1:]])

        if guess is None:
            M = self.SIG @ self.A.T @ self.SIG_I
            phis = level * self.SIG @ D / self.C2
            w, V = np.linalg.eig(M)
            T = np.log(np.sqrt(phis @ self.SIG_I @ phis) / eps) / self.lam_guess
            s = np.linspace(0, 1, self.n_guess)
            ph = np.real(np.einsum("ij,nj,jk,k->ni", V, np.exp(np.outer(s * T - T, w)), np.linalg.inv(V), phis))
            y = np.vstack([ph.T, (ph @ self.SIG_I.T).T, 0.5 * np.einsum("ni,ij,nj->n", ph, self.SIG_I, ph)[None]])
        else:
            s, y, T = guess
        with np.errstate(all="ignore"):
            sol = solve_bvp(f, bc, s, y, p=[T], tol=tol, max_nodes=30000)
        if sol.status != 0:
            raise RuntimeError(f"level {level}: {sol.message}")
        return float(sol.y[2 * n, -1]), float(sol.y[n:2 * n, -1] @ D / (D @ D)), sol

    def rate_curve(self, levels, eps=0.01):
        out, guess, prev = [], None, None
        for lev in levels:
            e = min(eps, 0.02 * abs(lev) / np.sqrt(self.C2))
            if guess is not None:
                s, y, T = guess
                y = y.copy()
                y[:2 * n] *= lev / prev
                guess = (s, y, T)
            try:
                J, dJ, sol = self.instanton(lev, e, guess=guess, tol=1e-10)
            except (RuntimeError, MemoryError):
                J, dJ, sol = self.instanton(lev, e, tol=1e-10)
            out.append((lev, J, dJ))
            guess, prev = (sol.x, sol.y, sol.p[0]), lev
        return np.array(out)


def exact_mean_var(alpha, scheme):
    """exact mean and variance of the gap for the linearised recursion driven by the chain"""
    rows, T = BI.chain(scheme)
    M = np.zeros((NX, NX))
    for (z, k, p, y, rho) in rows:
        M[z] += p * T[z, k]
    w, v = np.linalg.eig(M.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))])
    pi /= pi.sum()
    L = np.eye(NX * NX)
    rhs = np.zeros(NX * NX)
    Bs = {}
    for (z, k, p, y, rho) in rows:
        u = np.zeros(NX)
        u[z] = 1
        if y >= 0:
            u[y] -= G
        B = np.eye(NX) - alpha * np.outer(np.eye(NX)[z], u)
        c = np.zeros(NX)
        c[z] = alpha * rho
        Bs[(z, k)] = (B, c)
        for z2 in range(NX):
            if T[z, k, z2] == 0:
                continue
            cc = p * T[z, k, z2]
            L[z2 * NX:(z2 + 1) * NX, z * NX:(z + 1) * NX] -= cc * B
            rhs[z2 * NX:(z2 + 1) * NX] += cc * c * pi[z]
    m = np.linalg.solve(L, rhs).reshape(NX, NX)
    N2 = NX * NX
    L2 = np.eye(NX * N2)
    r2 = np.zeros(NX * N2)
    for (z, k, p, y, rho) in rows:
        B, c = Bs[(z, k)]
        BB = np.kron(B, B)
        src = (np.outer(B @ m[z], c) + np.outer(c, B @ m[z]) + np.outer(c, c) * pi[z]).ravel()
        for z2 in range(NX):
            if T[z, k, z2] == 0:
                continue
            cc = p * T[z, k, z2]
            L2[z2 * N2:(z2 + 1) * N2, z * N2:(z + 1) * N2] -= cc * BB
            r2[z2 * N2:(z2 + 1) * N2] += cc * src
    S = np.linalg.solve(L2, r2).reshape(NX, NX, NX).sum(axis=0)
    mean = m.sum(axis=0)
    return float(DFULL @ mean), float(DFULL @ S @ DFULL - (DFULL @ mean) ** 2)


def hybrid2(alpha, cgf, c2, k1, k2):
    """Lugannani-Rice with exact mean k1 and variance k2, and Lambda_0 for the orders >= 3"""
    rest = lambda s, d=0: cgf(s, d) - [c2 * s ** 2 / 2, c2 * s, c2][d]
    K = lambda t: k1 * t + k2 * t ** 2 / 2 + rest(alpha * t) / alpha
    K1 = lambda t: k1 + k2 * t + rest(alpha * t, 1)
    K2 = lambda t: k2 + alpha * rest(alpha * t, 2)
    return R.lugannani_rice(-R.GAP, K, K1, K2, 0.999 * cgf.smin / alpha)


def main(parts):
    t0 = time.time()
    f = os.path.join(P.RES, "rate_markov_results.json")
    res = json.load(open(f)) if os.path.exists(f) else {}
    sims = json.load(open(os.path.join(P.RES, "pilot_results.json")))["schemes"]
    alphas = [0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05]
    if "iid" in parts:
        # iid: hybrid2 against the 4-cumulant hybrid of rate.py, to see what we lose with only 2
        rr = json.load(open(os.path.join(P.RES, "rate_results.json")))
        cgf_iid = R.CGF(np.array(rr["curve"]), rr["c_exact_moments"])
        res["iid"] = {str(a): {"hybrid2": hybrid2(float(a), cgf_iid, rr["c_exact_moments"][0], 0.0, rr["pred"][str(a)]["kappa"][0]),
                               "hybrid4": rr["pred"][str(a)]["hybrid"]} for a in rr["pred"]}
        for a, v in res["iid"].items():
            print(f"iid alpha {a}: hybrid2 {v['hybrid2']:.3e}  hybrid4 {v['hybrid4']:.3e}  ratio {v['hybrid2'] / v['hybrid4']:.3f}")
    for scheme in ("markov", "egreedy"):
        if scheme not in parts:
            continue
        mm = MarkovModel(scheme)
        # check: Sigma from the Hamiltonian vs the exact variance at small alpha
        k1s, k2s = exact_mean_var(1e-3, scheme)
        print(f"{scheme}: C2 from H {mm.C2:.4f}, from exact moments at alpha=1e-3 {k2s / 1e-3:.4f}", flush=True)
        if scheme == "markov":
            levels = -np.concatenate([np.linspace(0.05, 1, 20), np.linspace(1.1, 9, 80)])
        else:   # slower, so fewer levels (the spline uses the slopes too, it is enough)
            levels = -np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8, 9])
        curve = mm.rate_curve(levels)
        J, _, _ = mm.instanton(-R.GAP, eps=0.005)
        Ig = R.GAP ** 2 / (2 * mm.C2)
        print(f"   rate I = {J:.5f}   Gaussian {Ig:.5f}   ({time.time() - t0:.0f}s)", flush=True)
        cgf = R.CGF(curve, (mm.C2, 0, 0))
        out = {"C2_H": mm.C2, "C2_moments": k2s / 1e-3, "I": J, "I_gauss": Ig, "curve": curve.tolist(), "pred": {}}
        for a in alphas:
            k1, k2 = exact_mean_var(a, scheme)
            hy = hybrid2(a, cgf, mm.C2, k1, k2)
            g = float(norm.cdf(-(R.GAP + k1) / np.sqrt(k2)))
            sm = sims[scheme]["sim"][str(a)]
            meas, se = sm["p_wrong_state1"], sm["se_state1"]
            out["pred"][str(a)] = {"k1": k1, "k2": k2, "gauss": g, "hybrid2": hy, "measured": meas, "se": se}
            txt = ""
            if scheme == "egreedy":   # same, but with the measured mean gap (it has the extra bias of the flips)
                k1m = sm["mean_gap_state1"] - R.GAP
                hym = hybrid2(a, cgf, mm.C2, k1m, k2)
                out["pred"][str(a)]["hybrid2_measured_mean"] = hym
                txt = f"  hybrid2 with measured mean {hym:.3e} (x{meas / hym:.2f})"
            print(f"   alpha {a}: measured {meas:.3e}  Gaussian (exact mean, var) {g:.3e} (x{meas / g:.2f})  "
                  f"hybrid2 {hy:.3e} (x{meas / hy:.2f}){txt}", flush=True)
        res[scheme] = out
        with open(f, "w") as fh:
            json.dump(res, fh, indent=1)
    with open(f, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "plot"]
    if "plot" not in sys.argv[1:]:
        main(args or ["iid", "markov"])
