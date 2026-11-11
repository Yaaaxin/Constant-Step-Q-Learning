# The same tools as rate.py, but for ANY tabular MDP (iid sampling of the pairs).
# I wrote rate.py only for the student dilemma, and one MDP is not enough to claim anything.
#
#   mdp = TabularMDP(P, R, gamma, terminal)      P[s, a, s'], R[s, a, s'], terminal = bool mask
#   lm = LinModel(mdp)                           linearised Q-learning around q*
#   lm.events()                                  all the (state, wrong action) with their Gaussian rate
#   lm.rate(D, gap)                              exact rate of the event {D.delta <= -gap}
#   lm.rate(D, gap, additive=True)               same, but the randomness of the bootstrap term is
#                                                averaged out (only additive noise is left)
#   simulate(mdp, alphas, ...)                   real Q-learning, to check
#
# The Jacobian of Hamilton's equations is given to solve_bvp in closed form, otherwise it is too
# slow when there are 40+ pairs (FrozenLake).

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm


class TabularMDP:
    def __init__(self, P, R, gamma, terminal=None):
        self.P, self.R, self.gamma = np.asarray(P, float), np.asarray(R, float), gamma
        self.S, self.A = self.P.shape[:2]
        self.terminal = np.zeros(self.S, bool) if terminal is None else np.asarray(terminal, bool)
        self.states = np.where(~self.terminal)[0]
        self.n = len(self.states) * self.A
        self.row = -np.ones(self.S, int)
        self.row[self.states] = np.arange(len(self.states))
        # value iteration
        q = np.zeros((self.S, self.A))
        for _ in range(100000):
            v = np.where(self.terminal, 0.0, q.max(axis=1))
            qn = np.einsum("sat,sat->sa", self.P, self.R + gamma * v[None, None, :])
            qn[self.terminal] = 0.0
            if np.max(np.abs(qn - q)) < 1e-13:
                break
            q = qn
        self.q = qn
        self.v = np.where(self.terminal, 0.0, qn.max(axis=1))
        self.pi = qn.argmax(axis=1)

    def idx(self, s, a):
        return self.row[s] * self.A + a

    def q_vec(self):
        return self.q[self.states].ravel()

    def min_tie(self):
        """smallest gap between the best and the second best action (0 = the optimal action is not unique)"""
        qs = np.sort(self.q[self.states], axis=1)
        return float(np.min(qs[:, -1] - qs[:, -2]))


class LinModel:
    def __init__(self, mdp, tol=1e-9):
        self.mdp = m = mdp
        g = m.gamma
        outs = []   # (x, prob, y, rho)
        for s in m.states:
            for a in range(m.A):
                x = m.idx(s, a)
                for s2 in np.where(m.P[s, a] > 0)[0]:
                    y = -1 if m.terminal[s2] else m.idx(s2, m.pi[s2])
                    outs.append((x, m.P[s, a, s2], y, m.R[s, a, s2] + g * m.v[s2] - m.q[s, a]))
        self.outs_full = outs
        n = m.n
        # full linear model, to find the pairs that never move (no noise reaches them)
        A = np.zeros((n, n))
        Gm = np.zeros((n, n))
        for (x, p, y, rho) in outs:
            A[x, x] += p / n
            if y >= 0:
                A[x, y] -= g * p / n
            Gm[x, x] += p * rho ** 2 / n
        Sig = solve_continuous_lyapunov(A, Gm)
        d = np.diag(Sig)
        self.keep = np.where(d > tol * d.max())[0]
        self.pos = -np.ones(n, int)
        self.pos[self.keep] = np.arange(len(self.keep))
        self.nk = nk = len(self.keep)
        ko = [(self.pos[x], p / n, (self.pos[y] if y >= 0 else -1), rho) for (x, p, y, rho) in outs if self.pos[x] >= 0]
        self.w = np.array([o[1] for o in ko])
        self.xo = np.array([o[0] for o in ko])
        self.rho = np.array([o[3] for o in ko])
        self.wconst = 1.0 - self.w.sum()
        O = len(ko)
        self.EX = np.zeros((O, nk))
        self.EX[np.arange(O), self.xo] = 1.0
        EY = np.zeros((O, nk))
        for o, (x, p, y, rho) in enumerate(ko):
            if y >= 0:
                EY[o, y] = 1.0
        self.DZ = -self.EX + g * EY
        # additive-only version: every outcome of a pair gets the mean bootstrap term of that pair
        px = self.w @ self.EX
        self.DZ_add = (self.EX * (self.w / px[self.xo])[:, None]).T @ self.DZ      # (nk, nk) mean per pair
        self.DZ_add = self.DZ_add[self.xo]
        self.LOGW = np.log(np.append(self.w, max(self.wconst, 1e-300)))
        self.A = np.einsum("o,oi,oj->ij", self.w, self.EX, -self.DZ)
        self.G = np.diag((self.w * self.rho ** 2) @ self.EX)
        self.SIG = solve_continuous_lyapunov(self.A, self.G)
        self.SIG_I = np.linalg.inv(self.SIG)
        self.lam_min = float(np.min(np.linalg.eigvals(self.A).real))

    # events
    def D(self, s, a_wrong):
        m = self.mdp
        v = np.zeros(self.nk)
        v[self.pos[m.idx(s, m.pi[s])]] = 1.0
        v[self.pos[m.idx(s, a_wrong)]] = -1.0
        return v

    def events(self):
        """(Gaussian rate, state, wrong action, gap), sorted, most likely error first"""
        m = self.mdp
        ev = []
        for s in m.states:
            for a in range(m.A):
                if a == m.pi[s] or self.pos[m.idx(s, a)] < 0 or self.pos[m.idx(s, m.pi[s])] < 0:
                    continue
                gap = m.q[s, m.pi[s]] - m.q[s, a]
                Dv = self.D(s, a)
                ev.append((gap ** 2 / (2 * Dv @ self.SIG @ Dv), int(s), int(a), float(gap)))
        return sorted(ev)

    # Hamiltonian
    def ham(self, phi, p, DZ, second=False):
        K = len(self.w)
        z = self.rho + phi @ DZ.T
        pz = p[:, self.xo]
        e = np.concatenate([pz * z, np.zeros((len(p), 1))], axis=1) + self.LOGW
        H = logsumexp(e, axis=1)
        pi = np.exp(e[:, :K] - H[:, None])
        gp = (pi * z) @ self.EX
        gphi = (pi * pz) @ DZ
        if not second:
            return H, gp, gphi
        Hpp = -np.einsum("mi,mj->mij", gp, gp)
        i = np.arange(self.nk)
        Hpp[:, i, i] += (pi * z * z) @ self.EX
        Hff = np.einsum("mo,oi,oj->mij", pi * pz * pz, DZ, DZ, optimize=True) - np.einsum("mi,mj->mij", gphi, gphi)
        Hpf = np.einsum("mo,oi,oj->mij", pi * (z * pz + 1.0), self.EX, DZ, optimize=True) - np.einsum("mi,mj->mij", gp, gphi)
        return H, gp, gphi, Hpp, Hff, Hpf

    def instanton(self, Dv, level, eps=0.01, additive=False, guess=None, tol=1e-8, max_nodes=20000):
        n = self.nk
        DZ = self.DZ_add if additive else self.DZ
        Pd = np.eye(n) - np.outer(Dv, Dv) / (Dv @ Dv)
        j = int(np.argmax(np.abs(Dv)))
        keepeq = [i for i in range(n) if i != j]

        def f(s, y, par):
            phi, p = y[:n].T, y[n:2 * n].T
            H, gp, gphi = self.ham(phi, p, DZ)
            return par[0] * np.vstack([gp.T, -gphi.T, np.einsum("mi,mi->m", p, gp)[None]])

        def fjac(s, y, par):
            phi, p = y[:n].T, y[n:2 * n].T
            H, gp, gphi, Hpp, Hff, Hpf = self.ham(phi, p, DZ, second=True)
            m = len(p)
            J = np.zeros((m, 2 * n + 1, 2 * n + 1))
            J[:, :n, :n] = Hpf
            J[:, :n, n:2 * n] = Hpp
            J[:, n:2 * n, :n] = -Hff
            J[:, n:2 * n, n:2 * n] = -np.swapaxes(Hpf, 1, 2)
            J[:, 2 * n, :n] = np.einsum("mi,mij->mj", p, Hpf)
            J[:, 2 * n, n:2 * n] = gp + np.einsum("mij,mj->mi", Hpp, p)
            fv = np.vstack([gp.T, -gphi.T, np.einsum("mi,mi->m", p, gp)[None]])
            return par[0] * np.transpose(J, (1, 2, 0)), fv[:, None, :]

        def bc(ya, yb, par):
            ph0, p0, V0 = ya[:n], ya[n:2 * n], ya[2 * n]
            return np.concatenate([p0 - self.SIG_I @ ph0, [ph0 @ self.SIG_I @ ph0 - eps ** 2, V0 - eps ** 2 / 2],
                                   [Dv @ yb[:n] - level], (Pd @ yb[n:2 * n])[keepeq]])

        if guess is None:   # Gaussian instanton
            M = self.SIG @ self.A.T @ self.SIG_I
            phis = level * self.SIG @ Dv / (Dv @ self.SIG @ Dv)
            w, V = np.linalg.eig(M)
            # time scale of the guess: the median eigenvalue. The slowest one ((1 - gamma) / n, all the
            # values moving together) gives a path 10 times too long and solve_bvp fails. And the mesh
            # is finer near the end, where everything happens.
            T = np.log(np.sqrt(phis @ self.SIG_I @ phis) / eps) / np.median(w.real)
            s = np.append(1 - np.geomspace(1, 1e-3, 500), 1.0)
            ph = np.real(np.einsum("ij,nj,jk,k->ni", V, np.exp(np.outer(s * T - T, w)), np.linalg.inv(V), phis))
            y = np.vstack([ph.T, (ph @ self.SIG_I.T).T, 0.5 * np.einsum("ni,ij,nj->n", ph, self.SIG_I, ph)[None]])
        else:
            s, y, T = guess
        with np.errstate(all="ignore"):
            sol = solve_bvp(f, bc, s, y, p=[T], fun_jac=fjac, tol=tol, max_nodes=max_nodes)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        return float(sol.y[2 * n, -1]), float(sol.y[n:2 * n, -1] @ Dv / (Dv @ Dv)), sol

    def rate(self, Dv, gap, additive=False, eps=None):
        """exact rate. If the direct solve fails, go there step by step from a smaller level"""
        if eps is None:   # start sphere: 1% of the (Gaussian) distance to the event
            eps = 0.01 * gap / np.sqrt(Dv @ self.SIG @ Dv)
        try:
            return self.instanton(Dv, -gap, eps, additive)[0]
        except (RuntimeError, np.linalg.LinAlgError, MemoryError):
            guess, prev, J = None, None, None
            for fr in (0.25, 0.5, 0.75, 1.0):
                lev = -gap * fr
                if guess is not None:
                    s, y, T = guess
                    y = y.copy()
                    y[:2 * self.nk] *= lev / prev
                    guess = (s, y, T)
                J, _, sol = self.instanton(Dv, lev, eps, additive, guess=guess)
                guess, prev = (sol.x, sol.y, sol.p[0]), lev
            return J

    def curve(self, Dv, levels, eps=0.01, additive=False):
        out, guess, prev = [], None, None
        c2 = Dv @ self.SIG @ Dv
        for lev in sorted(levels, key=abs):
            e = min(eps, 0.05 * abs(lev) / np.sqrt(c2))
            if guess is not None:
                s, y, T = guess
                y = y.copy()
                y[:2 * self.nk] *= lev / prev
                guess = (s, y, T)
            try:
                J, dJ, sol = self.instanton(Dv, lev, e, additive, guess=guess)
            except (RuntimeError, np.linalg.LinAlgError, MemoryError):
                J, dJ, sol = self.instanton(Dv, lev, e, additive)
            out.append((lev, J, dJ))
            guess, prev = (sol.x, sol.y, sol.p[0]), lev
        return np.array(out)

    def c3(self, Dv):
        """leading order third cumulant of D.delta (kappa_3 = c3 alpha^2), split in two parts:
        the skewness of the target noise, and the correlation between the noise and the random
        bootstrap direction u (this second part is zero in the additive-only model).
            (A + A + A) C3 = E[rho^3 e_x e_x e_x] - 2 sym E[rho (Sigma u) e_x e_x]
        solved with a Schur form of A (A is often not diagonalisable here): one Sylvester equation
        for each value of the first index."""
        from scipy.linalg import schur, solve_sylvester
        n = self.nk
        T, Z = schur(self.A.astype(complex), output="complex")
        Zh = Z.conj().T
        d = Dv @ Z
        S_add = np.einsum("o,oi,oj,ok->ijk", self.w * self.rho ** 3, self.EX, self.EX, self.EX)
        su = -(self.DZ @ self.SIG)       # rows: Sigma u_o
        t = np.einsum("o,oi,oj,ok->ijk", self.w * self.rho, su, self.EX, self.EX)
        S_mult = -2 * (t + t.transpose(1, 0, 2) + t.transpose(1, 2, 0))
        out = []
        for S in (S_add, S_mult):
            Sp = np.einsum("ia,jb,kc,abc->ijk", Zh, Zh, Zh, S, optimize=True)
            X = np.zeros((n, n, n), complex)
            for i in range(n - 1, -1, -1):
                rhs = Sp[i] - np.einsum("a,ajk->jk", T[i, i + 1:], X[i + 1:])
                X[i] = solve_sylvester(T + T[i, i] * np.eye(n), T.T, rhs)
            out.append(float(np.real(np.einsum("ijk,i,j,k->", X, d, d, d))))
        return out

    # exact variance at finite alpha (iid): (I - E[B x B]) vec V = E[c x c]
    def exact_var(self, alpha, Dv):
        n = self.nk
        L = np.eye(n * n)
        r = np.zeros(n * n)
        for o in range(len(self.w)):
            B = np.eye(n)
            B[self.xo[o]] += alpha * self.DZ[o]
            L -= self.w[o] * np.kron(B, B)
            r[self.xo[o] * n + self.xo[o]] += self.w[o] * (alpha * self.rho[o]) ** 2
        L -= self.wconst * np.eye(n * n)
        V = np.linalg.solve(L, r).reshape(n, n)
        return float(Dv @ V @ Dv)


def cgf_from_curve(curve):
    """Lambda_0 on the left side from J and J' (see rate.py)"""
    lev, J, dJ = curve.T
    s = np.concatenate([dJ[::-1], [0.0]])
    L0 = np.concatenate([(dJ * lev - J)[::-1], [0.0]])
    x = np.concatenate([lev[::-1], [0.0]])
    return CubicHermiteSpline(s, L0, x), s[0]


def hybrid2(alpha, cgf, smin, c2, k2, gap):
    """Lugannani-Rice with the exact variance k2 and Lambda_0 for the orders >= 3 (mean = 0, iid)"""
    rest = lambda s, d=0: cgf(s, d) - [c2 * s ** 2 / 2, c2 * s, c2][d]
    K = lambda t: k2 * t ** 2 / 2 + rest(alpha * t) / alpha
    K1 = lambda t: k2 * t + rest(alpha * t, 1)
    K2 = lambda t: k2 + alpha * rest(alpha * t, 2)
    t = brentq(lambda t: K1(t) + gap, 0.999 * smin / alpha, -1e-12)
    w = -np.sqrt(2 * (-t * gap - K(t)))
    u = t * np.sqrt(K2(t))
    return float(norm.cdf(w) + norm.pdf(w) * (1 / w - 1 / u))


def simulate(mdp, alphas, s_ev, a_wrong, runs=200, T=1_000_000, burn=None, seed=0, every=10):
    """real Q-learning (with the max), iid pairs, started at q*. Returns for each alpha the fraction
    of time where Q(s_ev, a_wrong) > Q(s_ev, pi*(s_ev)), its standard error over the runs, and the
    fraction of time where the greedy action in s_ev is not pi* (any wrong action)"""
    rng = np.random.default_rng(seed)
    m = mdp
    al = np.repeat(np.asarray(alphas, float), runs)
    nr = len(al)
    rows = np.arange(nr)
    Sn = len(m.states)
    Q = np.tile(m.q_vec(), (nr, 1))
    cum = np.cumsum(m.P[m.states].reshape(m.n, m.S), axis=1)
    Rx = m.R[m.states].reshape(m.n, m.S)
    term = m.terminal
    rowof = np.maximum(m.row, 0)
    i_opt, i_bad = m.idx(s_ev, m.pi[s_ev]), m.idx(s_ev, a_wrong)
    r_ev = m.row[s_ev]
    burn = T // 10 if burn is None else burn
    wrong = np.zeros(nr)
    anyw = np.zeros(nr)
    cnt = 0
    for t in range(T):
        x = rng.integers(m.n, size=nr)
        u = rng.random(nr)
        s2 = np.minimum((u[:, None] > cum[x]).sum(axis=1), m.S - 1)
        V = Q.reshape(nr, Sn, m.A).max(axis=2)
        vnext = np.where(term[s2], 0.0, V[rows, rowof[s2]])
        Q[rows, x] += al * (Rx[x, s2] + m.gamma * vnext - Q[rows, x])
        if t >= burn and t % every == 0:
            wrong += Q[:, i_bad] > Q[:, i_opt]
            anyw += Q.reshape(nr, Sn, m.A)[:, r_ev].argmax(axis=1) != m.pi[s_ev]
            cnt += 1
    out = {}
    for j, a in enumerate(alphas):
        sl = slice(j * runs, (j + 1) * runs)
        w = wrong[sl] / cnt
        out[str(a)] = {"p_wrong": float(w.mean()), "se": float(w.std(ddof=1) / np.sqrt(runs)),
                       "p_any": float((anyw[sl] / cnt).mean())}
    return out


# ---------------------------------------------------------------------------------------------
# some MDPs

def student():
    import student_mdp as e
    P = np.zeros((8, 2, 8))
    R = np.zeros((8, 2, 8))
    for (s, a), d in e.P.items():
        for s2, p in d.items():
            P[s, e.ACTIONS.index(a), s2] = p
            R[s, e.ACTIONS.index(a), s2] = e.r[s2]
    term = np.ones(8, bool)
    term[e.NON_ABS] = False
    P[0, :, 0] = 1.0   # state 0 does not exist, make it a harmless terminal state
    return TabularMDP(P, R, e.GAMMA, term)


def garnet(S, A, b, gamma, rng, reward_sd=1.0):
    """random MDP: each (s, a) goes to b states picked at random, with random probabilities,
    and has a deterministic reward r(s, a) ~ N(0, 1)"""
    P = np.zeros((S, A, S))
    R = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            nxt = rng.choice(S, size=b, replace=False)
            P[s, a, nxt] = rng.dirichlet(np.ones(b))
            R[s, a, :] = rng.normal() * reward_sd
    return TabularMDP(P, R, gamma)


def frozen_lake(gamma=0.95, slip=1 / 3):
    """FrozenLake 4x4 of gymnasium (slippery): the move goes in the wanted direction or in one of
    the two perpendicular ones. Reward 1 when arriving on G, holes and G are terminal."""
    grid = ["SFFF", "FHFH", "FFFH", "HFFG"]
    S, A = 16, 4
    moves = [(0, -1), (1, 0), (0, 1), (-1, 0)]   # left, down, right, up
    P = np.zeros((S, A, S))
    R = np.zeros((S, A, S))
    term = np.array([grid[i // 4][i % 4] in "HG" for i in range(S)])
    for s in range(S):
        r, c = divmod(s, 4)
        for a in range(A):
            for d, pr in ((a, 1 - 2 * slip), ((a - 1) % 4, slip), ((a + 1) % 4, slip)):
                r2 = min(max(r + moves[d][0], 0), 3)
                c2 = min(max(c + moves[d][1], 0), 3)
                s2 = r2 * 4 + c2
                P[s, a, s2] += pr
                if grid[r2][c2] == "G":
                    R[s, a, s2] = 1.0
    return TabularMDP(P, R, gamma, term)
