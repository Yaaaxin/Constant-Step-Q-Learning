"""Joint frozen-policy instantons with analytic Perron-root derivatives.

This computes the SAME frozen-policy model as rr.py, not a large-deviation
theorem for nonlinear Q-learning. Policy-cell validity is checked separately.
"""

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_continuous_lyapunov

import rr as RR
import rate as R


class JointPaths(RR.JointModel):
    def __init__(self, ratio=2.0):
        super().__init__(ratio)
        b = self.b
        self.EX = np.zeros((len(b.zo), R.n))
        self.EX[b.active, b.zr[b.active]] = 1.0
        # At q*, the Bellman residual has conditional mean zero for each
        # state-action pair. Thus all nonzero-lag noise covariances vanish;
        # no finite difference of the Perron root is needed for G.
        prob = b.pi[b.zo] * b.W.sum(axis=(1, 2))
        G0 = np.diag((prob * b.rho**2) @ self.EX)
        c = self.c
        self.G = np.block([[G0, c * G0], [c * G0, c*c * G0]])
        self.SIG = solve_continuous_lyapunov(self.A, self.G)
        self.SIG_I = np.linalg.inv(self.SIG)
        n, d = R.n, 4 * R.n
        self.exp_hessian = np.zeros((len(b.zo), d, d))
        mixed = np.einsum('oi,oj->oij', b.DZ, self.EX)
        self.exp_hessian[:, :n, 2*n:3*n] = mixed
        self.exp_hessian[:, 2*n:3*n, :n] = mixed.transpose(0, 2, 1)
        self.exp_hessian[:, n:2*n, 3*n:4*n] = c * mixed
        self.exp_hessian[:, 3*n:4*n, n:2*n] = c * mixed.transpose(0, 2, 1)

    def derivatives(self, phi, p, second=False):
        """H, gradient and optionally Hessian in theta=(phi,p).

        The reduced resolvent differentiates both Perron eigenvectors. Ignoring
        this term would incorrectly treat temporally correlated noise as iid.
        Exponential scaling is algebraic and does not clip phi or p.
        """
        b, n, c = self.b, R.n, self.c
        z1 = b.rho + phi[:, :n] @ b.DZ.T
        z2 = b.rho + phi[:, n:] @ b.DZ.T
        p1, p2 = p[:, :n] @ self.EX.T, p[:, n:] @ self.EX.T
        exponent = p1*z1 + c*p2*z2
        shift = exponent.max(axis=1)
        E = np.exp(exponent - shift[:, None])
        K = np.einsum('no,ozw->nzw', E, b.W)
        vals, rights = np.linalg.eig(K)
        ind = vals.real.argmax(axis=1)
        rows = np.arange(len(phi))
        lam = vals[rows, ind].real
        r = rights[rows, :, ind].real
        r *= np.sign(r.sum(axis=1))[:, None]
        vals_l, lefts = np.linalg.eig(K.transpose(0, 2, 1))
        ind_l = vals_l.real.argmax(axis=1)
        l = lefts[rows, :, ind_l].real
        l *= np.sign(l.sum(axis=1))[:, None]
        l /= np.einsum('ni,ni->n', l, r)[:, None]
        Wr = np.einsum('ozw,nw->noz', b.W, r)
        q = E * np.einsum('nz,noz->no', l, Wr) / lam[:, None]
        ge = np.concatenate([
            p1[:, :, None] * b.DZ,
            c*p2[:, :, None] * b.DZ,
            z1[:, :, None] * self.EX,
            c*z2[:, :, None] * self.EX,
        ], axis=2)
        grad = np.einsum('no,nod->nd', q, ge)
        H = np.log(lam) + shift
        if not second:
            return H, grad
        # A_d=K_d r; B_d=l K_d, with l r=1.
        A = np.einsum('no,ozw,nw,nod->nzd', E, b.W, r, ge, optimize=True)
        B = np.einsum('nz,no,ozw,nod->nwd', l, E, b.W, ge, optimize=True)
        projector = np.einsum('ni,nj->nij', r, l)
        resolvent = np.linalg.inv(lam[:, None, None]*np.eye(K.shape[1])-K+projector)-projector
        correction = np.einsum('nid,nij,nje->nde', B, resolvent, A, optimize=True)
        hess = np.einsum('no,nod,noe->nde', q, ge, ge, optimize=True)
        hess += np.einsum('no,ode->nde', q, self.exp_hessian)
        hess += (correction + correction.transpose(0, 2, 1))/lam[:, None, None]
        hess -= np.einsum('nd,ne->nde', grad, grad)
        return H, grad, hess

    def H(self, phi, p):
        H, grad = self.derivatives(phi, p)
        return H, grad[:, 2*R.n:], grad[:, :2*R.n]

    def instanton(self, Dv, level, eps=0.005, tol=1e-7, guess=None,
                  max_nodes=16000):
        n = 2*R.n
        projector = np.eye(n)-np.outer(Dv, Dv)/(Dv@Dv)
        keep = [i for i in range(n) if i != int(np.argmax(np.abs(Dv)))]

        def f(x, y, par):
            _, g = self.derivatives(y[:n].T, y[n:2*n].T)
            gp, gf = g[:, n:], g[:, :n]
            return par[0]*np.vstack([gp.T, -gf.T, np.einsum('ni,ni->n', y[n:2*n].T, gp)])

        def jac(x, y, par):
            p = y[n:2*n].T
            _, g, h = self.derivatives(y[:n].T, p, second=True)
            gp = g[:, n:]
            J = np.zeros((len(x), 2*n+1, 2*n+1))
            J[:, :n, :n], J[:, :n, n:2*n] = h[:, n:, :n], h[:, n:, n:]
            J[:, n:2*n, :n], J[:, n:2*n, n:2*n] = -h[:, :n, :n], -h[:, :n, n:]
            J[:, 2*n, :n] = np.einsum('ni,nij->nj', p, h[:, n:, :n])
            J[:, 2*n, n:2*n] = gp + np.einsum('nij,nj->ni', h[:, n:, n:], p)
            return par[0]*J.transpose(1, 2, 0), (f(x, y, [1.0]))[:, None, :]

        def bc(ya, yb, par):
            ph0, p0 = ya[:n], ya[n:2*n]
            return np.r_[p0-self.SIG_I@ph0,
                         ph0@self.SIG_I@ph0-eps**2, ya[2*n]-eps**2/2,
                         Dv@yb[:n]-level, (projector@yb[n:2*n])[keep]]

        if guess is None:
            end = level*self.SIG@Dv/(Dv@self.SIG@Dv)
            M = self.SIG@self.A.T@self.SIG_I
            vals, vecs = np.linalg.eig(M)
            T = np.log(np.sqrt(end@self.SIG_I@end)/eps)/np.min(vals.real)
            # Allocate most of the mesh to the final part of a long path.
            x = np.r_[1-np.geomspace(1, 1e-4, 350), 1.0]
            phi = np.einsum('ij,nj,jk,k->ni', vecs,
                            np.exp(np.outer((x-1)*T, vals)), np.linalg.inv(vecs), end).real
            y = np.vstack([phi.T, (phi@self.SIG_I.T).T,
                           0.5*np.einsum('ni,ij,nj->n', phi, self.SIG_I, phi)])
        else:
            x, y, T = guess
        sol = solve_bvp(f, bc, x, y, p=[T], fun_jac=jac,
                        tol=tol, max_nodes=max_nodes)
        if sol.status:
            raise RuntimeError(sol.message)
        return float(sol.y[2*n, -1]), float(sol.y[n:2*n, -1]@Dv/(Dv@Dv)), sol


def direction(w):
    return np.r_[(1+w)*R.D, -w*R.D]


def verify_derivatives(seed=31):
    """Independent finite differences, including off-equilibrium Markov terms."""
    model = JointPaths()
    rng = np.random.default_rng(seed)
    theta = np.r_[rng.normal(size=2*R.n), rng.normal(scale=.025, size=2*R.n)]
    _, grad, hess = model.derivatives(theta[None, :2*R.n], theta[None, 2*R.n:], True)
    h = 1e-6
    numerical = []
    numerical_grad = []
    for j in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        hp, gp = model.derivatives(tp[None, :2*R.n], tp[None, 2*R.n:])
        hm, gm = model.derivatives(tm[None, :2*R.n], tm[None, 2*R.n:])
        numerical.append((gp[0]-gm[0])/(2*h))
        numerical_grad.append((hp[0]-hm[0])/(2*h))
    error_h = float(np.max(np.abs(np.array(numerical).T-hess[0])))
    error_g = float(np.max(np.abs(numerical_grad-grad[0])))
    # Also compare original and analytic implementations on the same model.
    old_H, old_gp, old_gf = RR.JointModel.H(model, theta[None, :2*R.n], theta[None, 2*R.n:])
    new_H, new_g = model.derivatives(theta[None, :2*R.n], theta[None, 2*R.n:])
    original_error = float(np.max(np.abs(np.r_[old_H-new_H,
        np.r_[old_gf[0], old_gp[0]]-new_g[0]])))
    if error_h > 2e-5 or error_g > 2e-7 or original_error > 1e-9:
        raise AssertionError((error_h, error_g, original_error))
    return {'hessian_max_abs_error': error_h, 'gradient_max_abs_error': error_g,
            'original_H_gradient_max_abs_error': original_error}
