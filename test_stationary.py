"""Fast checks of STATIONARY.md (the slower ones are in stationary_checks.py)."""
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import phase
import stationary_checks as sc


class StationaryLemmas(unittest.TestCase):
    def test_kalman_determinant_and_c_equal_one(self):
        for a in (0.1, 0.2, 0.7):
            for c in (1.0, 1.3, 2.0, 4.0):
                A, B, G = sc.gramian(a, c)
                self.assertAlmostEqual(np.linalg.det(np.hstack([B, A @ B])), a * c * (1 - c), places=12)
                smallest = np.linalg.eigvalsh(G)[0]
                if c == 1.0:
                    self.assertLess(abs(smallest), 1e-12)
                else:
                    self.assertGreater(smallest, 1e-6)

    def test_contraction_slopes(self):
        for a in (0.05, 0.2, 0.9):
            gam = 1 - a
            for c in (1.5, 2.0, 4.0):
                for b in (1.0, c):
                    al = 1 / c
                    g = np.linspace(-20, 20, 40001)
                    for F in (lambda x: a * (1 - x) + gam * np.maximum(-x, 0), lambda x: a * (1 - x)):
                        G = g + b * al * (F(g) + 0.3)
                        slopes = np.diff(G) / np.diff(g)
                        self.assertGreaterEqual(slopes.min(), -1e-9)    # slope 0 when b alpha = 1 below 0
                        self.assertLessEqual(slopes.max(), 1 - b * al * a + 1e-9)

    def test_correction_terms_on_the_frozen_path(self):
        (D1, D2), _ = sc.frozen_D(2.0, 1.0)
        self.assertAlmostEqual(D1, 1 / 24, places=7)
        self.assertAlmostEqual(D2, 16 / 81, places=7)
        for c, u in ((3.0, 1.5), (1.5, 1.0)):
            (Da, Db), _ = sc.frozen_D(c, u / (c - 1))
            J, Dp1, Dpc, _, _ = phase.D_first(c, u / (c - 1))
            self.assertAlmostEqual(Da, Dp1, places=6)
            self.assertAlmostEqual(Db, Dpc, places=6)

    def test_binary_scaling_of_remark_B2(self):
        """binary example (gamma = 0.8, r = 1, RR, c = 2): the tau-time problem with l(u) = D(rho u) / a, rho = a r,
        and its KKT control u* = -tanh(theta' k) / rho give the same frozen value as the Chernoff formula in the time t"""
        a, r = 0.2, 1.0
        rho = a * r
        k = lambda s: 2 * np.exp(s) - 2 * np.exp(2 * s)
        self.assertGreater(quad(lambda s: abs(k(s)), -60, 0)[0], rho)
        th = brentq(lambda x: quad(lambda s: k(s) * np.tanh(x * k(s)), -60, 0, limit=200)[0] / rho - 1, 1e-6, 50)
        D = lambda m: 0.5 * ((1 + m) * np.log1p(m) + (1 - m) * np.log1p(-m))
        tau_value = quad(lambda s: D(np.tanh(th * k(s))) / a, -60, 0, limit=200)[0]
        kt = lambda t: 2 * (np.exp(-a * t) - np.exp(-2 * a * t))
        f = lambda x: -(x - quad(lambda t: np.log(np.cosh(x * kt(t))), 0, 400, limit=400)[0])
        from scipy.optimize import minimize_scalar
        t_value = -minimize_scalar(f, bounds=(0.1, 2), method="bounded", options={"xatol": 1e-10}).fun
        self.assertAlmostEqual(tau_value, t_value, places=6)
        self.assertAlmostEqual(t_value, 0.3031547, places=6)
        self.assertLess(np.tanh(th * 0.5), 0.999)   # max |k| = 1/2, so rho sup|u*| = tanh(theta' / 2): away from the edge

    def test_gamma_close_to_one_control(self):
        """Theorem 4 of the manuscript: the control v = -m e^tau reaches the RR error set at cost exp(2 kappa_c (1 - gamma))"""
        import gamma_one_check as g1
        for c, eps in ((2.0, 5.3), (2.0, 99.0), (1.5, 14.3), (3.0, 9.0), (5.0, 19.0)):
            r = g1.replay(c, eps)
            self.assertGreaterEqual(eps, r["eps_min"])
            self.assertLessEqual(r["readout"], 1e-9)
            self.assertLessEqual(r["g1"], r["proof_g1_upper"] + 1e-9)
            self.assertGreaterEqual(r["gc"], r["proof_gc_lower"] - 1e-9)
            self.assertAlmostEqual(r["cost"], r["bound"], places=8)
            self.assertGreaterEqual(r["bound"], 1.0)

    def test_controllability_of_the_pair_in_a_general_mdp(self):
        """Lemma B.8 of the manuscript: with M = I - gamma P (P the transition matrix of pi* on pairs, deterministic),
        the system with blocks -M, -cM and input (I, cI) is controllable iff c != 1"""
        rng = np.random.default_rng(0)
        for d in (1, 2, 5, 9):
            for gam in (0.3, 0.9, 0.99):
                P = np.zeros((d, d))
                for i in range(d):
                    if rng.random() < 0.8:                   # the other pairs terminate
                        P[i, rng.integers(d)] = 1.0
                M = np.eye(d) - gam * P
                for c in (1.0, 1.3, 2.0, 7.0):
                    A = -np.block([[M, np.zeros((d, d))], [np.zeros((d, d)), c * M]])
                    B = np.vstack([np.eye(d), c * np.eye(d)])
                    K = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(2 * d)])
                    rank = np.linalg.matrix_rank(K, tol=1e-9)
                    self.assertEqual(rank, d if c == 1.0 else 2 * d)


if __name__ == "__main__":
    unittest.main()
