# Tests for the formulas of Theorem 5 and Proposition 2.  python test_cycle_family.py  (about 3 minutes)
from fractions import Fraction as F

import numpy as np

import cycle_family_check as cf


def test_variance_formulas_against_lyapunov():
    for c in (1.5, 2.0, 3.0):
        for n in (1, 2, 3, 5, 8):
            for gam in (0.5, 0.8, 0.95, 0.999):
                a = 1 - gam
                plain, rr = cf.variances(n, gam, c)
                assert abs((1 + a * cf.S_n(n, gam)) / (2 * a * n) / plain - 1) < 1e-8
                assert abs((c / (c + 1) + a * cf.T_n(n, gam, c)) / (2 * a * n) / rr - 1) < 1e-8


def test_bounds_on_the_sums():
    for c in (1.5, 2.0, 3.0):
        for n in (2, 3, 5, 8, 13):
            for gam in (0.5, 0.8, 0.95, 0.999):
                S, T = cf.S_n(n, gam), cf.T_n(n, gam, c)
                assert S <= (n * n - 1) / (6 * gam) + 1e-12
                assert c / (c + 1) * S - 1e-12 <= T <= c * (c + 1) / (c - 1) ** 2 * S + 1e-12
                assert c / (c + 1) - 1e-12 <= cf.rho_n(n, gam, c) <= c / (c + 1) + (1 - gam) * T + 1e-12
    for c in (1.5, 2.0, 3.0):                       # exact matching by c/(c+1) only for n <= 2
        assert abs(cf.rho_n(1, 0.9, c) - c / (c + 1)) < 1e-12 and abs(cf.rho_n(2, 0.9, c) - c / (c + 1)) < 1e-12
        assert cf.rho_n(3, 0.9, c) > c / (c + 1) + 1e-4


def test_synchronized_control_reaches_the_error_set():
    for c in (2.0, 3.0):
        for n in (1, 3, 5):
            for gam in (0.9, 0.99):
                worst, cost, e1, in_range = cf.synchronized(n, gam, c)
                assert in_range and worst <= 1e-7
                assert abs(cost - n * e1) < 1e-9          # n times the one-state cost exp(2 kappa_c (1 - gamma))


def test_three_state_matching_step_and_replay():
    assert F(3461020, 1434231) / F(210, 59) == F(346102, 510489)
    assert abs(cf.rho_n(3, 0.95, 2.0) - 346102 / 510489) < 1e-9
    assert F(1434231, 6922040) - F(1533248892390145879, 10**19) == F(93227495922992865493171, 1730510000000000000000000)
    r = cf.replay_three_state()
    assert r["cost"] <= r["certified_cost_upper"] + 1e-12 and r["largest_h0"] < -0.0138 and min(r["smallest_h1"], r["smallest_h2"]) > 0.049


if __name__ == "__main__":
    for name, fun in sorted(globals().items()):
        if name.startswith("test_"):
            fun()
            print("ok", name)
