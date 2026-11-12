# Strict separation of the exponents of real and frozen Richardson-Romberg in a small bounded MDP
# (SEPARATION.md). Three things here:
#   cert : the algebraic inequalities of the proof, with exact fractions (no floating point)
#   ode  : an independent floating point integration of the controlled path (only a cross-check)
#   sim  : the real algorithm, the frozen one and the variance-matched plain learner, same noise
#
# The MDP: one state. Action B stops with reward 1/2. Action A comes back to the state with reward
# 0.102 + 0.01 Z, Z = (e_1 + ... + e_64) / 8, e_j = +-1. gamma = 0.8, so Q_A* = 0.51, Q_B* = 0.5.
# In the variable g = 100 (Q_A - 1/2) and for a step s:
#     real   : g' = g + s (a + Z - g + 0.8 max(g, 0))        a = 0.2
#     frozen : g' = g + s (a + Z - a g)
# Two learners with steps alpha and 2 alpha, same Z. Richardson-Romberg is wrong when 2 g1 - g2 < 0.
#
# python separation_check.py cert | ode | sim

from fractions import Fraction as F
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "separation_results.json")
A = 0.2
ETA = 0.95


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    with open(OUT, "w") as fh:
        json.dump(d, fh, indent=1)



class Interval:
    def __init__(self, lo, hi=None):
        self.lo = F(lo)
        self.hi = F(lo if hi is None else hi)
        assert self.lo <= self.hi

    @staticmethod
    def cast(x):
        return x if isinstance(x, Interval) else Interval(x)

    def __add__(self, other):
        b = self.cast(other)
        return Interval(self.lo + b.lo, self.hi + b.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-self.cast(other))

    def __rsub__(self, other):
        return self.cast(other) + (-self)

    def __mul__(self, other):
        b = self.cast(other)
        v = [self.lo*b.lo, self.lo*b.hi, self.hi*b.lo, self.hi*b.hi]
        return Interval(min(v), max(v))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = self.cast(other)
        assert not b.lo <= 0 <= b.hi
        return self * Interval(1/b.hi, 1/b.lo)

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        v = Interval(1)
        for _ in range(n):
            v = v * self
        return v

    def approx(self):
        return [float(self.lo), float(self.hi)]


def certify():
    eta = F(19, 20)
    kappa = 5
    end_gaps = []
    rows = []
    return_boxes = {
        1: (F(8740647, 10**7), F(8740649, 10**7)),
        2: (F(8403834, 10**7), F(8403837, 10**7)),
    }
    for speed in (1, 2):
        b = speed
        p1 = -6*eta*b/F(1+b)
        p2 = 6*eta*b/F(2+b)

        def positive_particular(z):
            return 1 + p1*z + p2*z*z

        def negative_particular(z):
            return F(1, kappa) - 6*eta*b*z/F(1+b*kappa) + 6*eta*b*z*z/F(2+b*kappa)

        # First zero of the positive-region solution; decreasing before vertex.
        left = F(0)
        right = -p1/(2*p2)
        assert positive_particular(left) > 0
        assert positive_particular(right) < 0
        for _ in range(70):
            mid = (left + right)/2
            if positive_particular(mid) > 0:
                left = mid
            else:
                right = mid
        entry = Interval(left, right)
        coefficient = -negative_particular(entry) * entry**(b*kappa)
        assert coefficient.lo > 0

        def negative_solution(z):
            zz = Interval.cast(z)
            return negative_particular(zz) + coefficient/(zz**(b*kappa))

        lo, hi = return_boxes[b]
        assert negative_solution(F(4, 5)).hi < 0
        assert negative_solution(lo).hi < 0
        assert negative_solution(hi).lo > 0
        # For z >= .8, 1-6*eta*z+6*eta*z^2 > 0 and is increasing.
        # At a zero, dg/d(log z)=b*(1-6*eta*z+6*eta*z^2)>0;
        # so the certified return is unique and the path then stays positive.
        assert 1 - 6*eta*F(4,5) + 6*eta*F(4,5)**2 > 0
        ret = Interval(lo, hi)
        end = (1-eta) - positive_particular(ret)*ret**b
        end_gaps.append(end)
        rows.append({"speed": b, "entry_z": entry.approx(),
                     "return_z": ret.approx(), "terminal_gap": end.approx()})

    output = 2*end_gaps[0] - end_gaps[1]
    assert output.hi < F(-8, 1000)

    # Elementary exponential inequalities used for finite time and tail bounds.
    # Positive Taylor partial sums are lower bounds on exp(x).
    def exp_lower(x, n):
        return sum((F(x)**k/F(math.factorial(k)) for k in range(n+1)), F(0))

    assert exp_lower(12, 30) > 10**5

    # T=60, a=.2: exp(-a*T) < 1e-5.
    finite_start_error = 18*eta/F(10**5)
    # Z = (epsilon_1+...+epsilon_64)/8. Lambda(theta)=64 log cosh(theta/8).
    # Its tilted mean is 8*tanh(theta/8). For |theta|<=.285,
    # |Lambda'(theta)-theta| <= |theta|^3/(3*64).
    # Each scalar response gain is 1/a=5; the RR output has coefficient norm 3.
    binomial_mean_error = 15*F(285,1000)**3/F(3*64)
    # Initial deviations <= 1 contract by exp(-a*T) < 1e-5.
    initial_ball_error = F(3, 10**5)
    terminal_upper = output.hi + finite_start_error + binomial_mean_error + initial_ball_error
    assert terminal_upper < F(-6, 1000)

    # Infinite Gaussian control cost; finite truncation only decreases it.
    gaussian_cost = F(3,10)*eta**2
    # D(theta)=theta*Lambda'(theta)-Lambda(theta) <= theta^2/2,
    # since D'(theta)=theta*sech^2(theta/8) <= theta for theta>=0.
    bounded_noise_cost_upper = gaussian_cost
    assert gaussian_cost == F(1083,4000)
    assert bounded_noise_cost_upper < F(271,1000)

    return {
        "arithmetic": "exact fractions; decimals below are display only",
        "eta": float(eta), "paths": rows,
        "infinite_gaussian_control_terminal_output": output.approx(),
        "finite_T": 60,
        "finite_start_output_error_bound": float(finite_start_error),
        "initial_ball_radius": 1.0,
        "reward_atoms": 65,
        "action_A_reward_range": [.022,.182],
        "action_B_reward": .5,
        "reward_mean_A": .102,
        "reward_noise_scale": .01,
        "optimal_Q_A": .51,
        "optimal_gap": .01,
        "binomial_tilt_output_error_bound": float(binomial_mean_error),
        "certified_terminal_upper_with_all_perturbations": float(terminal_upper),
        "gaussian_control_cost": float(gaussian_cost),
        "bounded_noise_control_cost_upper": float(bounded_noise_cost_upper),
        "real_probability_exponent_upper": float(gaussian_cost),
        "frozen_probability_exponent_lower": .3,
        "stationary_log_probability_ratio_liminf_lower": float(F(3,10)-gaussian_cost),
        "scope": "algebraic certificate; probabilistic lemmas are in the proof note"
    }


def theta(t):
    return -6 * A * ETA * (np.exp(A * t) - np.exp(2 * A * t))


def ode(T=60.0):
    """controlled path with the true tilted mean m = 8 tanh(theta / 8) and the true max, from (1, 1)"""
    res = {}
    for dt in (0.004, 0.002, 0.001):
        g = np.array([1.0, 1.0])
        b = np.array([1.0, 2.0])
        cost = 0.0
        f = lambda g, t: b * (A + 8 * np.tanh(theta(t) / 8) - g + 0.8 * np.maximum(g, 0))
        D = lambda t: theta(t) * 8 * np.tanh(theta(t) / 8) - 64 * np.log(np.cosh(theta(t) / 8))
        lowest = g.copy()
        for k in range(int(T / dt)):
            t = -T + k * dt
            k1 = f(g, t)
            k2 = f(g + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = f(g + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = f(g + dt * k3, t + dt)
            g = g + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            cost += dt / 6 * (D(t) + 4 * D(t + 0.5 * dt) + D(t + dt))
            lowest = np.minimum(lowest, g)
        res[str(dt)] = {"g1": float(g[0]), "g2": float(g[1]), "RR": float(2 * g[0] - g[1]), "cost": float(cost),
                        "lowest_g1": float(lowest[0]), "lowest_g2": float(lowest[1])}
        print(f"dt = {dt}: end g1 = {g[0]:.6f}, g2 = {g[1]:.6f}, 2 g1 - g2 = {2 * g[0] - g[1]:.6f}, cost = {cost:.6f}, "
              f"lowest values on the way {lowest.round(3)}")
    save("ode", res)


def sim(alphas=(0.2, 0.15, 0.1, 0.07, 0.05, 0.04), runs=20000, T=300_000, seed=11):
    """stationary error probabilities, same noise for everybody:
    RR real, RR frozen, plain real learner with the step 2 alpha / 3 (same leading variance as RR)"""
    out = {}
    for al in alphas:
        rng = np.random.default_rng(seed)
        s = np.array([al, 2 * al])[:, None]
        gr = np.ones((2, runs))
        gf = np.ones((2, runs))
        gp = np.ones(runs)
        gpf = np.ones(runs)
        be = 2 * al / 3
        cnt = np.zeros(6)
        n = 0
        for t in range(T):
            Z = (2.0 * rng.binomial(64, 0.5, size=runs) - 64.0) / 8.0
            gr += s * (A + Z - gr + 0.8 * np.maximum(gr, 0))
            gf += s * (A + Z - A * gf)
            gp += be * (A + Z - gp + 0.8 * np.maximum(gp, 0))
            gpf += be * (A + Z - A * gpf)
            if t >= 5000 and t % 5 == 0:
                cnt += [np.sum(2 * gr[0] - gr[1] < 0), np.sum(2 * gf[0] - gf[1] < 0), np.sum(gp < 0), np.sum(gpf < 0),
                        np.sum(gr[0] < 0), np.sum(gf[0] < 0)]
                n += runs
        p = cnt / n
        out[str(al)] = dict(zip(["RR_real", "RR_frozen", "plain_2a/3_real", "plain_2a/3_frozen", "plain_real", "plain_frozen"], p.tolist()))
        print(f"alpha = {al}: RR real {p[0]:.3e}  RR frozen {p[1]:.3e}  (ratio {p[0] / max(p[1], 1e-300):.2f}) | plain with 2a/3: real "
              f"{p[2]:.3e} frozen {p[3]:.3e} | RR real / plain 2a/3 real = {p[0] / max(p[2], 1e-300):.2f} | plain alpha: real {p[4]:.3e} "
              f"frozen {p[5]:.3e}", flush=True)
        save("sim", out)
    al = [a for a in alphas]
    lr = [np.log(out[str(a)]["RR_real"] / out[str(a)]["RR_frozen"]) for a in al]
    lp = [np.log(out[str(a)]["RR_real"] / out[str(a)]["plain_2a/3_real"]) for a in al]
    for i in range(len(al) - 1):
        d = 1 / al[i + 1] - 1 / al[i]
        print(f"between alpha {al[i]} and {al[i + 1]}: slope of log(RR real / RR frozen) = {(lr[i + 1] - lr[i]) / d:.4f}, "
              f"of log(RR real / plain 2a/3) = {(lp[i + 1] - lp[i]) / d:.4f}   (proved: at least 0.02925 in the limit)")


if __name__ == "__main__":
    if sys.argv[1] == "cert":
        r = certify()
        save("cert", r)
        print(json.dumps(r, indent=1))
    else:
        {"ode": ode, "sim": sim}[sys.argv[1]]()
