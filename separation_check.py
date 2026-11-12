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
# python separation_check.py cert --output results/certificate.json
# python separation_check.py ode --noise binary --output results/ode_binary.json
# python separation_check.py sim --runs 256 --steps 600000 --output results/paired.json

from fractions import Fraction as F
import json
import math
import os

import numpy as np
from result_io import atomic_json, display_safely

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "separation_results.json")
A = 0.2
ETA = 0.95


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    atomic_json(OUT,d)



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


def certify(noise="binomial64"):
    if noise not in ("binomial64","binary"):
        raise ValueError("unknown noise law")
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
        forcing=1-6*eta*entry+6*eta*entry**2
        assert forcing.hi<0  # first entry lies inside the negative-forcing interval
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
    binomial_mean_error = 15*F(285,1000)**3/F(3*64) if noise=="binomial64" else F(0)
    # Initial deviations <= 1 contract by exp(-a*T) < 1e-5.
    initial_ball_error = F(3, 10**5)
    terminal_upper = output.hi + finite_start_error + binomial_mean_error + initial_ball_error
    assert terminal_upper < F(-6, 1000)

    # Infinite Gaussian control cost; finite truncation only decreases it.
    gaussian_cost = F(3,10)*eta**2
    # D(theta)=theta*Lambda'(theta)-Lambda(theta) <= theta^2/2,
    # since D'(theta)=theta*sech^2(theta/8) <= theta for theta>=0.
    d=F(285,1000)
    # Binary control uses mean theta, not natural tilt theta. Its natural tilt is atanh(theta).
    # For |u|<=d: D_Ber(u)<=u^2/2+u^4/[12(1-d^2)].
    bounded_noise_cost_upper = (gaussian_cost if noise=="binomial64" else
                               gaussian_cost*(1+d*d/(6*(1-d*d))))
    assert gaussian_cost == F(1083,4000)
    assert bounded_noise_cost_upper < (F(271,1000) if noise=="binomial64" else F(275,1000))

    return {
        "arithmetic": "exact fractions; decimals below are display only",
        "noise":noise,
        "eta": float(eta), "paths": rows,
        "infinite_gaussian_control_terminal_output": output.approx(),
        "finite_T": 60,
        "finite_start_output_error_bound": float(finite_start_error),
        "initial_ball_radius": 1.0,
        "reward_atoms": 65 if noise=="binomial64" else 2,
        "action_A_reward_range": [.022,.182] if noise=="binomial64" else [.092,.112],
        "action_B_reward": .5,
        "reward_mean_A": .102,
        "reward_noise_scale": .01,
        "optimal_Q_A": .51,
        "optimal_gap": .01,
        "binomial_tilt_output_error_bound": float(binomial_mean_error),
        "certified_terminal_upper_with_all_perturbations": float(terminal_upper),
        "gaussian_control_cost": float(gaussian_cost),
        "bounded_noise_control_cost_upper": float(bounded_noise_cost_upper),
        "real_probability_exponent_upper": float(bounded_noise_cost_upper),
        "frozen_probability_exponent_lower": .3,
        "stationary_log_probability_ratio_liminf_lower": float(F(3,10)-bounded_noise_cost_upper),
        "scope": "algebraic certificate; probabilistic lemmas are in SEPARATION.md"
    }


def family_certificate():
    """Exact constants for the explicit weak-feedback theorem in SEPARATION.md.

    This checks the algebra, not the probabilistic change-of-measure argument.
    """
    def integral(coefficients,lo,hi):
        return sum((F(c)*(hi**(j+1)-lo**(j+1))/F(j+1)
                    for j,c in enumerate(coefficients)),F(0))
    d1=integral([-1,3,-2],F(1,2),F(1))
    d2=2*integral([0,-1,4,-3],F(1,3),F(1))
    k=F(37,648);epsilon_max=F(1,49)
    assert d1==F(1,24) and d2==F(16,81) and 2*d1-d2==-2*k
    endpoint_slack=k/2-(4*k+1)*epsilon_max
    assert endpoint_slack>0
    # Integral of [6*a*eta*z*(1-z)]^4 dt <= 162/35 for a,eta<=1.
    fourth_integral=6**4*integral([0,0,0,1,-4,6,-4,1],F(0),F(1))
    assert fourth_integral==F(162,35)
    extra_cost=fourth_integral/(12*F(3,4))
    assert extra_cost==F(18,35)
    # r^2<=gamma/16, gamma<=1/50: |r*u|^2<1/4, and eta is positive.
    assert F(9,4)*F(1,800)<F(1,4)
    assert 0<1-k*epsilon_max<1
    gain=F(3,2)*k-extra_cost/16
    assert gain==F(37,432)-F(9,280)
    assert gain>F(1,20)
    return {"arithmetic":"exact fractions; probabilistic proof in SEPARATION.md",
            "conditions":{"gamma":"0 < gamma <= 1/50","r_squared":"0 < r^2 <= gamma/16",
                          "order_of_limits":"fix gamma,r, then alpha -> 0"},
            "D1":str(d1),"D2":str(d2),"k":str(k),
            "endpoint_slack_after_dividing_by_epsilon":str(endpoint_slack),
            "cost_extra_coefficient":str(extra_cost),
            "gain_coefficient":str(gain),"claimed_gain_coefficient":"1/20",
            "claim":"liminf alpha*log(p_RR_real/p_reference) >= gamma*r^2/20",
            "references":["RR_frozen","plain_real_step_2alpha/3"]}


def theta(t):
    return -6 * A * ETA * (np.exp(A * t) - np.exp(2 * A * t))


def ode(T=60.0,noise="binomial64"):
    """Independent floating-point check: binomial natural tilt, or prescribed binary mean."""
    if noise not in ("binomial64","binary") or T<=0:
        raise ValueError("unknown noise or nonpositive horizon")
    res = {}
    for dt in (0.004, 0.002, 0.001):
        g = np.array([1.0, 1.0])
        b = np.array([1.0, 2.0])
        cost = 0.0
        mean = (lambda t: 8*np.tanh(theta(t)/8)) if noise=="binomial64" else theta
        f = lambda g, t: b * (A + mean(t) - g + 0.8 * np.maximum(g, 0))
        D = ((lambda t: theta(t)*8*np.tanh(theta(t)/8)-64*np.log(np.cosh(theta(t)/8)))
             if noise=="binomial64" else
             (lambda t: ((1+theta(t))*np.log1p(theta(t))+(1-theta(t))*np.log1p(-theta(t)))/2))
        lowest = g.copy()
        n=int(np.ceil(T/dt));h=T/n
        for k in range(n):
            t = -T + k * h
            k1 = f(g, t)
            k2 = f(g + 0.5 * h * k1, t + 0.5 * h)
            k3 = f(g + 0.5 * h * k2, t + 0.5 * h)
            k4 = f(g + h * k3, t + h)
            g = g + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            cost += h / 6 * (D(t) + 4 * D(t + 0.5 * h) + D(t + h))
            lowest = np.minimum(lowest, g)
        res[str(dt)] = {"g1": float(g[0]), "g2": float(g[1]), "RR": float(2 * g[0] - g[1]), "cost": float(cost),
                        "lowest_g1": float(lowest[0]), "lowest_g2": float(lowest[1])}
    return res


def sim(alphas=(.15,.1,.07,.05),runs=256,T=600000,seed=20261112,**kw):
    """Paired Monte Carlo, with run-level uncertainty and saved per-run sufficient statistics."""
    from paired_separation import run_simulation
    return run_simulation(alphas=alphas,runs=runs,steps=T,seed=seed,**kw)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    for command in ("cert","ode","sim","family"):
        sub=commands.add_parser(command)
        if command!="family":
            sub.add_argument("--noise",choices=["binomial64","binary"],default="binomial64")
        sub.add_argument("--output",help="write standalone JSON before displaying any output")
        if command=="ode":
            sub.add_argument("--T",type=float,default=60.)
        if command=="sim":
            sub.add_argument("--alphas",type=float,nargs="+",default=[.15,.1,.07,.05])
            for name,default in (("runs",256),("steps",600000),("burn",10000),("thin",5),
                                 ("seed",20261112),("threads",4),("bootstrap",3000)):
                sub.add_argument("--"+name,type=int,default=default)
    args=vars(parser.parse_args());command=args.pop("command");output=args.pop("output")
    if command=="family":
        result=family_certificate()
    elif command=="cert":
        result=certify(**args)
    elif command=="ode":
        result=ode(**args)
    else:
        from paired_separation import run_simulation
        result=run_simulation(**args)
        if output is None:
            output=os.path.join(HERE,"results",f"separation_paired_{args['noise']}.json")
    if output is not None:
        atomic_json(output,result)
    else:
        save(command+("_binary" if args.get("noise")=="binary" else ""),result)
    # All computation and saving finish BEFORE stdout can fail (e.g. a consumer closes its pipe).
    if command=="sim":
        for row in result["rows"]:
            ratio=row["ratios"]["RR_real/RR_frozen"]
            print(f"alpha={row['alpha']}: real/frozen={ratio['point']}, paired CI={ratio['ci95']}, "
                  f"alpha*log(ratio)={ratio['alpha_log_ratio']}")
    else:
        print(json.dumps(result,indent=1,allow_nan=False))


if __name__ == "__main__":
    display_safely(main)

