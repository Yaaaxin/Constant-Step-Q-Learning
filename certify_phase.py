"""Turn the binary RR path in PHASE.md into a finite rational control certificate.

`prepare` uses numerical shooting only to propose a control. `cert` is independent of
that search: it reads rational, piecewise constant means and encloses the real max ODE
with fractions, including sign changes and every initial condition in [0,2]^2.
The certificate concerns feasible action and Chernoff bounds, not global optimality.
"""

import argparse
from fractions import Fraction as F
import hashlib
import json
from math import factorial
from pathlib import Path

from result_io import atomic_json, display_safely

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "controls/one_state_binary_rr.json"
RESULT = ROOT / "results/one_state_rr_improved_certificate.json"
GRID = 10**24
A = F(1, 5)


def down(x):
    return F((x.numerator * GRID) // x.denominator, GRID)


def up(x):
    return -down(-x)


def exp_negative(x, degree=14):
    """Rational lower/upper bounds on exp(-x), 0<=x<=1, by alternating sums."""
    x = F(x)
    if not 0 <= x <= 1 or degree < 2 or degree % 2:
        raise ValueError("need 0<=x<=1 and a positive even degree")
    upper = sum(((-x)**j / factorial(j) for j in range(degree + 1)), F(0))
    return down(upper - x**(degree + 1) / factorial(degree + 1)), up(upper)


def integer_root(n, degree):
    """floor(n**(1/degree)); floating point is never used."""
    if n < 0 or degree < 1:
        raise ValueError("invalid root")
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + degree - 1) // degree)
    while True:
        y = ((degree - 1) * x + n // x**(degree - 1)) // degree
        if y >= x:
            break
        x = y
    while (x + 1)**degree <= n:
        x += 1
    while x**degree > n:
        x -= 1
    return x


def fifth_root(x):
    x = F(x)
    if x < 0:
        raise ValueError("negative root")
    n = (x.numerator * GRID**5) // x.denominator
    k = integer_root(n, 5)
    lo, hi = F(k, GRID), F(k + 1, GRID)
    assert lo**5 <= x <= hi**5
    return lo, hi


def flow_point(x, forcing, decay_positive, decay_negative):
    """Enclose one exact constant-forcing scalar flow, with gamma=4/5.

    ODE: g'=b*(forcing-lambda(g)*g), lambda=1/5 for g>=0, else 1.
    A constant forcing permits at most one zero crossing. Its crossing time is
    eliminated algebraically using 1/a=5; only a fifth root remains on upcrossing.
    A hull handles the case where the exponential bounds straddle the zero.
    """
    x, v = F(x), F(forcing)
    ep, en = decay_positive, decay_negative
    if x >= 0:
        equilibrium = v / A
        vals = [equilibrium + e * (x - equilibrium) for e in ep]
        same = min(vals), max(vals)
        if v >= 0 or same[0] >= 0:
            return same
        q5 = (1 - A * x / v)**5
        vals = [v * (1 - e * q5) for e in en]
        crossed = min(vals), max(vals)
        if same[1] <= 0:
            return crossed
    else:
        vals = [v + e * (x - v) for e in en]
        same = min(vals), max(vals)
        if v <= 0 or same[1] <= 0:
            return same
        rt = fifth_root(1 - x / v)
        crossed = (v / A * (1 - ep[1] * rt[1]),
                   v / A * (1 - ep[0] * rt[0]))
        if same[0] >= 0:
            return crossed
    return min(same[0], crossed[0]), max(same[1], crossed[1])


def entropy_bounds(mean, terms=10):
    """D(Ber((1+m)/2)||Ber(1/2)), using its positive even power series."""
    m = F(mean)
    if abs(m) >= 1 or terms < 1:
        raise ValueError("strictly interior Bernoulli mean required")
    partial = sum((m**(2*j) / (2*j*(2*j-1)) for j in range(1, terms+1)), F(0))
    remainder = m**(2*terms+2) / ((2*terms+2)*(2*terms+1)*(1-m*m))
    return down(partial), up(partial + remainder)


def frozen_bounds():
    """Rigorous Chernoff bounds from log cosh x <= x^2/2-x^4/12+x^6/45.

    M_j are exact integrals of the j-th power of the limiting impulse response.
    These are lower bounds on exponents, not numerical optimizations of exact rates.
    """
    out = {}
    for name, theta, m2, m4, m6 in (
        ("RR", F(6127, 10000), F(5, 3), F(2, 7), F(40, 693)),
        ("plain_2alpha_over_3", F(3083, 5000), F(5, 3), F(10, 27), F(80, 729)),
    ):
        value = theta - theta**2*m2/2 + theta**4*m4/12 - theta**6*m6/45
        out[name] = {"theta": str(theta), "M2": str(m2), "M4": str(m4), "M6": str(m6),
                     "lower_exact": str(value), "lower": float(value)}
    return out


def certify(control_path=CONTROL):
    raw = Path(control_path).read_bytes()
    control = json.loads(raw)
    if control["model"] != "one-state-binary-gamma4/5-c2-r1-RR":
        raise ValueError("unsupported model")
    dt, denominator = F(control["dt"]), control["mean_denominator"]
    if not 0 < dt <= F(1, 2) or not isinstance(denominator, int) or denominator <= 0:
        raise ValueError("invalid time grid / denominator")
    numerators = control["mean_numerators"]
    if not numerators or any(type(n) is not int or abs(n) >= denominator for n in numerators):
        raise ValueError("invalid or boundary control")
    decays = [(exp_negative(b*A*dt), exp_negative(b*dt)) for b in (1, 2)]
    # Scalar comparison makes propagation of these two endpoints sufficient for
    # every initial coordinate in [0,2], even when their crossing times differ.
    boxes = [[F(0), F(2)] for _ in (1, 2)]
    cost_lo, cost_hi = F(0), F(0)
    for n in numerators:
        mean = F(n, denominator)
        for j, (ep, en) in enumerate(decays):
            lo, hi = boxes[j]
            boxes[j] = [down(flow_point(lo, A+mean, ep, en)[0]),
                        up(flow_point(hi, A+mean, ep, en)[1])]
            assert boxes[j][0] <= boxes[j][1]
        dl, du = entropy_bounds(mean)
        cost_lo += dt*dl
        cost_hi += dt*du
    terminal_upper = 2*boxes[0][1] - boxes[1][0]
    terminal_lower = 2*boxes[0][0] - boxes[1][1]
    if terminal_upper >= 0:
        raise AssertionError("the finite control is not uniformly in the strict error set")
    bounds = frozen_bounds()
    common_lower = min(F(row["lower_exact"]) for row in bounds.values())
    gap = common_lower - cost_hi
    if gap <= 0:
        raise AssertionError("no strict exponential separation")
    return {
        "arithmetic": "fractions; outward rounding on a 10^-24 grid; decimals are display only",
        "control_sha256": hashlib.sha256(raw).hexdigest(),
        "control_intervals": len(numerators), "dt_exact": str(dt),
        "T_exact": str(len(numerators)*dt), "initial_box": [[0, 2], [0, 2]],
        "control_min_mean": float(F(min(numerators), denominator)),
        "control_max_mean": float(F(max(numerators), denominator)),
        "terminal_boxes_exact": [[str(v) for v in row] for row in boxes],
        "terminal_boxes": [[float(v) for v in row] for row in boxes],
        "terminal_readout_enclosure_exact": [str(terminal_lower), str(terminal_upper)],
        "certified_terminal_upper": float(terminal_upper),
        "cost_enclosure_exact": [str(cost_lo), str(cost_hi)],
        "real_exponent_upper_exact": str(cost_hi), "real_exponent_upper": float(cost_hi),
        "frozen_chernoff_bounds": bounds,
        "common_reference_exponent_lower": float(common_lower),
        "ratio_liminf_lower_exact": str(gap), "ratio_liminf_lower": float(gap),
        "scope": "finite feasible-control and Chernoff certificate, using SEPARATION.md Section 4; no global real-rate certificate",
    }


def prepare(output=CONTROL):
    """Propose rational controls; no conclusion of the certificate trusts this solver."""
    import numpy as np
    from scipy.integrate import solve_ivp
    import phase

    kappa = 0.024814382857578587 * 0.9999
    end_tau, T, dt, denominator = 6.2809, 80, F(1, 50), 10**12
    model = phase.OneState(4, 2, 1, a=.2, noise="binary")
    p0 = np.array([-1e-3, kappa*1e-6])
    g0 = 1 + model.S @ p0 / .2
    initial = np.r_[g0, p0, .5*p0@model.S@p0/.2]
    path = solve_ivp(model.rhs, (0, end_tau), initial, method="DOP853",
                     rtol=2e-12, atol=2e-14, max_step=.005, dense_output=True)
    if not path.success:
        raise RuntimeError(path.message)
    tau = end_tau + .2*(-T + (np.arange(int(T/dt)) + .5)*float(dt))
    early = tau < 0
    theta = np.empty(len(tau))
    theta[early] = p0[0]*np.exp(tau[early]) + 2*p0[1]*np.exp(2*tau[early])
    state = path.sol(tau[~early])
    theta[~early] = state[2] + 2*state[3]
    means = np.rint(np.tanh(theta)*denominator).astype(np.int64)
    proposed = {"model": "one-state-binary-gamma4/5-c2-r1-RR", "dt": str(dt),
                "mean_denominator": denominator, "mean_numerators": means.tolist(),
                "proposal_only": {"source_branch_head": "0dd93d2c866cff735333131336f5b9efc0dbbf84",
                                  "kappa": kappa, "end_tau": end_tau,
                                  "origin": "slightly perturb the numerical RR path; sample its mean at cell midpoints"}}
    atomic_json(output, proposed)
    return {"control": str(output), "intervals": len(means),
            "message": "proposed only; run cert to validate the actual rational finite control"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "cert"), nargs="?", default="cert")
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.output or args.control)
    else:
        result = certify(args.control)
        atomic_json(args.output or RESULT, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    display_safely(main)
