"""Reproduce the certified bounds and optional figures for the preprint."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from result_io import atomic_json

def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="also redraw the three paper figures from saved data")
    args = parser.parse_args()
    out = ROOT / "verification_output"
    out.mkdir(exist_ok=True)
    import certify_phase
    import certify_three_state
    import asynchronous_theory
    import cycle_family_check as cf

    one = certify_phase.certify()
    expected = json.loads((ROOT / "results/one_state_rr_improved_certificate.json").read_text())
    assert F(one["ratio_liminf_lower_exact"]) == F(expected["ratio_liminf_lower_exact"])
    assert F(one["ratio_liminf_lower_exact"]) > F(7315, 100000)
    assert one["certified_terminal_upper"] < 0
    atomic_json(out / "one_state.json", one)
    print("One state: ratio-exponent lower bound =", one["ratio_liminf_lower"], flush=True)

    three = certify_three_state.certify(output=out / "three_state.json")
    expected = json.loads((ROOT / "results/three_state_certificate.json").read_text())
    key = "ratio_exponent_liminf_lower_exact"
    assert F(three[key]) == F(expected[key]) and F(three[key]) > F(538, 10000)
    print("Three states: exact certificate reproduced.", flush=True)

    asynchronous = asynchronous_theory.certificate()
    expected = json.loads((ROOT / "results/asynchronous_certificate.json").read_text())
    key = "stationary_full_policy_ratio_liminf_lower_exact"
    assert F(asynchronous[key]) == F(expected[key]) and F(asynchronous[key]) > F(4, 1000)
    atomic_json(out / "asynchronous.json", asynchronous)
    print("Appendix D: ratio-exponent lower bound =", asynchronous["stationary_full_policy_ratio_liminf_lower"], flush=True)

    max_residual = 0.0
    for c in (1.5, 2.0, 3.0):
        for n in (1, 2, 3, 5, 8):
            for gamma in (0.5, 0.8, 0.95, 0.999):
                a = 1 - gamma
                plain, rr = cf.variances(n, gamma, c)
                formula_p = (1 + a * cf.S_n(n, gamma)) / (2 * a * n)
                formula_rr = (c / (c + 1) + a * cf.T_n(n, gamma, c)) / (2 * a * n)
                residual = max(abs(plain / formula_p - 1), abs(rr / formula_rr - 1))
                max_residual = max(max_residual, residual)
                assert residual < 1e-8
    rho = F(3461020, 1434231) / F(210, 59)
    assert rho == F(346102, 510489)
    print("Cycle formulas: maximum relative Lyapunov residual =", max_residual, flush=True)
    summary = {
        "one_state_ratio_exponent_lower": one["ratio_liminf_lower"],
        "three_state_ratio_exponent_lower": three["ratio_exponent_liminf_lower_display"],
        "appendix_D_ratio_exponent_lower": asynchronous["stationary_full_policy_ratio_liminf_lower"],
        "three_state_matching_step": str(rho),
        "cycle_variance_max_relative_residual": max_residual,
        "scope": "Exact numerical certificates and formula checks; not a formal verification of the probability proofs."
    }
    atomic_json(out / "summary.json", summary)
    if args.figures:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "paper/make_figures.py")], cwd=ROOT, check=True)
        print("Figures written to paper/figures/.", flush=True)
    print("All requested reproduction steps passed.", flush=True)

if __name__ == "__main__":
    run()

