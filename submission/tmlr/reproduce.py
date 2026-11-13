"""Regenerate all three separation certificates from the supplied fixed controls."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from result_io import atomic_json

def require(condition, message):
    if not condition:
        raise ArithmeticError(message)

def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checks', action='store_true', help='also run floating-point cycle variance formula checks')
    parser.add_argument('--figures', action='store_true', help='also redraw the three figures from supplied data')
    args = parser.parse_args()
    out = ROOT / 'verification_output'
    out.mkdir(exist_ok=True)
    import certify_phase
    import certify_three_state
    import asynchronous_theory
    from switching_theory import two_state_certificate

    one = certify_phase.certify()
    expected = json.loads((ROOT / 'results/one_state_rr_improved_certificate.json').read_text())
    gap_one = F(one['ratio_liminf_lower_exact'])
    require(gap_one == F(expected['ratio_liminf_lower_exact']), 'one-state reference mismatch')
    require(gap_one > F(7315, 100000), 'Theorem 1 separation bound failed')
    require(F(one['terminal_readout_enclosure_exact'][1]) < 0, 'one-state strict terminal margin failed')
    require(one['control_sha256'] == expected['control_sha256'], 'one-state control checksum mismatch')
    atomic_json(out / 'one_state.json', one)
    print('Theorem 1: exact gap =', gap_one, '> 0.07315', flush=True)

    three = certify_three_state.certify(output=out / 'three_state.json')
    expected = json.loads((ROOT / 'results/three_state_certificate.json').read_text())
    gap_three = F(three['ratio_exponent_liminf_lower_exact'])
    require(gap_three == F(expected['ratio_exponent_liminf_lower_exact']), 'three-state reference mismatch')
    require(gap_three > F(538, 10000), 'Proposition 2 separation bound failed')
    require(F(three['endpoint']['RR_upper_exact'][0]) < 0, 'three-state strict terminal margin failed')
    print('Proposition 2: exact gap =', gap_three, '> 0.0538', flush=True)

    # The asynchronous clock change doubles the horizon and halves the number
    # of reward channels per round. Its entropy is the same rational number.
    asynchronous = two_state_certificate()
    expected = json.loads((ROOT / 'results/asynchronous_certificate.json').read_text())
    gap_async = F(asynchronous['stationary_full_policy_ratio_liminf_lower_exact'])
    require(gap_async == F(expected['stationary_full_policy_ratio_liminf_lower_exact']), 'Appendix D reference mismatch')
    require(gap_async > F(4, 1000), 'Appendix D separation bound failed')
    require(asynchronous['certified_terminal_RR_upper'] < 0, 'Appendix D terminal margin failed')
    covariance = [asynchronous_theory.covariance_certificate(alpha)
                  for alpha in (F(1, 10), F(1, 20), F(1, 100))]
    atomic_json(out / 'asynchronous.json', {
        'clock': 'one uniformly selected A state per update; horizon 192',
        'finite_control_arithmetic': asynchronous,
        'exact_covariance_identities': covariance,
    })
    print('Appendix D: exact gap =', gap_async, '> 0.004', flush=True)

    rho = F(3461020, 1434231) / F(210, 59)
    require(rho == F(346102, 510489), 'three-state matching-step identity failed')
    summary = {
        'one_state_ratio_exponent_lower_exact': str(gap_one),
        'three_state_ratio_exponent_lower_exact': str(gap_three),
        'appendix_D_ratio_exponent_lower_exact': str(gap_async),
        'three_state_matching_step_exact': str(rho),
        'scope': 'Deterministic finite-control and reference-bound arithmetic; probability proofs are in the paper. No global path optimality is certified.',
    }
    atomic_json(out / 'summary.json', summary)

    if args.checks:
        import cycle_family_check as cf
        residual = 0.0
        for c in (1.5, 2.0, 3.0):
            for n in (1, 2, 3, 5, 8):
                for gamma in (0.5, 0.8, 0.95, 0.999):
                    a = 1 - gamma
                    plain, rr = cf.variances(n, gamma, c)
                    p = (1 + a * cf.S_n(n, gamma)) / (2 * a * n)
                    r = (c / (c + 1) + a * cf.T_n(n, gamma, c)) / (2 * a * n)
                    residual = max(residual, abs(plain / p - 1), abs(rr / r - 1))
        require(residual < 1e-8, 'cycle formula cross-check failed')
        atomic_json(out / 'numerical_checks.json', {'cycle_variance_max_relative_residual': residual})
        print('Optional cycle formula check: residual =', residual, flush=True)
    if args.figures:
        subprocess.run([sys.executable, str(ROOT / 'paper/make_figures.py')], cwd=ROOT, check=True)
        print('Figures written to paper/figures/.', flush=True)
    print('All requested reproduction steps passed.', flush=True)

if __name__ == '__main__':
    run()
