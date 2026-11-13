# Anonymous supplement

This supplement accompanies *Local Moment Agreement Does Not Preserve Decision Exponents in Coupled Q-Learning*. It contains the complete fixed controls, certificate programs, reference outputs and figure data. No repository access or external data download is needed after installing the dependencies.

## Reproduce every certified separation bound

Use Python 3.10 or later and a C++17 compiler named `g++` with signed 128-bit integer support. From this directory, run:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The command compiles the supplied C++ checker, regenerates the bounds below, compares them with the supplied reference outputs, and writes fresh results to `verification_output/`. It uses no random numbers and runs no path optimization. The fixed controls and archived outputs are never overwritten.

| Claim | Strict lower bound on the probability-ratio exponent |
| --- | ---: |
| Theorem 1, one-state bounded model | 0.07315 |
| Proposition 2, three-state bounded cycle | 0.0538 |
| Appendix D, asynchronous two-state example | 0.004 |

For reference, the first two regenerated rational values are

```
2073951594147288206127542209/28350000000000000000000000000
93227495922992865493171/1730510000000000000000000
```

The default run also verifies the three-state matching step `346102/510489` and the exact covariance identities used in Appendix D. The Appendix D endpoint calculation uses its equivalent synchronous clock, then the stated asynchronous time change. This is arithmetic verification of the fixed controls and reference bounds. The finite-control probability lemma and the stationary large-deviation argument are written proofs in the paper; these programs are not a formal verification of them.

Tested with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0 and Matplotlib 3.10.8. The certified inequalities use Python rational arithmetic, SymPy exact linear algebra and outward-rounded integer arithmetic. Floating-point values in those outputs are for display.

## Files needed for the certificates

- `controls/one_state_binary_rr.json`: all 4000 rational control means for Theorem 1.
- `controls/three_state_control.json`: all 2400 three-channel rational control cells for Proposition 2.
- `certify_phase.py`: one-state flow enclosure, entropy bound and both Chernoff bounds.
- `certify_three_state.py` and `certify_cycle.cpp`: three-state covariance calculation, entropy bound and six-dimensional integer flow enclosure.
- `switching_theory.py`, `separation_check.py` and `asynchronous_theory.py`: Appendix D endpoint, cost and covariance calculations.
- `result_io.py`: output writing.
- `results/`: supplied reference outputs and the numerical data used in the paper.

## Optional numerical checks and figures

```sh
python reproduce.py --checks
python reproduce.py --figures
```

The first command also compares the cycle variance formulas with numerical Lyapunov solutions. The explicit high-discount controls are in `gamma_one_check.py` and `cycle_family_check.py`. The second command regenerates all three figures from the supplied controls and archived phase data. These numerical checks are separate from the exact certificate calculations.

The phase-diagram and sampled-transition estimates in `results/` are archived numerical candidates, with no certified global optimality. The command does not rerun the historical path searches or Monte Carlo studies. The full transition and reward arrays of the student-dilemma and Garnet illustrations are in `results/illustration_models.json`. Those two illustrations use sampled transitions and are outside Theorem 2.

## Scope of the comparisons

The main RR/plain comparisons match leading marginal variances. They do not match computing time, memory or the full state covariance. Appendix D separately gives a finite-step match of the full frozen covariance. RR stores and updates two value tables on each sample; plain Q-learning uses one. The examples concern signed-output decision risk and do not establish a general ranking of the algorithms or assess the benefit of correcting a large mean bias.

AI tools assisted with the derivation of core formulas.

## Licenses

The controls and numerical data are licensed under CC BY 4.0: <https://creativecommons.org/licenses/by/4.0/>. The original supplementary source code is under the MIT License in `LICENSE.txt`. Dependencies are installed separately and retain their own licenses.
