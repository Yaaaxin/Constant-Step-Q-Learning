# Supplement for Local Moment Agreement Does Not Preserve Decision Exponents in Coupled Q-Learning

Yaxin Zheng. Version 1.0, 13 November 2026.

This supplement contains the fixed controls, exact numerical certificates and data needed to check the reported bounds and redraw the paper figures. The mathematical probability arguments are in the paper. The programs do not formally verify those proofs or certify global minima of the numerical path searches.

## Requirements and one entry point

Use Python 3.10 or later, and a C++17 compiler available as g++ with support for signed 128-bit integers.

    python -m pip install -r requirements.txt
    python reproduce.py

The command checks the one-state bound above 0.07315, the three-state bound above 0.0538, the Appendix D bound above 0.004, the three-state matching step, and the cycle variance formulas. It writes fresh output to verification_output/ and compiler files to tmp/. It does not overwrite the archived results.

To also redraw the three paper figures:

    python reproduce.py --figures

The source of the high-discount control check is gamma_one_check.py. The cycle formula and replay functions are in cycle_family_check.py.

## Files and claims

- controls/: the two fixed rational controls used in Theorem 1 and Proposition 2.
- certify_phase.py: the one-state rational endpoint, entropy and Chernoff certificate.
- certify_three_state.py and certify_cycle.cpp: the six-dimensional integer enclosure and its bounds.
- asynchronous_theory.py, switching_theory.py and separation_check.py: the arithmetic and control checks used in Appendix D.
- cycle_family_check.py and gamma_one_check.py: the formulas and explicit controls behind the high-discount results.
- result_io.py: safe output writing used by the certificate programs.
- paper/make_figures.py: redraws the three figures from the saved controls and phase data.
- results/: the expected certificate outputs and the numerical data cited in the paper.

The complete transition and reward arrays of the two sampled-transition illustrations are in results/illustration_models.json.

The phase and sampled-transition estimates are archived numerical candidates. Their global optimality is not certified. The reproduction command checks the finite-control bounds; it does not rerun the historical path optimizations or Monte Carlo studies.

The three-state plain reference matches each state gap's leading variance, not the full covariance matrix. The cycle limit result is Gaussian and concerns each fixed cycle length. For two or more states it is an upper bound.

## Provenance

The research code and original data are taken from repository commit 8293974c41b60e2f4dafd66fa668aa71053f0d37. This release adds the reproduction entry point and cleans the publication text and labels. The saved one-state paired data retain the original independent-run counts and uncertainty estimates. Old unused weight-search fields are omitted from the sampled-transition data archive.

AI tools assisted with reasoning about key formulas.

## Licenses

The paper, controls and numerical data are available under CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/

The original supplementary source code is available under the MIT License in LICENSE.txt. Dependencies are installed separately and retain their own licenses.

