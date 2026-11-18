# Boundaries of the formalization

The Lean statements retain explicit hypotheses. Checking those statements does not establish an unencoded instance of the stochastic model. No additional axiom is used to fill the gaps below.

1. **Chernoff probability exponents (Appendices A.4 and A.6).** The global log-cosh inequality and specified rational lower-bound expressions are formalized. The frozen chain's infinite random series, its impulse moments, the discrete-to-continuous summation limit and the full stationary probability bound have not been connected in Lean. The entropy bound remains an explicit input to the arithmetic margin lemma.

2. **General step ratio in Appendix C.** The real-power factorization and the two actual integrals for c=2 are formalized. The maximum bound, positive-measure strictness and integral comparison for general c are not.

3. **ODE and L2 model instance (Theorem 3).** The Lipschitz statement takes a Hilbert-kernel representation, norm bounds and integrability as inputs. The remainder result proves positivity, a first-order bound and a quadratic remainder from a unit-mass positive-kernel fixed-point equation. The specific exponential-kernel normalization, L2 time-translation representation, exact kernel norm and function-space existence/uniqueness have not been formalized.

4. **Complete small-discount expansion (Theorem 3).** Energy algebra and candidate-control feasibility are included. Combining these with the function-space estimates, the infimum over feasible controls, truncation limits and uniformity on compact parameter sets remains a written argument.

5. **Finite-control probability lower bound (Lemma A.1).** Finite-product likelihood identities and event bounds are included. The controlled stochastic recursion, filtration and martingale estimates, maximal inequality, uniform ODE tracking, entropy quadrature error, stationary-initial-state integration and alpha-log limit are not. The event-bound theorem takes the relevant failure probabilities as explicit inputs.

6. **Stationary LDP and interval certificates.** Theorem 2's stationary large-deviation argument and window limit, and the full fixed-control interval arithmetic for Theorem 1 and Proposition 2, are not formalized in this Lean project. The fixed rational paths are checked by the separate Python/C++ programs. Neither those programs nor the Lean components constitute a formal verification of the entire paper.
