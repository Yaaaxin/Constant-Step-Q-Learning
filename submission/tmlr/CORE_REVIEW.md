# Core proof and submission review

Reviewed against the manuscript on the release branch and the supplied certificate sources. This is a written mathematical and computational review. It is not an external probability specialist's review or a formal verification of the full paper.

## Findings

No conclusion-changing error was found in the arguments reviewed below. The theorem statements, certified constants and displayed mathematical formulas were retained. The anonymous version makes several proof conventions and limits of the claims explicit.

| Result | Argument checked | Outcome and scope |
| --- | --- | --- |
| Theorem 1, stationary laws and local agreement | Monotone contraction; bounded stationary support; second moment about the equilibrium; normalized geometric weights; frozen sub-Gaussian tail; polynomial growth; triangular-array CLT | The pair's polynomial moments agree beyond every power of the step. The plain learner comparison matches leading variance, not higher moments. |
| Lemma A.1, finite-control lower bound | Uniform trajectory ball; Euclidean martingale second moment; maximal inequality; quadrature across finitely many control jumps; discrete Gronwall; bounded independent likelihood increments; exact density on the finite noise product; stationary integration over the initial box | The strict endpoint margin is uniform on the full initial box. Noise and initial state are independent under the construction. No state-space density or injective noise-to-state map is assumed. The Euclidean norm convention is now explicit. |
| One-state arithmetic | Alternating exponential enclosures; fifth-root inequalities; sign-crossing hull; monotone propagation of both initial endpoints; positive entropy series and tail; global log-cosh polynomial bound; two rational Chernoff tilts | The exact checker uses a fixed feasible control, rather than a certified optimizer. All 4000 rational means are supplied. |
| Proposition 2 | Cooperative contractive vector dynamics; three noise channels shared by two learners; exact covariance Lyapunov identity; union Chernoff bound; monotone real/plain comparison; Euler-polygon residual and integer radius recursion | The radius starts with the full six-dimensional unit box. The entropy has three contributions per round, not six. All 2400 three-channel rational cells are supplied. |
| Integer enclosure | The radius uses an upper bound for the exponential contraction; reference rounding and integrated Lipschitz residual are rounded upward | The supplied fixed-model input and range guards keep intermediate arithmetic well inside signed 128-bit range. The C++ checker is rebuilt by the reproduction entry point. |
| Proposition 1 | Shared innovation cancellation; monotonicity and 1-Lipschitz drift; use of c alpha <= 1 in the sign argument | The entry sign statement is scalar. The noise-cancellation identity alone extends to vectors. |
| Theorem 2 | Fixed-window Mogulskii LDP; additive-driver solution map; super-exponential Euler and polygon errors; real-valued step rescaling; stationary tail bound and coupling sandwich | Positive definite noise covariance and exponential moments in all directions are used. The proof does not cover sampled transitions or asynchronous sampling. |
| Theorem 2, window limit | Bounded-action excursion estimate; local controllability of the shared-input pair; cheap prefix; inverse endpoint flow; fixed-window compactness; infinite-past truncation | The boundary argument uses the endpoint flow homeomorphism, so it does not require a transversality assumption at RR's corner. Gaps after omission of constant values are affine. A gap active at a nonpositive boundary cannot be a positive constant. The last-exit radius is now explicitly below the distance to the error set. |
| Corollary 1 | First contact with the policy-error boundary; equality of the real and frozen drifts before that contact; cutting a path without increasing cost | The conclusion is for the full policy error of one learner. It is not asserted for every selected single gap in a general MDP. |
| Theorem 3 | L2-to-uniform bound for the frozen convolution; fixed-point bound for the ODE correction; Lipschitz positive-part estimate for D_b; quadratic endpoint remainder; feasible rescaling; completion of the square | The O(epsilon^2) lower and upper remainders match. Constants are uniform only on the stated compact parameter sets. No derivative of max or of D_b is needed. |
| RR sign and Theorem 4 | Factorization of the frozen paths; strict integrated sign; cancellation at first boundary contact; negative-region exponential control and its cost | The lower bound and the high-discount equality are scalar statements. The Gaussian moment statement already used in the discussion now has its unbounded-support argument stated in Appendix A.2. |
| Theorem 5 | Circulant cross-covariance formula; mode sums; exact matching step; Gaussian affine-control exponent; shared synchronous control in all n independent channels | For n >= 2 only the stated upper bound is proved. Cycle length is fixed. Main-text matching is of leading marginal variances, not the full joint covariance. |
| Appendix D arithmetic | Rational endpoint, entropy and finite-step covariance identities; asynchronous clock change | The entry point regenerates the exact bound and covariance identities. The separate asynchronous probability argument remains a written proof. No stationary LDP is claimed for this model. |

## Independent execution of the delivered supplement

The anonymous ZIP was extracted into a fresh directory and its entry point was run without repository access or a path optimizer. It regenerated:

| Certificate | Exact probability-ratio exponent lower bound |
| --- | --- |
| Theorem 1 | 2073951594147288206127542209 / 28350000000000000000000000000 |
| Proposition 2 | 93227495922992865493171 / 1730510000000000000000000 |
| Appendix D | 156123 / 38704000 |

The corresponding decimal values are approximately 0.0731552590528, 0.0538728443771 and 0.00403376911947. The three-state matching step is exactly 346102/510489.

The default command is deterministic. Numerical Lyapunov comparisons and figure replays are optional and are separate from the certificate calculations. Reference outputs do not stand in for recomputation: the program reconstructs the flow enclosures, entropy bounds and covariance calculation from the included controls and source.

## Contribution and scope edits

- Lead with the exact single-learner result, its failure under signed combination, the two-real-algorithm comparison, and the discount-factor laws.
- Treat all-orders moment agreement as part of the explanation, rather than a novelty claim on its own.
- State deterministic transitions and synchronous sampling in the contribution summary. Sampled-transition studies remain numerical illustrations outside Theorem 2.
- State that RR keeps and updates two value tables while the reference keeps one. Neither compute nor memory is matched.
- State that the main examples have no leading polynomial mean bias to cancel. The conclusion concerns signed-output decision risk, rather than a general ranking of RR and plain Q-learning.
- Replace unnecessary book-number pointers with an explicit polygon approximation estimate and the already written real-step rescaling argument.

## Submission preparation

The official TMLR style, bibliography style and bundled header file are unchanged and checked against their upstream Git blob hashes. The anonymous source contains no author name or institution. Its AI disclosure is a first-page footnote. The wording was subsequently made more specific; see `AI_FORMAL_REVIEW.md` for the current text and the scoped Lean supplement.

The original numerical supplement is an explicit 24-file allowlist; the later Lean addition has a separate explicit source-file allowlist. It excludes research notes, Git data, publication metadata, logs, binaries, temporary outputs and the unused one-state control proposal generator. Removing proposal metadata does not change any rational control value. The control checksum in its reference output is updated to the actual anonymous file bytes.

The named preprint and its affiliation are unchanged. This task prepares an anonymous submission; it does not submit the paper or claim that peer review has occurred.
