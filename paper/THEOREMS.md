# Frozen theorem list for the first manuscript

12 November 2026. Research scope is frozen after one independent review of STATIONARY.md.
The paper's main text uses the one-state additive-reward model. Existing two-state and
IID asynchronous results are an appendix extension, not an additional research task.

| Paper item | Source | Exact scope |
|---|---|---|
| Theorem 1: local moment agreement and exponential decision separation | SEPARATION.md, PHASE.md section 3.1 | Every fixed polynomial real/frozen moment differs beyond every alpha power; binary RR/reference probability-ratio liminf >0.07315; real plain reference matches leading variance |
| Proposition 1: RR entry mechanism | PHASE.md section 2 | Shared additive sample cancels; for 0<alpha<=1/c, an entering update requires both pre-update gaps negative |
| Theorem 2: exact stationary decision exponent | STATIONARY.md Theorem A, minimally repaired | One state, IID additive centered nondegenerate noise with all exponential moments; 0<=gamma<1; exact variational value, including infinite values; ratio formula only when both rates are finite |
| Theorem 3: first-order decision exponent | STATIONARY.md Theorem B | Gaussian noise; uniform O(epsilon^2) remainder on compact subsets of c>1, w real |
| **Changed 12 Nov, 22:00 (to be confirmed):** Theorem 2 and Corollary 1 are now stated and proved for a class | manuscript sections 2.1, 4.2 and Appendix B | Any finite MDP with deterministic transitions, noisy rewards (IID, centered, positive definite covariance, all exponential moments), synchronous sampling, unique optimal actions, two learners with c > 1; error = a finite family of gaps of the combined estimate. New ingredients against the one-state proof: sup-norm contraction of the Bellman operator, Mogulskii in R^d, controllability by the Hautus test (holds iff c != 1 because I - gamma P is invertible). Corollary 1: for one learner the policy-error exponent of the real and frozen recursions are equal. Not covered: sampled transitions, asynchronous sampling |
| **Added 12 Nov, 21:40 (to be confirmed):** Corollary 1, one learner alone | follows from Theorem 2; proof in the manuscript, section 4.2 | For w = 0 and w = -1 the real and frozen exponents are equal (coordinates decouple, first hitting of zero) |
| **Added 12 Nov, 21:40 (to be confirmed):** Theorem 4, gamma close to one | manuscript section 5.1 and Appendix C; `gamma_one_check.py` | RR weight, any c > 1. Any noise of Theorem 2: V_R(RR) >= V_R(0) = V_F(0). Gaussian: 1 <= K_R <= exp(2 kappa_c (1 - gamma)) for 1 - gamma <= log((c+3)/4) / kappa_c, kappa_c = log(2c/(c-1)); K_F = (c+1)/c. Iterated limit (alpha first). Constant not sharp |
| **Added 13 Nov (certificate from THREE_STATE.md; plain reference to be confirmed):** Proposition 2, three-state cycle | THREE_STATE.md; manuscript section 3.1 and Appendix A.7 | n = 3, gamma = 19/20, c = 2, fair signs. Moments agree beyond all orders; full-policy RR real/frozen ratio liminf > 0.0538. New: same bound against the real plain learner at step (346102/510489) alpha, which matches the leading variance of each state gap only |
| **Added 13 Nov (to be confirmed):** Corollary 2, variance-matched comparison | manuscript section 5.1; follows from Theorem 4 and Corollary 1 | One-state Gaussian, RR weight, plain learner at step c alpha/(c+1): c/(c+1) <= I_RR/I_P <= c/(c+1) exp(2 kappa_c (1-gamma)) in the range of Theorem 4; limit c/(c+1). Iterated limit |
| **Added 13 Nov (to be confirmed):** Theorem 5, homogeneous cycles | manuscript section 5.2 and Appendix C; `cycle_family_check.py`, `test_cycle_family.py` | Any fixed n, Gaussian noise, RR weight. Explicit variances (sums S_n, T_n), plain exponent real = frozen, real RR <= n a r^2 exp(2 kappa_c (1-gamma)). limsup of I_RR/I_matched <= c/(c+1) as gamma -> 1. Upper bound only for n >= 2; leading variance of each state gap matched, not the covariance; correction O((1-gamma) n^2) |
| RR sign and nonnegative-path consequence | GENERAL_C.md; STATIONARY.md Remark B.1 | J>0 at RR for every fixed c>1; a nonnegative frozen optimum gives zero first-order correction |
| Appendix extension | ASYNCHRONOUS.md | Existing two-state IID asynchronous example: real RR/real plain means and covariances agree beyond every alpha power, but full-policy errors separate by >0.004 |

## Numerical conclusions

Use the existing phase diagram, paired simulations, student-dilemma illustration and
Garnet 72 illustration. Numerical path searches evaluate a proved variational formula
only where Theorem 2 applies; their global minima are not certified. The finite-control
certificate is a bound, not a proof of globally optimal numerical rates.

## Explicitly outside this version

- A general sign theorem for J(c,w).
- A new certified example between the geometric and rate thresholds.
- Small-epsilon threshold scaling, a bifurcation theorem, or a second-order coefficient.
- Global optimality of RR or a general rate-optimal weighting method.
- A stationary exponent theorem for the two-state or asynchronous model.
- More models, stronger constants, and another numerical testing cycle.

## Remaining review

One external probability reader should inspect STATIONARY.md sections 2--3, especially
the tail/sandwich and last-exit/window argument. This request is narrow and does not ask
for new experiments or a full review of the numerical repository. Manuscript editing,
citation alignment and venue formatting are writing tasks, not new research slots.
