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
