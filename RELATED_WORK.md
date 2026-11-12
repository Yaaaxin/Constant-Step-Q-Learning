# Related work: what the current decision-separation result adds

Source-level update, 12 November 2026. This replaces the earlier abstract-only novelty
inventory. The comparison concerns stationary **unaveraged** decisions at a fixed positive
action gap as alpha tends to zero. It is not a claim that bias, Gaussian limits, coupling,
concentration, or the large-deviation framework are new.

## Closest results checked

### Zhang and Xie, RLJ / RLC 2024

[Constant Stepsize Q-learning: Distributional Convergence, Bias and Extrapolation](https://rlj.cs.umass.edu/2024/papers/Paper144.html);
[official paper](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_144.pdf).

Checked Theorem 2, Theorem 3, Section 3.4 and Corollary 3. Their CLT concerns temporal
sums/averages at fixed step, not the small-step stationary raw-iterate limit. They give a
bias expansion and bounds for tail-averaged RR. Section 3.4 explicitly runs the two steps
on the **same data stream**. That construction must be credited directly in Q-learning,
not merely through SDE/MCMC analogies. Our fixed-gap, unaveraged wrong-decision probability
and real/frozen exponential ratio are different observables and limits. We do not refute
their bias/MSE guarantees, or claim that their local linearization is erroneous for its
stated purpose. Our IID reward-noise model is also more restricted than their Markov-data
setting.

### Zhang, Huo, Chen and Xie, prelimit coupling, v3 (September 2026)

[Author-linked paper, arXiv:2404.06023](https://arxiv.org/abs/2404.06023);
[full PDF](https://arxiv.org/pdf/2404.06023).

Checked Proposition 2 and Theorems 4--5. Their scaled stationary-law universality is in
Wasserstein distance. Crucially, Theorem 5(3) already gives bias O(alpha^n) for each n
under its Type-B and moment assumptions, including the unique-optimal-action case.
Thus **bias smaller than every polynomial order is already known** and cannot be a main
novelty claim. Our joint all-polynomial-moment coupling supports the decision counterexample;
the new target is the certified exponential difference, not small bias alone. Local
Gaussian universality does not assert equality of fixed-gap rare-event exponents.

### Chen, Maguluri and Zubeldia, Annals of Applied Probability 2025

[Paper, arXiv:2303.15740v2](https://arxiv.org/abs/2303.15740);
[full PDF](https://arxiv.org/pdf/2303.15740).
Published version: 35(2), 1298--1352,
[DOI 10.1214/24-AAP2143](https://doi.org/10.1214/24-AAP2143).

Checked Section 2, particularly Theorems 2.3--2.4. They distinguish sub-Gaussian additive
noise concentration from heavier multiplicative-noise behavior and provide impossibility
results. The displayed Theorem 2.4 uses decreasing polynomial steps with exponent in
(0,1]; it is not an exact constant-step stationary rate formula. Our bounded additive-noise
construction does **not** exhibit their multiplicative-noise impossibility mechanism.
Both our real and frozen laws can have exponential concentration while their decision
exponents differ. Thus neither “SA tails are studied for the first time” nor “the max
creates heavy-tailed stationary laws” describes our result. The issue is a specific tail
constant and a signed multi-learner readout.

### Azizian, Iutzeler, Malick and Mertikopoulos, ICML 2024

[Official proceedings entry](https://proceedings.mlr.press/v235/azizian24a.html),
*What is the Long-Run Distribution of Stochastic Gradient Descent? A Large Deviations Analysis*.

The proceedings abstract establishes the prior large-deviation treatment of constant-step
SGD and quasipotential-based stationary weights. We therefore claim no new general
stationary-LDP framework. Full-PDF retrieval did not succeed in this review, so no
theorem-by-theorem exclusion of overlap is claimed. Our finite-control lower bound is
proved directly and does not assume that a general LDP applies to our nonsmooth pair.

### A current paper still requiring full-text comparison

Zhang and Xie, *Steady-State Convergence of Stochastic Approximation*,
[arXiv:2609.14922](https://arxiv.org/abs/2609.14922), September 2026.
An indexed primary-source abstract describes Markovian multiplicative noise, local
linearization and scaled-stationary Gaussian approximation. Full text was unavailable to
this retrieval. Its exact hypotheses and remainder guarantees remain to be checked;
an abstract is not sufficient to declare this overlap question resolved.

## Claim-by-claim positioning

| Proposed claim | Current assessment |
|---|---|
| Same-stream two-step Q-learning RR is new | Already explicit in Zhang--Xie 2024 |
| All-orders small bias under unique optimal actions is new | Already covered under assumptions by prelimit coupling, Theorem 5(3) |
| Nonsmooth SA has non-Gaussian local limits | Already studied; also differs from our locally linear, unique-action model |
| Ordinary Gaussian/weak limits alone determine fixed-gap tails | Not implied by those limits; this general limitation is not new |
| A concrete shared-noise Q-learning pair agrees locally to all polynomial orders while its signed decision error separates exponentially | Central constructive claim; precise proof in SEPARATION.md and PHASE.md |
| The internal policy boundary causes that exponent difference | Central Q-learning mechanism, supported by the RR entry identity and certified control |
| The example has a certified ratio exponent greater than 0.07315 | Proved bound, not an exact-rate claim |
| General all-weight phase boundary, first-order optimal-value expansion, or RR globally optimal | Numerical / open as listed in PHASE.md |

The last three positive claims form a defensible **research positioning**, not a proof of
priority over every paper. In particular, the cited papers' conclusions should not be
portrayed as wrong. Their observables and precision differ from the exponentially rare
decision comparison studied here.

## What the phase diagram now tells the theory work to prove

The (gamma,c,w) computation has exposed two separate issues: a frozen optimizer can remain
inside its policy cell while a different switching path is cheaper, and a local perturbation
coefficient vanishes before the global transition occurs. Checking only the frozen path
therefore cannot establish a no-switching region. A strong general theorem would need a
global lower bound or comparison argument, not another successful shooting run.

The highest-value remaining steps are:

1. Prove the first-order expansion with a uniform remainder and a matching lower bound.
   A feasible perturbed control only proves one direction. Specify whether statements
   are for Gaussian noise or a bounded-noise small-gap limit, and fix the order of limits.
2. Prove the sign/range of J(c,w) beyond RR, including where the frozen path touches the
   internal boundary. GENERAL_C.md currently proves the RR sign only.
3. Give a sufficient global criterion that excludes cheaper excursions outside the policy
   cell. The geometric threshold u_c and the numerically observed rate threshold u* differ.
4. If claiming that RR maximizes the true rate, prove the global corner optimizer or an
   equivalent lower bound. A path to the corner supplies an upper bound for every weight;
   finding that path numerically does not establish equality for RR.

These steps reuse the same model. Improving the certified constant is complete; the
remaining publication-level advance is a proved predictive switching law.

The older references on correlated SDE/MCMC extrapolation, false selection, and action
gaps remain useful background candidates. They have not received a full-text review in
this update and are not used here to establish priority.

