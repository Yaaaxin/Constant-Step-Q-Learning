# Notes (where I am, what is running, what is next)

## 13 Nov: Zenodo v1 preparation completed (release/zenodo-v1-20261113)

- All 41 cited references have primary-source links and a claim-scope audit in paper/REFERENCE_AUDIT.md. The earlier pending memory-only bibliography check is complete.
- The preprint uses shorter English sentences. The original 78 displayed formulas are preserved; the existing three-state radius recurrence is now written in Appendix A.7.
- The versioned PDF is coupled_q_learning_v1.pdf (30 pages). The public supplement contains only 24 necessary files. Form values and the two-file upload list are in release/PUBLISH.md.
- Reproduction was run from the clean supplement: the certified lower bounds 0.0731552591, 0.0538728444 and 0.0040337691 agree with the archived outputs; cycle variances agree with Lyapunov solutions. See release/VALIDATION.json.
- Code/data/license and publication files are prepared for review. No Zenodo record has been published. The pending external probability review and the stated theoretical limitations remain as described in the paper.

## 13 Nov, morning: three-state result in the manuscript, variance-matched comparison, cycles (branch paper/humanized-20261112)

Main line of the paper is now four steps: (1) one learner, frozen is exact (Corollary 1, whole class); (2) signed combination of two real learners, exactness lost (Prop. 1, Theorem 1, Prop. 2); (3) the loss separates two real algorithms with matched leading variance; (4) law for gamma -> 1.

- **Proposition 2** (section 3.1, Appendix A.7): the three-state certificate (> 0.0538) is in the main text with a table and a figure (`paper/figures/paper_three_state`, made by `paper/make_figures.py` from the saved control).
  New against THREE_STATE.md, **to be confirmed**: the same bound against the real plain learner with step rho alpha, rho = 346102/510489 = 0.67798 (exact match of the leading variance of each state gap: 3461020/1434231 for RR, 210/59 per unit step for plain). Argument: same sub-Gaussian Chernoff bound gives the same L, and real plain <= frozen plain by the monotone coupling. Only the variance of each state gap is matched.
- **Corollary 2** (section 5.1): one-state Gaussian, plain learner at step c alpha/(c+1). c/(c+1) <= I_RR / I_P <= c/(c+1) exp(2 kappa_c (1-gamma)), so the limit is c/(c+1). Follows from Theorem 4 + Corollary 1. Below one (certified) for gamma >= 0.86 when c = 2.
- **Theorem 5** (section 5.2, proof in Appendix C): homogeneous cycle of n states, Gaussian noise.
  - plain variance of a state gap = rho alpha (1 + a S_n)/(2 a n r^2), RR variance = alpha (c/(c+1) + a T_n)/(2 a n r^2); S_n, T_n sums over the non-constant Fourier modes. Exact matching step rho_n = (c/(c+1) + a T_n)/(1 + a S_n); it is c/(c+1) only for n <= 2 (real modes), and tends to c/(c+1) when gamma -> 1.
  - plain exponent (real = frozen by Corollary 1) = a n r^2 / (rho (1 + a S_n)); with rho_n it is also the frozen RR exponent. So "RR against the matched real learner" = "real against frozen" on cycles.
  - real RR <= n a r^2 exp(2 kappa_c (1-gamma)): the Theorem 4 control in all channels keeps the states equal.
  - ratio <= (c/(c+1) + (1-gamma) T_n) exp(2 kappa_c (1-gamma)) -> c/(c+1). Correction of order (1-gamma) n^2, so n is fixed.
  - **Only an upper bound for n >= 2.** The lower bound of Theorem 4 does not pass (at the first zero of H_i one only gets phi_{1,i} <= gamma phi_{1,i+1} when the next slow gap is positive). The synchronized control is not optimal: at the parameters of Prop. 2 it costs 0.1723, the certified asymmetric control 0.1533.
- Checks: `cycle_family_check.py` (formulas against Lyapunov, synchronized control on the real cycle for n up to 8, replay of the three-state control from 25 starts), `test_cycle_family.py` (4 tests).
- Abstract, introduction, contributions, discussion and limitations rewritten for this line. Related work: we say explicitly that the bias and averaging results of Zhang-Xie are not questioned.
- Not reviewed by anybody: Corollary 2, Theorem 5, the plain reference of Prop. 2 (and still Theorem 4 and the general Theorem 2).
- Main text is now about 14 pages (29 with appendices). To do for submission: venue template and cut to the page limit, anonymisation, one reproduction entry point, check the 36 bibliography entries added from memory.
- Left for later (stop rule): sampled transitions, sign of J for general weights, full Lean coverage, lower bound for cycles.

## 12 Nov: user-requested three-state separation completed

Base: paper/humanized-20261112 at a6f1d161. New model: three active states on an A
cycle plus one terminal state; B terminates at .5. Independent A rewards .0255 ± .01,
gamma=19/20, synchronous shared-vector updates, steps alpha and 2alpha.

- THREE_STATE.md gives the standalone theorem and proof. No manuscript formulas
  or previous results were changed for this experiment.
- Extended phase_direct.py's forward/adjoint method to six dimensions with independent
  state controls, via cycle_direct.cpp and three_state_separation.py. Two initializations
  give local discretized candidates; no global numerical optimality is claimed.
- Saved 2400 rational control cells on [-240,0]. The independent ODE replay has
  h0 about -.014046 and positive h1,h2. The coarse Euler optimizer endpoint is
  about -.024998; the certificate explicitly handles this discretization difference.
- certify_cycle.cpp uses only integer arithmetic to bound the continuous ODE from
  every initial point in [0,2]^6, including all max switches. Certified h0 upper
  = -.013852331703960; h1,h2 lower = .049045039896620, .050408374439913.
- Three-stream entropy U <= 1533248892390145879/10^19.
  Frozen full-policy exponent L >= 1434231/6922040.
  Ratio exponent liminf >= L-U = .0538728443770870... > .0538.
- Five focused validations pass. The independent Fraction replay and the C++ engine
  use the same specified increment-rounding convention; original-Q integrations cover
  the center, extreme and asymmetric initial states. Existing model test suites and
  Monte Carlo simulations were not rerun.
- Reproduce: python three_state_separation.py search; python certify_three_state.py;
  python validate_three_state.py. The saved control can be certified without reoptimization.
- No jobs remain running. This resolves the old "multi-state separation open" item
  below for a new synchronous member, without asserting a result for every MDP,
  for asynchronous sampling or for sampled transitions.

## Current priority, 12 Nov night: manuscript, then scoped Lean formalization

The manuscript baseline is 2609fe18 on research/stationary-ldp-20261112. Its review
repairs (binary strict feasibility, arbitrary step sizes, infinite-past limit, duality
and minor corrections) are retained. One additional independent pass adds explicit
0 ≤ γ < 1 and restricts the ratio formula to finite rates. The Gaussian expansion
and the certified bounded-example separation are unchanged.

- First English manuscript: paper/MANUSCRIPT.md; PDF: output/pdf/coupled_q_learning_draft.pdf.
- Frozen theorem list: paper/THEOREMS.md. Review/provenance: paper/REVIEW.md.
- No new simulations, optimizations, models, constants or scientific tests were added
  for the manuscript. Existing figures were formatted from saved data.
- The earlier general-J, threshold-certificate and scaling tasks below are intentionally
  deferred. External human review remains narrowly focused on STATIONARY.md sections 2–3.
- New user-authorized task after the manuscript: Lean proofs for exact arithmetic,
  RR entry, and the abstract quadratic perturbation core. Formal checking applies to
  the stated lemmas and assumptions; it does not itself certify the full stationary LDP.

## 12 Nov: direct weight comparison completed

See `WEIGHT_COMPARISON.md`. New scripts and results are additive; existing pilot
and extrapolation files are retained. Three fixed weights (RR, leading variance,
frozen-policy rate) now have direct rate, finite-alpha prediction, and paired
real-Q-learning simulation comparisons. The variance weight wins at all tested
alphas, including 0.05 (rate weight / variance weight = 1.0544, paired bootstrap
95% interval [1.0321, 1.0774]). This example does not support a practical benefit
of rate-based weight selection.

All three frozen-policy instantons cross an individual learner's action
boundary before the combined estimator makes its first error. In RR the fast
learner switches back before the endpoint, so an endpoint-only check misses it.
The next theory task is the coupled nonlinear, piecewise-smooth path problem.
The current frozen-policy rates must not be reported as exact nonlinear rates.

I update this file at each step, so that I can stop anytime and start again without losing the thread.

## Done (see README for the results)

- pilot, exact cumulants, exact rate (iid), one trajectory, bias, Richardson-Romberg: all on the student dilemma.
- `tabular.py`: the same tools for any tabular MDP (iid sampling). Checked on the student dilemma: it gives back I = 0.37628, Gaussian 0.48515, and the exact variance of pilot3.
- New check of the mechanism on the student dilemma: if I average out the randomness of the bootstrap term (the "additive-only" model), the rate becomes 0.4908, so even a bit *lighter* than the Gaussian (0.4851). The full model gives 0.3763. So all the heavy tail comes from the random bootstrap term.
- Leading third cumulant c3 for any MDP, split in two parts (skewness of the target noise / correlation between the noise and the bootstrap direction). Student dilemma: +0.96 and −104.74, total −103.78, same as the exact moments. First order formula: rate / Gaussian rate ≈ 1 + skew·z/3.

- Smallest model that shows the mechanism: one pair that loops on itself with probability q (target r1 + γQ) or exits (target r2). Then c2 = σ²/(2(1 − γq)) and the multiplicative part of the third cumulant is exactly γ q ρ_loop σ² / (1 − γq)², checked against the code. So the sign is the sign of ρ_loop: if staying is the bad outcome, the lower tail is heavy (rate 0.349 instead of 0.5 at z = 1 for q = 0.5, γ = 0.8) and the upper tail is light (1.36). If staying is the good outcome it is the opposite.

- Garnet ensemble done (200 random MDPs, 196 solved, `results/generality_ensemble.jsonl`). At the standard depth z = 1 the ratio true rate / Gaussian rate has mean 1.03 and sd 0.30: 37% of the MDPs are below 0.9 and 30% above 1.1 (range 0.62 to 2.75). So the Gaussian is wrong in both directions. The self-loop prediction works: greedy action with a self-loop where staying is bad, median 0.81 (84% below 1); staying is good, median 1.12 (14% below 1); no self-loop, median 1.00. The first order formula 1 + skew/3 has correlation 0.87 with the exact ratio. In Garnets the additive part of the skewness is as big as the multiplicative one (the 3-point noise is skewed), "everything comes from the bootstrap term" is only true for the student dilemma.

- Self-loop experiment done (30 Garnets, key `loop` in `results/generality_results.json`, everything at z = 1). Loop of probability q on the greedy action of the critical state: when staying is bad the multiplicative skewness goes from −0.03 (q = 0) to −0.78 (q = 0.6) and the ratio from 0.94 to 0.76; when staying is good, +0.82 and 1.21. Loop on the wrong action: nothing changes with q (its loop bootstraps on the value of the greedy action, not on itself). As predicted by the toy model.

## Literature I missed in the proposal (to add to the write-up)

- Glynn & Juneja 2004, "A large deviations perspective on ordinal optimization": probability of false selection with iid sample means decays with a large deviation rate. Same spirit, but no bootstrapping, no constant step.
- Hodgkinson & Mahoney 2021 (ICML), "Multiplicative noise and heavy tails in stochastic optimization"; Gürbüzbalaban, Şimşekli, Zhu 2021 (ICML), "The heavy-tail phenomenon in SGD": multiplicative noise gives power-law tails in SGD.
- Durmus, Moulines, Naumov, Samsonov 2021 (NeurIPS), "Tight high probability bounds for linear stochastic approximation with fixed stepsize": the tails of fixed-step linear SA are not sub-Gaussian in general.
- So "multiplicative noise makes tails heavy" is known. What I did not find anywhere: the decision error of Q-learning, its exact rate, and the bootstrap/self-loop reading of it. Searched again on 11 Nov 2026, nothing.

## Running / next

Nothing is running. Part 3 is finished and in the README (ensemble, loop, 4 validation simulations, FrozenLake).
Simulations: Garnets 39, 72, 58, 85 of S6_A2_b3_g0.9, results under `sim_garnetXX` in `results/generality_results.json`.

### 12 Nov: proof and replay follow-up

Current main line: **the real and frozen pairs can agree in every fixed polynomial moment beyond every power of alpha, while their signed decision readout has exponentially different error probabilities**. Weight selection remains an application. The concrete bounded-reward proof no longer waits for a full stationary LDP.

- Added `SEPARATION.md`: full model/update algebra, contraction and second-moment bound, common-past moment coupling, frozen Chernoff bound, finite-time tracking and likelihood concentration, stationary initialization, and variance-matched real single-learner comparison. It distinguishes written probability proofs from machine-checked endpoint/cost algebra.
- The 65-atom construction retains terminal upper bound -.006519051265959537, real cost upper .27075, frozen exponent lower .3, and ratio liminf lower .02925.
- Added a two-reward version (.092/.112), using an exactly prescribed Bernoulli mean rather than confusing it with a natural tilt. Its terminal upper bound is -.008327576656584536, entropy-cost upper .2747393098146989, and ratio liminf lower .02526069018530108 > .025. See `results/separation_certificate_binary.json` and `results/separation_ode_binary.json`.
- Closed the written proof of the explicit sufficient region: binary noise, c=2, w=1, 0<gamma<=1/50 and 0<r^2<=gamma/16 (r=gap/noise scale) imply ratio liminf >= gamma*r^2/20. The proof bounds the nonlinear remainder, truncates the infinite-past path at a finite parameter-dependent T, and invokes the same probability lemma. `family` checks the constants with fractions. This is a fixed-parameter theorem draft, not a joint gamma/alpha limit or an exact phase boundary.
- Paired simulation is saved for both noises: 256 runs x 600000 updates, burn 10000, thin 5, seed 20261112; per-run counts and approximate paired bootstrap intervals are retained. At alpha=.05, binary RR real/frozen = 5.524 [5.152,5.923], real RR/matched real plain = 6.766 [6.476,7.094]. The 65-atom ratios are 5.341 [4.962,5.762] and 6.680 [6.361,7.005]. These support the finite-alpha phenomenon; .025/.02925 are liminf bounds for alpha*log(ratio), not bounds on adjacent finite-alpha slopes.
- Repaired the original random-transition toy's exact-q* replay: it grazed the boundary while still positive by about .00071. The old continuation eventually reached extreme controls without fixing that. The new extraction stops at crossing/grazing, log-tilt strengthening is charged at its actual KL, and the finite control is followed by baseline probabilities. Strength 1.005 reaches gap -.005 at cost .4401724. Independent RK4 steps .004/.002/.001 confirm the endpoint. The frozen subsolution is still only grid-checked; no strict certificate is claimed for this toy.
- `separation_check.py` saves JSON atomically before stdout and handles a closed pipe without masking numerical failures. The earlier `print(json.dumps(certify()))` evaluates the certificate before writing; a BrokenPipeError from `head` truncates display, not that completed arithmetic. New commands and results avoid the pipeline.
- Focused tests pass for fraction/entropy checks, leading-variance matching, weak-feedback ODE bounds, native replay in original Q units (including negative gaps), thread reproducibility, paired bootstrap, repaired control, and closed-stdout saving. Run `OPENBLAS_NUM_THREADS=1 python -m unittest -v test_separation`.

### 12 Nov: general step ratios and two-state transfer

- Added GENERAL_C.md. For every fixed real c>1, the explicit reference paths obey P1-z^(c-1)*Pc=(1-z^(c-1))*(1-(c+1)*(z-z^c)/(c-1))>0. This proves J(c)=(D_fast-c*D_slow)/(c-1)>0 analytically. The signed memory correction yields a strict probability-ratio exponent on an explicit c-dependent weak-feedback region. A real plain learner at step c*alpha/(c+1) matches leading variance and integrated response lag. The leading-variance-minimizing extrapolation weight is 1/(c-1), so the result applies to the Gaussian criterion's own leading choice.
- `switching_theory.py` certifies J and parameter constants for rational c via polynomial root isolation. The saved c values 6/5,3/2,2,3,5 all pass exact arithmetic and independent ODE checks. The analytic theorem covers irrational c too; the certificate implementation limits polynomial sizes.
- Added TWO_STATE.md: two states with A switching between them, independent binary reward streams, gamma=7/8, A rewards .05375/.07375, B=.5. Synchronous updates give a four-dimensional paired process. Both streams are tilted and BOTH entropy costs are charged. Certified terminal RR upper=-.001154083..., cost upper .347528730880529..., frozen full-policy exponent lower .3515625, hence ratio liminf >=.0040337691194708.... It also holds against the real single learner with the same leading state-gap covariance.
- Four-dimensional ODE checks include asymmetric initial points. Full-policy paired simulation is saved in `results/paired_two_state.json`: 256 runs x 600000 rounds, independent state innovations, seed 20261113. At alpha=.05, real RR/frozen RR policy ratio=8.304 [7.388,9.363], real RR/matched plain policy=10.046 [9.235,10.948]. The intervals resample independent runs. Synchronous sampling and the union over both state errors are explicit; this does not certify IID single-pair asynchronous sampling.
- Audited the finite-control probability lemma: stated a finite baseline alphabet, uniformly positive time-Lipschitz control laws, fixed T before alpha->0, a uniform martingale/Gronwall tracking estimate, a likelihood concentration estimate, and the stationary-initialization factor. These give an explicit eventual lower-bound form before taking liminf. Fraction algebra still does not machine-prove this probability argument.
- The new theoretical and numerical checks cover the all-c memory coefficient with independent quadrature, the two-state covariance with a full matrix discrete Lyapunov solve, native updates in original Q units, gamma=0 equality and thread reproducibility. Historical one-state result files retain the source hashes from their generating version.

### 12 Nov: IID asynchronous proof and a stronger plain reference

- Closed the IID single-pair two-state case in ASYNCHRONOUS.md. The frozen paired covariance Sigma=K tensor A^-1, K_lm=s_l*s_m/(s_l+s_m-s_l*s_m), is preserved by EACH selected-coordinate kernel. It supplies an exact covariance and sub-Gaussian bound despite random update matrices. The algebra applies to symmetric positive-definite A with unit diagonal; the Q-learning application here uses deterministic A transitions between two states.
- The asynchronous mean control runs for 192 A updates in scaled time, twice the synchronous horizon. Only the selected reward is tilted, so its per-update entropy is D rather than 2D; the integrated cost is exactly the same two-stream cost. The stationary full-policy ratio liminf lower bound .0040337691194708... is retained under standard IID state-action sampling.
- The plain learner step beta(alpha)=2alpha*(2-3alpha+2alpha^2)/(6-11alpha+6alpha^2) matches the entire frozen RR state-gap covariance at finite alpha. Common-past coupling bounds real/frozen corrections exponentially, so the two REAL algorithms' means and covariance matrices agree beyond every alpha power. Their higher polynomial moments are not all claimed equal. Beta is constant within each run and beta/alpha tends to 2/3.
- The asynchronous all-orders real/frozen argument handles random filter weights explicitly: each weight depends on the current/future IID selectors, independent of the negative part before that update. Nonnegative row sums telescope to one; Jensen then retains the exponential moment bound. This is not an argument for Q-dependent behaviour.
- Saved `results/asynchronous_certificate.json` and `results/paired_asynchronous.json`: 256 runs x 1200000 A updates, burn 20000, thin 10, seed 20261114. At alpha=.05, real RR/frozen RR policy ratio=7.008 [6.456,7.629], real RR/covariance-matched REAL plain=8.659 [8.138,9.218]. The frozen/frozen comparison at exactly matched covariance is only 1.068 [1.022,1.117] at this alpha; covariance equality alone does not imply equal bounded-noise laws.
- The finite-alpha frozen variance-optimal weight is explicit: w_var=(2-c*alpha)/(2(c-1)), with k_min=c*alpha/[2(1+c-c*alpha)] and a matching plain step beta_var=2c*alpha/[2(c+1)-c*alpha]. At c=2 this weight tends to RR; the same fixed-margin control therefore proves the same asymptotic separation for it. The real population variance optimum differs from this weight beyond every alpha power. This is an analytic corollary; the saved asynchronous simulation uses RR weights.
- 24 checks pass across the three test modules. New checks use exact fractions, a full random-scan covariance equation with unequal selection probabilities, conditional covariance telescoping, the finite-alpha variance optimum, original-Q native replay with unselected coordinates unchanged, gamma=0 equality and thread reproducibility. Simulation source hashes were verified.

### 12 Nov: independent checks and completion of the finite-product probability proof

- Independent algebra/ODE/simulation checks are on [review/independent-checks-20261112](https://github.com/Yaaaxin/Constant-Step-Q-Learning/tree/review/independent-checks-20261112), commit `5f2e218`. That branch is separate from the research PR and main. Its mathematical/numerical review does not claim specialist or machine-formal verification of the probability lemma.
- Expanded SEPARATION.md Section 4 into a self-contained proof with quantified constants: the controlled path stays in a deterministic compact ball; centered increments are martingale differences; a first-crossing argument bounds their maximum; discrete Gronwall gives tracking uniformly over K; the finite innovation-product likelihood has a Riemann-sum mean and O(alpha) scaled variance. Starting with the baseline invariant distribution gives exactly p_R=P_pi(X_N in E), and integration over K yields the explicit eventual lower bound before taking liminf. One common margin m>0 and one fixed T/control are chosen before alpha tends to zero. No density or stationary LDP is assumed.
- Added a model-by-model checklist of alphabets, positive control probabilities, stationary unit-box masses, horizons, margins and entropy multiplicities. In particular, asynchronous sampling uses joint (I,Z) innovations and charges only the selected reward, over the doubled horizon.
- Fixed the asynchronous Jensen explanation by expanding weights over fixed state coordinates and conditioning on current/future selectors. The selected negative part itself was not independent of its selector. Added the compact-set inclusion for the alpha-dependent variance-optimal readout. Expanded both local-CLT arguments instead of leaving a CLT outline.
- Standard probability reference checked against the author's text: Durrett, Probability: Theory and Examples, 5th ed., Theorems 3.4.10, 4.4.2 and 4.4.7. The likelihood and uniform-initialization steps are proved in the repository, not inferred from a citation.
- The review's suggested exact binary log-MGF improvements still need reproducible computation and a scope check. A deterministic synchronous filter formula must not be transferred to the random-scan law merely because their covariances agree. Existing certified constants remain unchanged.

Current research order after the phase work below: keep the same models; the numerical single-state diagram and improved control certificate are complete. The all-positive-weight conjecture fails numerically above a finite transition. Source-level comparisons below narrow the novelty claim. Next prove a predictive switching result, through the first-order expansion/sign criterion or a global lower bound; distinguish it from numerical action estimates. IID asynchronous two-state sampling is already covered. Existing sufficient regions are not full phase boundaries.

### 12 Nov: numerical rates of the one-state model (branch research/one-state-phase-diagram-20261112)

No new model. `phase.py` searches a one-parameter family of normal Hamiltonian paths for the one-state model of SEPARATION.md (2 learners = 2 dimensions). Each candidate is integrated until its first wrong read-out and the lowest found cost is kept. These are numerical rate candidates, not globally certified exact rates. Results in `results/phase_results.json`.

Done:
- `check`: frozen model, 6 cases, the search gives the formula a r^2 / (2 V) to 8 digits.
- `example`: bounded example of Theorem 2 (gamma = 0.8, rewards 0.092/0.112): **frozen 0.30316, real 0.22998, difference 0.0732**. Proved: 0.0253. Slopes of the paired simulation: 0.078 to 0.081 (finite alpha). The frozen value is the same as the exact Chernoff exponent that I computed in another way (0.30315).
- `first`: K_real = K_frozen (1 - 2 eps J(c, w)) + o(eps), eps = gamma / (1 - gamma), J(c, w) = w D_c - (1 + w) D_1 on the frozen optimal path of the weight w. 24 points (c = 1.5, 2, 3) at eps = 0.01: agreement better than 1%. J > 0 for 0 < u < u_c(c) (u = w (c - 1)), J = 0 above. u_c(2) = 2 exactly, u_c(1.5) = 1.797, u_c(3) = 2.355.
- Exact fact, any alpha <= 1/c, any noise: at the RR weight the common sample cancels in the read-out, c g_1 - g_c moves by c alpha [psi(g_c) - psi(g_1)] with psi(x) = x - gamma x_+. So the RR decision can become wrong only from a state where both learners are already wrong (g_c < g_1 < 0). Checked on 3.4 million entries in simulation, 0 exception.
- With the real max the best path for RR ends exactly at the corner (both gaps 0), like the frozen one. With Prop. 4 (a) of THEORY.md this means RR is the best weight for the real exponent too in this model; what changes is the value.

Careful:
- above u_c the first-order term is 0 but the exponents can still differ when gamma is big (c = 1.5, gamma = 0.8, u = 2: 0.968 against 1.000): another path that leaves the region is cheaper. So u_c is the threshold for small gamma only.
- the search is not a certificate. First version missed the best path at 2 points (cost not continuous in kappa); fixed with zoom grids and the frozen kappa as a start. `phase_direct.py` is a second method (direct minimisation over the control) to compare on some points.

All of this is finished and written in PHASE.md (README Part 6), nothing is running:
- `diagram`: c = 1.5, 2, 3; gamma = 0.2, 0.5, 0.8, 0.9, 0.95; 13 weights (195 points). Real exponent largest at u = 1 on the whole grid. RR against the slow learner alone, c = 2: 1.427, 1.299, 1.136, 1.071, 1.036 (frozen: 1.5 for every gamma).
- `threshold 2.0`: the difference stops at u* = 2.030, 2.117, 2.243, 2.335 (gamma = 0.2, 0.5, 0.8, 0.95).
- `binary_rates` + `sim`: six weights, slopes of the paired simulation go to the rate differences (0.026/0.022, 0.048/0.046, 0.077/0.073, 0.068/0.058, 0.005/0, -0.006/0 at the smallest alphas).
- `phase_direct.py`: same values on 8 cases; first version of this check (multiplier found by a root search) was wrong for u > 1, it stopped at controls that do not reach the error set; replaced by a penalty.

Not proved: sign of J(c, w) for u != 1, the first-order formula (lower bound side), that the cheapest RR entry is the corner. The path-guided improved control is now certified below. A closed form or bounds for the real corner cost when gamma -> 1 remain open (numbers look like 1 + 0.7 (1 - gamma) for c = 2).

### 12 Nov: path-guided binary RR certificate and source-level review

- `certify_phase.py cert` validates the saved finite rational control independently of `phase.py`: 4000 mean values on cells of length 1/50, physical horizon 80, gamma=4/5, c=2, r=1, exactly the existing bounded binary model. It propagates both endpoints 0 and 2 for each scalar learner, with rational exponential and fifth-root enclosures across max switches. A 10^-24 grid rounds each enclosure outwards. The initial state is neither taken from the numerical unstable manifold nor given a free displacement.
- Uniform terminal RR upper bound is -0.000032741823590847245, actual entropy upper is 0.22999785855319477. The entropy bound uses the positive even Bernoulli series with an explicit remainder. All control probabilities stay strictly positive.
- Sharper, rigorously justified frozen Chernoff bounds: RR at least 0.30315311760600916 and plain at step 2alpha/3 at least 0.30409772473177793 (decimal displays). These follow from the global sixth-degree upper polynomial for log cosh and exact impulse moments, not a numerical maximization. The certified common ratio liminf bound is the fraction 2073951594147288206127542209/28350000000000000000000000000, approximately 0.07315525905 > 0.07315. Monotone coupling covers the real plain reference.
- Extended the written probability lemma to controls with a fixed finite number of jumps. With total variation V_q, summed ODE quadrature error is at most alpha*(TLB/2+B*V_q); entropy Riemann error is at most alpha*((G+1)*V_q+G). Tracking, likelihood variance and stationary integration remain as proved. The control grid is fixed before alpha tends to zero.
- Five new checks use independent high-precision logarithmic crossing times (rather than the certifier's algebraic crossing formulas), full-control replay over the initial-box corners, direct entropy logs, independent impulse quadrature and exact result/provenance comparison. The certificate does not prove the global real minimum, the corner optimizer, or a phase boundary.
- Corrected method descriptions: the `phase_direct.py` penalty can leave positive terminal h, its cost rescaling is only heuristic for nonlinear dynamics, and within-cell sign changes are approximated. Its agreement is useful numerical evidence, not a validated upper bound. Also corrected the simulator docstring: u* around 2.24 at gamma=.8 differs from the frozen-path geometry threshold u_c=2.
- Source-level related-work comparison is now in RELATED_WORK.md. Zhang--Xie 2024 explicitly uses same-stream RR and its CLT is for temporal averages. Prelimit coupling v3, Theorem 5(3), already proves all-orders small bias under its Type-B/moment assumptions; small bias by itself is not our novelty. Chen--Maguluri--Zubeldia's concentration results do not give the pair's stationary decision exponent, and our bounded additive-noise example is not their heavy-tail impossibility construction. Main contribution remains the constructive local-moment / exponential-decision mismatch and internal-switching mechanism. Exact global rates and a general predictive switching law remain open; the latest Markovian SSC paper still needs a full-text comparison.
- All 29 focused checks pass: the previous 24 plus the five certificate checks. No long Monte Carlo rerun was used to support the new theorem; its constants come from the rational certificate and written probability argument.

### 12 Nov, night: stationary LDP and first order (branch research/stationary-ldp-20261112)

- Second check of the certificate of 879147c: `independent_checks/certificate_879147c.py`, all agrees (details in `independent_checks/README.md`).
- STATIONARY.md: Theorem A (lim α log p = −V for real and frozen, any weight, IID additive noise with Λ finite everywhere) and Theorem B (K_R = K_F(1 − 2εJ) + O(ε²), Gaussian; Remark B.2 for binary with the two conditions and the scaling ρ = ar). Plan agreed in the discussion of 12 Nov evening: integral equation + Mogulskii + contraction + exponential equivalence; exact sandwich by coupling (for every α); last-exit cut + local controllability (c ≠ 1) for the window limit; boundary by moving the start point; Theorem B by completing the square (the frozen constraint is affine in the control).
- Checks: `stationary_checks.py` (results/stationary_checks.json), `test_stationary.py` (4 fast tests, 33 tests in total pass). Remainder/ε² converges: 0.248 (c=2, RR), 0.0845 (c=2, u=0.5), 0.184 (c=3, u=1.5); exactly 0 at c=1.5, u=1.9 for ε ≤ 0.04.
- Independent review done (independent_checks/README.md): one error (uniformity in a of Remark B.2, the r = 1 binary example is not covered when γ → 0) and three gaps, all corrected. Not done: Lemma 5.1.4 of Dembo–Zeitouni to check in the book; a probabilist for sections 2–3; sign of J for u ≠ 1 (will stay a conjecture with numerical evidence). Dropped on purpose (not needed for the paper): certified example between u_c and u*, small-ε comparison of the two branches, more constant improvements, stationary LDP for the other models.

### 12 Nov, 21:40: manuscript pushed towards a main-conference version (branch paper/humanized-20261112)

- New result, not in the frozen list, to confirm: **Theorem 4** (RR weight, gamma -> 1). Lower bound V_R(RR) >= V_R(0) from the continuous version of the entry property (the driver cancels in c phi_1 - phi_c). Upper bound for Gaussian noise with the explicit control v = -m e^tau, m = 2 exp(kappa_c (1 - gamma)): K_R <= exp(2 kappa_c (1 - gamma)). So K_R -> 1 = slow learner alone, frozen value (c+1)/c. `gamma_one_check.py` replays the control (23 cases, all in the error set) and compares with the path search: (K_R - 1)/(1 - gamma) is 0.72 at gamma = 0.95, c = 2, the constant of the bound is 2.77. Also **Corollary 1**: frozen is exact for one learner alone.
- Manuscript: abstract and introduction rewritten (motivation by the decision exponent, "what is expected and what is not", list of contributions), related work with 41 references (was 5), limitations paragraph, the two sentences about reviews removed.
- The 36 new bibliography entries are written from memory, with 4 of them checked on the web (Li et al. 2024, Allmeier-Gast 2024, Fort-Pages 1999, and the ICML dates). Volumes and pages have to be checked one by one before a submission.
- Not done: full proofs in the appendix for Theorems 1 to 3 (still the compressed version), venue template.

### 12 Nov, 22:00: full proofs in the appendix, and Theorem 2 for a class of MDPs

- Appendix A, B, C of the manuscript are now complete proofs (Theorem 1 with the finite-control lemma and its constants, Theorem 2, Theorems 3 and 4).
- **Theorem 2 and Corollary 1 are now for every finite MDP with deterministic transitions, noisy rewards and synchronous sampling** (section 2.1). The proof is the same as STATIONARY.md with the sup norm: the Bellman operator is a gamma-contraction, so the coupling sandwich and the a priori bounds are unchanged; Mogulskii in R^d; near Q* both models are z' = -M z + v, M = I - gamma P_pi*, and the pair of learners is controllable iff c != 1 (Hautus test, uses only that M is invertible). Test added (random deterministic MDPs, d up to 9).
- Still for the one-state example only: Theorem 1 (certificate), the sign part of Proposition 1, Theorems 3 and 4. The cancellation identity itself is general.
- Not reviewed by anybody: the generalisation of Theorem 2 and Theorem 4. STATIONARY.md was not changed (it is still the one-state version).
- Open for "not a toy": a certified or at least numerical separation in a multi-state member of the class (tabular.py can compute frozen rates; the real ones need the path solver in dimension 2d), and sampled transitions.

Novelty check done on 12 Nov, see RELATED_WORK.md. arXiv:2610.27179 is a tutorial (lecture notes), no overlap. Still to read in full: Farahmand 2011 and Chen-Maguluri-Zubeldia 2023 in full.

Main line since 12 Nov (morning): **freezing the policy is exact for the rate of one learner and wrong in the exponent for a combination of learners**, because an internal learner crosses its own policy boundary before the combined estimate fails. The weight design is the application. README Part 4 is rewritten like this (items 14 to 21).

What is done for it (all in `results/extrapolate_results.json` unless said):
- `corner`: cost J(0,0) of the two gaps at zero together + weight from the multipliers. Frozen: 0.53829, u = 0.7235. Real max: 0.50574, u = 0.796 (tau = 0.01).
- `tau_check`: the same target temperatures (0.3, 0.1, 0.03, 0.01) for every weight, c = 2. Low-temperature results are saved for u = 0.8, 0.725, 0.638 and RR (u = 1). **RR at tau = 0.01 is done: I = 0.4858736105657127**, a numerical estimate with the real max smoothed at this temperature; source: `tau_check["2.0"]["1.0"]["tau0.01"]` in `results/extrapolate_results.json`. This does not mean that every intermediate temperature is solved: the RR entries at tau = 0.3, 0.1 and 0.03 in `tau_check` are null. u = 0.9 and 0.5 failed with the mesh limit of 15000 nodes; I only have them at tau = 0.1 (key `maxpath_scan`: 0.5013 and 0.4819).
- `sim2_frozen`: frozen algorithm on the same trajectories as `sim2`. P(real)/P(frozen) = 1.00 for u = 0 and grows with 1/alpha for 0 < u <= 1, slopes equal to the rate differences.
- `results/maxpath_tabular_results.json`: Garnet 72, iid. Rates done (plain unchanged, RR 0.4051 -> 0.3726, corner 0.4076 -> 0.3735). Paired simulation done and in the README (ratio 0.97 for plain, slopes 0.033-0.035 for u in 0.8-1, like the rate differences).

Corrections asked by the review of 12 Nov, done in the README:
1. exponential factor and measured improvement are reported separately (item 19); no more "any extrapolation".
2. the real-max rates are called numerical estimates, with one temperature for all the weights.
3. the "both at zero" statement is now the bound I(w) <= J(0,0) + envelope formula, not limited to the linear model, and "two gaps at zero" is not "both wrong".

THEORY.md (12 Nov): first exit (Prop. 1), decomposition (Prop. 2), quasi-concavity (Prop. 3), corner bound + sufficient condition + counter-example (Prop. 4). Checks in `theory_checks.py`. `toy2d.py` is the 2-D model of THEORY section 5 (global computation with the fan of optimal paths + paired simulation): see the json `results/toy2d_results.json` if it exists, otherwise it was not run yet.

Other numerical follow-ups:
- complete the missing `tau_check` entries (RR intermediate temperatures, and the low-temperature u = 0.9 and 0.5 points), if needed, using a geometric mesh or a homotopy in u. The RR endpoint at tau = 0.01 is already saved; it is not an unfinished run.
- a second MDP with a simulation that is clean enough to read the slope; then c = 1.2 with the real max.
- check the conditions of item 18 on actual Q-learning models; the conditional proposition and an abstract counterexample are already in THEORY.md.
- prediction at finite alpha with the real-max rate curve (the `pred` key uses the frozen rate and is too low).

Longer-term objectives (separate from the bounded-reward proof):
1. Try to prove the large deviation principle for iid sampling, tabular case (write the statement first, see what is missing).
2. One trajectory on the Garnets (rate_markov.py is still written only for the student dilemma, it has to be moved into tabular.py).
3. A better solver for the optimal paths (FrozenLake: half of the solves ran out of memory; deep events fail).
4. Write-up.

## Things that did not work

- Deep events (Gaussian rate above ~1.4) on Garnets: solve_bvp runs out of mesh nodes. Not important in practice (probability below e^{-14} at α = 0.1) but it would be nicer to have a robust solver.
- eps-greedy prediction curve: too slow (see README).
- FrozenLake: state 6 has two optimal actions (symmetry) so the theory does not apply there, and the gaps are tiny. Only 2 of 4 events solved at gamma = 0.9, none for the full model at gamma = 0.95 (memory).
- First version of the loop experiment used the actual gap, which changes with q. Not comparable, redone at the standard depth.
