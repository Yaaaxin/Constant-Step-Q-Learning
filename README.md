# Constant-Step-Q-Learning
Distribution à l'état stationnaire de l'apprentissage Q à pas constant

**Certified three-state extension, 12 Nov 2026.** [THREE_STATE.md](THREE_STATE.md)
proves real/frozen RR full-policy exponent separation greater than **0.0538** in
a four-state bounded-reward MDP: three active states on a directed cycle plus termination,
with three independent reward streams. The path search has six state coordinates and
three distinct control channels. An integer ODE enclosure, rational entropy bound and
exact frozen covariance calculation certify the same saved control. Five focused checks
pass, including arbitrary-precision arithmetic and original-Q ODE replays. This new
result belongs to the deterministic-transition synchronous class of manuscript Theorem 2.

**Manuscript draft, 12 Nov 2026.** The [full first draft](paper/MANUSCRIPT.md)
and [PDF](output/pdf/coupled_q_learning_draft.pdf) collect the existing separation
theorem, RR entry mechanism, stationary exponent, first-order correction and numerical
illustrations. The [theorem list is frozen](paper/THEOREMS.md); the
[review record](paper/REVIEW.md) documents minimal repairs, including the latest
stationary-proof revision at 2609fe18. The following dated sections retain the research
history; the manuscript claim list takes priority over their earlier open tasks.

**Update, 12 Nov 2026 — direct weight comparison and path audit.**
The [new comparison](WEIGHT_COMPARISON.md) fixes three weights before simulation:
RR (`w = 1`), leading-variance optimal (`w = 0.637739`), and frozen-policy-rate
optimal (`w = 0.723472`). The variance weight has a lower measured decision error
at all four tested steps (0.2, 0.1, 0.07, 0.05); at 0.05 the rate weight is about
5.4% worse, with a paired 95% bootstrap interval of 3.2%–7.7% worse.
The continuous-path audit also finds early `max` switching in one or both
learners for all three weights, including RR, whose fast learner later switches
back. The three-weight table in the linked note therefore contains **frozen-policy
numerical rates, not established exact rates for nonlinear Q-learning**. The note contains
the direct rates, finite-step predictions, real and frozen simulations, path
plots, independent-run uncertainty, and reproducible commands.

This historical comparison fixes the frozen-rate weight w=0.723472. It does not test the later real-max candidate near w=0.8 reported on main. Finite-alpha rankings also depend on subleading terms, so the variance weight winning these four tested steps is compatible with a larger limiting real-max rate at another weight. These data alone do not establish an eventual crossover or identify prefactors as the sole cause.

**How often is the greedy policy of constant-step Q-learning wrong, once it has "converged"? And can we predict it without running it?**

This is a small research project I do on the side of my M2 (Mathematics & Statistical Learning, UVSQ / Paris-Saclay). It's a work in progress, so the numbers and the text can still change.

**Short version of what I have now:** the Gaussian approximation gets the variance of Q-learning exactly right and can still be wrong on the probability of a wrong decision by a factor 17 (student dilemma) or more. The reason is that this probability is a large deviation, and its exponential rate is not the Gaussian one. On 200 random MDPs the true rate is more than 10% away from the Gaussian rate in two thirds of the cases, sometimes below (errors much more frequent than predicted), sometimes above. What decides is mostly the correlation between the noise of the target and the random bootstrap term: a greedy action that can come back to its own state has a heavy tail on the side of "staying". With the exact rate (optimal paths of a Hamiltonian system) plus a few exact moments, I predict the decision error of real Q-learning within a few % with iid sampling, on the student dilemma and on 4 random MDPs, and within ~20% with one trajectory (40% at the smallest α), without simulating anything. The same tools explain why Richardson-Romberg extrapolation makes decisions worse for big α and much better for small α.

**What I think is the main result (Part 4):** when two learners with different steps are combined, one of them crosses its own policy boundary before the combined estimate makes a wrong decision. The usual linearisation with a frozen policy is exact for the rate of one learner, but for the combination it gets the exponent itself wrong (0.534 instead of 0.498 for the smallest-variance weight, 0.497 instead of 0.486 for Richardson-Romberg). Simulations of the real and of the frozen algorithm on the same trajectories show the same differences, and so does a second MDP. As an application: the cost of bringing the two gaps to zero together is an upper bound for the rate of every weight, the path to this point gives a candidate weight, and in my example this candidate reaches the bound. It is neither the Richardson-Romberg weight nor the smallest-variance one. (Reaching the bound is not automatic, THEORY.md has a counter-example.)

## How it started

In my RL course project ([rl-projet-m2](https://github.com/Yaaaxin/rl-projet-m2)) we ran Q-learning on the "student dilemma", a tiny MDP with 4 states and 2 actions. With α = 0.5 the final greedy policy was the optimal one in only 88% of the seeds. First I thought it was a bug. It's not: with a constant step the Q-values never stop moving, they wander around q* forever, so the policy you read at the end is a random draw.

There is a lot of recent work on this stationary distribution (Zhang & Xie 2024, Wu et al. 2026 and others, the list is in [PROPOSAL.md](PROPOSAL.md)). But as far as I could see, they all look at the error on the Q-values: bias, covariance, distance to a Gaussian. What I care about is the decision, the probability that argmax Q is not the optimal action. And this one is a tail probability, which is a different story.

Everything below is on the student dilemma with γ = 0.8, where q* is known exactly. In state 1 the gap between the two actions is only 5.56, so state 1 is where the mistakes happen.

## Part 1: the pilot (simulations)

![summary](figures/pilot_summary.png)

**1. The Gaussian gets the variance right but not the decisions.** Near q*, Q-learning is basically a linear recursion, so its fluctuations should be roughly Gaussian with a covariance given by a Lyapunov equation. The variance is indeed exact (predicted sd 1.296, measured 1.295 at α = 0.05). But the probability of a wrong decision is several times bigger than the Gaussian one, and it gets worse when α goes down: ×2.2 at α = 0.1, ×6 to ×8 at α = 0.05.

**2. Markov sampling gives a bias, and here it helps.** With one trajectory instead of iid pairs, the mean gap becomes about 5.56 + 5.5 α. The optimal action looks better than it really is, so there are less mistakes.

**3. With ε-greedy it's messier.** The bias is bigger and not linear in α. By pure luck the naive Gaussian is the closest prediction in this case, because the bias and the heavy tail more or less cancel.

**4. Richardson-Romberg fixes the values, not always the decisions.** 2Q_α − Q_2α removes the bias of the gap, but the decision error is 2.5 times worse than plain Q_α at α = 0.2 and 3.2 times better at α = 0.05.

## Part 2: exact computations

### 5. The shape of the tail, with 4 exact cumulants

![saddlepoint](figures/pilot3_saddlepoint.png)

With iid sampling the linearised recursion has closed moment equations, so I solved them for the moments of order 3 and 4 of the 8-dim error (for order 4 I only need the projection on the gap, so it's one linear solve of size 4096 with the adjoint, a few seconds). It gives a skewness of −0.127 and an excess kurtosis of 0.106 at α = 0.05, and the simulation gives −0.127 and 0.114. With these cumulants in a saddlepoint approximation (Lugannani–Rice) the error is predicted within 5% from α = 0.5 down to 0.07. Below that it starts to underestimate, because 4 cumulants are not enough when you look far in the tail.

Also: if you replace the max by Q(s', π*(s')) (the linearised recursion, grey squares) you get the same error as real Q-learning within a few %. At α = 0.07 and 0.05 Q-learning was 13–15% higher, but with the longer runs at α = 0.04 and 0.035 they agree again (0.97 and 0.86, with ~5% and ~10% noise), so I think it was mostly noise. The max is not the problem.

### 6. The exact rate, and how a wrong decision actually happens

![rate](figures/rate.png)

For the linearised recursion the stationary law should satisfy a large deviation principle, P(wrong) ≈ exp(−I/α), and I is the cost of the cheapest path from q* to the wrong decision (Freidlin–Wentzell). The cost is given by the Hamiltonian H(φ, p) = log E[exp(p·update)] with the real distribution of the transitions, and the optimal path solves Hamilton's equations, leaving 0 along the unstable manifold and ending on the hyperplane "gap = 0". I solve it as a boundary value problem with scipy, it takes less than a second (first I tried the minimum action method with L-BFGS, it was very slow and not precise, so I dropped it).

**I = 0.376**, against 0.485 for the Gaussian and 0.390 with 4 cumulants. Since the probability is exp(−I/α), a difference of 0.11 in the rate is a factor e^{0.11/α}: ×9 at α = 0.05, ×230 at α = 0.02.

Two checks, because I didn't trust it at first: with the quadratic Hamiltonian the code gives back the Gaussian rate to 10 digits, and the Taylor coefficients of the rate function at 0, computed from the optimal paths, are the same as the exact cumulants of item 5 (c2 = 31.8202 vs 31.8202, c3 = −103.78 vs −103.78, c4 = 2225 vs 2215). These two methods have nothing in common, so I'm quite confident now.

To predict at finite α I put both together ("hybrid" in the code): exact cumulants up to order 4, and the exact rate for all the orders above. Compared with simulations of the linearised recursion it's within 1% for α between 0.1 and 0.3, 2.5% at α = 0.5, and 5–8% at 0.07 and 0.05. Then I ran longer simulations (1000 runs × 3·10⁶ steps) at α = 0.04 and 0.035, where the two predictions really separate: the hybrid gives 0.96 and 0.98 of the measured error, the 4-cumulant saddlepoint 0.77 and 0.75, and the Gaussian is off by ×12 and ×17.

Panel (c) is the part I like the most, because it says *how* a wrong decision happens. Along the optimal path, the only thing that changes is that (1,W) goes back to state 1 more and more often, from its normal 50% up to 90% over the last ~15/α steps, and (1,R) goes a bit more to state 2. All the rest of the chain is untouched. The target of (1,W) → 1 is 0 + γ Q(1,W): it contains Q(1,W) itself, so this update almost doesn't pull Q(1,W) back (the pull is only 1 − γ = 0.2 of the usual one). So a streak of self-loops lets Q(1,W) drift down cheaply. At the end of the path, Q(1,W) is 6.1 below q* and nothing else moved more than ~0.5, while the Gaussian picture spreads the deviation over the whole chain (Q(3,W) −3.4, Q(2,W) −1.5, ...).

In other words: the heavy tail comes from noise in the restoring force (multiplicative noise), not from extreme rewards. The −1000 of the student dilemma plays no role here. I checked this on other MDPs in Part 3: the mechanism is the right one, but it can also go in the other direction.

### 7. One trajectory (what people actually do)

![one trajectory](figures/one_trajectory.png)

With one trajectory the pairs (s, a) are not iid, they follow a Markov chain. The tools still work:

- The mean and the variance of the gap are exact with moment equations that keep track of where the chain is (64 and 512 unknowns). The exact bias is 5.43 α at small α and matches the simulated Q-learning within 1% for α ≤ 0.3 (3% at 0.5), so the "B ≈ 5.5" of the pilot is now explained. Side remark: in the pilot figure the variance for one trajectory ignored the correlations of the chain. The exact sd is 0.6 to 2.4% smaller, so nothing changes, but the label "exact variance" there was a bit too optimistic.
- The Hamiltonian becomes the log of the principal eigenvalue of the tilted transition matrix. The rate is **I = 0.382** against 0.509 for the Gaussian, so the tail is even a bit heavier than with iid sampling.
- Prediction with exact mean and variance + exact rate for the orders above 2: the Gaussian with exact mean and variance is off by ×1.2 at α = 0.5 up to **×17** at α = 0.05, this one by ×1.12 to ×1.40 (it is always a bit low, ~6% of that is because I only use 2 exact cumulants here, I don't know yet for the rest).

**ε-greedy.** Here the actions depend on Q, so nothing is closed anymore. But near q* the greedy action is π* almost all the time, so I did the same computations with the behaviour fixed to ε-greedy around π*. For the bias this gives about 8 α, and the difference with the measured bias follows very closely the probability of a wrong decision in state 1 (the extra bias is 20 to 50 times P(wrong)):

![bias](figures/bias.png)

So the "selection effect" I guessed in the proposal is real, but it only lives in the moments where the greedy action is wrong: an underestimated non-greedy action is rarely tried and stays underestimated, an overestimated one becomes greedy, gets tried and is corrected. It disappears exponentially when α → 0.

For the decision error with ε-greedy I only have the rate for now (behaviour fixed around π*): I = 0.224 against 0.258 for the Gaussian, so the tail is heavier there too, but less than with uniform actions. The full prediction curve is too slow with my code (some pairs are visited only 5% of the time, so the optimal paths become very long and solve_bvp struggles), I need a better way.

**Richardson-Romberg.** Same thing for the pair (Q_α, Q_2α) driven by the same trajectory (14 dimensions, panel (b) above). It reproduces the crossover of the pilot, and now I understand it. Two things compete:

- RR removes the bias of the gap, and this bias was *helping* (+5.5 α). At α = 0.2 the RR gap also has a bigger sd (3.08 vs 2.76). So for big α, RR is worse.
- But at small α the RR gap has a *smaller* variance (26.7 α vs 30.3 α) and above all a much better rate: **I = 0.497 against 0.382**. The cheapest way to make Q_α wrong pushes the gap of Q_2α down even more (−7.9 when Q_α is at −5.6), so 2Q_α − Q_2α is only at −3.2 and still right. To make RR wrong you need a less natural combination, which costs more. Its tail is also less heavy (rate/Gaussian rate = 0.86, against 0.75 for plain Q_α).

The bias is a shift of order α, the rate is in the exponent, so the rate wins when α is small. Without simulation, the ratio "RR error / plain error" is predicted 2.9, 1.3 and 0.35 at α = 0.2, 0.1 and 0.05, and the pilot measured 2.5, 1.3 and 0.31. At α = 0.03 it predicts RR 14 times better.

## Part 3: is it only the student dilemma?

One MDP is not enough, so I rewrote the tools for any tabular MDP (`tabular.py`, iid sampling) and tried to break my own explanation. The honest answer: the mechanism is right, but "the tail is always heavier than Gaussian" is wrong.

![generality](figures/generality.png)

**8. Switching the mechanism off.** In the linearised recursion I can replace the random bootstrap term γ Q(s', π*(s')) by its mean and keep exactly the same noise on the target (the "additive-only" model, same covariance). On the student dilemma the rate goes from 0.376 to 0.491, a bit *above* the Gaussian (0.485). So there, all the heavy tail comes from the randomness of the bootstrap. The leading third cumulant says the same thing: it splits exactly in two parts, the skewness of the target noise (+0.96) and the correlation between the noise and the bootstrap direction (−104.7). The total, −103.78, is the value I had from the exact moments.

**9. The smallest model.** One pair that comes back to itself with probability q (target r₁ + γQ) or leaves (target r₂). Then the second part of the third cumulant is exactly

    γ q ρ_loop σ² / (1 − γq)²        (ρ_loop = noise of the target when you stay, σ² = variance of the noise)

So the sign is the sign of ρ_loop. If staying is the bad outcome, the lower tail is heavy and the upper one is light (rates 0.35 and 1.36 instead of 0.5, for q = 0.5 and γ = 0.8), and if staying is the good outcome it's the opposite. In the student dilemma, staying in state 1 is the bad outcome for (1,W), and a wrong decision needs Q(1,W) to go down: the worst case.

**10. 200 random MDPs** (Garnets, two families: 6 states × 2 actions with γ = 0.9, and 8 × 3 with γ = 0.8). For each one I take the most likely wrong decision and compute the exact rate at a standard depth (the level where the Gaussian rate is 0.5; the student dilemma is at 0.485). The solver worked for 196 of them. Panel (a):

- the ratio exact rate / Gaussian rate has mean 1.03 and standard deviation 0.30. It is below 0.9 for 37% of the MDPs and above 1.1 for 30%, from 0.62 to 2.75. A ratio of 0.7 at α = 0.05 means errors 20 times more frequent than what the Gaussian says, 1.3 means 20 times less;
- when the greedy action has a self-loop and staying is the bad outcome (43 MDPs) the median is 0.81 and 84% are below 1. When staying is the good outcome (22 MDPs), median 1.12 and only 14% below 1. Without self-loop (131 MDPs), median 1.00;
- the first order formula 1 + skewness/3, which costs almost nothing, has a correlation of 0.87 with the exact ratio. It's a cheap warning sign.

One thing I did not expect: in these MDPs the skewness of the target noise itself matters as much as the bootstrap part (with 3 possible next states the noise is rarely symmetric). "Everything comes from the bootstrap term" is only true for the student dilemma.

**11. More and more self-loop** (panel b). Same MDP, I put a self-loop of probability q on the greedy action of the critical state, and I look at the difference between the full model and the additive-only one. When staying is bad the ratio of the full model goes down with q (median 0.94 → 0.76 from q = 0 to 0.6), when staying is good it goes up (0.99 → 1.21). If I put the loop on the *wrong* action instead, nothing moves with q: its loop bootstraps on the value of the greedy action, not on itself. This is what the small model says.

**12. Real Q-learning on 4 of them** (panel c, 300 runs × 1.5·10⁶ steps, α from 0.3 to 0.07). I took two MDPs with a heavy tail, one neutral and one with a light tail. The Gaussian with the exact variance is off by ×6 on one side (errors underestimated) and ×2.3 on the other side (overestimated). The prediction "exact variance + exact rate" stays within 5% and 2% of the measured error for the two heavy ones, 8% for the neutral one (one point at 17%, where the measurement itself has 10% of noise) and 7% for the light one. So it also works when the Gaussian is too pessimistic.

**13. FrozenLake 4×4 (slippery), which is not a good test, but I prefer to say why.** State 6, between two holes, has two optimal actions by symmetry, so π* is not unique and the linearisation does not hold there. And the gaps are tiny compared to the noise: to have the gap at 3 standard deviations you need α ≈ 0.001. For such shallow events the correction is below 1%, the Gaussian is fine, the problem is just that errors are not rare at all for any usual α. At the standard depth the two events I could solve give a ratio of 0.94 (the others ran out of memory, 44 pairs is a lot for my solver).

**Where this leaves the claim.** It is not "Q-learning has heavy tails". It is: the probability of a wrong decision is governed by a rate that the Gaussian gets wrong in both directions, the sign and the size can be read on the MDP (skewness of the targets + who bootstraps on whom), and the exact rate can be computed and checked.

## Part 4: when freezing the policy gets the exponent wrong

This is now the main line of the project. Everything before used the linearised recursion, where the bootstrap term always uses π*(s') ("frozen policy"). For one learner this is harmless. For a combination of learners it is not, and the error is in the exponent.

The setting: a second learner Q_cα with the step cα on the *same* trajectory (no extra sample), and the combined estimate

    Q_w = Q_α + w (Q_α − Q_cα),        u = w (c − 1)        (u = 0: plain Q-learning, u = 1: Richardson-Romberg)

Student dilemma, one trajectory, uniform actions, decisions in state 1.

![extrapolate](figures/extrapolate.png)

**14. The mechanism.** For one learner, as long as the greedy policy is right in *every* state the real and the frozen algorithm do the same updates, so the cheapest way out of this region costs the same in both models (a first-exit argument, [THEORY.md](THEORY.md) section 1). In my two MDPs the numerical checks support that the cheapest way out is the wrong decision I look at (state 1 here): on the optimal path the other states stay far from switching, and the other wrong decisions that the solver could handle cost 2.5 times more or worse (not all of them could be solved, so it is a check, not a certificate). Under this condition the frozen model has the right rate for one learner. For Q_w the wrong decision is "the *combined* gap reaches 0", and nothing prevents one learner from crossing its own policy boundary earlier. It does: on the cheapest path (item 18) the gap of Q_α goes 0.38 below zero and the gap of Q_2α 1.42 below zero, before both come back to zero at the end. On that part of the path the real algorithm bootstraps on the other action, so the frozen model does not have the right dynamics exactly where it matters.

**15. Numerical estimates of the rate with the real max.** In `maxpath.py` the Hamiltonian keeps the max, smoothed with a temperature τ, and the path is followed down to τ = 0.01 (the rates change by less than 10⁻⁴ between τ = 0.03 and 0.01, and every number in the table is at the same temperature). These are numerical estimates, not a theorem. c = 2:

| u | frozen policy | real max (τ = 0.01) | difference |
|---|---|---|---|
| 0 (plain) | 0.38187 | 0.38188 | 0 |
| 0.64 (smallest variance) | 0.5345 | 0.4979 | 0.037 |
| 0.725 | 0.5383 | 0.5040 | 0.034 |
| 0.8 | 0.5350 | 0.5057 | 0.029 |
| 1 (Richardson-Romberg) | 0.4970 | 0.4859 | 0.011 |

Nothing changes for one learner, and every combination I tried has a smaller rate than the frozen model says.

**16. The simulations see the same thing.** I ran the real algorithm and the frozen one with exactly the same random numbers (400 runs × 2.5·10⁶ steps for each α) and looked at the ratio of the two error probabilities:

| P(real) / P(frozen), c = 2 | α = 0.15 | 0.1 | 0.07 | 0.05 |
|---|---|---|---|---|
| u = 0 (plain) | 1.00 | 1.00 | 1.00 | 1.00 |
| u = 0.5 | 1.17 | 1.30 | 1.50 | 1.62 |
| u = 0.7 | 1.08 | 1.21 | 1.40 | 1.53 |
| u = 1 (Richardson-Romberg) | 0.96 | 0.99 | 1.04 | 1.08 |

If the two models differ in the exponent, the log of this ratio is a line in 1/α and its slope is the difference of the rates. Between α = 0.15 and 0.07 the slopes are 0.033 (u = 0.5), 0.034 (u = 0.7) and 0.011 (Richardson-Romberg), and the differences of the computed rates are 0.033, 0.034 and 0.011. (Between α = 0.1 and 0.05 the slopes are smaller, 0.022, 0.024 and 0.009; at 0.05 the events are rare and the measured ratios have 15 to 20% of noise.)

**17. Another MDP.** Same computation on a random MDP (Garnet 72 of Part 3, iid sampling, `maxpath_tabular.py`, temperature down to 0.002 × gap):

| | frozen policy | real max |
|---|---|---|
| plain | 0.28184 | 0.28184 |
| Richardson-Romberg | 0.4051 | 0.3726 |
| smallest variance (u = 0.88) | 0.4075 | 0.3731 |
| two gaps at zero together | 0.4076 (u = 0.89) | 0.3735 (u = 0.93) |

Again nothing for one learner, and 8% less for the combinations (a factor 1.9 on the error at α = 0.05). The paired simulation (real and frozen algorithm on the same samples, 300 runs × 2·10⁶ steps) says the same: the ratio P(real)/P(frozen) stays at 0.97 for the plain learner, and for u between 0.8 and 1 it goes from 1.2 to 1.36 when α goes from 0.15 to 0.1, with a slope in 1/α of 0.033 to 0.035 (computed difference of the rates: 0.033 for Richardson-Romberg, 0.034 for u = 0.88).

**18. A bound for every weight, and the best weight.** Let g₁, g₂ be the full gaps of the two learners and J(g₁, g₂) the cost of reaching them. J does not depend on the weight, and

    I(w) = min { J(g₁, g₂) : (1 + w) g₁ − w g₂ ≤ 0 }.

All these lines go through the point (0, 0), so I(w) ≤ J(0, 0) for every w: no linear combination of the two learners can do better than the cost of bringing the two gaps to zero at the same time. And if the globally cheapest end point is unique, J is differentiable there and the end point moves smoothly with w, the envelope formula gives I′(w) = λ (g₁* − g₂*) with λ > 0, so at a smooth interior best weight g₁* = g₂*, which with the constraint means g₁* = g₂* = 0: then the bound is reached. Nothing here needs the dynamics to be linear. (Careful: "the two gaps are at zero together" is not "both learners are wrong". With g₁ = −1 and g₂ = −10, Richardson-Romberg still decides right.)

So one path to the point (0, 0) gives a *candidate* for the best weight: the two multipliers at the end give the direction of the line. The candidate is the best weight when a global condition holds (no cheaper end point somewhere else on the same line), and then it reaches the bound. Numbers:

- frozen policy: J(0, 0) = 0.53829 with u = 0.7235. The scan had found 0.5383 at u = 0.725.
- real max: J(0, 0) = 0.50574 with u = 0.796, and the rate computed separately at u = 0.8 is 0.50574.

So numerically the candidate reaches the bound in both models. This is an agreement of numbers, not a proof that the bound is reached: I did not prove the conditions. And they do matter: [THEORY.md](THEORY.md) has a counter-example with two cheapest paths where the best weight stays far below the bound, a sufficient condition (convex J), and one thing that is always true: I(w) is quasi-concave in w, it cannot have two peaks.

**19. Application: which weight for decisions?** Three criteria: cancel the bias (u = 1, Richardson-Romberg), smallest variance of the combined gap (Gaussian criterion, u = 0.64), best rate (u ≈ 0.8). With the real max the rates are 0.486, 0.498 and 0.506, against 0.382 for plain Q-learning. The exponent is only one part of the probability, P ≈ C(α) exp(−I/α), so here are the exponential factors and the measured ratios side by side (c = 2):

| | | α = 0.1 | 0.07 | 0.05 |
|---|---|---|---|---|
| Richardson-Romberg vs plain | exponential factor | 2.8 | 4.4 | 8.0 |
| | measured | 0.76 | 1.26 | 2.4 |
| u = 0.8 vs plain | exponential factor | 3.5 | 5.9 | 11.9 |
| | measured | 1.5 | 2.8 | 5.7 |
| u = 0.8 vs Richardson-Romberg | exponential factor | 1.22 | 1.32 | 1.48 |
| | measured | 2.0 | 2.2 | 2.4 |

The prefactors are not small: plain Q-learning has a bias that helps (item 2), so the measured gains over plain are 2 to 4 times smaller than the exponential factor, and for the same reason the gain over Richardson-Romberg is bigger than its exponential factor. In the limit, the smallest-variance weight is 0.008 below the best rate (a factor 1.17 at α = 0.05), so the Gaussian criterion takes about 60% of the gain over Richardson-Romberg. With the weights I tested (u between 0.5 and 0.8), the combination was always better than Richardson-Romberg (by 1.7 to 3 at these α), and with a closer second step, c = 1.2 and u = 0.7 at α = 0.07, the measured error is 17 times smaller than plain and 3.2 times smaller than Richardson-Romberg.

**20. At finite α the Gaussian criterion chooses a weight too small.** The best weight is not the same for every α, because the bias counts more when α is big. Measured best u, against the weight chosen by a Gaussian with the exact mean and the exact variance:

| α | 0.15 | 0.1 | 0.07 | 0.05 | α → 0 |
|---|---|---|---|---|---|
| measured best u (c = 2) | 0.40 | 0.50 | 0.58 | 0.62 | |
| Gaussian, exact mean and variance (c = 2) | 0.26 | 0.35 | 0.42 | 0.48 | 0.64 |
| measured best u (c = 1.2) | 0.57 | 0.64 | 0.69 | 0.78 | |
| Gaussian, exact mean and variance (c = 1.2) | 0.46 | 0.52 | 0.57 | 0.60 | 0.70 |
| best rate, real max (c = 2) | | | | | 0.80 |

The Gaussian weight is too small by 0.12 to 0.18. For small u the tail is heavier, so the Gaussian trusts the plain learner and its bias too much. The price is 10 to 25% more errors, the curve is flat near its minimum.

**21. What is known and what is not.** Same-stream RR for Q-learning is already explicit in Zhang--Xie (2024), Section 3.4. Correlated extrapolation also has earlier SDE/MCMC precedents, including Pagès (2007) and Durmus et al. (2016). Sharing samples is therefore not a novelty claim. In the 200 Garnets, the shared-sample RR gap has smaller Gaussian variance than plain in 85% of the cases at c=2. The current contribution is the internal-switching mechanism and the proved exponential decision mismatch, even under all-orders local moment agreement. The corner bound and multiplier construction remain conditional; their global attainment is not proved. See the updated source-level comparison in RELATED_WORK.md.

## Part 5 — Local moments can agree while decisions separate exponentially

[SEPARATION.md](SEPARATION.md) contains a self-contained proof draft for a bounded additive-reward MDP. It is separate from the random-transition toy and from the conditional LDP statements in THEORY.md. Three results now connect the research line:

- Every fixed polynomial stationary moment of the real and frozen learner pairs agrees beyond every power of alpha; their local Gaussian limits are the same.
- Their RR decision probabilities can nevertheless separate exponentially. With just two A rewards (.092 and .112), gamma=.8 and B value .5, the short analytic proof gives a ratio liminf greater than .025; the new validated finite control raises it to **greater than .07315** (Part 6). The same bound holds against a real single learner at step 2alpha/3 with matched leading variance. The 65-atom construction retains the .02925 guarantee.
- There is an explicit sufficient parameter region for binary noise: 0 < gamma <= 1/50 and 0 < r^2 <= gamma/16, where r is gap/noise scale, imply a probability-ratio exponent at least gamma*r^2/20. Parameters are fixed before alpha tends to zero; this is not the full phase boundary.

The proof uses contraction, a frozen Chernoff bound, and a shared finite-time change of measure. No full stationary LDP or globally optimal numerical path is assumed. Section 4 of SEPARATION.md gives the finite-product likelihood identity, a uniform martingale/Gronwall tracking bound, the stationary initialization and a hypothesis checklist for every construction. Fraction arithmetic checks endpoint/cost inequalities. Algebra, ODEs and simulations have separate [independent checks](https://github.com/Yaaaxin/Constant-Step-Q-Learning/tree/review/independent-checks-20261112); the written probability proof is not claimed to have external specialist or machine-formal verification.

Paired simulation (256 independent runs, 600000 updates each, burn 10000, thin 5) at alpha=.05:

| Noise | Real RR / frozen RR, paired 95% CI | Real RR / matched real plain, paired 95% CI |
|---|---|---|
| Binary | 5.524 [5.152,5.923] | 6.766 [6.476,7.094] |
| 65 atoms | 5.341 [4.962,5.762] | 6.680 [6.361,7.005] |

The files retain each run's counts; serial observations are not treated as independent. These finite-alpha ratios illustrate the phenomenon, rather than estimate its exact asymptotic exponent. Reproduction commands and evidence limits are in SEPARATION.md.

For `toy2d.py`, the old RR control missed the error set when replayed from exact q*. Truncating the grazing path and strengthening its log tilt by 0.5% now reaches a strict gap -.005 at actual entropy cost .4401724, confirmed by independent RK4 replay. The frozen lower bound is still a grid check, so that toy's separation remains numerical.

The next extension is [GENERAL_C.md](GENERAL_C.md): an analytic signed-memory identity proves the relevant coefficient is positive for **every fixed real c>1**. It yields computable sufficient regions for gamma and gap/noise ratio, with frozen RR and a variance-matched real plain learner as references. The leading-variance-optimal extrapolation weight is exactly the RR weight in this additive model; the theorem applies to that weight. The constants are conservative and depend on c.

[TWO_STATE.md](TWO_STATE.md) gives a structural extension with independent binary reward noise at two states, deterministic A transitions between them, and synchronous generative-model updates. The paired stochastic system has four coordinates. A rational witness proves a **full-policy** error probability-ratio exponent at least .0040337691 (real RR against frozen RR or the real plain learner at 2alpha/3). At alpha=.05, paired simulation gives ratios 8.304 [7.388,9.363] and 10.046 [9.235,10.948], respectively. The actual random process does not remain on the symmetric subspace used for the controlled mean witness.

[ASYNCHRONOUS.md](ASYNCHRONOUS.md) closes the IID single-pair version for this MDP. Each selected-coordinate kernel preserves a common paired covariance, giving an exact finite-alpha frozen covariance and a sub-Gaussian bound. This also supplies a plain step beta(alpha) that matches the entire frozen state-gap covariance exactly; real RR and real plain then have mean/covariance differences smaller than every alpha power, while their full-policy errors still separate exponentially. The same .0040337691 guarantee holds. At alpha=.05, asynchronous real RR/frozen RR = 7.008 [6.456,7.629], and real RR/covariance-matched real plain = 8.659 [8.138,9.218]. The two real covariances are not claimed to be exactly equal at finite alpha.

## Part 6: how big the effect really is, and for which weights

[PHASE.md](PHASE.md). Part 5 proves that the real exponent is smaller. `phase.py` searches a one-parameter family of two-dimensional Hamiltonian paths, checked against other computations and paired simulation. These are numerical rate candidates; the RR entry identity and the new separation certificate below are proved statements.

- **An exact property of RR.** In this model the common sample cancels in the RR read-out, for every 0<α≤1/c. An entering update can make RR wrong only if both learners were already wrong immediately before it. This does not constrain every later point in the error set. The algebraic proof is in PHASE.md; the reported simulation has 3.4 million entries and no exception.
- **The bounded example of Part 5** (γ = 0.8, rewards 0.092 / 0.112): numerical rates 0.3032 (frozen) and 0.2300 (real). A rational finite-control certificate now raises the proved probability-ratio exponent from 0.0253 to **greater than 0.07315**, against both frozen RR and the real plain learner at step 2α/3. It includes every initial point in the stationary unit box and uses a sharper binary Chernoff bound. Simulation slopes are 0.078 to 0.081; exact global real rates are not asserted.
- **All the weights, numerically** (Gaussian/small-gap regime; u = w (c − 1), u = 1 is RR): no difference at u = 0, a difference for 0 < u < u*, no difference above u*, where the candidate path pushes both values up without switching. For c=2, the observed u* ranges from 2.03 at γ=.2 to 2.33 at γ=.95. The separate binary-noise simulation uses six fixed weights. These computations are not a proved phase boundary.
- **First order in γ:** K_real = K_frozen (1 − 2 γ/(1−γ) · J(c, w)) + O(γ²), with explicit J; now proved in Part 7 (STATIONARY.md, Theorem B), together with the link to probabilities (Theorem A). The sign of J beyond RR is still unproved; 24 numerical checks agree within 1%. The frozen geometry threshold u_c(2)=2 is distinct from u*.
- **What RR is worth, numerically.** In the Gaussian/small-gap computation at c=2, the frozen gain over the slow learner is 1.5 for every γ. Real-max candidates give 1.43 at γ=.2, 1.14 at γ=.8 and 1.04 at γ=.95. RR maximizes the computed grid curves in all 15 (c,γ) settings. Global optimality and the γ→1 limit remain open.

![phase](figures/phase.png)

## Part 7: the exponent exists and is the value of the control problem

[STATIONARY.md](STATIONARY.md), proof draft, not reviewed yet. For the one-state model with any weight and any IID additive noise with a finite log-MGF (binary, 65 atoms, Gaussian):

- **Theorem A.** α log p → −V, where V is the cost of the cheapest controlled path from the equilibrium to the error set, for the real and for the frozen algorithm. So the probability-ratio exponent exists and equals V_F − V_R. The proof is a fixed-window LDP (Mogulskii and the contraction principle), an exact sandwich of the stationary probability between two window probabilities that holds for every α (the contraction does the job of the return times), and a lemma for the limit of the window values. Two different step sizes are what make the system locally controllable (Kalman determinant ac(1 − c)), and this is used both for the limit and for the boundary.
- **Theorem B** (Gaussian noise; other strongly convex noise under two stated conditions, at a fixed a: the binary example with r = 1 is not covered when γ → 0). K_real = K_frozen (1 − 2εJ(c, w)) + O(ε²), ε = γ/(1 − γ), with matching upper and lower bounds and constants uniform on compact sets of (c, w) with c > 1. So the first-order law of Part 6 is now a theorem about probabilities. Above u_c the loss is O(ε²). Numerically the remainder divided by ε² goes to a limit (0.248 for RR at c = 2).

Reviewed once by an independent reader (one error in the uniformity of Remark B.2 and three gaps, all corrected). Still open: a probabilist's reading, the sign of J for weights other than RR.

## What's next

- **A proved predictive switching law.** The numerical single-state diagram and improved finite-control certificate are complete. Keep the same model and prove the first-order expansion with a matching lower bound, the sign/range of J(c,w), or a global criterion excluding cheaper switching excursions. Local moment agreement and a good frozen path do not supply that lower bound. The general tabular stationary LDP remains separate.
- **One trajectory on other MDPs**, and ε-greedy for real (behaviour depending on Q).
- **A more robust solver** for the optimal paths: deep events and MDPs with 40+ pairs fail too often with solve_bvp.
- **What to report in practice (RQ4).** For example, with iid sampling on the student dilemma: if you choose α with the Gaussian to get P(wrong) = 10⁻⁵ in state 1, you get α ≈ 0.05 and the real error is ~7 times bigger. On a light-tailed MDP you would choose α too small for nothing.
- Write it up properly (workshop length).

**Position relative to prior work.** [RELATED_WORK.md](RELATED_WORK.md) now checks the closest theorem statements and distinguishes full-text from abstract-only checks. General stationary large deviations, Q-learning same-stream RR, concentration, and all-orders small bias already have precedents. Our constructive claim is that internal policy switching changes the exponentially rare signed-readout error even when local polynomial moments agree beyond every alpha power. It does not contradict existing bias/CLT results or identify every global rate. A general predictive switching theorem is the remaining theoretical priority.

The full plan, the research questions and the references are in [PROPOSAL.md](PROPOSAL.md) (also in [pdf](proposal.pdf)). The proposal is from before part 2, I keep it as it was.

## Files

```
student_mdp.py   the student dilemma (model + policy iteration, from my course project)
pilot.py         Gaussian prediction vs simulation, 3 sampling schemes (iid, one trajectory, eps-greedy)
pilot2.py        shape of the gap distribution (iid) + Richardson-Romberg test
pilot3.py        exact 3rd and 4th cumulants, saddlepoint, linearised recursion
rate.py          exact rate with the optimal paths (iid), the "hybrid" prediction
smallalpha.py    long simulations at alpha = 0.04, 0.035, 0.03
bias.py          exact bias with one trajectory (uniform and eps-greedy around pi*)
rate_markov.py   rate and predictions with one trajectory
rr.py            the same for Richardson-Romberg (Q_alpha and Q_2alpha together)
tabular.py       the same tools for any tabular MDP (iid), Garnet and FrozenLake
generality.py    part 3: random MDPs, self-loop experiment, FrozenLake, simulations
extrapolate.py   part 4: two learners on one trajectory (rates, real and frozen simulations, predictions)
compare_weights.py   part 4: RR vs smallest variance vs best rate, and the optimal paths (frozen policy)
maxpath.py       part 4: rates with the real max, cost of the two gaps at zero together, temperature check
maxpath_tabular.py   part 4: the same on any tabular MDP (iid), with a paired simulation
NOTES.md         my notes: what is done, what is running, what failed
THEORY.md        statements and short proofs (first exit, decomposition, quasi-concavity, corner), what is still assumed
theory_checks.py small checks for THEORY.md
SEPARATION.md    proof draft: moment agreement, bounded-reward separation, explicit parameter region
separation_check.py   rational certificates and independent controlled ODE checks
paired_separation.py, separation_sim.cpp   paired stationary simulation with run-level uncertainty
replay_controls.py    exact-q* open-loop replay and independent fixed-step verification for toy2d
result_io.py     atomic JSON saving and closed-stdout handling
test_separation.py    focused proof, simulation, replay and output regressions
GENERAL_C.md, TWO_STATE.md   all-c sign theorem and independent-noise two-state full-policy proof
switching_theory.py   rational certificates and controlled-path checks for these extensions
paired_two_state.py, two_state_sim.cpp   paired four-dimensional synchronous simulation
test_switching_theory.py    independent quadrature, full-matrix covariance and original-Q replay checks
STATIONARY.md    the stationary exponent is the variational value (Theorem A), first order in gamma with O(eps^2) (Theorem B)
stationary_checks.py, test_stationary.py   numerical checks of its lemmas
PHASE.md         one-state model: exact exponents for all weights, RR entry property, first-order formula
phase.py         numerical Hamiltonian path search (2-D), phase diagram, thresholds, paired simulation over weights
phase_direct.py  diagnostic direct minimisation and replay (penalty output is not a feasible-control certificate)
fig_phase.py     figure of PHASE.md
certify_phase.py, controls/one_state_binary_rr.json   rational finite-control and sharper Chernoff certificate
test_phase_certificate.py   independent crossing-time replay, entropy and impulse-moment checks
ASYNCHRONOUS.md   IID single-pair proof and beyond-all-orders mean/covariance matching for real algorithms
asynchronous_theory.py    rational covariance preservation and asynchronous control certificate
paired_asynchronous.py, asynchronous_sim.cpp   paired IID single-state Q-learning simulation
test_asynchronous.py     random-scan covariance, exact matching and selected-coordinate replay checks
RELATED_WORK.md  what is new and what is not, claim by claim
summary_fig.py, fig_onetraj.py   figures, they only read the json
results/         all the numbers (json)
figures/         all the plots
```

## Run it

```
pip install -r requirements.txt
python pilot.py          # ~5 min
python pilot2.py         # ~4 min
python pilot3.py         # ~3 min (the cumulants alone take ~20 s)
python summary_fig.py
python rate.py           # ~3 min
python smallalpha.py linear ; python smallalpha.py qlearning    # long, ~25 min each
python bias.py           # a few seconds
python rate_markov.py iid markov    # ~20 min (eps-greedy is much slower, see above)
python rr.py             # ~10 min
python fig_onetraj.py
python generality.py ensemble    # ~10 min (can be stopped and started again)
python generality.py loop        # ~8 min
python generality.py lake        # ~8 min, needs memory
python generality.py sim garnet39 garnet72 garnet58 garnet85    # ~15 min each
python generality.py plot
python extrapolate.py rate ; python extrapolate.py sim2    # part 4, ~10 and ~15 min
python extrapolate.py sim2_frozen                           # same trajectories with the frozen policy, ~15 min
python compare_weights.py ; python maxpath.py 2.0           # ~10 and ~25 min
python maxpath.py corner 2.0 ; python maxpath.py tau_check 2.0    # ~10 and ~40 min
python maxpath_tabular.py rates garnet72 ; python maxpath_tabular.py sim garnet72    # ~5 and ~25 min
python fig_extrapolate.py
```

The simulations are vectorised with numpy (150 runs of 10⁶ steps for each α in the pilot), the seeds are fixed.

---

If you see a mistake, or if this is already done in a paper I missed, please open an issue, I would really like to know. I searched quite a lot but the literature on this moves fast.

Yaxin Zheng
