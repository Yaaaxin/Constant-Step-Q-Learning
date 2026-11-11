# Constant-Step-Q-Learning
Distribution à l'état stationnaire de l'apprentissage Q à pas constant

**How often is the greedy policy of constant-step Q-learning wrong, once it has "converged"? And can we predict it without running it?**

This is a small research project I do on the side of my M2 (Mathematics & Statistical Learning, UVSQ / Paris-Saclay). It's a work in progress, so the numbers and the text can still change.

**Short version of what I have now:** the Gaussian approximation gets the variance of Q-learning exactly right and still underestimates the probability of a wrong decision by a factor up to 17. The reason is a heavier tail, which comes from the noise in the *restoring force* of the update, not from big rewards. With the exact large deviation rate (computed from optimal paths of a Hamiltonian system) plus a few exact moments, I can predict the decision error within a few % with iid sampling and within ~20% with one trajectory (40% at the smallest α), without simulating anything. The same tools explain why Richardson-Romberg extrapolation makes decisions worse for big α and much better for small α.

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

In other words: the heavy tail comes from noise in the restoring force (multiplicative noise), not from extreme rewards. The −1000 of the student dilemma plays no role here. I guess the same thing happens in any MDP where the next state of the greedy action is random and sometimes the same state, but I didn't check yet.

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

## What's next

- **Other MDPs.** Check the "self-loop" explanation on FrozenLake 4×4 and on random Garnet MDPs. If it's right, the ratio between the real rate and the Gaussian one should depend on how random the next state of the greedy actions is, not on the size of the rewards.
- **ε-greedy for real**, with the behaviour depending on Q. The flips only start when the gap is already 0, so I think the rate does not change, only the prefactor and the bias, but this needs to be done properly.
- **What to report in practice (RQ4).** For example, with iid sampling: if you choose α with the Gaussian to get P(wrong) = 10⁻⁵ in state 1, you get α ≈ 0.05 and the real error is ~7 times bigger. A small table "α vs real error" for a few MDPs would already be useful.
- Write it up properly (workshop length).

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
```

The simulations are vectorised with numpy (150 runs of 10⁶ steps for each α in the pilot), the seeds are fixed.

---

If you see a mistake, or if this is already done in a paper I missed, please open an issue, I would really like to know. I searched quite a lot but the literature on this moves fast.

Yaxin Zheng
