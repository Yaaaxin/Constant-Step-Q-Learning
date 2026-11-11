# When is constant-step Q-learning wrong? Decision errors beyond the Gaussian approximation

*Research proposal and pilot results, Yaxin Zheng, November 2026 (draft)*

## The question

People run Q-learning with a constant step size all the time, and then they report the greedy policy at the end. With a constant step the Q-values never settle, they keep moving around a stationary distribution, so that final policy is a random draw. In our course project we saw it on a tiny MDP: with α = 0.5 the greedy policy was optimal only 88% of the time, and whether a run "ends on the optimal policy" was basically a coin flip.

The question is simple: **for a given α, what is the probability that the greedy action is wrong at stationarity, and can we predict it without simulating?**

## Why now

The stationary distribution of constant-step SA and Q-learning has become a very active topic in the last two years:

- Zhang & Xie (RLC 2024) show that constant-step Q-learning has a unique stationary distribution with bias αB + O(α²), and they use Richardson–Romberg (RR) extrapolation to remove it.
- Zhang, Huo, Chen & Xie (2024) show the bias can be of order √α when the operator is not smooth.
- Allmeier & Gast (2024) give a way to *compute* the O(α) bias when the Markov noise depends on θ (they mention ε-greedy exploration as motivation, but do not apply it to Q-learning).
- Wu et al. (Feb 2026) give explicit Wasserstein bounds between the stationary law and a Gaussian, including for contractive nonlinear SA like Q-learning.
- Forzo et al. (ICML 2026 workshop) do the same with a diffusion approximation for TD, where the stationary covariance solves a Lyapunov equation.
- Zeng, Zhang & Shao (Aug 2026) build confidence regions for constant-step TD with RR.
- Zhang & Xie (Sept 2026) have the most recent steady-state theory for asynchronous Q-learning with Markovian, multiplicative noise.

All of them measure the error of the **Q-values** (bias, covariance, Wasserstein distance, confidence regions). In what we have read, none of them looks at the **decisions**, the probability that argmax Q is not π*. The most recent one even says that near q* the greedy action stays fixed and uses this to linearise, but does not bound the error of the greedy policy. Wang, Blanchet & Glynn (May 2026) relate estimation error to policy regret, but for continuous actions and decreasing-error estimators, not for the stationary regime of a constant-step learner.

The decision error is not just one more number. It is a **tail event**: the action gap has to be crossed by a fluctuation of several standard deviations. Bounds in Wasserstein distance or on the variance control the bulk of the distribution and say very little about these tails in relative terms. This is exactly what the pilot shows.

## Pilot (student dilemma of the course, γ = 0.8, 4 states × 2 actions, exact q* known)

We linearise Q-learning around q* (the max picks π*(s')), compute the exact stationary covariance V of the linearised recursion (Lyapunov equation, plus the second-moment correction for large α), and predict P(wrong in state s) = Φ(−gap_s / sd_s). Then we measure it with 150 runs of 10⁶ steps for α from 0.5 down to 0.05, under three sampling schemes: iid pairs, one trajectory with uniform actions, and one trajectory with ε-greedy (as in the project).

![pilot](figures/pilot_summary.png)

What came out, in order of how surprised we were:

1. **The variance is right, the decisions are not.** With iid sampling there is no bias at all (mean gap 5.556 for a true gap of 5.56), and the predicted standard deviation of the gap is exact to 0.1% (1.296 against 1.295 at α = 0.05). But the probability of a wrong decision is 2.2 times the Gaussian value at α = 0.1 and 5.9 times at α = 0.05. The distribution has a slightly heavier left tail (skewness −0.13, excess kurtosis 0.10), which is invisible in the bulk and dominant for decisions. With one trajectory, even after correcting for the bias, the Gaussian is off by a factor 1.1 at α = 0.5 and by a factor 15 at α = 0.05. The gap between theory and measurement *grows* when α goes to 0, so it is a difference in the exponential rate, not in a constant: this is a large-deviation question, not a CLT one.

2. **Markovian sampling creates a bias in the action gap, and here it helps.** With one trajectory and uniform actions, the mean gap in state 1 is 5.56 + B·α with B ≈ 5.5, linear in α to within a few percent from α = 0.5 to 0.05. With iid sampling the bias is zero. So the bias comes from the Markov sampling, not from the max, which fits the theory of Markovian linear SA. Its sign makes the optimal action look better, so it reduces decision errors.

3. **With ε-greedy the bias is larger and not linear in α** (B goes from about 14 at α = 0.5 to 8.6 at α = 0.05). Our guess is a selection effect: an action that is underestimated is rarely tried, so it is rarely corrected. Funny enough, the naive Gaussian prediction is the most accurate in this case, because the bias and the heavy tail roughly cancel.

4. **RR extrapolation fixes the values but not always the decisions.** 2Q_α − Q_2α removes the bias of the gap (5.53 to 5.55 instead of 5.83 to 6.67). But the decision error is 2.5 times *worse* than plain Q_α at α = 0.2, 1.3 times worse at α = 0.1, and 3.2 times *better* at α = 0.05. We do not have an explanation for this crossover yet.

## Research questions

**RQ1, the rate.** Is P_α(wrong in s) = exp(−I_s/α + o(1/α))? If yes, what is I_s, and how far is it from the Gaussian value gap²/(2v)? The natural tools are large deviations for SA (Freidlin–Wentzell, Dupuis–Kushner) and the quasi-potential of the linearised dynamics with the real, non-Gaussian noise of the rewards. For a small tabular MDP the quasi-potential should be computable numerically, which would give a prediction we can test exactly.

**RQ2, the bias that matters.** Compute the decision-relevant bias for Markovian and for ε-greedy sampling (Allmeier & Gast give the machinery for θ-dependent noise) and check it against the B ≈ 5.5 and the non-linear ε-greedy curve of the pilot.

**RQ3, extrapolation for decisions.** Explain the RR crossover, and look for combinations of Q_α and Q_2α (or tail averaging) that minimise the decision error instead of the bias.

**RQ4, practice.** Turn this into a rule: which α guarantees P(wrong) ≤ δ, how long the relaxation takes at that α, and what should be reported instead of "the final policy" (for example the stationary error rate, in the spirit of Flageat et al., AAAI 2024).

## Plan

| week | what |
|---|---|
| 1 | Systematic literature check (papers citing Zhang & Xie 2024 and Wu et al. 2026, large deviations for constant-step SA). Stop or change the question if it is already done. |
| 2 | RQ1: compute the quasi-potential for the student dilemma, compare the rate with the slopes of the pilot. Add FrozenLake 4×4 slippery and a few random Garnet MDPs with known q*. |
| 3 | RQ2 and RQ3: bias computation, RR and tail averaging for decisions. |
| 4 | RQ4 and write-up (workshop length, around 8 pages). |

## Risks

Someone may have done it already, we only read abstracts and parts of the papers. The large-deviation rate may be hard to compute beyond small MDPs. And the effects could be specific to the very skewed rewards of the student dilemma (−1000, +100), which is why the extra MDPs in week 2 matter.

## References

- S. Allmeier, N. Gast. Computing the Bias of Constant-step Stochastic Approximation with Markovian Noise. arXiv:2405.14285, 2024.
- M. Flageat et al. Beyond Expected Return: Accounting for Policy Reproducibility when Evaluating RL Algorithms. AAAI 2024.
- M. Forzo, E. Monzio Compagnoni, A. Russo, A. Pacchiano. A Diffusion Approximation for TD Learning with Linear Features under Markovian Noise. ICML 2026 workshop, arXiv:2606.18183.
- S. Wang, J. Blanchet, P. Glynn. Fast Convergence of Policy Regret in Learning Stochastic Optimal Control. arXiv:2605.26361, 2026.
- D. Wu et al. Steady-State Behavior of Constant-Stepsize Stochastic Approximation: Gaussian Approximation and Tail Bounds. arXiv:2602.13960, 2026.
- M. Zeng, Y. Zhang, X. Shao. Self-Normalized Inference for Constant-Stepsize TD Learning under Markovian Sampling. arXiv:2608.10896, 2026.
- Y. Zhang, Q. Xie. Constant Stepsize Q-learning: Distributional Convergence, Bias and Extrapolation. RLC 2024, arXiv:2401.13884.
- Y. Zhang, D. Huo, Y. Chen, Q. Xie. Prelimit Coupling and Steady-State Convergence of Constant-stepsize Nonsmooth Contractive SA. arXiv:2404.06023, 2024.
- Y. Zhang, Q. Xie. Steady-State Convergence of Stochastic Approximation. arXiv:2609.14922, 2026.
