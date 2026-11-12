# What is new here and what is not

Second, more systematic check of the literature (12 Nov 2026). I split the project in separate claims and searched each of them. I only write "new" when I searched and found nothing, which is not a proof. The paper I could not open at first (arXiv:2610.27179) is read now: Cirigliano, Piñeros, Poggialini, Rotskoff, Vanden-Eijnden, *Large deviations in stochastic dynamics: a Hamiltonian perspective* (lecture notes, Oct 2026). It is a tutorial on SDEs and jump processes (quasi-potential, minimum action methods, tilted generators). Nothing on RL or decisions, but the geometric minimum action method and the instanton-guided importance sampling are what I need to make my solver more robust.

## Not new: the framework

**Large deviations for the invariant measure of a constant-step algorithm, with the log-moment generating function of the noise as Hamiltonian.** This exists.

- Azizian, Iutzeler, Malick, Mertikopoulos, *What is the long-run distribution of stochastic gradient descent? A large deviations analysis* (ICML 2024, arXiv:2406.09241). Constant-step SGD in discrete time, iid sub-Gaussian noise that can depend on the state, non-convex objective. The invariant measure is a Boltzmann-Gibbs law over the critical components, with energies given by a Freidlin-Wentzell quasi-potential built on the CGF of the noise. This is the same object as my H(φ, p). They say that computing the energies in general remains a challenge, and they do not treat Markov noise, RL or decisions.
- Faure & Schreiber, *Quasi-stationary distributions for stochastic approximation algorithms with constant step size* (2013), and before them Freidlin-Wentzell, Kifer, Dupuis-Kushner, Kushner-Yin. For Markov noise the Hamiltonian with the principal eigenvalue is also classical.
- Hult, Lindhe, Nyquist, Wu (arXiv:2502.02529): large deviations for stochastic approximation, decreasing step.

So I must not present the large deviation principle as mine. What I do is use it for one precise question and compute it.

**Multiplicative noise changes the tails.** Also known.

- Chen, Maguluri, Zubeldia, *Concentration of contractive stochastic approximation: additive and multiplicative noise* (arXiv:2303.15740): with multiplicative noise the tails are only Weibull and sub-exponential tails are impossible in general; Q-learning and TD are among the applications. These are bounds with decreasing steps, no exact rate, no decision.
- Hodgkinson & Mahoney (ICML 2021), Gürbüzbalaban, Şimşekli, Zhu (ICML 2021): power-law tails of SGD from multiplicative noise.
- Durmus, Moulines, Naumov, Samsonov (NeurIPS 2021): fixed-step linear SA is not sub-Gaussian in general.
- Seo, *Sharp stationary Gaussian approximation for constant-stepsize SGD* (arXiv:2609.39144): the distance to the Gaussian is of order √α and cannot be better, shown with an example where a third cumulant of order √α appears. Additive Markov noise only, Wasserstein distance, no tails.

**Exact bias with Markov noise.** Known machinery (Huo, Chen, Xie 2023; Allmeier & Gast 2024; Lauand & Meyn 2023). My 64-unknown system is an instance of it.

**Gaussian approximation of the steady state**, with Berry-Esseen type tail bounds: Wang et al. (arXiv:2602.13960), Haque et al. (NeurIPS 2026, arXiv:2602.13906), Zhang & Xie 2024 and 2026. These bounds come from a Wasserstein distance, so they are informative where the Gaussian probability is not too small, not in the large deviation range.

**Decisions vs values, in general.** Farahmand, *Action-gap phenomenon in reinforcement learning* (NeurIPS 2011): with an action gap the loss of the greedy policy goes to zero faster than the error on the values. Glynn & Juneja (2004): probability of false selection for iid sample means, with a large deviation rate. Schaul et al., *The phenomenon of policy churn* (NeurIPS 2022): in deep RL the greedy policy changes in a large fraction of the states after a few updates (empirical).

**Correlated chains reduce the variance of an extrapolation.** Known for discretised SDEs and MCMC: Pagès, *Multi-step Richardson-Romberg extrapolation: remarks on variance control and complexity* (2007), on consistent Brownian increments and the optimal coupling for two levels; Durmus, Şimşekli, Moulines, Badeau, Richard, *Stochastic gradient Richardson-Romberg MCMC* (NeurIPS 2016), with correlated Brownian increments and the coupling that minimises the variance of the CLT. So "run the second learner on the same data" is not new as a variance trick.

## Not found anywhere (so, new as far as I can tell)

1. **The question itself for Q-learning**: the stationary probability that the greedy action is wrong for a constant step, treated as a large deviation, with its exact rate, and the comparison with the Gaussian rate. All the steady-state papers above measure the error on the values.
2. **Numbers that can be checked**: exact rates computed from the optimal paths (boundary value problem), cross-checked with exact moment equations, and predictions of the error of real Q-learning within a few % on 5 MDPs. Azizian et al. say the energies are hard to compute in general; here the structure (linear recursion, finite noise) makes it possible.
3. **The reading of the skewness for Q-learning**: the exact split of the third cumulant (noise skewness / correlation between the target noise and the bootstrap direction), the closed form γ q ρ_loop σ²/(1 − γq)² for a self-loop, the rule "heavy on the side of staying", and the fact that on random MDPs the Gaussian rate is wrong in both directions (two thirds of 200 Garnets by more than 10%).
4. **Richardson-Romberg for decisions**: worse for big α because the bias was helping, much better for small α because the pair (Q_α, Q_2α) has a better rate (0.497 vs 0.382). Zhang & Xie 2024 study RR for the bias of the values only.
6. **Frozen policy and combinations of learners** (now the main claim): the linearisation with a frozen policy gives the right rate for one learner and a wrong rate for a combination, because an internal learner crosses its policy boundary before the combination fails; the bound I(w) ≤ J(0,0) and the best weight read from the multipliers. Zhang & Xie 2024 use the fact that the greedy action is fixed near q* to linearise, for one learner.
5. **ε-greedy**: the extra bias follows the probability of a wrong greedy action (empirical, not explained by a theorem).

## How I should present it

Not "a large deviation theory of Q-learning". Rather: the recent steady-state theory of constant-step RL is about values and Gaussian approximations; for decisions it is the wrong tool, here is by how much, here is why (who bootstraps on whom), here is how to compute the right number, and here is one consequence people use in practice (extrapolation).

## Weak points of this check

- Keyword searches only, in English, mostly arXiv and proceedings. Applied probability and simulation journals (ordinal optimization, steady-state simulation) could hide something close.
- I read abstracts and summaries, not every proof. Farahmand 2011 and Chen et al. 2023 should be read completely before writing the related work section.
- The field moves fast: the groups of Maguluri and of Xie published several steady-state papers in 2026. Someone could add decisions any month. A short arXiv note soon would be safer than a perfect paper later.
