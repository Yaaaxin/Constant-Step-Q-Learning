# Constant-Step-Q-Learning
Distribution à l'état stationnaire de l'apprentissage Q à pas constant

**How often is the greedy policy of constant-step Q-learning wrong, once it has "converged"? And can we predict it without running it?**

This is a small research project I do on the side of my M2 (Mathematics & Statistical Learning, UVSQ / Paris-Saclay). It's a work in progress, so the numbers and the text can still change.

## How it started

In my RL course project ([rl-projet-m2](https://github.com/Yaaaxin/rl-projet-m2)) we ran Q-learning on the "student dilemma", a tiny MDP with 4 states and 2 actions. With α = 0.5 the final greedy policy was the optimal one in only 88% of the seeds. First I thought it was a bug. It's not: with a constant step the Q-values never stop moving, they wander around q* forever, so the policy you read at the end is a random draw.

There is a lot of recent work on this stationary distribution (Zhang & Xie 2024, Wu et al. 2026 and others, the list is in [PROPOSAL.md](PROPOSAL.md)). But as far as I could see, they all look at the error on the Q-values: bias, covariance, distance to a Gaussian. What I care about is the decision, the probability that argmax Q is not the optimal action. And this one is a tail probability, which is a different story.

## What I found until now

Everything is on the student dilemma with γ = 0.8, where q* is known exactly. In state 1 the gap between the two actions is only 5.56, so state 1 is where the mistakes happen.

![summary](figures/pilot_summary.png)

**1. The Gaussian gets the variance right but not the decisions.** Near q*, Q-learning is basically a linear recursion, so its fluctuations should be roughly Gaussian with a covariance given by a Lyapunov equation. The variance is indeed exact (predicted sd 1.296, measured 1.295 at α = 0.05). But the probability of a wrong decision is several times bigger than the Gaussian one, and it gets worse when α goes down: ×2.2 at α = 0.1, ×6 to ×8 at α = 0.05.

**2. Markov sampling gives a bias, and here it helps.** With one trajectory instead of iid pairs, the mean gap becomes about 5.56 + 5.5 α. The optimal action looks better than it really is, so there are less mistakes.

**3. With ε-greedy it's messier.** The bias is bigger and not linear in α. By pure luck the naive Gaussian is the closest prediction in this case, because the bias and the heavy tail more or less cancel.

**4. Richardson-Romberg fixes the values, not always the decisions.** 2Q_α − Q_2α removes the bias of the gap, but the decision error is 2.5 times worse than plain Q_α at α = 0.2 and 3.2 times better at α = 0.05. I have no explanation for this yet.

**5. (new) The missing piece is the shape of the tail, and it can be computed exactly.**

![saddlepoint](figures/pilot3_saddlepoint.png)

With iid sampling the linearised recursion has closed moment equations, so I solved them for the moments of order 3 and 4 of the 8-dim error (for order 4 I only need the projection on the gap, so it's one linear solve of size 4096 with the adjoint, a few seconds). It gives a skewness of −0.127 and an excess kurtosis of 0.106 at α = 0.05, and the simulation gives −0.127 and 0.114. Then I put these exact cumulants in a saddlepoint approximation (Lugannani–Rice). That's the red line above, and there is no simulation in it.

Two things come out of it:

- The max in Q-learning is not the problem. If you replace the max by Q(s', π*(s')) (the linearised recursion, grey squares), you get almost the same error: within 3% for α between 0.1 and 0.3. At α = 0.5 the max adds ~6%, and at α = 0.07 and 0.05 the real Q-learning is 13 to 15% higher, which I don't really understand yet (could partly be noise, the errors are rare events and they come in clusters).
- Against its own model, the saddlepoint with k2, k3, k4 is within 5% from α = 0.5 down to α = 0.07, while the Gaussian is off by a factor 3.2 at α = 0.07. At α = 0.05 it starts to underestimate (×0.81). I think it's expected: with only 4 cumulants the cumulant generating function is truncated, and when α goes down you look further in the tail, so all the higher cumulants start to matter.

So the next step is clear: get the real large deviation rate, P(wrong) ≈ exp(−I/α), with the quasi-potential of the linearised dynamics instead of a truncated expansion.

## What's next

- **RQ1, the rate.** Compute I exactly (Hamiltonian of the linearised recursion with the real reward noise, then minimum action path) and compare with the slopes of the measured curves.
- **RQ2, the bias.** Exact bias for Markov sampling (should give the 5.5), then the ε-greedy case where the noise depends on Q itself.
- **RQ3.** Understand the Richardson-Romberg crossover.
- **Other MDPs.** The student dilemma has a reward of −1000, which makes everything very skewed. I want to check FrozenLake 4×4 and some random Garnet MDPs before saying anything general.

The full plan, the research questions and the references are in [PROPOSAL.md](PROPOSAL.md) (also in [pdf](proposal.pdf)).

## Files

```
student_mdp.py   the student dilemma (model + policy iteration, from my course project)
pilot.py         Gaussian prediction vs simulation, 3 sampling schemes (iid, one trajectory, eps-greedy)
pilot2.py        shape of the gap distribution (iid) + Richardson-Romberg test
pilot3.py        exact 3rd and 4th cumulants, saddlepoint, linearised recursion
summary_fig.py   the summary figure, only reads the json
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
```

The simulations use 150 runs of 10⁶ steps for each α, all vectorised with numpy, the seeds are fixed.

---

If you see a mistake, or if this is already done in a paper I missed, please open an issue, I would really like to know. I searched quite a lot but the literature on this moves fast.

Yaxin Zheng
