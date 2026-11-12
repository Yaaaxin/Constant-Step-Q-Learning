# Notes (where I am, what is running, what is next)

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

Novelty check done on 12 Nov, see RELATED_WORK.md. arXiv:2610.27179 is a tutorial (lecture notes), no overlap. Still to read in full: Farahmand 2011 and Chen-Maguluri-Zubeldia 2023 in full.

Goal fixed on 12 Nov: go for novelty, not only for a clean analysis. So the next step is a METHOD that comes out of the theory:
`extrapolate.py`: choose the weight w of Q_alpha + w (Q_alpha - Q_2alpha) to maximise the decision rate instead of cancelling the bias (w = 1 is Richardson-Romberg). Steps: `rate` (I(w) on a grid), `sim` (real Q-learning, all w at once), `pred` (finite alpha predictions). Results in `results/extrapolate_results.json`, each step saves when it finishes.

After that, in this order:
1. Try to prove the large deviation principle for iid sampling, tabular case (write the statement first, see what is missing).
2. One trajectory on the Garnets (rate_markov.py is still written only for the student dilemma, it has to be moved into tabular.py).
3. A better solver for the optimal paths (FrozenLake: half of the solves ran out of memory; deep events fail).
4. Write-up.

## Things that did not work

- Deep events (Gaussian rate above ~1.4) on Garnets: solve_bvp runs out of mesh nodes. Not important in practice (probability below e^{-14} at α = 0.1) but it would be nicer to have a robust solver.
- eps-greedy prediction curve: too slow (see README).
- FrozenLake: state 6 has two optimal actions (symmetry) so the theory does not apply there, and the gaps are tiny. Only 2 of 4 events solved at gamma = 0.9, none for the full model at gamma = 0.95 (memory).
- First version of the loop experiment used the actual gap, which changes with q. Not comparable, redone at the standard depth.

