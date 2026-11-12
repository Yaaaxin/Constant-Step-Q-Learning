# One-state model: exact exponents, and for which weights the max matters

12 November 2026, evening. Same model as [SEPARATION.md](SEPARATION.md) (one state, action A comes back with a noisy reward, action B stops), two learners with steps α and cα on the same samples, read-out (1 + w) g_1 − w g_c. I write u = w (c − 1), so u = 0 is the slow learner alone and u = 1 is Richardson-Romberg (RR).

SEPARATION.md and GENERAL_C.md prove that the real exponent is smaller than the frozen one, with constants that are safe but small. Here I compute the exponents themselves, for every weight. No new model.

**Status.** Section 2 is an exact statement with a three-line proof. Everything else is numerical: a complete search over optimal paths, checked by a second method and by simulation. It is not a certificate.

![phase](figures/phase.png)

## 1. What is computed

Normalised gaps g_b (1 at equilibrium, 0 at the decision boundary), time τ = (1 − γ) t, ε = γ / (1 − γ):

    dg_b/dτ = b [ 1 − g_b + ε (−g_b)_+ ] + b · (input of the tilted noise),        b = 1, c

ε = 0 is the frozen model. With Gaussian noise the exponent is a r² K(ε, c, u), where a = 1 − γ and r = gap / noise scale, and this is also the limit of small r for bounded noise. So K depends on three numbers only. For the frozen model K_F = 1 / (2V), V = (1+w)²/2 − 2w(1+w)c/(1+c) + w²c/2.

There are 2 dimensions, so all the optimal paths leaving the equilibrium form a one-parameter family (near the equilibrium p_b(τ) = q_b e^{bτ}, and the parameter is κ = q_c / |q_1|^c with the sign of q_1). `phase.py` integrates every path until its first wrong read-out and keeps the cheapest.

Checks of the method:
- frozen model, 6 cases: the search gives back 1/(2V) to 8 digits;
- frozen model with fair signs (not Gaussian): 0.303155, and the exact Chernoff exponent of the linear filter computed in another way is 0.30315;
- the best path of 8 cases was applied again from exactly (1, 1) with another integrator: same cost to 6 digits, read-out at the end between −3e-7 and +2e-5;
- `phase_direct.py`, no Hamiltonian at all (the control is a vector of 2400 values, minimised with a penalty): on 8 cases and 4 different starting controls, the best value is within 0.02% of `phase.py` for 7 cases and 0.2% above for one, and it never found something cheaper (the penalty leaves the read-out at about 1e-4 from 0, so differences of this size mean nothing). At two points it found two local minima, the frozen path (cost 1.000) and a cheaper one (0.968, 0.876), and `phase.py` had the cheaper one.

## 2. An exact property of the RR read-out

**Proposition.** One-state model, any noise law, any α with cα ≤ 1, real or frozen algorithm. Let H_n = c g_1(n) − g_c(n) (the RR read-out times c − 1). Then

    H_{n+1} − H_n = c α [ ψ(g_c(n)) − ψ(g_1(n)) ],        ψ(x) = x − γ x_+   (real),   ψ(x) = (1 − γ) x   (frozen),

and if H_n ≥ 0 and H_{n+1} < 0 then g_c(n) < g_1(n) < 0.

*Proof.* The two learners receive the same sample, and c · α = 1 · cα, so the sample cancels in H: this gives the formula. ψ is increasing and 1-Lipschitz. H decreases only if ψ(g_c) < ψ(g_1), so g_c < g_1. Then 0 > H_{n+1} ≥ c g_1 − g_c − cα (g_1 − g_c) = c (1 − α) g_1 − (1 − cα) g_c ≥ (c − 1) g_1, because g_c < g_1 and 1 − cα ≥ 0. So g_1 < 0. ∎

In words: **the RR decision can become wrong only at a moment when both learners are already wrong.** For one learner it is the opposite (the first exit is on the boundary of the region where the two algorithms are the same, Proposition 1 of THEORY.md). So for RR in this model it is not that some cheap path happens to cross an internal boundary: every error starts outside the region where the frozen model is valid. In simulation (5 settings of c, α, γ): 3.4 million entries into the error set, 0 exception.

It uses that the noise is the same additive term for the two learners. With random transitions the sample does not cancel exactly.

## 3. The bounded example of Theorem 2 (γ = 0.8, rewards 0.092 / 0.112, c = 2, RR)

| | frozen RR | real RR | difference |
|---|---|---|---|
| proved in SEPARATION.md | ≥ 0.3 | ≤ 0.27474 | ≥ 0.0253 |
| exact exponents (`python phase.py example`) | 0.30315 | 0.22998 | **0.0732** |
| slope of log(P_real / P_frozen) in 1/α, saved paired simulation, α from 0.15 to 0.05 | | | 0.081, 0.081, 0.078 |

So the theorem keeps one third of the real effect. The cheapest real path (right panel of the figure) is not the frozen path made a bit weaker, which is what the proof uses: it waits longer, the gaps go much less below zero (−0.03 and −0.12 instead of −0.12 and −0.33) because the max pulls them back, and both come back to exactly 0 together at the end.

## 4. All the weights

Same example, six weights, exact exponents with fair signs (`binary_rates`) and a paired simulation of the real and frozen algorithms on the same noise (`sim`, 4000 runs):

| u | frozen | real | difference | slopes of log(P_real / P_frozen), α: 0.15→0.1, 0.1→0.07, 0.07→0.05 |
|---|---|---|---|---|
| 0.25 | 0.2370 | 0.2153 | 0.0217 | 0.033, 0.029, 0.026 |
| 0.5 | 0.2695 | 0.2233 | 0.0462 | 0.053, 0.050, 0.048 |
| 1 (RR) | 0.3032 | 0.2300 | 0.0732 | 0.082, 0.077, 0.077 |
| 1.5 | 0.2690 | 0.2106 | 0.0584 | 0.079, 0.072, 0.068 |
| 2.5 | 0.1422 | 0.1422 | 0 | 0.017, 0.010, 0.005 |
| 3 | 0.1007 | 0.1007 | 0 | 0.001, −0.004, −0.006 |

The slopes go down to the predicted differences when α decreases, also for the two weights where the prediction is "no difference".

The left and middle panels are the Gaussian K for c = 2 (the grid is c = 1.5, 2, 3; γ = 0.2, 0.5, 0.8, 0.9, 0.95; 13 weights; in `results/phase_results.json`, key `diagram`). Three regimes:

| weight | what the cheapest path does | real against frozen |
|---|---|---|
| u = 0 | stops when the slow gap reaches 0 | same exponent (first exit) |
| 0 < u < 1 | both gaps negative at the end | real smaller |
| u = 1 | both gaps negative on the way, both exactly 0 at the end | real smaller, difference close to its maximum |
| 1 < u < u*(c, γ) | the fast gap is negative on the way, both are positive again at the end ("recovery") | real smaller |
| u ≥ u*(c, γ) | both gaps stay positive: the error comes from pushing the values *up*, the fast one goes up faster | same exponent |

For c = 2: u* = 2.030, 2.117, 2.243, 2.335 for γ = 0.2, 0.5, 0.8, 0.95 (`python phase.py threshold 2`), and u* → u_c = 2 when γ → 0. u_c(c) is the weight where the frozen optimal path stops touching the boundary: u_c(1.5) = 1.797, u_c(2) = 2 exactly (the fast gap is (1 − 2z)² there), u_c(3) = 2.355, u_c(10) = 3.998. Between u_c and u* the frozen path stays inside the region and is still a local minimum for the real model, but another path that leaves the region is cheaper.

## 5. First order in γ

Take the frozen optimal path of the weight w, in the variable z = e^τ ∈ (0, 1]: P_b(z) = 1 − b λ (1+w) z / (1+b) + b λ w c z^c / (c+b), λ = 1/V. Put D_b = b ∫_0^1 z^{b−1} (−P_b(z))_+ dz and

    J(c, w) = w D_c − (1 + w) D_1.

Then K_real = K_frozen (1 − 2 ε J(c, w)) + o(ε). The reason is the usual one: at first order the change of the minimum is the change of the constraint on the old optimal path, and the max moves the end of the read-out by ε [(1+w) D_1 − w D_c]. For u = 1 this J is the J(c) of GENERAL_C.md, where its sign is proved.

Check (`python phase.py first`): 24 points, c = 1.5, 2, 3, u from 0.1 to 3, ε = 0.01: (K_F − K_R) / (2 ε K_F) and J agree to better than 1% (for example 0.06566 and 0.06597; 0.11337 and 0.11420). J > 0 for all 0 < u < u_c(c) that I computed (c from 1.05 to 10), and J = 0 for u ≥ u_c. I have a proof of the sign only at u = 1.

It is a small-γ formula. At γ = 0.2 it gives 5.7% at RR and the exact loss is 4.8% (dashed line in the middle panel); at γ = 0.8 the exact loss is 24%.

## 6. How much RR really gains

Exponent divided by the exponent of the slow learner alone, at the RR weight:

| c | frozen prediction | γ = 0.2 | γ = 0.5 | γ = 0.8 | γ = 0.9 | γ = 0.95 |
|---|---|---|---|---|---|---|
| 1.5 | 1.667 | 1.579 | 1.420 | 1.204 | 1.110 | 1.057 |
| 2 | 1.500 | 1.427 | 1.299 | 1.136 | 1.071 | 1.036 |
| 3 | 1.333 | 1.279 | 1.188 | 1.081 | 1.041 | 1.021 |

The frozen number does not depend on γ. The real one goes to 1 when γ → 1, about 1 + 0.7 (1 − γ) for c = 2. Said with step sizes: for the variance, RR with (α, 2α) is like one learner with the step 2α/3. For the probability of a wrong decision at γ = 0.8 it is like one learner with the step α / 1.136 = 0.88 α, and at γ = 0.95 with 0.965 α.

In all the cases of the grid the real exponent is largest at u = 1, like the frozen one: the best path for u = 1 ends at the corner (both gaps 0), and no weight can do better than the cost of the corner (Proposition 4 (a) of THEORY.md). So in this model the max does not move the best weight. It changes how much the best weight is worth.

## 7. Limits

- The search over paths is complete only if every optimal path belongs to the family, and my grid in κ can miss a narrow branch. The first version did miss the best path at 2 points (the cost is not continuous in κ). The checks of section 1 are the answer I have, not a proof.
- Sections 4 to 6 use Gaussian noise, i.e. the limit of a small gap compared with the noise. For the example with fair signs and r = 1 the Gaussian numbers are 0.3000 and 0.2273 instead of 0.3032 and 0.2300.
- One state, additive reward noise, exponents only (no prefactor, no bias). For the student dilemma and the Garnets the best weight was not RR (README Part 4), so "the max does not move the best weight" is a property of this model.
- The first-order formula and the sign of J for u ≠ 1 are not proved. That the cheapest RR entry is the corner is numerical (section 2 only says that the entry is on the half-line where both gaps are ≤ 0).

## 8. Run it

```bash
python phase.py check            # frozen formula
python phase.py example          # section 3
python phase.py first            # section 5
python phase.py diagram          # sections 4 and 6 (about 1 hour); python phase.py diagram 2.0 for one c
python phase.py threshold 2.0
python phase.py binary_rates && python phase.py sim
python phase_direct.py           # second method
python fig_phase.py
```
