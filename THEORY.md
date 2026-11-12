# Theory notes: when the frozen policy gives the right exponent, and when it does not

Status of this file: statements with short proofs, all of them **conditional on a large deviation principle for the stationary law** (Assumption A below, not proved yet, see section 7). The numerical checks are in `theory_checks.py`, `maxpath.py`, `maxpath_tabular.py` and in the README (Part 4). The separate [SEPARATION.md](SEPARATION.md) now gives unconditional probability-ratio bounds for a bounded additive-reward class, including moment agreement and an explicit parameter region; it does not prove Assumption A for these general propositions.

## 0. Setting and assumption

Q-learning with a constant step α, tabular, fixed behaviour (iid pairs, or one trajectory with a policy that does not depend on Q). Every state has a unique optimal action. Two models:

- **real**: the bootstrap term is γ max_a Q(s', a);
- **frozen**: the bootstrap term is γ Q(s', π*(s')).

For a path φ (in the Q-space, time unit = 1/α steps) the cost is S_m(φ) = ∫ L_m(φ_t, φ̇_t) dt, m ∈ {real, frozen}, where L_m ≥ 0 is the Legendre transform of the Hamiltonian H_m(x, p) = log Σ_z p_z exp(p · F_m(x, z)) (iid case; F is the increment for the sample z). For two learners on the same samples, F is the *joint* increment, the cost is not the sum of two costs.

**Assumption A.** For each model the stationary law satisfies P(Q ∈ B) = exp(−(inf_B V_m + o(1))/α), where V_m(x) is the smallest cost of a path from q* to x, and for the sets B used below the infimum over the interior and over the closure are the same.

## 1. One learner: first exit

Let C = { Q : Q(s, π*(s)) > Q(s, a) for all s and all a ≠ π*(s) } be the region where the whole greedy policy is right. Inside C the two algorithms do exactly the same update, because max_a Q(s, a) = Q(s, π*(s)). So L_real = L_frozen on the closure of C.

**Proposition 1.** Under Assumption A, the rate of the event "the greedy policy is wrong in at least one state" is the same for the real and for the frozen model.

*Proof.* A path from q* to the complement of C has to touch ∂C. Cut it at the first time it does. The cost does not increase (L ≥ 0), the cut path stays in the closure of C where the two costs are equal, and its end point is in the closure of the error set. So the two infima are equal. ∎

**What it does not say.** The event of my simulations is "state 1 is wrong", not "some state is wrong". Before the gap of state 1 reaches zero, another state could switch, and then the two models differ. So for one state the statement needs one more condition: the cheapest exit from C goes through the boundary of that state (then the rate of the state is the rate of the exit, in both models).

**Numerical checks on my examples** (`python theory_checks.py scope` and `scope_markov`, frozen rates):

| | most likely wrong decision | other wrong decisions | on the optimal path, the closest other decision |
|---|---|---|---|
| student dilemma, iid | state 1: 0.376 | state 3: 1.35, state 2: 2.42 | gap of state 3 goes from 16.51 to 16.11 |
| student dilemma, one trajectory (the model of README Part 4) | state 1: 0.382 | states 2 and 3 not solved (Gaussian rates 1.16 and 1.63) | gap of state 3 goes from 16.51 to 16.29 |
| Garnet 72, iid | state 3: 0.282 | state 0: 0.957; the 4 others not solved (Gaussian rates 5.2 to 84) | gap of state 2 goes from 0.392 to 0.391 |

So the existing numerical checks support the condition: the optimal path stays inside C until the end, and the other exits that could be computed are much more expensive. It is not a global certificate (some events are not solved, and the rates come from a path solver). In general `events()[0]` is the Gaussian order, it is not guaranteed to be the cheapest exit, so this check has to be done each time.

## 2. Two learners: where the argument breaks

Two learners Q₁ (step α) and Q₂ (step cα) on the same samples, and the read-out Q_w = (1 + w) Q₁ − w Q₂. The region where *both* have the right greedy policy is D = C × C. For one state and one wrong action, with the full gaps g₁, g₂, the error set of the read-out is E_w = { (1 + w) g₁ − w g₂ ≤ 0 }.

The point: **the boundary of E_w is not the boundary of D.** With w = 1, g₁ = −1, g₂ = −10 both learners are wrong and the read-out is right (2g₁ − g₂ = 8). So a path can leave D long before it reaches E_w, and after that the two models have different costs.

**Proposition 2 (decomposition).** Let A(w) be the smallest cost of a path that stays in the closure of D until it reaches E_w, V_D(z) the smallest cost from (q*, q*) to z ∈ ∂D inside D, and V_m(z, E_w) the smallest cost from z to E_w in model m. Under Assumption A and if paths can be glued at ∂D,

    I_m(w) = min { A(w), B_m(w) },      B_m(w) = inf over z ∈ ∂D of [ V_D(z) + V_m(z, E_w) ].

*Proof.* Cut any path at its first exit from D and add the two costs. ∎

So I_real(w) < I_frozen(w) if and only if B_real(w) < min{ A(w), B_frozen(w) }. Two different things are needed: the optimal path leaves D before the error (a *possible* source of mismatch), and what comes after is really cheaper in the real model. Seeing a path cross an internal boundary is not enough.

**What I have numerically.** On the student dilemma (c = 2) and on Garnet 72 the computed paths leave D, and the real cost after that is smaller: the rates go from 0.5345 to 0.4979 (smallest-variance weight) and from 0.4051 to 0.3726 (Richardson-Romberg on the Garnet). The paired simulations give the same differences (README items 16 and 17). I did not compute A(w) and B_m(w) separately.

## 3. The rate is quasi-concave in the weight

Let J(g₁, g₂) be the smallest cost to reach the gaps (g₁, g₂). It does not depend on w, and I(w) = inf { J(g) : h_w(g) ≤ 0 } with h_w(g) = (1 + w) g₁ − w g₂.

**Proposition 3.** For all w₀, w₁ and θ ∈ [0, 1], I((1 − θ) w₀ + θ w₁) ≥ min { I(w₀), I(w₁) }.

*Proof.* h_w(g) is linear in w, so h at the middle weight is a convex combination of h_{w₀}(g) and h_{w₁}(g). If it is ≤ 0, one of the two is ≤ 0. So E at the middle weight is inside E_{w₀} ∪ E_{w₁}, and the infimum over a smaller set is bigger. ∎

No convexity of J, no uniqueness of the path. Consequences: the true curve I(w) cannot have two peaks with a valley between them, which is a test for the solver (a valley means a missed branch), and the same proof works for several learners with a fixed linear read-out and for "wrong in some state". All the scans I saved pass the test (`python theory_checks.py concave`). It is for fixed c and a fixed behaviour: if c changes or if the weight is used in the behaviour, J changes.

## 4. The corner (0, 0)

**Proposition 4.** (a) For every w, I(w) ≤ J(0, 0), because (0, 0) is on the boundary of every E_w.
(b) Suppose that near w the *globally* cheapest end point g*(w) is unique, J is differentiable at g*(w), g*(w) is differentiable in w, the constraint is active and the multiplier λ is > 0. Then I′(w) = λ (g₁* − g₂*). So if I has an interior maximum at a point where all this holds, g₁* = g₂*, and with the constraint g₁* = g₂* = 0: the bound (a) is reached. This is a necessary condition for a *smooth* maximum; it says nothing when the maximum is a kink between two branches (see the counter-example).
(c) Sufficient condition: if J is convex and ∇J(0, 0) = −λ (1 + w*, −w*) with λ > 0, then I(w*) = J(0, 0). Indeed for g in E_{w*}, J(g) ≥ J(0, 0) + ∇J(0, 0) · g = J(0, 0) − λ h_{w*}(g) ≥ J(0, 0).

With the gradient (p₁, p₂) at the corner, w* = −p₂ / (p₁ + p₂) is a **candidate** weight. This is what `maxpath.py corner` computes. The multipliers alone do not exclude a cheaper end point somewhere else on the same line: the candidate is optimal, and reaches the bound, only under a global condition like (c). A linear recursion with multiplicative noise does not give a convex J for free.

**Numbers.** Frozen: J(0, 0) = 0.53829, candidate w* = 0.7235, and the scan gives 0.5383 at 0.725. Real max: J(0, 0) = 0.50574, candidate w* = 0.796, and the rate computed alone at 0.8 is 0.50574. So numerically the candidate reaches the bound in both models. This is not a proof that it does: the solver could miss a cheaper branch.

**It can fail.** A counter-example at the level of the rate function (not a Q-learning one): J = min(J₁, J₂) with J_k(g) = ½ (g − m)ᵀ Σ_k⁻¹ (g − m), m = (1, 1), Σ₁ = [[1, 1], [1, 2]], Σ₂ = [[5, 7], [7, 10]]. Then

    I(w) = min { 1 / (2 (1 + w²)),  1 / (2 (1 + (w − 2)²)) },      max over w = I(1) = 1/4,      J(0, 0) = 1/2.

At w = 1 there are two end points with the same cost, (1/2, 1) and (−1/2, −1), I has a corner there, and the best weight is far below the bound. A smooth version (soft-min with ε = 0.05) still has max I ≈ 0.285 against J(0, 0) = 0.5. So smoothness of J is not enough, uniqueness of the optimal path matters. (`python theory_checks.py counter` checks these numbers.)

## 5. To do: a model where the strict gap can be proved

The self-loop model of README item 9, with a second action of known value. Action A: stays with probability q (reward r_L) or stops (reward r_E). Action B: stops at once with reward b, so Q_B = b. Real update of Q_A on a loop: r_L + γ max(Q_A, b) − Q_A. Frozen: r_L + γ Q_A − Q_A. Choose Q_A* = (q r_L + (1 − q) r_E) / (1 − γq) > b and "staying is bad". With two learners the system has 2 dimensions, the internal boundaries are Q₁ = b and Q₂ = b, the error set is (1 + w)(Q₁ − b) − w (Q₂ − b) ≤ 0.

Plan for a proof of I_real(w) < I_frozen(w):
- upper bound for the real model: one explicit common controlled path. With the actual IID clock of `toy2d.py`, the three outcomes are loop, exit, and B sampled, of baseline probabilities p0 = (q/2,(1-q)/2,1/2); the entropy cost is U = ∫ sum_j ν_j log(ν_j/p0_j) dt. A conditional binary entropy formula applies only after explicitly changing to the A-update clock;
- lower bound for the frozen model: a function W with W(q*, q*) = 0 and H_frozen(x, ∇W(x)) ≤ 0, then L_frozen(x, v) ≥ ∇W(x) · v and I_frozen(w) ≥ inf over E_w of W;
- if inf W > U the gap is strict, and it stays strict on a range of parameters.

This is stronger than the difference of two numerical solutions, because it excludes a cheaper frozen path that the solver did not find. The global frozen inequality is not done: `lower_bound_frozen` checks a grid, not the entire region. The exact-q* upper-path replay is now numerically feasible: `python toy2d.py replay` strengthens the log tilt and charges its full KL cost; the saved RR path reaches gap -.005 at cost .4401724. This is still a numerical candidate, not an interval certificate.

For a proof that does not require this random-transition subsolution, see [SEPARATION.md](SEPARATION.md). It uses additive finite-support rewards and proves stationary probability bounds directly by contraction, a Chernoff upper bound and a common finite-time change of measure. Its binary example gives a ratio exponent greater than .025 against frozen RR and a real single learner with matched leading variance. An explicit region, 0 < gamma <= 1/50 and 0 < (gap/noise-scale)^2 <= gamma/16, gives the lower bound gamma*(gap/noise-scale)^2/20. These are bounds on liminf alpha*log(probability ratio), not exact rate values.

## 6. What is only numerical for now

- the rates with the real max (temperature continuation, README item 15);
- that the bound of Proposition 4 is reached in the student dilemma and on Garnet 72;
- the conditions of Proposition 4 (b) and (c).

## 7. To do: Assumption A

For the iid model: (1) invariant region, stationary law and global stability of the mean ODE from the discount, bounded rewards and positive sampling probabilities; (2) finite-time path large deviations for the joint recursion with the shared noise (the Hamiltonian is the log of Σ_z p_z exp(p · F(x, z)) with the joint increment F); (3) from finite time to the stationary law with return times to a neighbourhood of q* (Freidlin-Wentzell); (4) same infimum on the interior and on the closure of the error half-spaces. The real max is continuous and Lipschitz, so (2) does not need it to be differentiable. The temperature in my code is only a numerical tool. The closest existing results are Azizian et al. 2024 for SGD and the classical theory (Freidlin-Wentzell, Dupuis-Kushner); their assumptions have to be checked one by one for this recursion.

