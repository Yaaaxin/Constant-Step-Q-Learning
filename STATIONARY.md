# The stationary error exponent is the variational value, and its first order in γ

Proof draft, 12 November 2026, evening. Same one-state model as [SEPARATION.md](SEPARATION.md) and [PHASE.md](PHASE.md), any weight w, real and frozen algorithm.

Until now every theorem in this repository was one-sided on the real model: a lower bound on the real error probability by a change of measure (SEPARATION.md section 4), and Chernoff upper bounds on the frozen one. Here I prove the two-sided statement: the limit of α log p exists and is minus the value of the control problem (Theorem A). Then the first-order expansion of PHASE.md section 5 becomes a statement about probabilities, with a matching lower bound and an O(ε²) remainder (Theorem B).

**Status.** Paper proof. One independent review (a reader who did not see how it was written, 12 Nov night): it found one error (Remark B.2 claimed too much uniformity in a, corrected below) and three gaps (non-integer number of steps in Mogulskii, the limit at −∞ in Lemma 3.5, the duality claim of section 5), all filled now. Not yet read by a probabilist. The finite-window part uses three standard theorems that I cite and do not prove again; the theorem numbers have now been checked against the corrected second-edition text (see paper/REVIEW.md). A separate independent pass makes the discount assumption explicit and restricts the ratio formula to finite rates. The numerical checks of section 6 only test the lemmas, they prove nothing.

## 0. Model and assumptions

Normalised gaps g = (g_1, g_c), equilibrium q* = (1, 1), a = 1 − γ. The learner b ∈ {1, c} has step bα and both learners receive the same normalised input ξ_k = Z_k / r at step k:

$$
g_b \leftarrow g_b + b\alpha\,[F_m(g_b) + \xi_k],\qquad F_F(g) = a(1-g),\qquad F_R(g) = a(1-g) + \gamma(-g)_+ .
$$

F_R is the real map of SEPARATION.md written in another way: for g ≥ 0 it is a − g + γg, for g < 0 it is a − g. Two facts are used all the time:

- F_m(g) = −λ_m(g)(g − 1) with λ_m(g) ∈ [a, 1] (for g < 0, λ_R(g) = (a − g)/(1 − g));
- |F_m(g) − F_m(g′)| ≤ |g − g′|.

Read-out h(g) = (1 + w)g_1 − w g_c with w ∈ ℝ fixed, ℓ = |1 + w| + |w| its Lipschitz constant for the ∞-norm. Error set {h < 0}. p_m^α = π_m^α(h < 0), where π_m^α is the stationary law.

**Assumptions.**
- (A0) 0 ≤ γ < 1, so a = 1 − γ ∈ (0, 1].
- (A1) The ξ_k are IID, E ξ = 0, Var ξ > 0, and Λ(θ) = log E e^{θξ} is finite for **all** real θ.
- (A2) c > 1. (The proofs also use cα ≤ 1; this is a condition on α, true for all small α, not on the model.)

(A1) holds for the bounded noises of SEPARATION.md (binary, 65 atoms) and for Gaussian rewards. Λ* is the Legendre transform of Λ.

**The control problem.** For T > 0 let C_0[0, T] be the continuous ζ with ζ(0) = 0. For x ∈ ℝ² and ζ ∈ C_0[0, T], Ψ^m_x(ζ) is the solution of the integral equation

$$
\varphi_b(t) = x_b + \int_0^t bF_m(\varphi_b(s))\,ds + b\,\zeta(t),\qquad b\in\{1,c\}.
$$

The same ζ enters both learners: this is the shared noise, and it is paid once. The cost is J_T(ζ) = ∫_0^T Λ*(ζ̇(t)) dt if ζ is absolutely continuous, +∞ otherwise. The quasipotential and the value are

$$
S_m(y) = \inf\{J_T(\zeta) : T>0,\ \Psi^m_{q^*}(\zeta)(T) = y\},\qquad V_m = \inf\{S_m(y) : h(y)\le 0\}.
$$

**Theorem A.** Under (A0)–(A2), for m ∈ {R, F},

$$
\lim_{\alpha\downarrow0}\alpha\log p^\alpha_m = -V_m \quad(\text{with } -\infty \text{ when } V_m=\infty),\qquad\text{and}\qquad V_m=\inf\{S_m(y): h(y)<0\}.
$$

When both V_F and V_R are finite, the probability-ratio exponent exists and equals V_F − V_R. If both rates are infinite, this subtraction and the probability ratio need not be defined. The certificate of PHASE.md section 3.1 says V_F − V_R > 0.07315 in the binary example; the path search of PHASE.md gives 0.0732 for it, but that number is still not certified.

The proof has three parts: a large deviation principle on a fixed window (section 1), an exact sandwich of the stationary probability between two window probabilities (section 2), and the limit of the window values (section 3).

## 1. A fixed window

**Lemma 1.1 (the integral equation).** For every x and ζ ∈ C_0[0, T] there is a unique solution, and

$$
\|\Psi_x(\zeta) - \Psi_{x'}(\zeta')\|_\infty \le e^{cT}\big(|x-x'|_\infty + c\,\|\zeta-\zeta'\|_\infty\big).
$$

For a fixed ζ, the end map x ↦ Ψ_x(ζ)(T) is a homeomorphism of ℝ², and its inverse is also e^{cT}-Lipschitz.

*Proof.* χ = φ − bζ solves χ̇_b = bF(χ_b + bζ), a Carathéodory equation whose right side is continuous in t and c-Lipschitz in χ. This gives existence and uniqueness forward and backward in time, so the end map is a bijection. Gronwall gives both estimates. ∎

This needs no derivative of the max and no continuity of the control in a strong topology.

**Lemma 1.2 (the chain is close to the integral equation).** Start the chain at q*. Let X^α be the polygonal interpolation of X_k at t_k = kα, and ζ^α the polygonal function with ζ^α(t_k) = α Σ_{j<k} ξ_j. Then for t ≤ T,

$$
|X^\alpha(t) - \Psi_{q^*}(\zeta^\alpha)(t)|_\infty \le C_T\,\alpha\,\max_{k\le T/\alpha}|\xi_k|,\qquad C_T = c^2\,\big(c(T+1)+1\big)\,T\,e^{cT}.
$$

*Proof.* On [t_k, t_{k+1}] both have the same slope of noise ξ_k, so e = X^α − φ satisfies ė_b = b[F(X_k) − F(φ_b)], hence |ė| ≤ c|e| + c|X^α(t) − X_k| ≤ c|e| + c²α(|F(X_k)| + |ξ_k|). The one-step inequality |g′ − 1| ≤ (1 − bαa)|g − 1| + bα|ξ| of the proof of Lemma 2.2 (it uses cα ≤ 1) gives |X_k − q*| ≤ cα Σ_{j<k} |ξ_j| ≤ c(T + 1) max|ξ|, and |F(g)| ≤ |g − 1|. Gronwall. ∎

**Lemma 1.3 (finite-window LDP).** For fixed T, the paths X^α on [0, T] started at q* satisfy the LDP in C([0, T]; ℝ²) with the sup norm, speed 1/α and good rate function

$$
I_T(\varphi) = \inf\{J_T(\zeta) : \Psi_{q^*}(\zeta) = \varphi\}.
$$

*Proof.* (i) Mogulskii's theorem for the polygonal partial sums ζ^α, in the sup norm, which needs exactly Λ finite everywhere (Dembo–Zeitouni, Theorem 5.1.2 and Lemma 5.1.4). The theorem is for an integer number n of steps on [0, 1], and here α runs over a continuum. Take n = ⌊T/α⌋ + 1 and T_α = nα ∈ (T, T + α]. Then ζ^α(t) = T_α Z̃_n(t/T_α) with Z̃_n the polygonal process of Dembo–Zeitouni, and on [0, T] the difference between T_α Z̃_n(·/T_α) and T Z̃_n(·/T) is at most α‖Z̃_n‖_∞ + T max|ξ|/n, which is super-exponentially small as in (iii). Since nα → T, the speed n and the speed 1/α differ by a factor that goes to T. The rate is J_T. (ii) The contraction principle (Theorem 4.2.1) with the continuous map Ψ_{q*} of Lemma 1.1. (iii) Exponential equivalence (Theorem 4.2.13): by Lemma 1.2 it is enough that α max_{k≤T/α}|ξ_k| is super-exponentially small, and for every θ > 0

$$
\alpha\log P\big(\alpha\max_{k\le T/\alpha}|\xi_k|>\eta\big)\le \alpha\log\big[(T/\alpha+1)(e^{\Lambda(\theta)}+e^{\Lambda(-\theta)})\big]-\theta\eta\ \longrightarrow\ -\theta\eta. \qquad ∎
$$

For the end point I use N = ⌊T/α⌋ steps. X_N and X^α(T) differ by at most one increment, cα(|F(X_N)| + |ξ_N|), which is super-exponentially small in the same way. Write

$$
V_T(\delta) = \inf\{I_T(\varphi): h(\varphi(T))\le\delta\},\qquad V^o_T(\delta) = \inf\{I_T(\varphi): h(\varphi(T))<\delta\}.
$$

Then for every fixed T, for δ > 0 in the first one and δ < 0 in the second one (for the first one, h(X_N) ≤ δ forces h(X^α(T)) ≤ 2δ unless the two end points are more than δ/ℓ apart; the second one is the same with 3δ/2):

$$
\limsup_{\alpha\downarrow0}\alpha\log P_{q^*}(h(X_N)\le\delta)\le -V_T(2\delta),\qquad
\liminf_{\alpha\downarrow0}\alpha\log P_{q^*}(h(X_N)<\delta)\ge -V^o_T(3\delta/2)\quad(\delta<0).
$$

## 2. The stationary probability between two window probabilities

**Lemma 2.1 (contraction).** With the same input, |g′ − g̃′| ≤ (1 − bαa)|g − g̃| for each learner, real or frozen. So two chains started at x and y and driven by the same inputs satisfy |X_N(x) − X_N(y)|_∞ ≤ (1 − αa)^N |x − y|_∞ ≤ e^{a} e^{−aT}|x − y|_∞.

*Proof.* The difference quotients of F_m are in [−1, −a] (F_R has slope −a above 0 and −1 below 0). So the difference quotients of g ↦ g + bα[F(g) + ξ] are in [1 − bα, 1 − bαa] ⊂ [0, 1 − bαa] when bα ≤ 1. ∎

**Lemma 2.2 (tail of the stationary law).** Let Λ_+(s) = log E e^{s|ξ|} (finite by (A1)). Then

$$
\limsup_{\alpha\downarrow0}\alpha\log\pi^\alpha_m(|X-q^*|_\infty>R)\le-\kappa(R),\qquad \kappa(R)=\sup_{\theta>0}\big[\theta R-\Lambda_+(c\theta)/a\big]\ \xrightarrow[R\to\infty]{}\ \infty.
$$

For bounded noise π^α_m is carried by |X − q*| ≤ sup|ξ|/a and the tail is 0 for large R.

*Proof.* g′ − 1 = (1 − bαλ)(g − 1) + bαξ, so |g′ − 1| ≤ (1 − bαa)|g − 1| + bα|ξ|. Coupling from the past gives, under π^α, |X_b − 1| ≤ Σ_{j≥0}(1 − bαa)^j bα|ξ_j| for IID ξ_j. By Chebyshev with e^{θ(·)/α}, and since Λ_+ is convex with Λ_+(0) = 0 (so Λ_+(s) ≤ (s/S)Λ_+(S) for s ≤ S),

$$
\alpha\log P\Big(\textstyle\sum_j(1-b\alpha a)^jb\alpha|\xi_j|>R\Big)\le-\theta R+\alpha\sum_j\Lambda_+\big(\theta b(1-b\alpha a)^j\big)\le-\theta R+\frac{\Lambda_+(\theta b)}{ba}.
$$

Use b ≤ c and take the two learners together (a factor 2, nothing at this scale). ∎

**Proposition 2.3 (sandwich).** For T, R > 0, N = ⌊T/α⌋ and δ = ℓe^{a}e^{−aT}R,

$$
P_{q^*}(h(X_N)<-\delta)\cdot\pi^\alpha(|X-q^*|_\infty\le R)\ \le\ p^\alpha\ \le\ P_{q^*}(h(X_N)\le\delta)+\pi^\alpha(|X-q^*|_\infty>R).
$$

*Proof.* Take x with law π^α, independent of ξ_0, …, ξ_{N−1}. Then X_N(x) has law π^α, and by Lemma 2.1, |h(X_N(x)) − h(X_N(q*))| ≤ δ on {|x − q*| ≤ R}. For the left side, use the independence of x and the inputs. ∎

This holds for every α, not only in the limit. It is why no Freidlin–Wentzell argument with return times is needed: the contraction does that job exactly.

**Proof of Theorem A from Proposition 3.4.** From Lemma 1.3 and Proposition 2.3, for all T and R,

$$
\limsup\alpha\log p^\alpha\le\max\{-V_T(2\delta_{T,R}),\,-\kappa(R)\},\qquad \liminf\alpha\log p^\alpha\ge -V^o_T(-3\delta_{T,R}/2),
$$

because π^α(|X − q*| ≤ R) → 1 once κ(R) > 0. Order of the limits: first α → 0, then T → ∞ with R fixed, then R → ∞. Proposition 3.4 (a) gives liminf_T V_T(2δ_{T,R}) ≥ V, so the upper bound is −min{V, κ(R)}, and R → ∞ gives −V. Proposition 3.4 (b) gives limsup_T V^o_T(−3δ_{T,R}/2) ≤ V. ∎

## 3. From windows to the quasipotential

This is the part that cannot be one sentence. The difficulty is that the window values V_T decrease with T, and the infimum over all T need not be lower semicontinuous for free.

**Lemma 3.1 (a priori bounds).** Let φ = Ψ_x(ζ) with v = ζ̇ and J_T(ζ) ≤ M. Then for almost every t, d/dt |φ_b − 1| ≤ −ab|φ_b − 1| + b|v|. Put κ_1(ρ) = inf_{|v|≥ρ} Λ*(v)/|v|; it is > 0 because Λ* is convex, Λ*(0) = 0 and Λ* > 0 away from 0. Then:

1. sup_t |φ_b(t) − 1| ≤ |x_b − 1| + ρ/a + cM/κ_1(ρ) for every ρ > 0;
2. if |φ(t) − q*|_∞ ≥ η for all t in an interval [s, s + τ], then

$$
\tau\le\frac{2}{a\eta}\Big(W(s)+\frac{2M}{\kappa_1(a\eta/4)}\Big),\qquad W=\sum_b|\varphi_b-1|/b .
$$

*Proof.* The first inequality comes from F(g) = −λ(g − 1) with λ ≥ a. Split |v| ≤ ρ + |v|1{|v|≥ρ} and use |v|1{|v|≥ρ} ≤ Λ*(v)/κ_1(ρ). For (1), integrate with the factor e^{abt}. For (2), dW/dt ≤ −aΣ_b|φ_b − 1| + 2|v| ≤ −aη + 2ρ + 2|v|1{|v|≥ρ} with ρ = aη/4; integrate on [s, s + τ] and use W ≥ 0. ∎

This bound uses only the L¹ size of the large part of the control, so it works for every Λ finite everywhere; it does not assume that the cost controls the L² norm.

**Lemma 3.2 (exact local controllability; here c ≠ 1 is used).** There are r_1, C_1 > 0 such that every y with |y − q*|_∞ ≤ r_1 is the end point at time 1 of a path Ψ_{q*}(ζ) (real or frozen) with J_1(ζ) ≤ C_1|y − q*|².

*Proof.* While both gaps stay ≥ 0, F_R = F_F = a(1 − g), so z = φ − q* follows the linear system ż = Az + Bv, A = −a diag(1, c), B = (1, c)ᵀ. det[B, AB] = ac(1 − c) ≠ 0, so the Gramian 𝒢 = ∫_0^1 e^{As}BBᵀe^{Aᵀs} ds is invertible. The control v(s) = Bᵀe^{Aᵀ(1−s)}𝒢^{−1}(y − q*) gives sup|v| ≤ C_2|y − q*| and sup|z| ≤ C_3|y − q*|. Since Λ is smooth with Λ″(0) = Var ξ, there is v_0 > 0 with Λ*(v) ≤ v²/Var ξ for |v| ≤ v_0. Take r_1 = min(1/C_3, v_0/C_2): the path stays where both gaps are ≥ 0 and the cost is at most C_2²|y − q*|²/Var ξ, so C_1 = C_2²/Var ξ. ∎

For c = 1 the two learners are the same and the reachable set near q* is the diagonal. So this is the exact place where two different step sizes give back local reachability, even though the noise has only one dimension.

**Lemma 3.3 (closed and open value are the same).** If V < ∞, then for every ε′ > 0 there are T and ζ with h(Ψ_{q*}(ζ)(T)) < 0 and J_T(ζ) ≤ V + ε′.

*Proof (move the start point).* Take ζ on [0, T] with J_T(ζ) ≤ V + ε′/2 and y = Ψ_{q*}(ζ)(T), h(y) ≤ 0. h is linear and not constant, so y_η = y − η∇h has h(y_η) = h(y) − η|∇h|² < 0, and |y_η − y|_∞ ≤ ηℓ. By Lemma 1.1 the point x_η with Ψ_{x_η}(ζ)(T) = y_η satisfies |x_η − q*|_∞ ≤ e^{cT}ηℓ. For η small, Lemma 3.2 brings q* to x_η in time 1 at cost ≤ C_1e^{2cT}η²ℓ². Then use ζ unchanged: the path ends exactly at y_η, after time T + 1. ∎

This needs no margin at the end, does not need to know where the optimum is, and works for every weight. It also avoids the problem of "pushing the control a bit more" when a bounded control is already close to the edge of the mean range. (For RR there is also the direct argument with PHASE.md section 2; it is not needed.)

**Proposition 3.4.** Let T_n → ∞ and δ_n → 0.
- (a) liminf_n V_{T_n}(δ_n) ≥ V.
- (b) limsup_n V^o_{T_n}(−δ_n) ≤ V.

*Proof of (a).* Assume the liminf is M < ∞ (otherwise there is nothing to prove) and pass to a subsequence with paths φ_n = Ψ_{q*}(ζ_n), h(φ_n(T_n)) ≤ δ_n, J_{T_n}(ζ_n) ≤ V_{T_n}(δ_n) + 1/n ≤ M + 1. Fix η ∈ (0, r_1]. Let σ_n be the **last** time with |φ_n − q*|_∞ ≤ η. After σ_n the path stays outside the ball, so by Lemma 3.1 (2), with W(σ_n) ≤ 2η,

$$
T_n-\sigma_n\le t_\eta=\frac{2}{a\eta}\Big(2\eta+\frac{2(M+1)}{\kappa_1(a\eta/4)}\Big).
$$

Replace the part before σ_n by the path of Lemma 3.2 from q* to φ_n(σ_n) (cost ≤ C_1η²), keep the increments of ζ_n on [σ_n, T_n], and put a rest at q* in front so that every new path has the same length T̄ = 1 + t_η. The new path ends at φ_n(T_n) and costs at most J_{T_n}(ζ_n) + C_1η². Now the window is fixed: the sublevel sets of J_{T̄} are compact in the sup norm, so a subsequence of the new drivers converges uniformly to some ζ with J_{T̄}(ζ) ≤ M + C_1η² (lower semicontinuity), and by Lemma 1.1 the end points converge, so h(Ψ_{q*}(ζ)(T̄)) ≤ 0. Hence V ≤ M + C_1η². Let η → 0. ∎

*Proof of (b).* Lemma 3.3 gives a path of some length T with h(end) = −η′ < 0 and cost ≤ V + ε′. For n large, T_n ≥ T and δ_n < η′; put a rest at q* in front. So V^o_{T_n}(−δ_n) ≤ V + ε′. ∎

Order of the limits in (a): for a fixed η, compactness and the limit in n; then η → 0. If V = ∞ the proof of (a) shows that V_{T_n}(δ_n) → ∞, which gives the −∞ case of Theorem A.

**Lemma 3.5 (infinite horizon).** For a control v on (−∞, 0] with ∫Λ*(v) < ∞ there is a unique solution of ġ_b = b[F_m(g_b) + v] with g(t) → q* as t → −∞, and

$$
V_m = \inf\Big\{\int_{-\infty}^0\Lambda^*(v(t))\,dt:\ h(g^{m,v}(0))\le0\Big\}.
$$

*Proof.* Two solutions with the same v get closer at rate a (same computation as Lemma 2.1), and by Lemma 3.1 (1) the solutions started at q* at time −n stay in a fixed ball; so they form a Cauchy sequence, and the limit is a solution. It tends to q* at −∞: the bound of Lemma 3.1 (1) applied from time −∞ gives |g_b(t) − 1| ≤ ρ/a + c∫_{−∞}^t Λ*(v)/κ_1(ρ), which goes to ρ/a when t → −∞, and ρ > 0 is arbitrary. Uniqueness: two such solutions get closer at rate a and are equal at −∞. A finite path is a control that is 0 before its start, so "≥" holds. Conversely, cut a control v at −n (put 0 before). The end point moves by at most e^{−an} times a fixed bound, the cost does not increase, and Proposition 3.4 (a) with δ_n = ℓe^{−an}·const gives "≤". ∎

## 4. First order in γ (Gaussian noise)

Take ξ ~ N(0, 1/r²), so Λ*(v) = r²v²/2. With the time τ = at, the control u = v/a and ε = γ/a = γ/(1 − γ), Lemma 3.5 becomes V_m = a r² K_m with

$$
K_m(\varepsilon)=\inf\Big\{\tfrac12\|u\|^2:\ h(g^{u}(0))\le0\Big\},\qquad \frac{dg_b}{d\tau}=b\,[\,1-g_b+\varepsilon(-g_b)_++u\,],
$$

‖·‖ the norm of L²(−∞, 0], and ε = 0 for the frozen model. These are the K of PHASE.md.

**Frozen problem.** g⁰_b(τ) = 1 + ∫_{−∞}^τ b e^{−b(τ−s)}u(s) ds, so h(g⁰(0)) = 1 + ⟨k, u⟩ with

$$
k(s)=(1+w)e^{s}-wc\,e^{cs},\qquad V=\|k\|^2=\frac{(1+w)^2}2-\frac{2w(1+w)c}{1+c}+\frac{w^2c}2,\qquad K_F=\frac1{2V},\qquad u^*=-k/V.
$$

**The two correction terms**, both on the **frozen** path, so that they do not depend on ε:

$$
D_b(u)=\int_{-\infty}^0 b\,e^{bs}\,\big(-g^0_b(s)\big)_+\,ds,\qquad \Delta(u)=(1+w)D_1(u)-wD_c(u),\qquad J(c,w)=-\Delta(u^*).
$$

With z = e^s, g⁰_b(u*)(s) = P_b(z) and D_b(u*) = b∫_0^1 z^{b−1}(−P_b(z))_+ dz, so this J is exactly the J of PHASE.md section 5 (and of GENERAL_C.md at u = 1).

**Theorem B.** Let 𝒦 be a compact subset of (1, ∞) × ℝ. There are ε_0 > 0 and C < ∞ such that for all (c, w) ∈ 𝒦 and 0 ≤ ε ≤ ε_0,

$$
\big|K_R(\varepsilon)-K_F\,(1-2\varepsilon J(c,w))\big|\le C\varepsilon^2 .
$$

With Theorem A, for Gaussian rewards and fixed (γ, r),

$$
\lim_{\alpha\downarrow0}\alpha\log\frac{p^\alpha_R}{p^\alpha_F}=ar^2\,\big(K_F-K_R(\varepsilon)\big)=2\,ar^2\,\varepsilon\,J(c,w)\,K_F+O(ar^2\varepsilon^2).
$$

The compact set is there on purpose: the RR weight w = 1/(c − 1) leaves every compact set when c ↓ 1, so the statement says nothing uniform about RR with c close to 1.

*Proof.* Fix the cost ball ‖u‖ ≤ β, β² = 2K_F + 2. The upper bound of Step 3 shows that K_R ≤ K_F + 1/2 for ε small, so all nearly optimal controls are in this ball.

*Step 1 (real path).* For ε < 1 the real path is g = g⁰ + d with

$$
d_b(\tau)=\varepsilon\int_{-\infty}^\tau b\,e^{-b(\tau-s)}\big(-g^0_b(s)-d_b(s)\big)_+ds ,
$$

a fixed point of a map that is an ε-contraction in the sup norm. d ≥ 0, so (−g_b)_+ ≤ (−g⁰_b)_+ ≤ ρ_b(u) := sup(−g⁰_b)_+, and ‖d_b‖_∞ ≤ ερ_b(u).

*Step 2 (bounds on the ball).* By Cauchy–Schwarz, |g⁰_b(τ) − 1| ≤ √(b/2)‖u‖. Hence ρ_b ≤ √(c/2)β, and, since (·)_+ is 1-Lipschitz and ∫be^{bs} ds = 1,

$$
|D_b(u)-D_b(u')|\le\sqrt{b/2}\,\|u-u'\|,\qquad |d_b(0)-\varepsilon D_b(u)|\le\varepsilon\|d_b\|_\infty\le\varepsilon^2\rho_b(u).
$$

So h(g(0)) = 1 + ⟨k, u⟩ + εΔ(u) + R_ε(u) with |R_ε(u)| ≤ C_Rε² and |Δ(u) − Δ(u′)| ≤ L‖u − u′‖, where

$$
C_R=(|1+w|+|w|)\sqrt{c/2}\,\beta,\qquad L=|1+w|/\sqrt2+|w|\sqrt{c/2}.
$$

*Step 3 (upper bound).* Take u_t = t u* with t = 1 + εΔ(u*) + Mε², M = 2(L‖u*‖|Δ(u*)| + C_R) + 1. Since ⟨k, u*⟩ = −1,

$$
h(g(0))\le -\varepsilon\Delta(u^*)-M\varepsilon^2+\varepsilon\Delta(u^*)+\varepsilon L|t-1|\,\|u^*\|+C_R\varepsilon^2
\le\varepsilon^2\big(-M+L\|u^*\|\,|\Delta(u^*)|+C_R+L\|u^*\|M\varepsilon\big)<0
$$

for ε ≤ 1/(4L‖u*‖) (and ε small enough that u_t is in the ball). So K_R ≤ t²K_F = K_F + εΔ(u*)/V + O(ε²), because 2K_F = 1/V.

*Step 4 (lower bound).* Let u be feasible for the real problem, in the ball, and write u = u* + v. Then ½‖u‖² = K_F − ⟨k, v⟩/V + ½‖v‖². Feasibility gives ⟨k, v⟩ ≤ −εΔ(u) − R_ε(u) ≤ −εΔ(u*) + εL‖v‖ + C_Rε². So

$$
\tfrac12\|u\|^2\ \ge\ K_F+\frac{\varepsilon\Delta(u^*)}V-\frac{\varepsilon L\|v\|}V+\tfrac12\|v\|^2-\frac{C_R\varepsilon^2}V
\ \ge\ K_F+\frac{\varepsilon\Delta(u^*)}V-\varepsilon^2\Big(\frac{L^2}{2V^2}+\frac{C_R}V\Big).
$$

The quadratic term absorbs εL‖v‖ into ε²: no transversality and no differentiability of D are needed.

Steps 3 and 4 give K_R = K_F + εΔ(u*)/V + O(ε²) = K_F(1 − 2εJ) + O(ε²). V, ‖u*‖ = V^{−1/2}, Δ(u*), L and C_R are continuous in (c, w) and V > 0 on 𝒦, so ε_0 and C are uniform on 𝒦. ∎

**Remark B.1 (what it says about u_c < u\*).** Here u = w(c − 1) > 0. That the weights for which the frozen optimal path makes a gap negative form an interval (0, u_c) is only checked numerically (c = 1.2, 1.5, 2, 3, 10); for w < 0 the frozen path also goes below 0. For u ≥ u_c the frozen optimal path never makes a gap negative, so D_b(u*) = 0, J = 0 and |K_F − K_R| ≤ Cε². So at small γ, the gap between u_c and u* of PHASE.md is a second-order effect. A loss of size O(ε²) and a threshold that moves by O(ε) do not contradict each other. Below u_c the first-order term has the sign of J; this sign is proved only at u = 1 (GENERAL_C.md).

**Remark B.2 (other noise laws).** The same proof works when ½u² is replaced by a cost ℓ(u) with ℓ(0) = ℓ′(0) = 0 and ℓ″ ≥ μ > 0 on its domain, if two things hold for the frozen problem:

- (H1) It has an optimal control u* and a finite KKT multiplier θ* > 0, with ℓ′(u*(s)) = −θ*k(s) and ⟨k, u*⟩ = −1.
- (H2) sup|u*| is at a positive distance from the edge of the domain of ℓ, and ℓ″ ≤ μ′ on a neighbourhood of the range of u*.

Strong convexity gives the lower bound: ∫ℓ(u* + v) ≥ K_F − θ*⟨k, v⟩ + (μ/2)‖v‖², and the same completion of the square works with 1/V replaced by θ*. (H2) gives the upper bound: ∫ℓ(tu*) = K_F + (t − 1)θ* + O((t − 1)²), because ∫ℓ′(u*)u* = −θ*⟨k, u*⟩ = θ*. The result is K_R = K_F + εθ*Δ(u*) + O(ε²).

*Scaling for the binary noise.* ξ = ±1/r, so v ∈ [−1/r, 1/r] and Λ*(v) = D(rv), with D(m) the Bernoulli entropy of SEPARATION.md (D(±1) = log 2 is finite, so the domain is closed). In the time τ with u = v/a, the cost is ∫ℓ(u) dτ with ℓ(u) = D(ρu)/a and ρ = ar. Its domain is |u| ≤ 1/ρ, and ℓ″(u) = ρ²/(a(1 − ρ²u²)) ≥ ρ²/a inside. A control that stays at the edge for an infinite time has infinite cost, so the frozen problem has a finite value iff ∫|k| > ρ (strict). In that case u*(s) = −tanh(θ′k(s))/ρ for some finite θ′ > 0, so sup|u*| = tanh(θ′‖k‖_∞)/ρ < 1/ρ, and (H1)–(H2) hold.

Here the frozen problem depends on a (through ℓ), so the statement is about K_F − K_R **at a fixed a**. The constants are uniform for a in a compact subset of {a ∈ (0, 1] : ar < ∫|k|}, and not beyond: when ar ↑ ∫|k|, θ′ → ∞, u* goes to the edge of the domain, (H2) fails and K_F → ∞. For 0 ≤ u ≤ 1 and w ≥ 0, k ≥ 0 and ∫|k| = 1, so the condition is ar < 1. So the statement can be used along the physical relation ε = (1 − a)/a, a → 1, only when r < ∫|k| (r < 1 for these weights). **The binary example of SEPARATION.md and PHASE.md has r = 1 and is not covered when γ → 0**: there the frozen exponent itself blows up (RR, c = 2: K_F = 0.303, 1.53, 1.98, 2.42 for a = 0.2, 0.8, 0.9, 0.95). For this example Remark B.2 only gives the expansion at a fixed a, with ε as a free parameter of the control problem.

## 5. Scope and what changes in the other files

- **Covered:** one state, two learners with steps α and cα (c > 1), any fixed weight, real and frozen, IID additive noise with Λ finite everywhere: the binary and 65-atom examples of SEPARATION.md and PHASE.md, and Gaussian rewards.
- **Not covered:** the asynchronous model (the noise selects a coordinate, it is not one additive input), random transitions, and the two-state model of TWO_STATE.md. For the synchronous two-state model the same plan should work (two inputs, Mogulskii in ℝ², contraction in the sup norm across states, a Kalman rank condition for four coordinates), but I did not write it. For these models the one-sided lemma of SEPARATION.md section 4 is still what we have.
- **PHASE.md:** the rate curves are now numerical values of a proved formula. They are still not certified, because the path search could miss a branch. In the binary example, 0.07315 < V_F − V_R, and the computed value is 0.0732.
- **Frozen value in closed form:** for the frozen model V_F = sup_{θ≥0}[θ − ∫_0^∞Λ(−θk(t)) dt], with k(t) = (1 + w)e^{−at} − wc e^{−act} the frozen kernel in the time t. By Lemma 3.5 the frozen problem is to minimise the convex functional ∫Λ*(v) under the one linear constraint 1 + ∫k v ≤ 0. Weak duality is the pointwise inequality Λ*(v) + θkv ≥ −Λ(−θk); there is no duality gap because Lemma 3.3 gives a strictly feasible control with finite cost (Slater's condition), and the infimum of the Lagrangian is taken pointwise, v(t) = Λ′(−θk(t)), which is continuous in t (no measurable selection problem). For the binary example this is 0.3031547, and the certified Chernoff bound 0.3031531 is just below it.

## 6. Numerical checks

`python stationary_checks.py` (results in `results/stationary_checks.json`), and fast tests in `test_stationary.py`.

| Statement | Check | Result |
|---|---|---|
| Lemma 3.2 | det[B, AB] against ac(1 − c), smallest eigenvalue of the Gramian, a ∈ {0.05, 0.2, 0.5, 1}, c ∈ {1, 1.01, 1.5, 2, 5} | determinant exact; Gramian singular only for c = 1, and almost singular for c = 1.01 (1e-8 to 1e-6): the constant C_1 blows up when c ↓ 1 |
| Lemma 2.1 | slopes of the real and frozen maps, 3.6 million random pairs, cα ≤ 1 | largest ratio to 1 − bαa: 1 + 1.3e-9 (rounding) |
| Lemma 2.2 | κ(R) for Gaussian inputs, a = 0.2, c = 2, r = 1 | positive for R > 7.98, κ(20) = 6.7, κ(40) = 36.5, grows like 0.025 R². The bound ignores cancellations, so it is only useful far in the tail, which is all the proof needs |
| Proposition 2.3 | binary example, α = 0.1, T = 50, 200 000 runs: one chain from an almost stationary x and one from q*, same inputs | largest \|h(X_N(x)) − h(X_N(q*))\| / (ℓe^{a}e^{−aT}\|x − q*\|) = 0.49 ≤ 1; on the same runs 0.018420 ≤ 0.018530 ≤ 0.018670 |
| D_b(u*) on the frozen path | direct quadrature of the convolution against phase.D_first (z = e^s), 5 cases | same to 8 digits; D_1 = 1/24, D_2 = 16/81 for RR, c = 2 |
| Remark B.2 (binary scaling) | value of the τ-time problem with ℓ(u) = D(ρu)/a and u* = −tanh(θ′k)/ρ, against the Chernoff formula in the time t | both 0.3031547 (test) |
| Theorem B | (K_R − K_F(1 − 2εJ))/ε² for ε = 0.04, 0.02, 0.01, 0.005, path search of phase.py | c = 2, u = 1: 0.2414, 0.2450, 0.2469, 0.2479. c = 2, u = 0.5: 0.0834 → 0.0845. c = 3, u = 1.5: 0.1790 → 0.1839. c = 1.5, u = 1.9 (above u_c = 1.797): K_R = K_F exactly for all four ε |

So the remainder is really of order ε² and it seems to have a limit (a second-order coefficient), positive in the three cases. The constants of the proof (−46, −20, −30 for the lower bound) are valid but far from these values. At c = 1.5, u = 1.9 the threshold u* is already below 1.9 for ε ≤ 0.04, which agrees with u* − u_c = O(ε).

`python -m unittest test_stationary` (4 fast tests) checks the determinant, the slopes, the correction terms and the binary scaling.

## 7. What is left

- The standard theorem numbers and Lemma 5.1.4 have been checked in the source text; see paper/REVIEW.md.
- Targeted external human review of sections 2–3 (the sandwich, window limit and boundary argument).
- Manuscript editing and venue formatting; the theorem list is frozen in paper/THEOREMS.md.

General J signs, another certified threshold example, small-ε scaling, stronger constants
and additional-model stationary LDPs are intentionally deferred. The separately authorized
Lean task concerns arithmetic, RR entry and the abstract perturbation core.
