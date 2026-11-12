---
title: "Local Moment Agreement Does Not Preserve Decision Exponents in Coupled Q-Learning"
author: "Yaxin Zheng"
date: "Working draft · 12 November 2026"
lang: en
---

## Abstract {.unnumbered}

Constant-step Q-learning is often understood through its stationary bias, covariance, and local Gaussian approximation. We show that these descriptions can remain accurate while a signed combination of learners has an exponentially different decision error. In a bounded-reward Markov decision process, the real and frozen-policy learner pairs agree in every fixed polynomial stationary moment beyond every power of the step size. Nevertheless, their Richardson-Romberg decision errors have a probability-ratio exponent greater than 0.07315. The same bound holds against a real single learner with matched leading variance. A shared-sample cancellation identity explains why an entering RR error requires both constituent learners to have already crossed their policy boundaries. For the additive one-state model, we identify the stationary decision exponent with a shared-control variational value and prove a Gaussian first-order expansion with a uniform quadratic remainder. Existing numerical phase diagrams illustrate the range of the mechanism. The results distinguish local distributional agreement from the accuracy required for exponentially rare combined decisions.

# 1. Introduction

A constant step size allows Q-learning to keep adapting, but its last iterate does not converge to a deterministic optimal value. It approaches a stationary distribution. This distribution has become a useful object for analyzing bias reduction, iterate averaging, and uncertainty. A decision, however, depends on whether an action gap changes sign. At a fixed positive optimal gap, this is a rare event as the step size tends to zero.

The distinction becomes particularly sharp when two learners share observations and their outputs are combined with opposite signs. Richardson-Romberg (RR) extrapolation is designed to cancel leading bias terms. Sharing data also creates a strong covariance between the learners. These are local benefits. The error event of the combination can depend on a trajectory that leaves the region in which the greedy policy is fixed, even when its endpoint looks locally benign.

We study this issue in a small model for which the relevant statements can be separated cleanly. The *real* recursion uses the actual max. The *frozen* recursion always bootstraps on the uniquely optimal action. They have the same noise, fixed point, and dynamics in a neighborhood of that fixed point. We prove that their joint stationary polynomial moments differ by less than any power of the step size. Despite this agreement, the RR error probabilities differ exponentially.

The principal result is constructive. For a two-reward example, an auditable rational control and a frozen Chernoff bound give a probability-ratio exponent above 0.07315. The real RR estimate also has exponentially more errors than a real plain learner run at a smaller, leading-variance-matched step. The real/frozen comparison isolates the effect of the internal max; the plain comparison shows that equal leading variance is insufficient to rank these decisions.

We then explain the mechanism and give a predictive perturbation result. RR cancels the common additive innovation at every update. An update entering the RR error set must therefore start with both learners already individually wrong. For the additive one-state model, standard sample-path large deviations, contraction, and a last-exit argument identify the exact stationary decision exponent as a variational value. A quadratic-growth argument yields its first-order change under the real max, with an $O(\varepsilon^2)$ remainder. The correction is an explicit signed memory functional of the frozen optimum.

The numerical study supports this distinction across weights and discount factors. It also displays a regime where a frozen optimal path stays in its policy region while another real path is cheaper. These computations evaluate variational problems; finite path searches do not certify their global minima. The paper's certified separation and perturbation statements do not depend on identifying those numerical optimizers.

**Relation to existing theory.** Same-stream RR for Q-learning already appears in Zhang and Xie [@zhang2024], whose analysis concerns bias and tail-averaged estimation. Their CLT is a temporal averaging result at a fixed step size. Prelimit coupling [@prelimit2026] studies scaled stationary limits and already proves all-orders small bias under its Type-B and moment assumptions. We use local agreement as part of a decision counterexample, rather than as an isolated novelty claim. Chen, Maguluri, and Zubeldia [@chen2025] establish concentration results distinguishing additive and multiplicative noise. Our bounded additive-noise example concerns a decision exponent within a concentrated family, rather than a heavy-tail impossibility. Stationary large deviations and quasipotentials also have an established role in constant-step optimization [@azizian2024]. Our contribution is a concrete Q-learning separation, its internal-switching mechanism, and an explicit perturbative correction for signed decisions.

# 2. Model and the decision observable

There is one nonterminal state and a terminal state. Action B terminates with reward $b_0=1/2$. Action A returns to the nonterminal state with reward $\mu+\sigma Z_k$, with independent noise across updates. Set

$$
a=1-\gamma>0,\qquad \Delta=\mu/a-b_0>0,\qquad
r=\Delta/\sigma,\qquad g=(Q_A-b_0)/\Delta.
$$

The optimal normalized gap is one. B's value stays at $b_0$ if initialized there and equals $b_0$ at stationarity. We count A updates; adding IID identity B updates does not change the stationary A law. Two learners have steps $\alpha,c\alpha$, with $c>1$ and $0<\alpha\le1/c$, and share every reward sample. Writing $\xi_k=Z_k/r$, their recursions are

$$
g_b^+=g_b+b\alpha\,[F_m(g_b)+\xi_k],\qquad b\in\{1,c\},
$$
$$
F_F(g)=a(1-g),\qquad
F_R(g)=a(1-g)+\gamma(-g)_+ .
$$

Subscripts F and R denote frozen and real dynamics. The real update is exactly Q-learning with its max. Both maps agree while the learner's gap is nonnegative. The combined gap and its stationary error probability are

$$
h_w(g_1,g_c)=(1+w)g_1-wg_c,\qquad
p_m^\alpha(w)=\pi_m^\alpha(h_w<0).
$$

RR uses $w=1/(c-1)$. For numerical figures we also use the relative weight $u=w(c-1)$, so RR is $u=1$. Controls below are denoted by $v$ to distinguish them from this relative weight. All decisions in the main theorems are unaveraged stationary decisions. Limits in step size are taken with the model parameters fixed.

For the main bounded example,

$$
\gamma=4/5,\quad \mu=.102,\quad \sigma=.01,\quad
Z\in\{-1,1\}\text{ equiprobably},\quad c=2.
$$

Thus A rewards are .092 and .112, $Q_A^*=.51$, and $\Delta=.01$, $r=1$. Rewards lie in $[0,1]$, and A is uniquely optimal. Gaussian rewards enter only the separate perturbation theorem; the bounded separation does not use a Gaussian approximation.

# 3. Local agreement and a certified exponential separation

**Theorem 1 (local agreement and separated decisions).** Suppose $Z$ is bounded, centered, has variance one, and satisfies $\log\mathbb E e^{tZ}\le t^2/2$. The real and frozen pairs have unique stationary laws. Couple them by their common infinite past. For every fixed polynomial $P$ and every $m>0$,

$$
\left|\mathbb E P(g_{R,1},g_{R,c})-
\mathbb E P(g_{F,1},g_{F,c})\right|=o(\alpha^m).
$$

Both centered pairs, divided by $\sqrt\alpha$, have Gaussian limit with covariance

$$
\Sigma_{ij}=\frac{b_i b_j}{ar^2(b_i+b_j)},\qquad (b_1,b_2)=(1,c).
$$

In the bounded binary example of Section 2, let $p_P^\alpha$ denote the real plain learner's error probability at step $2\alpha/3$. Then

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha(1)}{p_F^\alpha(1)}
>0.07315,\qquad
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha(1)}{p_P^\alpha}
>0.07315.
$$

Real RR and real plain have the same leading variance $\alpha/(3ar^2)$ in normalized gap units.

The moment assertion concerns the *joint pair*, and therefore covers every polynomial in its combined output. It is stronger than matching its mean and variance. The plain-reference comparison matches leading variance, not all higher moments. Appendix D records an existing IID asynchronous example with an exact frozen covariance match and exponentially small corrections for the two real algorithms.

**Proof outline.** Each scalar update is increasing and contractive with factor $1-ab\alpha$. Bounded noise gives a common compact support. The common-past coupling has $g_R\ge g_F$. Its difference is a geometrically weighted average of past negative real gaps. A frozen sub-Gaussian tail bounds these negative gaps by $C e^{-\kappa/\alpha}$. Jensen's inequality transfers this bound to moments of the difference, and compact support transfers it to all fixed polynomials. The frozen Gaussian limit follows from its independent triangular-array representation; the coupling transfers it to the real pair. Details are in Appendix A.

The numerical constants come from the following bounds, in physical $\alpha$-scaled time.

| Quantity | Certified bound |
|:--|--:|
| Entropy cost of a shared real RR control | $U<0.2299978586$ |
| Frozen RR exponent | $L_F>0.3031531176$ |
| Frozen plain exponent at $2\alpha/3$ | $L_P>0.3040977247$ |
| Uniform controlled terminal RR gap over $[0,2]^2$ | $<-0.0000327418$ |
| Common probability-ratio exponent | $>0.07315$ |

The control has 4000 rational means on fixed cells over a horizon of 80. Its endpoint enclosure includes every initial point in the stationary unit box. The control cells are fixed before $\alpha$ tends to zero. A finite-horizon change of measure gives $\liminf\alpha\log p_R^\alpha\ge-U$; Chernoff bounds give the reference upper bounds. Scalar monotone coupling bounds the real plain error by its frozen counterpart. Appendix A states the arithmetic and probability arguments separately.

The stationary binary simulation at $\alpha=.05$ gives real RR/frozen RR $=5.524$, with a paired 95% interval $[5.152,5.923]$, and real RR/matched real plain $=6.766$, with interval $[6.476,7.094]$. These finite-step ratios illustrate the effect. They do not estimate the certified lower bound on the limiting exponent, nor do they imply that RR is inferior to plain at the same slow step.

# 4. Internal switching and an exact variational description

## 4.1. RR cancels the common innovation

**Proposition 1 (entry into the RR error set).** For any shared additive noise, define $H_n=cg_1(n)-g_c(n)$. In either model,

$$
H_{n+1}-H_n=c\alpha\,[\psi(g_c(n))-\psi(g_1(n))],
$$

where $\psi_R(x)=x-\gamma x_+$ and $\psi_F(x)=ax$. If $H_n\ge0$ and $H_{n+1}<0$, then
$g_c(n)<g_1(n)<0$.

*Proof.* The shared constant and noise cancel exactly. A decrease requires $g_c<g_1$, since $\psi$ is increasing. Its one-Lipschitz property gives

$$
H_{n+1}\ge c(1-\alpha)g_1-(1-c\alpha)g_c
\ge(c-1)g_1.
$$

The claimed sign follows from $c\alpha\le1$. $\square$

This is an entry statement about the values immediately before an update. It does not say that every point in the RR error set has two negative gaps. Both learners may subsequently recover while the signed readout remains wrong. Consequently, examining only the endpoint of a proposed rare path can miss the internal policy changes.

## 4.2. The stationary exponent equals the shared-control value

For this subsection assume $0\le\gamma<1$, $c>1$, and IID centered nondegenerate input $\xi$ with cumulant generating function $\Lambda(\theta)=\log\mathbb E e^{\theta\xi}$ finite for all real $\theta$. This covers binary, finite-atom, and Gaussian inputs. Let $\Lambda^*$ be its Legendre transform.

For an absolutely continuous scalar driver $\zeta$ starting at zero, let $\Psi_x^m(\zeta)$ solve

$$
\varphi_b(t)=x_b+\int_0^t bF_m(\varphi_b(s))\,ds+b\zeta(t).
$$

The control cost is $A_T(\zeta)=\int_0^T\Lambda^*(\dot\zeta)dt$. The driver is shared, so this cost is paid once. Define

$$
S_m(y)=\inf_{T>0,\,\Psi_{q^*}^m(\zeta)(T)=y}A_T(\zeta),\qquad
V_m(w)=\inf_{h_w(y)\le0}S_m(y),\quad q^*=(1,1).
$$

**Theorem 2 (stationary decision exponent).** Under these assumptions,

$$
\lim_{\alpha\downarrow0}\alpha\log p_m^\alpha(w)=-V_m(w),\qquad
V_m(w)=\inf_{h_w(y)<0}S_m(y).
$$

The value may be infinite. If both $V_R,V_F$ are finite, the probability-ratio exponent exists and equals $V_F-V_R$. No subtraction of two infinite values is asserted.

The max causes no obstruction to the fixed-window contraction principle: the drift is globally Lipschitz, and the integral solution map is continuous in the driver's uniform norm. The main additional step is passing from finite windows to stationarity. Contractive coupling gives an exact probability sandwich, while a last-exit cut near $q^*$ reduces bounded-action paths to a fixed window. Local controllability near $q^*$ supplies an arbitrarily cheap replacement for the removed prefix. It also proves equality of the open and closed error values. Appendix B gives the argument, using standard results from Dembo and Zeitouni [@dembo2010].

Theorem 2 identifies the mathematical object being computed in the one-state numerical study. It does not prove that a finite search has found the global minimum of that object. The bounded certificate remains a valid separation bound independently of numerical global optimality.

# 5. A predictive first-order correction

Assume Gaussian $\xi\sim N(0,1/r^2)$. With $\tau=at$ and $\varepsilon=\gamma/a$, put the normalized control $v=\dot\zeta/a$. Then

$$
V_m=ar^2K_m,\qquad
K_R(\varepsilon)=\inf\left\{\frac12\|v\|_2^2:h_w(g^v(0))\le0\right\},
$$
$$
\frac{dg_b}{d\tau}=b[1-g_b+\varepsilon(-g_b)_++v],\qquad
g_b(-\infty)=1.
$$

The frozen endpoint is affine in $v$. Define

$$
k_w(s)=(1+w)e^s-wc e^{cs},\quad W_w=\|k_w\|_2^2,
\quad K_F=\frac1{2W_w},\quad v^*=-k_w/W_w.
$$

For the frozen controlled trajectory $g_b^{0,v}$, set

$$
D_b(v)=\int_{-\infty}^0 b e^{bs}(-g_b^{0,v}(s))_+\,ds,
\qquad J(c,w)=wD_c(v^*)-(1+w)D_1(v^*).
$$

**Theorem 3 (quadratic-remainder expansion).** On every compact subset of $(1,\infty)\times\mathbb R$ in $(c,w)$, there are uniform $C,\varepsilon_0>0$ such that

$$
\left|K_R(\varepsilon)-K_F(1-2\varepsilon J(c,w))\right|
\le C\varepsilon^2,\qquad 0\le\varepsilon\le\varepsilon_0.
$$

Thus, after taking the stationary small-step limit, the real/frozen probability-ratio exponent has expansion

$$
V_F-V_R=2ar^2\varepsilon K_FJ(c,w)+O(ar^2\varepsilon^2).
$$

This is an iterated-limit statement, not a joint limit in $\alpha$ and $\gamma$. Constants are not asserted uniform for RR as $c\downarrow1$, because its weight $1/(c-1)$ diverges.

The proof uses the affine frozen constraint and quadratic growth, rather than differentiability of the max. On a bounded energy ball,

$$
h_w(g^{\varepsilon,v}(0))=1+\langle k_w,v\rangle
+\varepsilon\Delta(v)+R_\varepsilon(v),
\quad \Delta=(1+w)D_1-wD_c,
$$

where $|R_\varepsilon|\le C_R\varepsilon^2$ and $\Delta$ is Lipschitz in $L^2$. Writing $v=v^*+z$, feasibility and completion of the square absorb the term $\varepsilon\|z\|$ into an $O(\varepsilon^2)$ error. A small rescaling of $v^*$ gives the matching upper bound. Appendix C supplies the details.

At RR, $J(c,1/(c-1))>0$ for every fixed $c>1$. An analytic signed-memory identity proves this sign; Appendix C records it. A general sign theorem for arbitrary weights is not needed here and is left open.

A useful consequence requires no general sign classification. If the frozen optimal trajectory has no negative constituent gap, then $D_1=D_c=0$, and the same trajectory is feasible in the real model. Hence

$$
0\le K_F-K_R\le C\varepsilon^2.
$$

This gives a precise first-order criterion. It does not exclude a cheaper excursion outside the policy region at second order or at larger discount factors.

# 6. Numerical illustrations and their scope

## 6.1. The bounded example and the Gaussian phase diagram

For the bounded binary example, the numerical path search gives $V_F\approx.3031547$ and $V_R\approx.2299759$, a difference near .07318. The certified difference is greater than .07315. Agreement at this precision makes further tightening of the witness unnecessary for the present claim. The fitted paired-simulation slopes, about .078--.081 over the recorded finite steps, are consistent with the effect but are not estimates with a proved asymptotic error bar.

![Existing Gaussian one-state rate candidates for c=2, replotted from the saved phase-diagram data. The frozen curve is available analytically. The real curves are numerical action minima found by the path search; global minimality is not certified. Relative weight u=w(c-1), so RR is u=1.](figures/paper_phase.svg)

The Gaussian phase diagram contains 195 existing points: three step ratios, five discount factors, and thirteen relative weights. At $c=2$, the frozen RR exponent is 1.5 times the slow learner's exponent. Real-max candidates give the following smaller gains.

| Discount $\gamma$ | .2 | .5 | .8 | .9 | .95 |
|:--|--:|--:|--:|--:|--:|
| Computed real RR / slow exponent | 1.43 | 1.30 | 1.14 | 1.07 | 1.04 |
| Frozen prediction | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |

The computed maximum stays at RR on this grid. This is evidence about this model, not a theorem of global optimality or a universal prescription for weights.

The computations also distinguish a geometric threshold, where the frozen optimal path ceases to cross an internal boundary, from the observed transition where real and frozen action values coincide. At $c=2$, the geometric threshold is $u_c=2$, while the observed transition is approximately 2.03 at $\gamma=.2$ and 2.24 at $\gamma=.8$. A non-switching frozen candidate therefore need not be the cheapest real path. The second-order bound in Section 5 is compatible with this numerical observation; neither a global threshold theorem nor a scaling law is claimed.

![The saved certified binary RR control, replayed from the equilibrium for display. Constituent gaps become negative before the combined readout does. The plotted control is feasible and certified uniformly over the initial unit box; it is not asserted globally optimal. Time is the physical alpha-scaled time of the certificate.](figures/paper_control.svg)

Numerical searches were checked against frozen closed forms, independent replays, and a direct discretized-control minimization. The first search missed branches at two points and was refined. The direct penalty method can leave a positive terminal gap and approximates within-cell sign changes, so its output is a diagnostic rather than a validated action upper bound. The finite-control certificate avoids both issues.

## 6.2. Broader numerical illustrations

The existing student-dilemma and Garnet 72 studies use sampled transitions and lie outside Theorem 2. They illustrate why the mechanism matters beyond the additive proof model. At $c=2$, the student-dilemma RR candidates change from approximately .4970 under freezing to .4859 with the smoothed real max. Garnet 72 changes from .4051 to .3726. Corresponding paired real/frozen simulations show increasing error ratios at smaller steps. These are numerical comparisons, with smoothing and optimizer limitations documented in the accompanying repository.

Weight selection is an application rather than the main theorem. In those examples the computed real rate optimum can differ from both RR and the variance optimum. At practical finite steps, prefactors and bias also affect rankings. The historical paired comparison fixes a frozen-rate weight and does not test every later real-max candidate. The present results establish a failure mode of local prediction; they do not establish a generally superior weight-selection algorithm.

# 7. Discussion

The counterexample locates a specific boundary of local steady-state analysis. Extremely accurate polynomial moments and a correct Gaussian limit do not determine the exponentially small error of a signed readout. In this Q-learning construction, the internal max is invisible to all algebraic orders locally but changes the decision exponent.

The mechanism has a concise discrete signature, and its small-discount effect has a quantitative expansion. This combination is stronger than a numerical discrepancy alone. At the same time, the example has deliberately simple additive noise and deterministic transitions. The stationary exponent theorem is restricted to that model; the appendix extension uses a separate finite-control argument. General signs of the correction, global optimal weights, Markov-dependent sampling, and a general switching classification remain outside the present results.

The source code, fixed rational control, certificate outputs, and existing simulation data are supplied with the manuscript. The probability proofs are written arguments supported by independent review; exact arithmetic certifies the stated numerical inequalities, not the entire probability theory. Targeted external human review of the stationary sandwich and window limit remains pending for this working draft.

# References {.unnumbered}

::: {#refs}
:::

# Appendix A. Local agreement and the bounded separation

For a scalar learner at step $s$, contraction and fresh centered noise give

$$
\mathbb E(g-1)^2\le(1-as)^2\mathbb E(g-1)^2+s^2/r^2,
\qquad \mathbb E(g-1)^2\le\frac{s}{r^2(2a-a^2s)}.
$$

Consequently the stationary mass of $K=[0,2]^2$ tends to one at rate $1-O(\alpha)$. Both recursions are increasing, and the real map dominates the frozen map. Their common-past difference satisfies

$$
d^+=(1-as)d+\gamma s(-g_R)_+,\qquad
d=\frac\gamma a\sum_{j\ge0}as(1-as)^j(-g_{R,-1-j})_+.
$$

The frozen stationary filter is sub-Gaussian about one with proxy $s/[r^2(2a-a^2s)]$. Thus $\mathbb P(g_R<0)\le\mathbb P(g_F<0)\le e^{-\kappa/s}$ for a fixed positive constant and sufficiently small steps. The displayed weights sum to one. Bounded support and Jensen imply $\mathbb E d^p\le C_p e^{-\kappa/s}$. A polynomial is Lipschitz on the common compact support, proving the moment statement.

For the frozen pair, the centered and scaled stationary vector is a sum of independent centered innovations with largest coefficient $O(\sqrt\alpha)$. Its covariance entries are

$$
\frac{\alpha b_i b_j}{r^2[1-(1-ab_i\alpha)(1-ab_j\alpha)]}
\longrightarrow\frac{b_i b_j}{ar^2(b_i+b_j)}.
$$

Truncating the infinite series at $\lceil\alpha^{-1}\log(1/\alpha)\rceil$ leaves an $L^2$ tail tending to zero. Bounded noise gives the triangular-array Lindeberg condition. The exponentially small coupling difference divided by $\sqrt\alpha$ tends to zero in probability, transferring the CLT. At $c=2$, RR and plain at $2\alpha/3$ have the stated common leading variance.

**Finite-control lower bound.** Fix a horizon, compact initial set, and strictly positive shared innovation law $q(t)$ with finitely many fixed jumps. Suppose every controlled ODE endpoint from $K$ has $h\le-m<0$. Under the controlled product law, the recursion's centered increments form a martingale with scaled variance $O(\alpha)$. A maximal inequality and Gronwall give tracking uniformly over $K$. The log likelihood is

$$
L_N=\sum_{k<N}\log\frac{q_{Z_k}(k\alpha)}{p_{Z_k}},\qquad
\alpha L_N\longrightarrow U=\int_0^T D(q(t)\Vert p)dt
$$

in probability under the controlled law. Its scaled variance is $O(\alpha)$. Fixed jumps contribute $O(\alpha)$ Riemann errors. On the event of tracking and $\alpha L_N\le U+\eta$, the exact innovation-space likelihood identity bounds the baseline probability below by $e^{-(U+\eta)/\alpha}(1-o(1))$, uniformly over $K$. Integration against the baseline invariant law gives $\liminf\alpha\log p_R\ge-U$. No state density or injectivity of the innovation-to-state map is needed.

**Arithmetic certificate.** The binary mean values are rational with denominator $10^{12}$. For a constant forcing, the scalar clipped ODE has at most one zero crossing. At $a=1/5$, eliminating its crossing time requires only exponentials and a fifth root. Alternating Taylor bounds and integer root inequalities enclose the flow; each endpoint is rounded outward on a $10^{-24}$ grid. Monotonicity propagates the initial endpoints 0 and 2 separately. The final RR upper endpoint is less than $-0.0000327418$.

The binary entropy has positive series

$$
D(m)=\sum_{j\ge1}\frac{m^{2j}}{2j(2j-1)}.
$$

After term $N$, the tail is at most $m^{2N+2}/[(2N+2)(2N+1)(1-m^2)]$. Ten terms give $U\le.22999785855319478$.

For the reference upper bounds, the global inequality
$\log\cosh x\le x^2/2-x^4/12+x^6/45$
gives a rational Chernoff certificate. To verify it, set $T(x)=x-x^3/3+2x^5/15$. Then $z=T-\tanh$ satisfies

$$
z'+(T+\tanh)z=\frac{x^6(85-20x^2+4x^4)}{225}\ge0,
\qquad z(0)=0.
$$

Integrate for $x\ge0$ and use evenness. The limiting RR and plain kernels are $2(e^{-t/5}-e^{-2t/5})$ and $(2/3)e^{-2t/15}$. Their second, fourth, and sixth power integrals are respectively $(5/3,2/7,40/693)$ and $(5/3,10/27,80/729)$. Rational tilts $6127/10000$ and $3083/5000$ give the reference bounds in Section 3. The exact common ratio bound is

$$
\frac{2073951594147288206127542209}{28350000000000000000000000000}>.07315.
$$

The committed control and fraction output are sufficient to reproduce these arithmetic inequalities. Independent logarithmic crossing-time replay checks the enclosure by a different formula.

# Appendix B. Proof of the stationary exponent theorem

The integral solution map obeys

$$
\|\Psi_x(\zeta)-\Psi_{x'}(\zeta')\|_\infty
\le e^{cT}(\|x-x'\|_\infty+c\|\zeta-\zeta'\|_\infty).
$$

For fixed driver its endpoint map in the initial state is a homeomorphism, with inverse Lipschitz constant at most $e^{cT}$. These facts follow by solving forward and backward and applying Gronwall. For the polygonal partial-sum driver, the Euler interpolation differs from this solution by at most $C_T\alpha\max_{k\le T/\alpha}|\xi_k|$. Every exponential moment gives, for arbitrary fixed $\theta>0$,

$$
\limsup_{\alpha\downarrow0}\alpha\log
\mathbb P(\alpha\max|\xi_k|>\eta)\le-\theta\eta.
$$

Letting $\theta$ increase proves exponential equivalence. Mogulskii's theorem, the contraction principle, and this equivalence yield the good fixed-window rate $I_T(\varphi)=\inf_{\Psi_{q^*}(\zeta)=\varphi}A_T(\zeta)$ [@dembo2010, Theorem 5.1.2, Lemma 5.1.4, Theorems 4.2.1 and 4.2.13]. Theorem 5.1.19 and a time rescaling cover arbitrary steps and fixed horizons. The terminal discrete iterate has the same endpoint LDP.

**Stationarity and tails.** The update is contractive with factor $1-ab\alpha$ and has an integrable innovation. Backward iterates from $q^*$ construct the unique stationary pair. With $\Lambda_+(s)=\log\mathbb E e^{s|\xi|}$, the scalar past bound and convexity give

$$
\limsup\alpha\log\pi_m^\alpha(\|X-q^*\|_\infty>R)
\le-\kappa(R),\qquad
\kappa(R)=\sup_{\theta>0}\left[\theta R-\frac{\Lambda_+(c\theta)}a\right]\to\infty.
$$

Indeed the stationary scalar deviation is bounded by $\sum_{j\ge0}b\alpha(1-ab\alpha)^j|\xi_j|$. Its exponential moment at scale $1/\alpha$ is bounded using $\Lambda_+(s)\le s\Lambda_+(S)/S$ for $s\le S$. A union over the two coordinates has no exponent cost.

Let $N=\lfloor T/\alpha\rfloor$ and $\delta_{T,R}=\ell e^a e^{-aT}R$, where $\ell=|1+w|+|w|$. Couple an initial state with law $\pi_m^\alpha$ to $q^*$ using the same future noise. Exact stationarity and independence of the initial state give

$$
\mathbb P_{q^*}(h(X_N)<-\delta_{T,R})\,
\pi_m^\alpha(\|X-q^*\|\le R)\le p_m^\alpha
$$
$$
\le\mathbb P_{q^*}(h(X_N)\le\delta_{T,R})
+\pi_m^\alpha(\|X-q^*\|>R).
$$

**Window limit.** Put $V_T(d)=\inf_{h(\varphi(T))\le d}I_T(\varphi)$ and define $V_T^o$ with a strict inequality. Bounded-action controls have uniformly bounded trajectories. Moreover their terminal excursion outside a fixed neighborhood of $q^*$ has bounded duration. To see this without a quadratic-cost assumption, put

$$
\kappa_1(\rho)=\inf_{|v|\ge\rho}\frac{\Lambda^*(v)}{|v|}>0,
\qquad W=\sum_{b\in\{1,c\}}|\varphi_b-1|/b.
$$

The drift gives $d|\varphi_b-1|/dt\le-ab|\varphi_b-1|+b|v|$. Splitting $|v|$ at $\rho$ bounds its large part by $\Lambda^*(v)/\kappa_1(\rho)$. This bounds the trajectory uniformly for fixed action. On an interval outside radius $\eta$, choose $\rho=a\eta/4$ and integrate
$\dot W\le-a\eta/2+2|v|\mathbf1_{|v|\ge\rho}$.
The interval length is bounded in terms of $\eta$, initial $W$, and the action bound.

Near $q^*$ the real and frozen dynamics are exactly linear, with $A=-a\operatorname{diag}(1,c)$ and $B=(1,c)^T$. Since $\det[B,AB]=ac(1-c)\ne0$, the unit-time Gramian is invertible. Its steering control stays small for a small endpoint displacement. Local smoothness of $\Lambda^*$ at zero then gives a cost at most $C\|y-q^*\|^2$.

For a bounded-action sequence of increasingly long paths with terminal readout tending to a nonpositive value, cut each path at its last visit to a radius-$\eta$ ball about $q^*$. Replace the prefix by this unit-time local steering control, and pad with zero control. The remaining duration is uniformly bounded by the excursion estimate. All resulting drivers live on one fixed window and cost at most the original action plus $C\eta^2$. Goodness of the fixed-window rate and continuity of the solution map yield a limiting path in the closed error set. Letting $\eta$ decrease proves

$$
\liminf_{n\to\infty}V_{T_n}(d_n)\ge V_m
\quad\text{for }T_n\to\infty,\ d_n\to0.
$$

**Open and closed values.** Take any finite-cost path ending on $h=0$. Move its endpoint slightly into $h<0$. The inverse endpoint flow maps this change to a small change of the initial state near $q^*$. Prepend a unit-time local steering control to that changed initial state, at cost tending to zero, and then replay the original driver. Thus the open and closed infima agree. A strictly feasible finite path can be padded at $q^*$ to any longer horizon, giving the matching open-window upper limit.

Apply the finite-window upper and lower LDP bounds in the probability sandwich. First let $\alpha\downarrow0$, then $T\to\infty$ at fixed $R$, and finally $R\to\infty$. The two window limits give $-V_m$, while the stationary tail is removed by $\kappa(R)\to\infty$. This also covers $V_m=\infty$. Subtracting the two individual limits is legitimate when both values are finite, as stipulated in Theorem 2.

# Appendix C. The first-order expansion and the RR sign

A finite-action infinite-past control has a unique controlled path tending to $q^*$ in its past. Truncation, contraction, and the window argument identify its infimum with $V_m$. Convergence to $q^*$ follows by applying the preceding small/large-control bound to the vanishing past action and then decreasing its small-control threshold.

On an $L^2$ ball $\|v\|\le\beta$, write $g_b^{\varepsilon,v}=g_b^{0,v}+d_b$. For $\varepsilon<1$,

$$
d_b(\tau)=\varepsilon\int_{-\infty}^\tau
b e^{-b(\tau-s)}(-g_b^{0,v}(s)-d_b(s))_+ds
$$

is a contraction equation in the supremum norm. Its fixed point is nonnegative and satisfies $\|d_b\|_\infty\le\varepsilon\sup(-g_b^{0,v})_+$. Cauchy-Schwarz bounds the latter by $\sqrt{b/2}\,\beta$. The positive-part Lipschitz property gives

$$
|D_b(v)-D_b(v')|\le\sqrt{b/2}\|v-v'\|_2,
\quad |d_b(0)-\varepsilon D_b(v)|\le C\varepsilon^2.
$$

Hence the endpoint expansion in Section 5 holds uniformly on the ball. A scaled frozen optimizer $(1+\varepsilon\Delta(v^*)+M\varepsilon^2)v^*$ is strictly feasible for small positive $\varepsilon$ if $M$ is sufficiently large. It gives
$K_R\le K_F+\varepsilon\Delta(v^*)/W_w+O(\varepsilon^2)$.

For the lower bound write any feasible control in the ball as $v^*+z$. Then

$$
\tfrac12\|v^*+z\|^2
=K_F-\langle k_w,z\rangle/W_w+\tfrac12\|z\|^2
$$
$$
\ge K_F+\varepsilon\Delta(v^*)/W_w
-\varepsilon L\|z\|/W_w+\tfrac12\|z\|^2-C_R\varepsilon^2/W_w
$$
$$
\ge K_F+\varepsilon\Delta(v^*)/W_w
-\varepsilon^2\left(\frac{L^2}{2W_w^2}+\frac{C_R}{W_w}\right).
$$

The constructed upper bound restricts near-minimizers to a fixed energy ball. All displayed constants are bounded on compact parameter sets with $c>1$, proving the uniform statement. No transverse-zero assumption is used.

**RR sign.** For $w=1/(c-1)$ and $z=e^s$, the frozen optimal gaps are

$$
P_1=1-\frac{c+1}{c-1}z+\frac2{c-1}z^c,
\quad P_c=1-\frac{2c}{c-1}z+\frac{c+1}{c-1}z^c.
$$

They obey

$$
P_1-z^{c-1}P_c=(1-z^{c-1})
\left[1-\frac{c+1}{c-1}(z-z^c)\right]>0\quad(0<z<1).
$$

The maximum subtracted term is $Q_c=((c+1)/c)c^{-1/(c-1)}<1$, as follows from $\log(1+1/c)<1/c$ and $\log c>1-1/c$. Wherever $P_1<0$, the identity gives $z^{c-1}(-P_c)>-P_1$. This region has positive length because $P_1(1)=0$ and $P_1'(1)=1$. Elsewhere the corresponding positive-part inequality is nonstrict. Integration yields $D_c/c>D_1$, hence $J=(D_c-cD_1)/(c-1)>0$.

The extension to a strongly convex non-Gaussian cost also needs a finite frozen KKT multiplier and a neighborhood of its optimizer on which the cost has bounded second derivative. For binary noise, uniformity must stay a positive distance inside the feasibility region. We do not claim uniformity up to its boundary.

# Appendix D. An existing exact-covariance-matched extension

Two nonterminal states alternate under A, with independent rewards $.06375\pm.01$, discount $7/8$, and terminal B reward $.5$. Select one state-action pair IID and uniformly. Omitting identity B updates leaves a uniform A-state selector. Two learners share its selected state and reward. Their normalized state gaps have equilibrium one.

For the frozen pair let $A=\left(\begin{smallmatrix}1&-\gamma\\-\gamma&1\end{smallmatrix}\right)$ and steps $s_1,s_2$. With $E_i=e_ie_i^T$,

$$
K_{\ell m}=\frac{s_\ell s_m}{s_\ell+s_m-s_\ell s_m},\qquad
\Sigma=K\otimes A^{-1},\qquad B_i(s)=I-sE_iA.
$$

Direct multiplication gives $B_i(s)A^{-1}B_i(t)^T=A^{-1}-(s+t-st)E_i$. Thus each selected-coordinate kernel preserves the same paired covariance and sub-Gaussian proxy. At $s_1=\alpha,s_2=2\alpha$, the plain step

$$
\beta(\alpha)=\frac{2\alpha(2-3\alpha+2\alpha^2)}{6-11\alpha+6\alpha^2}
$$

matches the whole frozen RR state-gap covariance exactly. Common-past coupling and the frozen tail bound make the real/frozen moment corrections exponentially small. In the random-filter Jensen step, expand over fixed state coordinates and condition on current/future IID selectors; the pre-update state is independent of those selectors. This establishes beyond-all-orders agreement of the two real algorithms' means and covariance matrices, without claiming agreement of their higher moments.

A symmetric mean control with $\eta=24/25$ and $u(t)=-6a\eta(e^{at}-e^{2at})$, $a=1/8$, is run for 192 A-clock units after the asynchronous time change. It tilts only the selected reward. A rational endpoint certificate gives each final RR state gap below $-.001154083$, uniformly over the initial unit box, at total entropy at most $.3475287308805292$. The frozen full-policy Chernoff lower exponent is $45/128=.3515625$. The shared-control probability argument therefore gives a ratio liminf at least $.0040337691194708$ against frozen RR and against the covariance-matched real plain learner. The stored certificate encloses the scalar entry/return roots; it does not assume that independently noisy stochastic state values stay symmetric.

This appendix records an existing transfer result. It uses finite-control bounds, and does not assert the stationary variational theorem of Section 4 for asynchronous sampling.
