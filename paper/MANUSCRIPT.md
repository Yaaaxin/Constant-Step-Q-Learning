---
title: "Local Moment Agreement Does Not Preserve Decision Exponents in Coupled Q-Learning"
author: "Yaxin Zheng"
date: "Working draft · 12 November 2026"
lang: en
---

## Abstract {.unnumbered}

Constant-step Q-learning is usually studied through its stationary bias, its covariance and a local Gaussian approximation. We show that these local descriptions can all be accurate and still give the wrong exponent for the probability of a wrong greedy decision, as soon as the decision is read from a signed combination of two learners. In a Markov decision process with bounded rewards, the real learner pair and its frozen-policy linearization agree in every fixed polynomial stationary moment, up to an error smaller than any power of the step size. Still, their Richardson-Romberg (RR) decision errors have a probability-ratio exponent greater than 0.07315, and the same bound holds against a real single learner with the same leading variance. For one learner alone the linearization gives the exact exponent, so the failure is specific to the combination. A cancellation identity explains it: an update can make the RR decision wrong only if both learners are already wrong. For the additive one-state model we prove that the stationary decision exponent is the value of a shared-control variational problem. With Gaussian noise we get a first-order expansion in the discount factor with a uniform quadratic remainder. We also prove that, when the discount factor $\gamma$ goes to one, the RR exponent goes back to the exponent of the slow learner alone, while the linearization predicts a gain by the factor $(c+1)/c$ for a step ratio $c$. Numerically, for $c=2$ the predicted gain 1.5 becomes 1.14 at $\gamma=0.8$ and 1.04 at $\gamma=0.95$.

# 1. Introduction

A constant step size allows to keep the learner adaptive, but the last iterate of Q-learning [@watkins1992] does not converge to the optimal values. It converges in law to a stationary distribution [@pflug1986; @fort1999; @zhang2024]. This distribution is now a standard tool to study bias, iterate averaging and extrapolation [@polyak1992; @bach2013; @dieuleveut2020]. But in the end an agent acts, and a decision only depends on the sign of an action gap [@farahmand2011]. When the optimal gap is fixed and positive, a wrong greedy decision at stationarity is a rare event: its probability behaves like $e^{-V/\alpha}$ when the step size $\alpha$ goes to zero. The exponent $V$ tells how small the step must be for a given reliability, in the same way as the probability of incorrect selection in ordinal optimization [@glynn2004] and in best-arm identification [@audibert2010; @kaufmann2016]. As far as we know, this exponent has not been studied for constant-step Q-learning.

The question becomes interesting for combinations of learners. Richardson-Romberg (RR) extrapolation runs two learners with different step sizes on the same data and combines them with opposite signs, to cancel the leading bias. It was proposed for constant-step SGD [@dieuleveut2020], for stochastic approximation with Markovian noise [@huo2023; @allmeier2024] and for Q-learning [@zhang2024], and it is analyzed through a bias expansion and a covariance, that is through local quantities. Does a better bias and a known variance mean a more reliable decision? The error event of the combination can depend of a trajectory that leaves the region where the greedy policy is fixed, even when the end point of this trajectory looks harmless.

We study this question in a small model where the different statements can be separated cleanly. The *real* recursion uses the actual max. The *frozen* recursion always bootstraps on the optimal action, which is unique; it is the linearization behind the local analyses. The two recursions have the same noise, the same fixed point, and the same dynamics near this fixed point.

**What is expected and what is not.** The two recursions differ only when a gap is negative, and this has an exponentially small probability. So it is not a surprise that their stationary moments agree to all polynomial orders, and a general statement of this kind for the bias is already known [@prelimit2026]. We prove it here because it is one half of the contrast. The other half is not automatic at all. First, linearization is *not* wrong for rare decisions in general: for one learner alone, the frozen recursion gives exactly the right decision exponent (Corollary 1). It fails for the signed combination, and it fails for a structural reason (Proposition 1). Second, the failure is visible between two real algorithms: real RR makes exponentially more errors than a real single learner with the same leading variance. Third, the size of the effect is not small in the regime that matters: when $\gamma\to1$, the gain of RR in the exponent disappears completely (Theorem 4), while every local quantity says that RR helps.

**Contributions.**

- *A certified separation* (Theorem 1). In a bounded two-reward example, the real and frozen pairs agree in all polynomial moments beyond every power of $\alpha$, but the exponent of the ratio of their RR error probabilities is above 0.07315. The constant comes from a rational control that can be checked exactly, and from a frozen Chernoff bound. The same bound holds against a real plain learner with matched leading variance.
- *The mechanism* (Proposition 1, Corollary 1). RR cancels the shared noise at every update. So an update that enters the RR error set starts from a state where both learners are already wrong, that is outside the region where the linearization is valid. For one learner the first error happens on the boundary of this region, and the linearization is exact.
- *The exact exponent* (Theorem 2). For the additive one-state model, the stationary decision exponent is the value of a shared-control variational problem. The proof uses standard sample-path large deviations, an exact sandwich by contraction, and a last-exit argument.
- *Two quantitative laws* (Theorems 3 and 4). For small $\gamma$, the loss of exponent has an explicit first-order term with an $O(\varepsilon^2)$ remainder. For $\gamma\to1$, the RR exponent tends to the exponent of the slow learner alone, while the linearization predicts the factor $(c+1)/c$.
- *Numerical illustrations.* A phase diagram over weights and discount factors, and two models with sampled transitions where the same effect is observed.

The numerical computations evaluate variational problems, and a finite path search does not certify a global minimum. The theorems do not depend on these numerical optimizers.

**Related work.** *Constant-step stochastic approximation.* The stationary law of constant-step algorithms and its Gaussian approximation go back to [@pflug1986; @fort1999]; for SGD see [@mandt2017; @dieuleveut2020; @yu2021]. RR extrapolation comes from numerical probability [@pages2007]. It was used with two chains driven by correlated noise in [@durmus2016], and for constant-step SGD and stochastic approximation in [@dieuleveut2020; @huo2023; @allmeier2024]. All these results are about bias, variance or weak error. *Q-learning.* Convergence and rates with decreasing steps are classical [@tsitsiklis1994; @szepesvari1997; @borkar2000; @evendar2003], and finite-sample bounds are now sharp [@beck2012; @wainwright2019; @qu2020; @chen2024lyapunov; @li2024]. Same-stream RR for Q-learning appears in Zhang and Xie [@zhang2024]; their analysis is about bias and tail-averaged estimation, and their CLT is for temporal averages at a fixed step size. Prelimit coupling [@prelimit2026] studies scaled stationary limits and already proves that the bias is small to all orders under its Type-B and moment assumptions. So we do not present local agreement as a new result by itself. The overestimation bias of the max [@thrun1993; @hasselt2010] is a different effect: it is about the mean of a maximum of noisy estimates, while here the max changes a rare event and leaves the moments unchanged. *Concentration and tails.* High-probability and concentration bounds for stochastic approximation [@mou2020; @durmus2021; @chen2025] and heavy-tail results for multiplicative noise [@hodgkinson2021; @gurbuzbalaban2021] control deviations of the iterates. Our example has bounded additive noise, so it lives inside a concentrated family, and the question is the exact exponent of a decision event of a combination. *Large deviations.* The theory for small random perturbations and stochastic approximation is classical [@freidlin2012; @dupuis1989; @kushner2003; @dembo2010], and quasipotentials were recently used for the long-run distribution of SGD [@azizian2024]. We use these tools for a nonsmooth recursion with a degenerate (one-dimensional) noise shared by two learners. *Action gaps.* The role of the action gap for the quality of the greedy policy is studied in [@farahmand2011; @bellemare2016].

# 2. Model and the decision observable

There is one nonterminal state and one terminal state. Action B terminates with reward $b_0=1/2$. Action A goes back to nonterminal state with reward $\mu+\sigma Z_k$, where the noise is independent across updates. Set

$$
a=1-\gamma>0,\qquad \Delta=\mu/a-b_0>0,\qquad
r=\Delta/\sigma,\qquad g=(Q_A-b_0)/\Delta.
$$

The optimal normalized gap is one. The value of B stays at $b_0$ if it is initialized there, and it is $b_0$ at stationarity. We count only A updates: adding IID B updates, which leave the values unchanged, does not change the stationary law of A. Two learners use the steps $\alpha$ and $c\alpha$, with $c>1$ and $0<\alpha\le1/c$, and they share every reward sample. With $\xi_k=Z_k/r$, their recursions are

$$
g_b^+=g_b+b\alpha\,[F_m(g_b)+\xi_k],\qquad b\in\{1,c\},
$$
$$
F_F(g)=a(1-g),\qquad
F_R(g)=a(1-g)+\gamma(-g)_+ .
$$

The subscripts F and R mean frozen and real. The real update is exactly Q-learning with its max. The two maps are equal as long as the gap of the learner is nonnegative. The combined gap and its stationary error probability are

$$
h_w(g_1,g_c)=(1+w)g_1-wg_c,\qquad
p_m^\alpha(w)=\pi_m^\alpha(h_w<0).
$$

RR uses $w=1/(c-1)$. In the figures we also use the relative weight $u=w(c-1)$, so that RR is $u=1$. Controls are written $v$, to avoid confusion with this weight. All decisions in the main theorems are stationary decisions, without averaging. Limits in the step size are taken with the model parameters fixed.

For the main bounded example,

$$
\gamma=4/5,\quad \mu=.102,\quad \sigma=.01,\quad
Z\in\{-1,1\}\text{ equiprobably},\quad c=2.
$$

So the A rewards are .092 and .112, $Q_A^*=.51$, $\Delta=.01$ and $r=1$. All rewards are in $[0,1]$, and A is the unique optimal action. Gaussian rewards are used only in the perturbation theorem; the bounded separation does not use any Gaussian approximation.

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

In the bounded binary example of Section 2, let $p_P^\alpha$ be the error probability of the real plain learner at step $2\alpha/3$. Then

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha(1)}{p_F^\alpha(1)}
>0.07315,\qquad
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha(1)}{p_P^\alpha}
>0.07315.
$$

Real RR and real plain have the same leading variance $\alpha/(3ar^2)$ in normalized gap units.

The moment statement is about the *joint pair*, so it covers every polynomial of the combined output. This is stronger than to match the mean and the variance. The comparison with the plain learner matches only the leading variance, not the higher moments. Appendix D gives an IID asynchronous example where the frozen covariances match exactly, and the corrections for the two real algorithms are exponentially small.

**Proof outline.** Each scalar update is increasing and contracts with factor $1-ab\alpha$. Bounded noise gives a common compact support. In the coupling through the common past, $g_R\ge g_F$, and the difference is a geometric average of past negative real gaps. A sub-Gaussian bound on the frozen tail bounds these negative gaps by $C e^{-\kappa/\alpha}$. Jensen's inequality transfers this bound to the moments of the difference, and the compact support transfers it to every fixed polynomial. The frozen Gaussian limit comes from a representation as a triangular array of independent terms, and the coupling transfers it to the real pair. Details are in Appendix A.

The numerical constants come from the bounds below, in the physical $\alpha$-scaled time.

| Quantity | Certified bound |
|:--|--:|
| Entropy cost of a shared real RR control | $U<0.2299978586$ |
| Frozen RR exponent | $L_F>0.3031531176$ |
| Frozen plain exponent at $2\alpha/3$ | $L_P>0.3040977247$ |
| Uniform controlled terminal RR gap over $[0,2]^2$ | $<-0.0000327418$ |
| Common probability-ratio exponent | $>0.07315$ |

The control has 4000 rational means on fixed cells, over a horizon of 80. The enclosure of its end point covers every initial point in the stationary unit box. The cells are fixed before $\alpha$ goes to zero. A finite-horizon change of measure gives $\liminf\alpha\log p_R^\alpha\ge-U$, and Chernoff bounds give the upper bounds for the two references. A scalar monotone coupling bounds the error of the real plain learner by the frozen one. Appendix A gives the arithmetic and the probability arguments separately.

The stationary binary simulation at $\alpha=.05$ gives real RR/frozen RR $=5.524$, with paired 95% interval $[5.152,5.923]$, and real RR/matched real plain $=6.766$, with interval $[6.476,7.094]$. These ratios at a finite step only illustrate the effect. They are not estimates of the certified bound on the limiting exponent, and they do not mean that RR is worse than plain at the same slow step.

# 4. Internal switching and an exact variational description

## 4.1. RR cancels the common innovation

**Proposition 1 (entry into the RR error set).** For any shared additive noise, define $H_n=cg_1(n)-g_c(n)$. In either model,

$$
H_{n+1}-H_n=c\alpha\,[\psi(g_c(n))-\psi(g_1(n))],
$$

where $\psi_R(x)=x-\gamma x_+$ and $\psi_F(x)=ax$. If $H_n\ge0$ and $H_{n+1}<0$, then
$g_c(n)<g_1(n)<0$.

*Proof.* The shared constant and the noise cancel exactly. Since $\psi$ is increasing, a decrease needs $g_c<g_1$. Since $\psi$ is also 1-Lipschitz,

$$
H_{n+1}\ge c(1-\alpha)g_1-(1-c\alpha)g_c
\ge(c-1)g_1.
$$

The sign follows from $c\alpha\le1$. $\square$

This is a statement about entry: it is about the values just before an update. It does not say that every point of the RR error set has two negative gaps. Both learners can recover later, while the signed readout stays wrong. So if we only look at the end point of a rare path, we can miss the policy changes inside it.

## 4.2. The stationary exponent equals the shared-control value

In this subsection we assume $0\le\gamma<1$, $c>1$, and an IID centered nondegenerate input $\xi$ whose cumulant generating function $\Lambda(\theta)=\log\mathbb E e^{\theta\xi}$ is finite for all real $\theta$. This includes binary, finite-atom and Gaussian inputs. $\Lambda^*$ is its Legendre transform.

For an absolutely continuous scalar driver $\zeta$ with $\zeta(0)=0$, let $\Psi_x^m(\zeta)$ be the solution of

$$
\varphi_b(t)=x_b+\int_0^t bF_m(\varphi_b(s))\,ds+b\zeta(t).
$$

The control cost is $A_T(\zeta)=\int_0^T\Lambda^*(\dot\zeta)dt$. The driver is shared, so this cost is paid only once. Define

$$
S_m(y)=\inf_{T>0,\,\Psi_{q^*}^m(\zeta)(T)=y}A_T(\zeta),\qquad
V_m(w)=\inf_{h_w(y)\le0}S_m(y),\quad q^*=(1,1).
$$

**Theorem 2 (stationary decision exponent).** Under these assumptions,

$$
\lim_{\alpha\downarrow0}\alpha\log p_m^\alpha(w)=-V_m(w),\qquad
V_m(w)=\inf_{h_w(y)<0}S_m(y).
$$

The value can be infinite. If $V_R$ and $V_F$ are both finite, the probability-ratio exponent exists and is equal to $V_F-V_R$. We never subtract two infinite values.

The max is not a problem for the contraction principle on a fixed window: the drift is globally Lipschitz, and the solution of the integral equation depends continuously on the driver in the uniform norm. The main extra step is to go from finite windows to the stationary law. A contractive coupling gives an exact sandwich for the probability, and a cut at the last exit near $q^*$ brings the paths with bounded action back to a fixed window. Local controllability near $q^*$ gives a cheap replacement for the part that was cut, and it also shows that the open and the closed error sets have the same value. Appendix B gives the argument. It uses standard results from Dembo and Zeitouni [@dembo2010].

**Corollary 1 (one learner alone).** For $w=0$ and for $w=-1$, that is when the decision is read from only one of the two learners, $V_R(w)=V_F(w)$.

*Proof.* The two coordinates share the driver $\zeta$, but each one follows its own scalar equation. Take $w=0$. If the first coordinate of a path ends at a value $\le0$, it is equal to zero at some earlier time, and before the first such time it is nonnegative. There $F_R=F_F$, so the same driver gives the same first coordinate in the two models. Cutting the path at this time does not increase the cost. So the two infima are equal. The case $w=-1$ is the same with the second coordinate. $\square$

So the linearization is not wrong for rare decisions in general. It gives the exact exponent for each learner alone, and by Theorem 1 a wrong exponent for their signed combination. Proposition 1 is the reason: one learner makes its first error on the boundary of the region where the two models are equal, the RR readout makes it outside.

Theorem 2 says which object the numerical study of the one-state model computes. It does not prove that a finite search finds the global minimum of this object. The bounded certificate is a valid separation bound, whether or not the numerical minimum is global.

# 5. A predictive first-order correction

Assume Gaussian $\xi\sim N(0,1/r^2)$. With $\tau=at$ and $\varepsilon=\gamma/a$, let $v=\dot\zeta/a$ be the normalized control. Then

$$
V_m=ar^2K_m,\qquad
K_R(\varepsilon)=\inf\left\{\frac12\|v\|_2^2:h_w(g^v(0))\le0\right\},
$$
$$
\frac{dg_b}{d\tau}=b[1-g_b+\varepsilon(-g_b)_++v],\qquad
g_b(-\infty)=1.
$$

The frozen end point is affine in $v$. Define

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

So, after the small-step stationary limit, the real/frozen probability-ratio exponent has the expansion

$$
V_F-V_R=2ar^2\varepsilon K_FJ(c,w)+O(ar^2\varepsilon^2).
$$

This is a statement about iterated limits, not a joint limit in $\alpha$ and $\gamma$. We do not claim uniform constants for RR when $c\downarrow1$, because the RR weight $1/(c-1)$ goes to infinity.

The proof uses that the frozen constraint is affine and that the cost grows quadratically. It does not use any derivative of the max. On a ball of bounded energy,

$$
h_w(g^{\varepsilon,v}(0))=1+\langle k_w,v\rangle
+\varepsilon\Delta(v)+R_\varepsilon(v),
\quad \Delta=(1+w)D_1-wD_c,
$$

where $|R_\varepsilon|\le C_R\varepsilon^2$ and $\Delta$ is Lipschitz in $L^2$. Writing $v=v^*+z$, feasibility and a completion of the square absorb the term $\varepsilon\|z\|$ into an $O(\varepsilon^2)$ error. A small rescaling of $v^*$ gives the matching upper bound. Details are in Appendix C.

At RR, $J(c,1/(c-1))>0$ for every fixed $c>1$. This sign comes from an analytic identity for the signed memory, which is given in Appendix C. A general sign theorem for all weights is not needed here, and we leave it open.

One consequence does not need any general sign result. If the frozen optimal trajectory has no negative gap, then $D_1=D_c=0$, and the same trajectory is feasible for the real model. So

$$
0\le K_F-K_R\le C\varepsilon^2.
$$

This is a precise first-order criterion. It does not exclude a cheaper excursion out of the policy region at second order, or for larger discount factors.

## 5.1. Discount factors close to one

Theorem 3 is for small $\gamma$. In reinforcement learning the interesting regime is the opposite one, and there the answer is simple.

**Theorem 4 (the RR gain disappears when $\gamma\to1$).** Take the RR weight $w=1/(c-1)$ with $c>1$. For every noise as in Theorem 2 and every $\gamma$, $V_R(w)\ge V_R(0)=V_F(0)$: the RR exponent is at least the exponent of the slow learner alone. For Gaussian noise, where this exponent is $K_P=1$ in normalized units, put $\kappa_c=\log(2c/(c-1))$. If $1-\gamma\le\log((c+3)/4)/\kappa_c$, then

$$
1\le K_R\le\exp\big(2\kappa_c(1-\gamma)\big).
$$

In particular $K_R\to1$ when $\gamma\to1$, while $K_F=(c+1)/c$ for every $\gamma$.

So when the discount factor is close to one, the frozen analysis says that RR multiplies the exponent of the slow learner by $(c+1)/c$, and the truth is that it multiplies it by a number that tends to one. For $c=2$ the condition is $\gamma\ge.84$ and the bound is $e^{2.78(1-\gamma)}$. The bias, the covariance and the Gaussian limit are the same for the real and the frozen pair for every $\gamma<1$, so no local quantity can see this.

The reason is the following. When $\gamma$ is close to one, a learner whose gap is negative is pulled back to zero at rate one in the time $t$, while above zero all rates are of order $a=1-\gamma$. In the normalized time the region below the boundary is very stiff. The fast learner reaches zero first. If the control goes on pushing, the fast learner stays stuck just below zero, and this costs nothing more, while the slow learner continues to zero. By Proposition 1 the readout can then fail as soon as the slow learner is wrong. In the frozen model nothing stops the fast learner below zero, it goes far down, and bringing the readout to zero needs a longer and more expensive push. The proof is in Appendix C.

# 6. Numerical illustrations and their scope

## 6.1. The bounded example and the Gaussian phase diagram

For the bounded binary example, the numerical path search gives $V_F\approx.3031547$ and $V_R\approx.2299759$, so the difference is about .07318. The certified difference is greater than .07315, which is very close, so there is no need to make the certificate more tight for our claim. The slopes fitted on the paired simulation, about .078--.081 for the steps we recorded, agree with the effect, but they are not estimates with a proved error bar.

![Gaussian one-state rate candidates for c=2, from the saved phase-diagram data. The frozen curve is analytic. The real curves are numerical action minima from the path search; their global minimality is not certified. Relative weight u=w(c-1), so RR is u=1.](figures/paper_phase.svg)

The Gaussian phase diagram has 195 points: three step ratios, five discount factors and thirteen relative weights. At $c=2$, the frozen RR exponent is 1.5 times the exponent of the slow learner. The real-max candidates give smaller gains:

| Discount $\gamma$ | .2 | .5 | .8 | .9 | .95 |
|:--|--:|--:|--:|--:|--:|
| Computed real RR / slow exponent | 1.43 | 1.30 | 1.14 | 1.07 | 1.04 |
| Frozen prediction | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |

Theorem 4 explains the right part of this table: the ratio has to go to one when $\gamma\to1$. The computed $(K_R-1)/(1-\gamma)$ is .71 at $\gamma=.9$ and .72 at $\gamma=.95$, below the constant $2\kappa_2\approx2.77$ of the theorem, so the bound has the right order but not the right constant.

On this grid the computed maximum is always at RR. This is evidence for this model only. It is not a theorem of global optimality, and not a general rule to choose weights.

The computations also separate two thresholds. The geometric one is where the frozen optimal path stops crossing an internal boundary. The observed one is where the real and frozen action values become equal. At $c=2$ the geometric threshold is $u_c=2$, while the observed transition is about 2.03 at $\gamma=.2$ and 2.24 at $\gamma=.8$. So a frozen candidate that does not switch is not always the cheapest real path. This observation is compatible with the second-order bound of Section 5; we do not claim a global threshold theorem or a scaling law.

![The certified binary RR control, replayed from the equilibrium for display. The gaps of the two learners become negative before the combined readout does. The control is feasible and certified uniformly over the initial unit box; we do not claim it is globally optimal. Time is the physical alpha-scaled time of the certificate.](figures/paper_control.svg)

We checked the numerical searches against the frozen closed forms, against independent replays, and against a direct minimization over discretized controls. The first version of the search missed a branch at two points, and was then refined. The direct penalty method can end with a positive terminal gap and only approximates sign changes inside a cell, so its output is a diagnostic, not a validated upper bound on the action. The finite-control certificate has none of these two problems.

## 6.2. Broader numerical illustrations

The student-dilemma and Garnet 72 studies use sampled transitions, so they are outside Theorem 2. They show why the mechanism matters beyond the additive model of the proofs. At $c=2$, the RR candidates for the student dilemma go from about .4970 with the frozen policy to .4859 with the smoothed real max. For Garnet 72 they go from .4051 to .3726. The paired real/frozen simulations shows error ratios that grow when the step gets smaller. These are numerical comparisons; the smoothing and the limits of the optimizer are documented in the repository.

The choice of the weight is an application, not the main theorem. In these examples the computed real-rate optimum can be different from both RR and the variance optimum. At practical finite steps, prefactors and bias also change the ranking. The earlier paired comparison fixes a frozen-rate weight and does not test every later real-max candidate. Our results show one way in which local prediction fails. They do not give a weight-selection algorithm that is better in general.

# 7. Discussion

The counterexample shows a precise limit of local steady-state analysis. Very accurate polynomial moments and a correct Gaussian limit do not determine the exponentially small error of a signed readout. In this Q-learning example, the max inside the learners is invisible locally to all algebraic orders, but it changes the decision exponent, and when $\gamma\to1$ it removes the whole gain that the local analysis predicts.

The mechanism has a simple discrete signature, and its effect is quantified at both ends of the range of discount factors. For practice the message is modest but concrete: a step size or an extrapolation weight chosen with a bias and variance analysis can be much less reliable for decisions than this analysis says, and the gap grows with the discount factor.

**Limitations.** The example is simple on purpose: one state, additive noise, deterministic transitions. Theorem 2 holds only for this model, and the extension in Appendix D uses a separate finite-control argument. The models with sampled transitions are treated only numerically. Theorem 4 gives the limit $\gamma\to1$ but not the sharp constant. The sign of the first-order correction for weights other than RR, the globally optimal weight, Markov-dependent sampling and a general classification of switching are not covered. The expansion in Theorem 3 and the bound in Theorem 4 are iterated limits: first $\alpha\to0$, then $\gamma$.

The source code, the fixed rational control, the certificate outputs and the simulation data come with the manuscript. The probability proofs are written arguments; exact arithmetic certifies the stated numerical inequalities only.

# References {.unnumbered}

::: {#refs}
:::

# Appendix A. Local agreement and the bounded separation

For a scalar learner at step $s$, contraction and fresh centered noise give

$$
\mathbb E(g-1)^2\le(1-as)^2\mathbb E(g-1)^2+s^2/r^2,
\qquad \mathbb E(g-1)^2\le\frac{s}{r^2(2a-a^2s)}.
$$

So the stationary mass of $K=[0,2]^2$ goes to one at rate $1-O(\alpha)$. Both recursions are increasing, and the real map is above the frozen map. In the common-past coupling, their difference satisfies

$$
d^+=(1-as)d+\gamma s(-g_R)_+,\qquad
d=\frac\gamma a\sum_{j\ge0}as(1-as)^j(-g_{R,-1-j})_+.
$$

The frozen stationary filter is sub-Gaussian around one, with proxy $s/[r^2(2a-a^2s)]$. So $\mathbb P(g_R<0)\le\mathbb P(g_F<0)\le e^{-\kappa/s}$ for some fixed positive constant and all small enough steps. The weights in the display sum to one. Bounded support and Jensen give $\mathbb E d^p\le C_p e^{-\kappa/s}$. A polynomial is Lipschitz on the common compact support, and this proves the moment statement.

For the frozen pair, the centered and scaled stationary vector is a sum of independent centered terms, and the largest coefficient is $O(\sqrt\alpha)$. Its covariance entries are

$$
\frac{\alpha b_i b_j}{r^2[1-(1-ab_i\alpha)(1-ab_j\alpha)]}
\longrightarrow\frac{b_i b_j}{ar^2(b_i+b_j)}.
$$

If we cut the infinite series at $\lceil\alpha^{-1}\log(1/\alpha)\rceil$, the $L^2$ tail goes to zero. Bounded noise gives the Lindeberg condition for the triangular array. The coupling difference is exponentially small, so divided by $\sqrt\alpha$ it goes to zero in probability, and the CLT transfers to the real pair. At $c=2$, RR and plain at $2\alpha/3$ have the same leading variance, as stated.

**Finite-control lower bound.** Fix a horizon, a compact initial set, and a strictly positive shared innovation law $q(t)$ with finitely many fixed jumps. Assume that every controlled ODE end point from $K$ has $h\le-m<0$. Under the controlled product law, the centered increments of the recursion form a martingale with scaled variance $O(\alpha)$. A maximal inequality and Gronwall give tracking, uniformly over $K$. The log-likelihood is

$$
L_N=\sum_{k<N}\log\frac{q_{Z_k}(k\alpha)}{p_{Z_k}},\qquad
\alpha L_N\longrightarrow U=\int_0^T D(q(t)\Vert p)dt
$$

in probability under the controlled law, and its scaled variance is $O(\alpha)$. The fixed jumps only add $O(\alpha)$ Riemann errors. On the event where the path tracks the ODE and $\alpha L_N\le U+\eta$, the exact likelihood identity in innovation space bounds the baseline probability from below by $e^{-(U+\eta)/\alpha}(1-o(1))$, uniformly over $K$. Integrating against the baseline invariant law gives $\liminf\alpha\log p_R\ge-U$. We need no density for the state, and no injectivity of the map from innovations to states.

**Arithmetic certificate.** The binary means are rationals with denominator $10^{12}$. For a constant forcing, the clipped scalar ODE crosses zero at most once. With $a=1/5$, eliminating the crossing time needs only exponentials and a fifth root. Alternating Taylor bounds and integer root inequalities enclose the flow, and each end point is rounded outward on a grid of step $10^{-24}$. By monotonicity, the initial end points 0 and 2 can be propagated separately. The final upper end point for RR is less than $-0.0000327418$.

The binary entropy has the positive series

$$
D(m)=\sum_{j\ge1}\frac{m^{2j}}{2j(2j-1)}.
$$

After term $N$, the tail is at most $m^{2N+2}/[(2N+2)(2N+1)(1-m^2)]$. With ten terms, $U\le.22999785855319478$.

For the reference upper bounds, the global inequality
$\log\cosh x\le x^2/2-x^4/12+x^6/45$
gives a rational Chernoff certificate. To check it, set $T(x)=x-x^3/3+2x^5/15$. Then $z=T-\tanh$ satisfies

$$
z'+(T+\tanh)z=\frac{x^6(85-20x^2+4x^4)}{225}\ge0,
\qquad z(0)=0.
$$

Integrate for $x\ge0$ and use that the functions are even. The limiting RR and plain kernels are $2(e^{-t/5}-e^{-2t/5})$ and $(2/3)e^{-2t/15}$. The integrals of their second, fourth and sixth powers are $(5/3,2/7,40/693)$ and $(5/3,10/27,80/729)$. The rational tilts $6127/10000$ and $3083/5000$ give the reference bounds of Section 3. The exact common ratio bound is

$$
\frac{2073951594147288206127542209}{28350000000000000000000000000}>.07315.
$$

The saved control and the fraction output are enough to reproduce these inequalities. An independent replay with logarithmic crossing times checks the enclosure with a different formula.

# Appendix B. Proof of the stationary exponent theorem

The solution map of the integral equation satisfies

$$
\|\Psi_x(\zeta)-\Psi_{x'}(\zeta')\|_\infty
\le e^{cT}(\|x-x'\|_\infty+c\|\zeta-\zeta'\|_\infty).
$$

For a fixed driver, its end point map is a homeomorphism of the initial state, with inverse Lipschitz constant at most $e^{cT}$. This follows by solving forward and backward and using Gronwall. For the polygonal partial-sum driver, the Euler interpolation differs from this solution by at most $C_T\alpha\max_{k\le T/\alpha}|\xi_k|$. Since every exponential moment is finite, for every fixed $\theta>0$,

$$
\limsup_{\alpha\downarrow0}\alpha\log
\mathbb P(\alpha\max|\xi_k|>\eta)\le-\theta\eta.
$$

Letting $\theta$ grow gives exponential equivalence. Mogulskii's theorem, the contraction principle and this equivalence give the good fixed-window rate $I_T(\varphi)=\inf_{\Psi_{q^*}(\zeta)=\varphi}A_T(\zeta)$ [@dembo2010, Theorem 5.1.2, Lemma 5.1.4, Theorems 4.2.1 and 4.2.13]. Theorem 5.1.19 and a time rescaling cover arbitrary steps and fixed horizons. The last discrete iterate has the same end point LDP.

**Stationarity and tails.** The update contracts with factor $1-ab\alpha$, and the innovation is integrable. Iterating backward from $q^*$ gives the unique stationary pair. With $\Lambda_+(s)=\log\mathbb E e^{s|\xi|}$, the scalar bound on the past and convexity give

$$
\limsup\alpha\log\pi_m^\alpha(\|X-q^*\|_\infty>R)
\le-\kappa(R),\qquad
\kappa(R)=\sup_{\theta>0}\left[\theta R-\frac{\Lambda_+(c\theta)}a\right]\to\infty.
$$

Indeed, the stationary scalar deviation is bounded by $\sum_{j\ge0}b\alpha(1-ab\alpha)^j|\xi_j|$. Its exponential moment at scale $1/\alpha$ is bounded with $\Lambda_+(s)\le s\Lambda_+(S)/S$ for $s\le S$. A union bound over the two coordinates costs nothing in the exponent.

Let $N=\lfloor T/\alpha\rfloor$ and $\delta_{T,R}=\ell e^a e^{-aT}R$, where $\ell=|1+w|+|w|$. Couple an initial state with law $\pi_m^\alpha$ to $q^*$, with the same future noise. Since the law is exactly stationary and the initial state is independent of the future noise,

$$
\mathbb P_{q^*}(h(X_N)<-\delta_{T,R})\,
\pi_m^\alpha(\|X-q^*\|\le R)\le p_m^\alpha
$$
$$
\le\mathbb P_{q^*}(h(X_N)\le\delta_{T,R})
+\pi_m^\alpha(\|X-q^*\|>R).
$$

**Window limit.** Put $V_T(d)=\inf_{h(\varphi(T))\le d}I_T(\varphi)$, and define $V_T^o$ in the same way with a strict inequality. Controls with bounded action have uniformly bounded trajectories. Also, their last excursion outside a fixed neighborhood of $q^*$ has a bounded duration. To see this without assuming a quadratic cost, put

$$
\kappa_1(\rho)=\inf_{|v|\ge\rho}\frac{\Lambda^*(v)}{|v|}>0,
\qquad W=\sum_{b\in\{1,c\}}|\varphi_b-1|/b.
$$

The drift gives $d|\varphi_b-1|/dt\le-ab|\varphi_b-1|+b|v|$. If we cut $|v|$ at $\rho$, its large part is bounded by $\Lambda^*(v)/\kappa_1(\rho)$. This bounds the trajectory uniformly for a fixed action. On an interval outside radius $\eta$, take $\rho=a\eta/4$ and integrate
$\dot W\le-a\eta/2+2|v|\mathbf1_{|v|\ge\rho}$.
The length of the interval is bounded in terms of $\eta$, the initial $W$ and the action bound.

Near $q^*$ the real and frozen dynamics are exactly linear, with $A=-a\operatorname{diag}(1,c)$ and $B=(1,c)^T$. Since $\det[B,AB]=ac(1-c)\ne0$, the Gramian on unit time is invertible. The steering control stays small when the end point moves a little. Since $\Lambda^*$ is smooth at zero, the cost is at most $C\|y-q^*\|^2$.

Take a sequence of longer and longer paths with bounded action, whose terminal readout tends to a nonpositive value. Cut each path at its last visit to the ball of radius $\eta$ around $q^*$. Replace the part before the cut by the local steering control on unit time, and pad with zero control. By the excursion estimate, the remaining duration is uniformly bounded. So all the new drivers live on one fixed window, and they cost at most the original action plus $C\eta^2$. Since the fixed-window rate is good and the solution map is continuous, we get a limit path in the closed error set. Letting $\eta$ go to zero proves

$$
\liminf_{n\to\infty}V_{T_n}(d_n)\ge V_m
\quad\text{for }T_n\to\infty,\ d_n\to0.
$$

**Open and closed values.** Take a path with finite cost that ends on $h=0$. Move its end point a little into $h<0$. The inverse end point flow turns this into a small change of the initial state near $q^*$. Put in front a local steering control on unit time, from $q^*$ to this new initial state (its cost goes to zero), and then replay the original driver. So the open and closed infima are equal. A strictly feasible finite path can be padded at $q^*$ to any longer horizon, which gives the matching upper limit for open windows.

Use the upper and lower finite-window LDP bounds in the probability sandwich. First let $\alpha\downarrow0$, then $T\to\infty$ with $R$ fixed, and at last $R\to\infty$. The two window limits give $-V_m$, and the stationary tail goes away because $\kappa(R)\to\infty$. This covers also the case $V_m=\infty$. Subtracting the two limits is allowed when both values are finite, as said in Theorem 2.

# Appendix C. The first-order expansion and the RR sign

A control on the infinite past with finite action has a unique controlled path that tends to $q^*$ in the past. Truncation, contraction and the window argument show that the infimum over these controls is $V_m$. The convergence to $q^*$ comes from the small/large control bound above, applied to the past action, which vanishes, and then letting the small-control threshold go down.

On an $L^2$ ball $\|v\|\le\beta$, write $g_b^{\varepsilon,v}=g_b^{0,v}+d_b$. For $\varepsilon<1$,

$$
d_b(\tau)=\varepsilon\int_{-\infty}^\tau
b e^{-b(\tau-s)}(-g_b^{0,v}(s)-d_b(s))_+ds
$$

is a contraction equation in the sup norm. Its fixed point is nonnegative and satisfies $\|d_b\|_\infty\le\varepsilon\sup(-g_b^{0,v})_+$. By Cauchy-Schwarz, the last term is at most $\sqrt{b/2}\,\beta$. Since the positive part is 1-Lipschitz,

$$
|D_b(v)-D_b(v')|\le\sqrt{b/2}\|v-v'\|_2,
\quad |d_b(0)-\varepsilon D_b(v)|\le C\varepsilon^2.
$$

So the end point expansion of Section 5 holds uniformly on the ball. For small positive $\varepsilon$ and $M$ large enough, the scaled frozen optimizer $(1+\varepsilon\Delta(v^*)+M\varepsilon^2)v^*$ is strictly feasible, and it gives
$K_R\le K_F+\varepsilon\Delta(v^*)/W_w+O(\varepsilon^2)$.

For the lower bound, write a feasible control in the ball as $v^*+z$. Then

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

The upper bound above keeps the near-minimizers in a fixed energy ball. All the constants are bounded on compact parameter sets with $c>1$, which proves the uniform statement. We do not use any transversality assumption.

**RR sign.** For $w=1/(c-1)$ and $z=e^s$, the frozen optimal gaps are

$$
P_1=1-\frac{c+1}{c-1}z+\frac2{c-1}z^c,
\quad P_c=1-\frac{2c}{c-1}z+\frac{c+1}{c-1}z^c.
$$

They satisfy

$$
P_1-z^{c-1}P_c=(1-z^{c-1})
\left[1-\frac{c+1}{c-1}(z-z^c)\right]>0\quad(0<z<1).
$$

The largest subtracted term is $Q_c=((c+1)/c)c^{-1/(c-1)}<1$, because $\log(1+1/c)<1/c$ and $\log c>1-1/c$. Where $P_1<0$, the identity gives $z^{c-1}(-P_c)>-P_1$. This region has positive length, since $P_1(1)=0$ and $P_1'(1)=1$. Elsewhere the inequality between the positive parts holds with $\le$. Integrating gives $D_c/c>D_1$, so $J=(D_c-cD_1)/(c-1)>0$.

**Proof of Theorem 4.** *Lower bound.* Let $\varphi=\Psi_{q^*}^R(\zeta)$ be a path of finite cost with $H(T)\le0$, where $H=c\varphi_1-\varphi_c$ is the RR readout times $c-1$. The driver cancels in $H$:

$$
\dot H=c\,[F_R(\varphi_1)-F_R(\varphi_c)],
$$

so $H$ is continuously differentiable, although $\zeta$ is only absolutely continuous. $H(0)=c-1>0$. Let $t^*$ be the first time with $H=0$. Then $\dot H(t^*)\le0$, and since $F_R$ is strictly decreasing, $\varphi_1(t^*)\ge\varphi_c(t^*)=c\varphi_1(t^*)$. So $\varphi_1(t^*)\le0$. The path cut at $t^*$ costs no more and ends in $\{y_1\le0\}$, which is the closed error set of the weight $w=0$. So $V_R(w)\ge V_R(0)$, and $V_R(0)=V_F(0)$ by Corollary 1. This is the continuous version of Proposition 1. For Gaussian noise $V_F(0)=ar^2$, because $k_0(s)=e^s$ and $W_0=1/2$.

*Upper bound.* Work in the normalized time, where $1+\varepsilon=1/(1-\gamma)$. Take the control $v(\tau)=-me^{\tau}$ on $(-\infty,0]$ with

$$
m=2e^{\kappa_c/(1+\varepsilon)},\qquad\text{cost}\quad \tfrac12\|v\|_2^2=\frac{m^2}4=\exp\big(2\kappa_c(1-\gamma)\big).
$$

While a gap is nonnegative it follows the frozen equation, so $g_b(\tau)=1-\frac{mb}{b+1}e^{\tau}$. The fast gap reaches zero at $e^{\tau_c}=(c+1)/(mc)$ and the slow one at $e^{\tau_1}=2/m$, and $\tau_c<\tau_1\le0$ because $m\ge2$. Below zero the equation is $dg_b/d\tau=b[(1+v)-(1+\varepsilon)g_b]$. At $\tau_c$, $1+v=-1/c<0$, and at $\tau_1$, $1+v=-1$; since $v$ is decreasing, both gaps stay negative after their hitting time.

For the slow gap, $1+v\le-1$ on $[\tau_1,0]$, so

$$
g_1(0)=\int_{\tau_1}^0e^{(1+\varepsilon)s}(1+v(s))\,ds\le-\frac{1-(2/m)^{1+\varepsilon}}{1+\varepsilon}=-\frac{1-e^{-\kappa_c}}{1+\varepsilon}.
$$

For the fast gap, the value $(1+v(0))/(1+\varepsilon)$ is the lowest equilibrium of its equation on $[\tau_c,0]$, and the gap starts above it, so it cannot cross it:

$$
g_c(0)\ge\frac{1+v(0)}{1+\varepsilon}=-\frac{m-1}{1+\varepsilon}.
$$

The end point is in the closed error set if $cg_1(0)\le g_c(0)$, and this holds if $c(1-e^{-\kappa_c})\ge m-1$. With $e^{-\kappa_c}=(c-1)/(2c)$ the left side is $(c+1)/2$, so the condition is $m\le(c+3)/2$, that is $e^{\kappa_c/(1+\varepsilon)}\le(c+3)/4$, which is the assumption on $\gamma$. By the infinite-horizon form of the variational problem (first paragraph of this appendix), $K_R\le m^2/4$. Finally $W_w=c/(2(c+1))$ at the RR weight, so $K_F=(c+1)/c$. $\square$

A replay of this control with the real dynamics for $c\in\{1.5,2,3,5\}$ and $\gamma$ up to .999 gives a nonpositive readout in all cases (`gamma_one_check.py`).

The extension to a strongly convex non-Gaussian cost also needs a finite frozen KKT multiplier, and a neighborhood of the optimizer where the second derivative of the cost is bounded. For binary noise, uniformity has to stay at a positive distance inside the feasibility region. We do not claim uniformity up to its boundary.

# Appendix D. An extension with exactly matched covariances

Two nonterminal states alternate under A, with independent rewards $.06375\pm.01$, discount $7/8$, and reward $.5$ for the terminal action B. One state-action pair is selected IID and uniformly. If we omit the B updates, which change nothing, the selector of the A state is uniform. The two learners share the selected state and the reward. Their normalized state gaps have equilibrium one.

For the frozen pair let $A=\left(\begin{smallmatrix}1&-\gamma\\-\gamma&1\end{smallmatrix}\right)$ and steps $s_1,s_2$. With $E_i=e_ie_i^T$,

$$
K_{\ell m}=\frac{s_\ell s_m}{s_\ell+s_m-s_\ell s_m},\qquad
\Sigma=K\otimes A^{-1},\qquad B_i(s)=I-sE_iA.
$$

A direct multiplication gives $B_i(s)A^{-1}B_i(t)^T=A^{-1}-(s+t-st)E_i$. So each selected-coordinate kernel keeps the same paired covariance and the same sub-Gaussian proxy. With $s_1=\alpha,s_2=2\alpha$, the plain step

$$
\beta(\alpha)=\frac{2\alpha(2-3\alpha+2\alpha^2)}{6-11\alpha+6\alpha^2}
$$

matches exactly the whole covariance of the frozen RR state gaps. The common-past coupling and the frozen tail bound make the real/frozen corrections of the moments exponentially small. In the Jensen step for the random filter, we expand over fixed state coordinates and condition on the current and future IID selectors; the state before the update is independent of these selectors. This shows that the means and the covariance matrices of the two real algorithms agree beyond all orders. We do not claim that their higher moments agree.

A symmetric mean control with $\eta=24/25$ and $u(t)=-6a\eta(e^{at}-e^{2at})$, $a=1/8$, is run for 192 A-clock units after the asynchronous time change. It tilts only the selected reward. A rational end point certificate gives each final RR state gap below $-.001154083$, uniformly over the initial unit box, with total entropy at most $.3475287308805292$. The frozen Chernoff lower exponent for the full policy is $45/128=.3515625$. The shared-control probability argument then gives a ratio liminf at least $.0040337691194708$, against frozen RR and against the covariance-matched real plain learner. The stored certificate encloses the scalar entry and return roots; it does not assume that the state values, which have independent noise, stay symmetric.

This appendix uses finite-control bounds only. It does not claim the stationary variational theorem of Section 4 for asynchronous sampling.
