## Abstract {.unnumbered}

With a constant step size, the last iterate of Q-learning does not settle: at stationarity it keeps fluctuating around the optimal values, and a greedy decision read from it is sometimes wrong. We study the exponential rate of these wrong decisions, without averaging. For one learner, the linearization at the optimal policy (the frozen model) gives the exact exponent of the policy error, for finite MDPs with deterministic transitions, additive reward noise and synchronous sampling, under the stated assumptions. This can fail for the signed Richardson-Romberg (RR) combination of two learners that share the samples, even though both learners use the true max. In a bounded one-state example, the real and frozen pairs agree in every fixed polynomial moment up to errors smaller than any power of the step size, and yet the ratio of their RR error probabilities has an exponent above 0.07315; in a three-state cycle it is above 0.0538. Both bounds also hold against a real single learner with the same leading variances, so the effect appears between two real algorithms. We prove that the stationary exponent is the value of a shared-control variational problem, and we use this to measure the loss. With Gaussian noise and step ratio $c>1$, the ratio of the real RR exponent to that of the variance-matched learner tends to $c/(c+1)$ in the one-state model as the discount factor tends to one, and on every homogeneous cycle of fixed length its limsup is at most this value, while the linearization predicts one. For small discount factors we give an expansion with a quadratic remainder. Our results concern decision risk at equal leading variance; they do not rank RR and plain Q-learning in general.\footnote{AI tools assisted with English editing, selected mathematical calculations, and Lean formalization of selected proof components.}

# 1. Introduction

With a constant step size, Q-learning stays adaptive, but its last iterate no longer converges to the optimal values. It keeps fluctuating around them, and under suitable assumptions its law converges to a stationary distribution [@pflug1986; @fort1999; @zhang2024]. This stationary point of view is now a standard way to study bias, averaging and extrapolation: averaging can reduce the estimation error [@polyak1992; @bach2013], and the stationary mean can be expanded in powers of the step size [@dieuleveut2020].

In the end, however, an agent has to choose an action, and in Q-learning [@watkins1992] a greedy decision depends only on the sign of an action gap [@farahmand2011]. When the optimal gap is fixed and positive, a wrong decision at stationarity can have a probability of order $e^{-V/\alpha}$, where $\alpha$ is the step size and $V$ is the error exponent; a larger exponent means fewer errors at small steps. Exponents of this kind also appear in ordinal optimization [@glynn2004] and in best-arm identification [@audibert2010; @kaufmann2016]. Here we study this exponent for a signed combination of coupled Q-learning iterates.

Richardson-Romberg (RR) extrapolation runs learners with different step sizes on the same data and combines their outputs with weights of opposite signs, usually chosen to remove the leading bias term. It has been studied for SGD [@dieuleveut2020], for stochastic approximation with Markovian noise [@huo2023; @allmeier2024] and for Q-learning [@zhang2024]. These analyses rely on a bias expansion and a variance, so they describe how well the target is estimated. We ask whether they also describe the probability of choosing a wrong action.

To answer this, we compare two recursions with the same samples and the same equilibrium. The real recursion uses the Bellman max at every update. The frozen recursion always bootstraps on the unique optimal action; it is therefore linear, and it coincides with the real one near the optimal Q-function. A rare path may leave this region before the combined output makes an error, and this is where the two recursions can differ.

Some of this is expected. A change that happens only on an exponentially rare set can leave every algebraic moment expansion unchanged; for the mean bias, a related all-orders bound is already known for Type-B MDPs under moment assumptions [@prelimit2026, Theorem 3.6(3) in the arXiv version]. More generally, a linearization can miss rare events. Our question is narrower: why is the frozen analysis exact for one learner, but wrong for a decision that combines two of them? We answer it in four steps.

1. **One learner.** For finite MDPs with deterministic transitions, additive reward noise and synchronous sampling, the frozen model gives the exact exponent of the full policy error under the assumptions of Section 2.1 (Corollary 1).
2. **A signed combination.** For real RR this equality can fail. We certify the failure in a bounded one-state model and in a three-state cycle (Theorem 1 and Proposition 2). In the scalar model the shared noise cancels, which gives a precise rule for how the readout enters the error set (Proposition 1).
3. **Two real algorithms.** The same certified bounds hold when the reference is a real plain learner whose state gaps have the same leading variances. The loss is therefore a difference between two real algorithms, and not only a defect of the frozen model.
4. **High discount factors.** For Gaussian noise, the ratio of the RR exponent to that of the variance-matched learner tends to $c/(c+1)$ in the scalar model, and its limsup is at most $c/(c+1)$ on every homogeneous cycle of fixed length (Corollary 2 and Theorem 5). The linearization predicts a ratio of one.

Behind these results is Theorem 2, which identifies the stationary exponent with the value of a shared-control variational problem; this is also the quantity that our numerical path search computes. Theorems 3 and 4 treat the small- and high-discount regimes of the scalar model, and the cycle bound has an explicit correction of order $(1-\gamma)n^2$ for fixed $n$.

We use RR because it is the standard signed combination, and not to rank it against plain Q-learning. Our examples have no leading polynomial bias to cancel, so they only test what bias and variance criteria say about decision risk. RR also stores and updates two value tables, while the plain learner needs one; we match leading variances, but not computing time, memory or the full joint covariance. The known guarantees of RR for the bias and for averaged iterates concern other quantities and remain valid. Our decisions are read from the unaveraged last iterate.

**Related work.** Constant-step stochastic approximation has a long history. @pflug1986 and @fort1999 study stationary laws and their small-step limits. For SGD, @mandt2017 use a Gaussian approximation for Bayesian inference, @dieuleveut2020 develop moment expansions and extrapolation, and @yu2021 prove a central limit theorem for averaged iterates under non-convex assumptions.

In numerical probability, @pages2007 uses RR to reduce the weak discretization error while keeping the variance under control through coupled noise. @durmus2016 use correlated chains for stochastic-gradient MCMC, and @huo2023 and @allmeier2024 study bias and extrapolation with Markovian noise. These works motivate the use of coupled learners, but their guarantees concern other observables.

Classical results for Q-learning cover asymptotic convergence and rates with decreasing steps [@tsitsiklis1994; @szepesvari1997; @borkar2000; @evendar2003]. Finite-sample analyses include constant-step and asynchronous settings [@beck2012; @qu2020; @chen2024lyapunov]. @wainwright2019 gives sharp sup-norm bounds, and @li2024 give matching sample-complexity bounds in specific synchronous settings. These are estimation guarantees, whereas we study a stationary decision exponent.

@zhang2024 study constant-step Q-learning, its bias expansion and RR; their central limit theorem concerns temporal averages at a fixed step size. @prelimit2026 study scaled stationary limits and show that, in Type-B MDPs, the mean bias can decay faster than any power of the step size. That result is about the mean and does not assert the joint polynomial moment agreement proved here. In our paper, local agreement is one step of the decision comparison rather than a contribution on its own. The overestimation studied by @thrun1993 and @hasselt2010 is a mean error caused by the max, whereas our bounded examples concern a change in a rare-event exponent.

Concentration results for stochastic approximation control the deviations of the iterates [@mou2020; @durmus2021; @chen2025], and multiplicative noise can lead to heavy-tailed stationary laws [@hodgkinson2021; @gurbuzbalaban2021]. Our certified examples have bounded additive noise, so they belong to a concentrated family; the question is how the max changes a decision exponent there.

The large-deviation tools we use are classical [@freidlin2012; @dupuis1989; @kushner2003; @dembo2010], and @azizian2024 use them to study the long-run distribution of SGD. Our stationary result applies them to a Lipschitz recursion with a Bellman max and a shared noise of lower dimension. Finally, action-gap analyses [@farahmand2011; @bellemare2016] explain why errors in value estimates and errors in decisions deserve separate attention.

# 2. Model and the decision observable

## 2.1. Deterministic transitions with noisy rewards

Theorem 2 and Corollary 1 hold for the following class. Assume $0\le\gamma<1$. A finite MDP has deterministic transitions: the pair $(s,a)$ leads to the state $f(s,a)$, or terminates. Its reward at update $k$ is $\bar r(s,a)+\xi_k(s,a)$. The noise vectors $\xi_k\in\mathbb R^d$, where $d$ is the number of state-action pairs, are IID and centered with a positive definite covariance, and $\Lambda(\theta)=\log\mathbb E e^{\langle\theta,\xi\rangle}$ is finite for every $\theta\in\mathbb R^d$. Sampling is synchronous, as in [@wainwright2019; @li2024]: every pair is updated at every step. Each state has a unique optimal action $\pi^*(s)$. Let $\mathcal T$ be the Bellman optimality operator of the mean rewards and $\mathcal T_{\pi^*}$ the Bellman operator of $\pi^*$. Two learners with steps $\alpha$ and $c\alpha$, where $c>1$ and $c\alpha\le1$, share all the samples:

$$
Q_b^+=Q_b+b\alpha\,[\mathcal T_m(Q_b)-Q_b+\xi_k],\qquad b\in\{1,c\},\qquad
\mathcal T_R=\mathcal T,\quad \mathcal T_F=\mathcal T_{\pi^*}.
$$

Both operators are $\gamma$-contractions for the sup norm with the same fixed point $Q^*$, and they coincide on the closed region $\bar{\mathcal C}$ where $\pi^*$ is greedy. Put $a=1-\gamma$. Pairs that terminate with a deterministic reward are also allowed; their value is a constant and they are left out of the vector. The decision is read from $Q_w=(1+w)Q_1-wQ_c$. For a finite family $\mathcal L$ of gaps $Q\mapsto Q(s,\pi^*(s))-Q(s,a)$, the error probability is

$$
p_m^\alpha=\pi_m^\alpha\Big(\min_{\ell\in\mathcal L}\ell(Q_w)<0\Big).
$$

A single gap describes the choice between two actions in one state, and the family of all gaps describes the event that the greedy policy of $Q_w$ is not $\pi^*$. If the family is empty, the error event is empty too, and its exponent is $+\infty$.

## 2.2. The one-state example

Theorem 1 and the results of Section 5 are first stated for the simplest member of this class. It has one nonterminal and one terminal state. Action B terminates with reward $b_0=1/2$. Action A returns to the nonterminal state with reward $\mu+\sigma Z_k$, where the noise is independent across updates. Set

$$
a=1-\gamma>0,\qquad \Delta=\mu/a-b_0>0,\qquad
r=\Delta/\sigma,\qquad g=(Q_A-b_0)/\Delta.
$$

The optimal normalized gap is one. The value of B stays at $b_0$ if it starts there, and it equals $b_0$ at stationarity. We count only A updates, since adding IID B updates, which leave the values unchanged, does not change the stationary law of A. The two learners use the steps $\alpha$ and $c\alpha$, with $c>1$ and $0<\alpha\le1/c$, and they share every reward sample. With $\xi_k=Z_k/r$, their recursions are

$$
g_b^+=g_b+b\alpha\,[F_m(g_b)+\xi_k],\qquad b\in\{1,c\},
$$
$$
F_F(g)=a(1-g),\qquad
F_R(g)=a(1-g)+\gamma(-g)_+ .
$$

The subscripts F and R stand for frozen and real, and the real update is exactly Q-learning with its max. The two maps coincide as long as the gap of the learner is nonnegative. The combined gap and its stationary error probability are

$$
h_w(g_1,g_c)=(1+w)g_1-wg_c,\qquad
p_m^\alpha(w)=\pi_m^\alpha(h_w<0).
$$

RR uses $w=1/(c-1)$. In the figures we also use the relative weight $u=w(c-1)$, for which RR is $u=1$, and we write controls as $v$ to avoid a clash with this weight. All decisions in the main theorems are stationary and unaveraged, and limits in the step size are taken with the model parameters fixed.

Our main bounded example is

$$
\gamma=4/5,\quad \mu=.102,\quad \sigma=.01,\quad
Z\in\{-1,1\}\text{ equiprobably},\quad c=2.
$$

The A rewards are then .092 and .112, $Q_A^*=.51$, $\Delta=.01$ and $r=1$. All rewards lie in $[0,1]$, and A is the unique optimal action. Gaussian rewards appear only in Section 5; the bounded separations use no Gaussian approximation.

## 2.3. Homogeneous cycles

The one-state example is the case $n=1$ of a family that we use in Proposition 2 and Theorem 5. The nonterminal states $0,\dots,n-1$ lie on a directed cycle. In state $i$, action A moves to the state $i+1$ modulo $n$ with reward $\mu+\sigma Z_{k,i}$, and action B terminates with reward $b_0$. The $n$ noises are independent, so there are $n$ noise channels. With the normalization of Section 2.2, $g_{b,i}=(Q_b(i,A)-b_0)/\Delta$ and $\xi_k=Z_k/r\in\mathbb R^n$, the two models are

$$
g_b^+=g_b+b\alpha\,[a\mathbf 1+\xi_k-g_b+\gamma P(g_b)_+]\quad\text{(real)},\qquad
g_b^+=g_b+b\alpha\,[a\mathbf 1+\xi_k-g_b+\gamma Pg_b]\quad\text{(frozen)},
$$

where $(Px)_i=x_{i+1}$ and the positive part is taken coordinatewise. All equilibrium gaps equal one. The states are really coupled, since the target of state $i$ uses the value of state $i+1$, and the model belongs to the class of Section 2.1 with $d=n$. The RR state gaps are $h_i=(cg_{1,i}-g_{c,i})/(c-1)$, and the error event is the full policy error $\min_ih_i<0$: the greedy policy of the RR estimate is wrong in at least one state.

# 3. Local agreement and a certified exponential separation

**Theorem 1 (local agreement and separated decisions).** Suppose $Z$ is bounded and centered, has variance one, and satisfies $\log\mathbb E e^{tZ}\le t^2/2$. The real and frozen pairs have unique stationary laws. Couple them through their common infinite past. For every fixed polynomial $P$ and every $m>0$,

$$
\left|\mathbb E P(g_{R,1},g_{R,c})-
\mathbb E P(g_{F,1},g_{F,c})\right|=o(\alpha^m).
$$

Both centered pairs, divided by $\sqrt\alpha$, have a Gaussian limit with covariance

$$
\Sigma_{ij}=\frac{b_i b_j}{ar^2(b_i+b_j)},\qquad (b_1,b_2)=(1,c).
$$

In the bounded binary example of Section 2, let $p_P^\alpha$ be the error probability of the real plain learner with step $2\alpha/3$. Then

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha(1)}{p_F^\alpha(1)}
>0.07315,\qquad
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha(1)}{p_P^\alpha}
>0.07315.
$$

Real RR and real plain have the same leading variance $\alpha/(3ar^2)$ in normalized gap units.

The moment statement concerns the *joint pair*, so it covers every polynomial of the combined output, which is much more than matching the mean and the variance. The comparison with the plain learner, on the other hand, matches only the leading variance and not the higher moments. Appendix D gives an IID asynchronous example in which the frozen covariances match exactly and the corrections for the two real algorithms are exponentially small.

**Proof outline.** Each scalar update is increasing and contracts with factor $1-ab\alpha$, and bounded noise gives a common compact support. Under the coupling through the common past, $g_R\ge g_F$, and the difference is a geometric average of past negative real gaps. A sub-Gaussian bound on the frozen tail bounds these negative gaps by $C e^{-\kappa/\alpha}$. Jensen's inequality carries this bound over to the moments of the difference, and the compact support extends it to every fixed polynomial. The frozen Gaussian limit follows from a representation as a triangular array of independent terms, and the coupling transfers it to the real pair. Details are in Appendix A.

The numerical constants come from the following bounds, stated in the physical $\alpha$-scaled time.

| Quantity | Certified bound |
|:--|--:|
| Entropy cost of a shared real RR control | $U<0.2299978586$ |
| Frozen RR exponent | $L_F>0.3031531176$ |
| Frozen plain exponent at $2\alpha/3$ | $L_P>0.3040977247$ |
| Uniform controlled terminal RR gap over $[0,2]^2$ | $<-0.0000327418$ |
| Common probability-ratio exponent | $>0.07315$ |

Table: Certified bounds for the one-state example.

The control has 4000 rational means on fixed cells over a horizon of 80, and the enclosure of its end point covers every initial point in the stationary unit box. The cells are fixed before $\alpha$ goes to zero. A finite-horizon change of measure then gives $\liminf\alpha\log p_R^\alpha\ge-U$, and Chernoff bounds give the upper bounds for the two references. A scalar monotone coupling bounds the error of the real plain learner by that of the frozen one. Appendix A treats the arithmetic and the probabilistic arguments separately, and it also shows the certified control.

A stationary binary simulation at $\alpha=.05$ gives real RR/frozen RR $=5.524$ (paired 95% interval $[5.152,5.923]$) and real RR/matched real plain $=6.766$ (interval $[6.476,7.094]$). These finite-step ratios only illustrate the effect. They are not estimates of the certified bound on the limiting exponent, and they do not mean that RR is worse than plain at the same slow step.

## 3.1. A three-state cycle

Theorem 1 concerns a scalar pair, so one may ask whether the separation is an accident of dimension one. The next result shows that it is not.

**Proposition 2 (three coupled states).** Take the cycle of Section 2.3 with $n=3$, $\gamma=19/20$, $c=2$, $b_0=1/2$ and A rewards $.0255+.01Z_i$, where the $Z_i$ are independent fair signs. Then $Q_A^*=.51$, $r=1$ and all rewards lie in $[0,1]$. Let $p_R^\alpha$ and $p_F^\alpha$ be the stationary probabilities of the full policy error of the real and of the frozen RR estimate. Under the coupling through the common past, the real and frozen pairs agree in every fixed polynomial moment up to $o(\alpha^m)$ for every $m$, and

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha}{p_F^\alpha}>0.0538,\qquad
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha}{p_P^\alpha}>0.0538 .
$$

Here $p_P^\alpha$ is the full policy error of the real plain learner with step $\rho\alpha$, $\rho=346102/510489\approx.678$. With this step, the state gaps of the plain learner have the same leading variance as the RR state gaps.

| Quantity | Certified bound |
|:--|--:|
| Entropy cost of a shared real control | $U<0.1533248893$ |
| Frozen exponent, RR and plain at $\rho\alpha$ | $L>0.2071977336$ |
| Terminal RR gap of state 0, uniformly over $[0,2]^6$ | $<-0.0138523$ |
| Terminal RR gaps of states 1 and 2 | $>0.0490$ |
| Probability-ratio exponent | $>0.0538$ |

Table: Certified bounds for the three-state cycle.

The paired process has six coordinates, driven by three independent noise channels. We found the control by a numerical search with the three channels free, and the result is not symmetric: at the end only state 0 is wrong, while the other two RR gaps are positive. As for Theorem 1, the proof uses only the saved control and its certificate. This control has 2400 cells with rational means. An enclosure in integer arithmetic follows the real ODE through every switch of the max and covers all initial points in $[0,2]^6$. The entropy is bounded by a rational series, and the frozen bound is a Chernoff bound with the exact covariance; Appendix A.7 gives the details. By Theorem 2 the ratio exponent has a limit in this model, namely $V_F-V_R$, so the bound holds for this difference. The plain reference matches the leading variance of each state gap, but not the whole covariance matrix and not the higher moments.

![The certified three-state control, replayed from the equilibrium for display (the last 12 time units out of 240). Left: the three control means. Middle: the gaps of the slow (solid) and fast (dashed) learner in the three states. Right: the three RR state gaps; only state 0 ends wrong. The cost and the end point are certified separately, uniformly over the initial box; we do not claim that this control is optimal.](figures/paper_three_state.svg)

# 4. Internal switching and an exact variational description

## 4.1. RR cancels the common innovation

**Proposition 1 (entry in the one-state model).** For any shared additive noise, define $H_n=cg_1(n)-g_c(n)$. In either model,

$$
H_{n+1}-H_n=c\alpha\,[\psi(g_c(n))-\psi(g_1(n))],
$$

where $\psi_R(x)=x-\gamma x_+$ and $\psi_F(x)=ax$. If $H_n\ge0$ and $H_{n+1}<0$, then
$g_c(n)<g_1(n)<0$.

*Proof.* The shared constant and the noise cancel exactly. Since $\psi$ is increasing, $H$ can decrease only if $g_c<g_1$. Since $\psi$ is also 1-Lipschitz,

$$
H_{n+1}\ge c(1-\alpha)g_1-(1-c\alpha)g_c
\ge(c-1)g_1.
$$

The sign then follows from $c\alpha\le1$. $\square$

This is a statement about entry, that is, about the values just before the update at which the readout becomes negative. It does not say that every point of the RR error set has two negative gaps: both learners can recover later while the signed readout stays wrong. Looking only at the end point of a rare path can therefore hide the policy changes along it.

## 4.2. The stationary exponent equals the shared-control value

In this subsection the model is any member of the class of Section 2.1. Write $X=(Q_1,Q_c)\in\mathbb R^{2d}$, $q^*=(Q^*,Q^*)$, $G_m(Q)=\mathcal T_m(Q)-Q$ and $h(X)=\min_{\ell\in\mathcal L}\ell(Q_w)$, and let $\Lambda^*$ be the Legendre transform of $\Lambda$. For an absolutely continuous driver $\zeta:[0,T]\to\mathbb R^d$ with $\zeta(0)=0$, let $\Psi_x^m(\zeta)$ be the solution of

$$
\varphi_b(t)=x_b+\int_0^t bG_m(\varphi_b(s))\,ds+b\zeta(t),\qquad b\in\{1,c\}.
$$

The control cost is $A_T(\zeta)=\int_0^T\Lambda^*(\dot\zeta)dt$. Since the driver is shared by the two learners, this cost is paid only once. Define

$$
S_m(y)=\inf_{T>0,\,\Psi_{q^*}^m(\zeta)(T)=y}A_T(\zeta),\qquad
V_m=\inf_{h(y)\le0}S_m(y).
$$

In the one-state example, after the normalization of Section 2.2, $G_m=F_m$, $q^*=(1,1)$ and $h=h_w$, and we write $V_m(w)$.

**Theorem 2 (stationary decision exponent).** For every model of the class of Section 2.1, every $w$ and every family $\mathcal L$,

$$
\lim_{\alpha\downarrow0}\alpha\log p_m^\alpha=-V_m,\qquad
V_m=\inf_{h(y)<0}S_m(y),\qquad m\in\{R,F\}.
$$

The value can be infinite. If $V_R$ and $V_F$ are both finite, the probability-ratio exponent exists and equals $V_F-V_R$; we never subtract two infinite values.

The max causes no difficulty for the contraction principle on a fixed window: the drift is globally Lipschitz, and the solution of the integral equation depends continuously on the driver in the uniform norm. The main additional step is to pass from finite windows to the stationary law. Because the update is a contraction for the sup norm, a coupling gives an exact sandwich for the probability, and a cut at the last exit from a neighborhood of $q^*$ brings the paths of bounded action back to a fixed window. Near $q^*$ both models are the same linear system, and this system is controllable as soon as $c\ne1$, even though the noise has only $d$ dimensions for $2d$ coordinates. This gives a cheap replacement for the part of the path that was cut, and it also shows that the open and the closed error sets have the same value. The proof is in Appendix B and relies on standard results from @dembo2010 and @mogulskii1977. Sampled transitions are not covered by this additive-driver argument, because their update noise depends on the current values.

**Corollary 1 (one learner alone).** Take $w=0$ and let $\mathcal L$ contain all the gaps, so that the error is "the greedy policy of the slow learner is not $\pi^*$". Then $V_R=V_F$. The same holds for the fast learner alone ($w=-1$).

*Proof.* The two learners share the driver $\zeta$, but each one follows its own equation. Take a path whose first component ends in $\{\min_\ell\ell\le0\}$. It starts at $Q^*$, where all gaps are positive, so there is a first time $t^*$ at which some gap is zero, and before $t^*$ the first component stays in $\bar{\mathcal C}$. There $\mathcal T=\mathcal T_{\pi^*}$, so up to $t^*$ the same driver gives the same first component in the two models. Cutting the path at $t^*$ does not increase the cost, hence the two infima are equal. $\square$

So the linearization is not wrong for rare decisions in general: in the whole class, it gives the exact exponent of the policy error of each learner on its own. By Theorem 1 and Proposition 2, however, it gives a wrong exponent for their signed combination, both in the one-state example and in the three-state cycle. In the scalar model, Proposition 1 explains the difference. A single learner makes its first error on the boundary where the two models agree, whereas the RR readout enters its error set only after both learners have crossed this boundary. The cancellation behind Proposition 1 is general: in the class of Section 2.1, $H_n=cQ_1(n)-Q_c(n)$ satisfies $H_{n+1}-H_n=c\alpha[\Psi(Q_c(n))-\Psi(Q_1(n))]$ with $\Psi(Q)=Q-\mathcal T_m(Q)$, and there is no noise term. The sign conclusion of Proposition 1, however, uses that the one-state example is scalar. For the three-state cycle we have no general entry statement, but the certified path shows the same picture: the slow gap of state 0 and the three fast gaps each become negative at some time along it, and this is part of the certificate.

Theorem 2 identifies the object that the numerical study of the one-state model computes. It does not prove that a finite search finds the global minimum of this object, but the bounded certificate is a valid separation bound whether or not the numerical minimum is global.

# 5. A predictive first-order correction

Assume Gaussian noise $\xi\sim N(0,1/r^2)$. With $\tau=at$ and $\varepsilon=\gamma/a$, let $v=\dot\zeta/a$ be the normalized control. Then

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

Hence, after the small-step stationary limit, the real/frozen probability-ratio exponent expands as

$$
V_F-V_R=2ar^2\varepsilon K_FJ(c,w)+O(ar^2\varepsilon^2).
$$

This is a statement about iterated limits, not about a joint limit in $\alpha$ and $\gamma$. We do not claim uniform constants for RR as $c\downarrow1$, because the RR weight $1/(c-1)$ blows up.

The proof only uses that the frozen constraint is affine and that the cost grows quadratically; it needs no derivative of the max. On a ball of bounded energy,

$$
h_w(g^{\varepsilon,v}(0))=1+\langle k_w,v\rangle
+\varepsilon\Delta(v)+R_\varepsilon(v),
\quad \Delta=(1+w)D_1-wD_c,
$$

where $|R_\varepsilon|\le C_R\varepsilon^2$ and $\Delta$ is Lipschitz in $L^2$. Writing $v=v^*+z$, feasibility and a completion of the square absorb the term $\varepsilon\|z\|$ into an $O(\varepsilon^2)$ error, and a small rescaling of $v^*$ gives the matching upper bound. Details are in Appendix C.

At the RR weight, $J(c,1/(c-1))>0$ for every fixed $c>1$. This sign comes from an analytic identity for the signed memory, given in Appendix C. We do not need a general sign theorem for all weights here, and we leave it open.

One consequence needs no sign result at all. If the frozen optimal trajectory has no negative gap, then $D_1=D_c=0$ and the same trajectory is feasible for the real model, so

$$
0\le K_F-K_R\le C\varepsilon^2.
$$

This gives a precise first-order criterion, although it does not exclude a cheaper excursion out of the policy region at second order, or for larger discount factors.

## 5.1. Discount factors close to one

Theorem 3 concerns small discount factors. We now turn to discount factors close to one, which are the usual case in reinforcement learning.

**Theorem 4 (the scalar RR gain disappears when $\gamma\to1$).** Take the RR weight $w=1/(c-1)$ with $c>1$. For every noise as in Theorem 2 and every $\gamma$, $V_R(w)\ge V_R(0)=V_F(0)$; that is, the RR exponent is at least the exponent of the slow learner alone. For Gaussian noise, where this exponent is $K_P=1$ in normalized units, put $\kappa_c=\log(2c/(c-1))$. If $1-\gamma\le\log((c+3)/4)/\kappa_c$, then

$$
1\le K_R\le\exp\big(2\kappa_c(1-\gamma)\big).
$$

In particular $K_R\to1$ as $\gamma\to1$, while $K_F=(c+1)/c$ for every $\gamma$.

Thus, for discount factors close to one, the frozen analysis predicts that RR multiplies the exponent of the slow learner by $(c+1)/c$, while the true factor tends to one. For $c=2$ the condition reads $\gamma\ge.84$ and the bound is $e^{2.78(1-\gamma)}$. For each fixed $\gamma<1$, the real and frozen pairs still have the same Gaussian limit, and their moments agree to every algebraic order in the step size, so these local expansions cannot reveal the change in the exponent.

The mechanism is as follows. When $\gamma$ is close to one, a learner with a negative gap is pulled back to zero at rate one in the time $t$, whereas above zero all rates are of order $a=1-\gamma$. In the normalized time, the region below the boundary is therefore very stiff. The fast learner reaches zero first. If the control keeps pushing, the fast learner stays just below zero under the same control, while the slow learner continues down to zero. The proof uses a control that makes both gaps negative and then makes the RR readout nonpositive. In the frozen model nothing holds the fast learner below zero; it goes far down, and bringing the readout back to zero needs a longer and more expensive push. The proof is in Appendix C.

The slow learner has a larger leading variance than RR. To compare at equal leading variance, we use a plain learner with step $\beta=c\alpha/(c+1)$, whose leading variance $\beta/(2ar^2)$ is the leading variance of the RR gap. We write $I=-\lim\alpha\log p^\alpha$ for an exponent measured in the variable $\alpha$, also for the learner with step $\beta$.

**Corollary 2 (RR against the variance-matched learner).** In the one-state Gaussian model, let $I_{RR}$ be the exponent of real RR and $I_P$ the exponent of the real plain learner with step $c\alpha/(c+1)$. Then $I_P=\frac{c+1}{c}ar^2$ for every $\gamma$, and if $1-\gamma\le\log((c+3)/4)/\kappa_c$,

$$
\frac{c}{c+1}\le\frac{I_{RR}}{I_P}\le\frac{c}{c+1}\exp\big(2\kappa_c(1-\gamma)\big),
\qquad\text{so}\qquad
\lim_{\gamma\uparrow1}\frac{I_{RR}}{I_P}=\frac{c}{c+1}.
$$

In the frozen model this ratio equals one for every $\gamma$.

*Proof.* By Corollary 1 and Theorem 2, the plain learner with step $\beta$ has $\lim\beta\log p=-V_F(0)=-ar^2$, and $\alpha=(c+1)\beta/c$. The rest follows from Theorem 4, with $I_{RR}=ar^2K_R$. $\square$

Here both sides are real algorithms with equal leading variances. For $c=2$, RR keeps only two thirds of the exponent of the matched learner in the limit, so it loses one third. The upper bound is below one when $2\kappa_c(1-\gamma)<\log((c+1)/c)$, which for $c=2$ means $\gamma\ge.86$. As in Theorem 4, the limit $\alpha\to0$ is taken first, and then $\gamma\to1$.

## 5.2. Cycles of any fixed length

The same number appears on the whole family of Section 2.3. Let $n\ge1$ and take Gaussian noise $\xi\sim N(0,I_n/r^2)$. With $\theta_k=2\pi k/n$, $x_k=1-\gamma\cos\theta_k$ and $y_k=\gamma\sin\theta_k$, define

$$
S_n=\sum_{k=1}^{n-1}\frac1{x_k},\qquad
T_n=\sum_{k=1}^{n-1}\frac{c(c+1)(x_k^2+y_k^2)}{x_k[(c+1)^2x_k^2+(c-1)^2y_k^2]},\qquad
\rho_n=\frac{c/(c+1)+aT_n}{1+aS_n}.
$$

These sums are empty for $n=1$. For $0<\gamma<1$ they satisfy $S_n\le(n^2-1)/(6\gamma)$ and $\frac{c}{c+1}S_n\le T_n\le\frac{c(c+1)}{(c-1)^2}S_n$.

**Theorem 5 (homogeneous cycles).** Take the RR weight and $c>1$. Let $I_{RR,n}$ be the exponent of the full policy error of real RR, and $I_{P,n}(\rho)$ that of the real plain learner with step $\rho\alpha$.

(a) *Variances.* The leading variance of a state gap is $\rho\alpha(1+aS_n)/(2anr^2)$ for the plain learner with step $\rho\alpha$, and $\alpha(c/(c+1)+aT_n)/(2anr^2)$ for RR. They are equal exactly when $\rho=\rho_n$. Moreover $\rho_n=c/(c+1)$ for $n\le2$, and $c/(c+1)\le\rho_n\le c/(c+1)+aT_n$ for every $n$.

(b) *The plain learner.* $I_{P,n}(\rho)=anr^2/[\rho(1+aS_n)]$. In particular $I_{P,n}(\rho_n)=anr^2/(c/(c+1)+aT_n)$, and this is also the exponent of frozen RR.

(c) *Real RR.* If $1-\gamma\le\log((c+3)/4)/\kappa_c$, then $I_{RR,n}\le anr^2\exp(2\kappa_c(1-\gamma))$.

Hence, against the plain learner with exactly the same leading variance, and against the one with step $c\alpha/(c+1)$,

$$
\frac{I_{RR,n}}{I_{P,n}(\rho_n)}\le\Big(\frac{c}{c+1}+(1-\gamma)T_n\Big)e^{2\kappa_c(1-\gamma)},
\qquad
\frac{I_{RR,n}}{I_{P,n}(c/(c+1))}\le\frac{c}{c+1}\big(1+(1-\gamma)S_n\big)e^{2\kappa_c(1-\gamma)} .
$$

For fixed $n$ both right-hand sides tend to $c/(c+1)$ as $\gamma\to1$, so $\limsup_{\gamma\uparrow1}I_{RR,n}/I_{P,n}\le c/(c+1)$ for the two references.

By (b), the first ratio is also the ratio of the real and the frozen exponent of RR. On these Gaussian cycles, "RR against the matched real learner" and "real against frozen" are thus the same comparison, and the local analysis, which predicts one, is wrong by a factor of at most $c/(c+1)$ in the limit.

The proof (Appendix C) has three short steps. A circulant computation gives the variances and shows that the common mode of the cycle, whose rate is $a$, dominates them as $\gamma\to1$; the other modes only add the bounded sums $S_n$ and $T_n$. Corollary 1 identifies the frozen exponent of the plain learner with its real exponent. Finally, the control of Theorem 4, applied to all the channels at once, keeps the $n$ states equal, so the real cycle follows the one-state path and the cost is multiplied by $n$.

Remarks on the scope of Theorem 5 follow its proof in Appendix C; in particular, RR can lose more than this bound indicates.

# 6. Numerical illustrations and their scope

For the bounded binary example, the numerical search gives $V_F\approx.3031547$ and $V_R\approx.2299759$, a difference of about .07318, very close to the certified .07315. Slopes fitted on paired simulations, about .078--.081 for the step sizes we recorded, are consistent with this but have no certified error bar.

![Gaussian one-state rate candidates for c=2, from the saved phase-diagram data. The frozen curve is analytic; the real curves are numerical action minima from the path search, and their global minimality is not certified. The relative weight is u=w(c-1), so RR corresponds to u=1.](figures/paper_phase.svg)

The Gaussian phase diagram has 195 points: three step ratios, five discount factors and thirteen relative weights. At $c=2$, the frozen RR exponent is 1.5 times the exponent of the slow learner, while the real-max candidates give smaller gains (Table \ref{tab:ratios}).

\begin{table}[tb]
\centering
\caption{One-state Gaussian action ratios computed by the numerical path search. ``Matched plain'' is the real plain learner with the same leading variance as RR.}\label{tab:ratios}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Discount $\gamma$ & .2 & .5 & .8 & .9 & .95 \\
\midrule
Real RR / slow learner & 1.43 & 1.30 & 1.14 & 1.07 & 1.04 \\
Frozen prediction & 1.50 & 1.50 & 1.50 & 1.50 & 1.50 \\
Real RR / matched plain & .95 & .87 & .76 & .71 & .69 \\
Frozen prediction & 1 & 1 & 1 & 1 & 1 \\
\bottomrule
\end{tabular}
\end{table}

Theorem 4 and Corollary 2 explain the right-hand columns of Table \ref{tab:ratios}: the first ratio must tend to one as $\gamma\to1$, and the second to $2/3$. The computed $(K_R-1)/(1-\gamma)$ is .71 at $\gamma=.9$ and .72 at $\gamma=.95$, below the constant $2\kappa_2\approx2.77$ of the theorem, so the bound has the right order but not the right constant.

On this grid the computed maximum is always at RR. This is evidence for this model only; it is neither a theorem nor a rule for choosing weights.

The computations also separate two thresholds. The geometric one is where the frozen optimal path stops crossing an internal boundary; the observed one is where the real and frozen action values become equal. At $c=2$ the geometric threshold is $u_c=2$, while the observed transition is about 2.03 at $\gamma=.2$ and 2.24 at $\gamma=.8$. A frozen candidate that does not switch is therefore not always the cheapest real path. This observation is compatible with the second-order bound of Section 5, and we claim no global threshold theorem or scaling law.

We checked the numerical candidates against frozen closed forms, independent ODE replays and a second discretized control method. A finite search cannot prove global optimality, so the certificates check the saved controls separately, including a strict margin inside the error set.

Appendix E gives numerical illustrations for two models with sampled transitions, outside Theorem 2.

# 7. Discussion

Our counterexamples show a precise limit of local steady-state analysis: very accurate polynomial moments and a correct Gaussian limit do not determine the exponentially small error of a signed readout. In our Q-learning examples, the max inside the learners is invisible locally to all algebraic orders, yet it changes the decision exponent. Since the same local analysis is exact for each learner alone, the failure comes from the combination and not from the max by itself. The effect is large as $\gamma\to1$: against a real learner with the same leading variance, RR loses the fraction $1/(c+1)$ of the exponent in the one-state model, and at least this fraction in the limit on every cycle of fixed length.

The mechanism has a simple discrete signature, and we can measure its effect at both ends of the range of discount factors. The practical message is modest. For a signed output, a bias and variance analysis can make decisions look more reliable than they are, and the gap grows with the discount factor. This is a warning about decision risk, not a judgement on RR as a bias correction.

**Limitations.** Theorem 2 and Corollary 1 require deterministic transitions and synchronous sampling, so that the noise enters as an additive input. With sampled transitions the noise depends on the state, and we only treat such models numerically (Appendix E). The certified separations are proved for two members of the class, the one-state example and the three-state cycle, and not for every MDP of the class. The entry property and Theorems 3 and 4 are proved for the one-state example. Theorem 5 is for homogeneous cycles of fixed length with Gaussian noise; for $n\ge2$ it is an upper bound only, and it matches the leading variance of each state gap but not the covariance between states. The extension in Appendix D uses a separate finite-control argument. Theorem 4 gives the limit $\gamma\to1$ but not the sharp constant. The expansion in Theorem 3 and the bounds in Theorem 4, Corollary 2 and Theorem 5 are iterated limits: first $\alpha\to0$, then $\gamma$. We say nothing about averaged iterates or about the bias, where the known guarantees of RR remain valid. Finally, we do not cover the sign of the first-order correction for weights other than RR, the globally optimal weight, Markov-dependent sampling, or a general classification of switching.

**Reproducibility.** The anonymous supplement contains the complete fixed rational controls, the exact certificate programs and their reference outputs, and `python reproduce.py` regenerates every certified bound deterministically. Appendix F describes the supplement and the scoped Lean formalization.


# References {.unnumbered}

::: {#refs}
:::

# Appendix A. Proof of Theorem 1

Throughout this appendix we work with the one-state example of Section 2.2, and we write $s$ for the step of one learner, $s\in\{\alpha,c\alpha\}$, $s\le1$.

## A.1. Stationary laws

The map $g\mapsto g+s[F_m(g)+\xi]$ is increasing and its difference quotients are in $[1-s,1-as]$, for $m=R$ and $m=F$. Two copies driven by the same noise therefore get closer by the factor $1-as$ at each step, and the chain started in the infinite past defines the unique stationary law. Since $F_m(g)=-\lambda(g-1)$ with $\lambda\in[a,1]$,

$$
|g^+-1|\le(1-as)|g-1|+s|\xi|,
$$

so with bounded noise the stationary law is supported in $I_0=[1-\|\xi\|_\infty/a,\,1+\|\xi\|_\infty/a]$. Since the noise is centered and independent of the present state,

$$
\mathbb E(g^+-1)^2\le(1-as)^2\mathbb E(g-1)^2+s^2/r^2,
\qquad\text{hence}\qquad \mathbb E(g-1)^2\le\frac{s}{r^2(2a-a^2s)}
$$

at stationarity. By Chebyshev's inequality, the stationary mass of $K=[0,2]^2$ is at least $1-C\alpha$.

## A.2. Agreement of the moments

Drive the real and the frozen learner with the same infinite past. Both maps are increasing and $F_R\ge F_F$, hence $g_R\ge g_F$ at all times. The difference $d=g_R-g_F\ge0$ satisfies

$$
d^+=(1-as)d+\gamma s(-g_R)_+,\qquad\text{so}\qquad
d=\frac\gamma a\sum_{j\ge0}\omega_j\,(-g_{R,-1-j})_+,\quad \omega_j=as(1-as)^j,
$$

where $g_{R,-1-j}$ is the real gap $j+1$ steps in the past. The weights $\omega_j$ sum to one. Since $g_R\ge g_F\ge1-\|\xi\|_\infty/a$, we have $(-g_R)_+\le M_0\mathbf 1\{g_F<0\}$ with $M_0=(\|\xi\|_\infty/a-1)_+$. By Jensen's inequality for the weights $\omega_j$ and by stationarity, for every $p\ge1$,

$$
\mathbb E d^p\le\Big(\frac{\gamma M_0}a\Big)^p\,\mathbb P(g_F<0).
$$

The frozen gap is a linear filter of the noise, $g_F-1=\sum_{j\ge0}s(1-as)^j\xi_{-1-j}$. With $\log\mathbb Ee^{tZ}\le t^2/2$ and $\xi=Z/r$, it is sub-Gaussian with variance proxy $s/[r^2(2a-a^2s)]\le s/(ar^2)$, so

$$
\mathbb P(g_F<0)=\mathbb P(g_F-1\le-1)\le\exp\Big(-\frac{ar^2}{2s}\Big)\le\exp\Big(-\frac{ar^2}{2c\alpha}\Big).
$$

A polynomial $P$ is Lipschitz on $I_0^2$, with some constant $L_P$ for the $\ell^1$ norm. Hence

$$
|\mathbb EP(g_{R,1},g_{R,c})-\mathbb EP(g_{F,1},g_{F,c})|\le L_P\,\mathbb E(d_1+d_c)\le\frac{2L_P\gamma M_0}{a}\,e^{-ar^2/(2c\alpha)}=o(\alpha^m)
$$

for every $m$. This is the moment statement of Theorem 1.

For Gaussian noise the same conclusion holds without compact support. Indeed, $(-g_R)_+\le(-g_F)_+$ and the same Jensen bound gives $\mathbb E d^p\le(\gamma/a)^p\mathbb E(-g_F)_+^p$. The frozen gap is Gaussian with mean one and variance $O(\alpha)$, so the last quantity is exponentially small for each fixed $p$. The one-step bound of A.1 gives uniform bounds for every fixed moment of $g_R$ and $g_F$, and the polynomial growth bound together with Hölder's inequality transfers the coupling estimate to every fixed polynomial. Here $\gamma<1$ is kept fixed.

## A.3. The Gaussian limit

For the frozen pair, $(g_{F,b}-1)/\sqrt\alpha=\sum_{j\ge0}\alpha^{-1/2}b\alpha(1-ab\alpha)^j\xi_{-1-j}$ for $b\in\{1,c\}$, with the same noise for the two values of $b$. This is a sum of independent centered vectors whose largest coefficient is $O(\sqrt\alpha)$. The covariance entries are

$$
\frac{\alpha b_i b_j}{r^2[1-(1-ab_i\alpha)(1-ab_j\alpha)]}
\longrightarrow\frac{b_i b_j}{ar^2(b_i+b_j)}.
$$

If the series is cut after $\lceil\alpha^{-1}\log(1/\alpha)\rceil$ terms, the $L^2$ norm of the remainder goes to zero. Since the noise is bounded, the Lindeberg condition holds for this triangular array, and the frozen pair has the Gaussian limit of Theorem 1. By A.2, $\mathbb E|d_b|/\sqrt\alpha\to0$, so the real pair has the same limit. For $c=2$ the variance of $2g_1-g_2$ is $\alpha/(3ar^2)$ at leading order, and it is also the leading variance of one learner with the step $2\alpha/3$.

## A.4. Upper bounds for the two references

Take the binary example. The frozen RR readout is $2g_{F,1}-g_{F,2}=1+\sum_{j\ge0}k_{\alpha,j}\xi_{-1-j}$ with $k_{\alpha,j}=2\alpha[(1-a\alpha)^j-(1-2a\alpha)^j]$, and $\xi=\pm1$. For $\theta>0$, the Chernoff bound with the parameter $\theta/\alpha$ and the inequality $\log\cosh x\le x^2/2-x^4/12+x^6/45$ (proved in A.6) give

$$
\alpha\log p_F^\alpha\le-\theta+\frac{\theta^2}2\,\alpha\sum_j\Big(\frac{k_{\alpha,j}}\alpha\Big)^2-\frac{\theta^4}{12}\,\alpha\sum_j\Big(\frac{k_{\alpha,j}}\alpha\Big)^4+\frac{\theta^6}{45}\,\alpha\sum_j\Big(\frac{k_{\alpha,j}}\alpha\Big)^6 .
$$

The ratio $k_{\alpha,j}/\alpha$ converges to $k_{RR}(t)=2(e^{-at}-e^{-2at})$ at $t=j\alpha$, uniformly on compact sets and with a common exponential bound. The three sums therefore converge to $M_n=\int_0^\infty k_{RR}^n$, $n=2,4,6$, and

$$
\limsup_{\alpha\downarrow0}\alpha\log p_F^\alpha\le-L_F,\qquad L_F=\theta-\frac{\theta^2M_2}2+\frac{\theta^4M_4}{12}-\frac{\theta^6M_6}{45}.
$$

No large deviation principle is used here. The same computation for one frozen learner with step $2\alpha/3$, whose kernel is $k_P(t)=(2/3)e^{-2at/3}$, gives $L_P$. By the monotone coupling of A.2, the real plain learner has $g_R\ge g_F$, so its error probability is at most the frozen one, and $\limsup\alpha\log p_P^\alpha\le-L_P$.

## A.5. A lower bound from a finite control

**Lemma A.1.** In this lemma $|\cdot|$ is the Euclidean norm on the finite-dimensional state space. Let $Z_k$ be IID on a finite set with probabilities $p_z>0$, and $X_{k+1}=X_k+\alpha\Phi(X_k,Z_k)$, where each $\Phi(\cdot,z)$ is $L$-Lipschitz. Fix $T>0$, a compact set $K$ and a family of laws $q(t)$, $t\in[0,T]$, piecewise constant with $J$ jumps, with $q_z(t)\ge q_{\min}>0$. Let $\phi_x$ be the solution of $\dot\phi=\sum_zq_z(t)\Phi(\phi,z)$ started at $x$, and let $h$ be $L_h$-Lipschitz. Assume

$$
\sup_{x\in K}h(\phi_x(T))\le-m<0,\qquad \pi_\alpha(K)\to1,
$$

where $\pi_\alpha$ is an invariant law of the chain. Then, with $U=\int_0^TD(q(t)\Vert p)\,dt$,

$$
\liminf_{\alpha\downarrow0}\alpha\log\pi_\alpha(h<0)\ge-U.
$$

*Proof.* Let $N=\lfloor T/\alpha\rfloor$, and let $\mathbb Q_x$ be the law of the chain started at $x$ when the $Z_k$ are independent with laws $q(k\alpha)$. All the paths from $K$ up to time $T$, for the chain with any values of the noise and for the ODE, stay in a ball where $|\Phi|\le B$, for some finite $B$ (Gronwall).

*Tracking.* The process $M_n=\alpha\sum_{k<n}[\Phi(X_k,Z_k)-\sum_zq_z(k\alpha)\Phi(X_k,z)]$ is a $\mathbb Q_x$-martingale with increments bounded by $2B\alpha$, so $\mathbb E|M_N|^2\le4B^2T\alpha$, and by Doob's inequality $\mathbb Q_x(\max_n|M_n|\ge\lambda)\le4B^2T\alpha/\lambda^2$. The error $e_n=X_n-\phi_x(n\alpha)$ is $M_n$, plus $\alpha\sum_{k<n}$ of a term bounded by $L|e_k|$, plus a quadrature error. The quadrature error is at most $(TLB+2BJ)\alpha$: the first part comes from the motion of $\phi_x$ inside a cell, the second from the cells that contain a jump of $q$. By the discrete Gronwall inequality, $\max_n|e_n|\le e^{LT}(\max_n|M_n|+(TLB+2BJ)\alpha)$. Also $|\phi_x(N\alpha)-\phi_x(T)|\le B\alpha$. So there are $C_1$ and $\alpha_0$, the same for all $x\in K$, with

$$
\mathbb Q_x(h(X_N)\ge0)\le\mathbb Q_x\big(|X_N-\phi_x(T)|\ge m/L_h\big)\le C_1\alpha/m^2,\qquad\alpha\le\alpha_0.
$$

*Likelihood.* Let $\ell_N=\sum_{k<N}\log(q_{Z_k}(k\alpha)/p_{Z_k})$. Under $\mathbb Q_x$ its terms are independent, bounded in absolute value by $G=\max\{\log(1/\min_zp_z),\log(1/q_{\min})\}$, with means $D(q(k\alpha)\Vert p)$. So $\alpha\,\mathbb E\ell_N\le U+(J+1)G\alpha$ (a Riemann sum of a piecewise constant function) and $\mathrm{Var}(\alpha\ell_N)\le TG^2\alpha$. For $\eta>0$ and $\alpha$ small, $\mathbb Q_x(\alpha\ell_N>U+\eta)\le4TG^2\alpha/\eta^2$.

*Change of measure.* The end point $X_N$ is a function of $x$ and of $(Z_0,\dots,Z_{N-1})$, and on this finite product space the density of the baseline law with respect to the controlled one is $e^{-\ell_N}$. So

$$
\mathbb P_x(h(X_N)<0)=\mathbb E_{\mathbb Q_x}\big[\mathbf 1\{h(X_N)<0\}e^{-\ell_N}\big]
\ge e^{-(U+\eta)/\alpha}\Big(1-\frac{C_1\alpha}{m^2}-\frac{4TG^2\alpha}{\eta^2}\Big).
$$

No density of the state and no injectivity of the map from the noise to the state is needed.

*Stationarity.* $\pi_\alpha(h<0)=\int\pi_\alpha(dx)\,\mathbb P_x(h(X_N)<0)\ge\pi_\alpha(K)\inf_{x\in K}\mathbb P_x(h(X_N)<0)$. Take logarithms, multiply by $\alpha$, let $\alpha\downarrow0$ and then $\eta\downarrow0$. $\square$

**Application.** In the binary example, $Z=\pm1$, $\Phi_b(x,z)=b[F_R(x_b)+z]$, $K=[0,2]^2$, and $\pi_\alpha(K)\ge1-C\alpha$ by A.1. The control is the saved one: 4000 cells of length $1/50$, with means $m_j$ and $q_j(\pm1)=(1\pm m_j)/2$, all between $.33$ and $.67$. A.6 certifies $\sup_{x\in K}h(\phi_x(80))<-0.0000327418$ and $U<0.2299978586$. Lemma A.1 gives $\liminf\alpha\log p_R^\alpha\ge-U$, and with A.4, $\liminf\alpha\log(p_R^\alpha/p_F^\alpha)\ge L_F-U$ and $\liminf\alpha\log(p_R^\alpha/p_P^\alpha)\ge L_P-U$. Both are above $0.07315$.

## A.6. The arithmetic certificate

The binary means of the saved control are rationals with denominator $10^{12}$. For a constant forcing, the clipped scalar ODE crosses zero at most once. With $a=1/5$, eliminating the crossing time needs only exponentials and a fifth root. Alternating Taylor bounds and integer root inequalities enclose the flow, and each end point is rounded outward on a grid of step $10^{-24}$. By monotonicity, the initial end points 0 and 2 can be propagated separately. The final upper end point for RR is less than $-0.0000327418$.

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

![The certified binary RR control, replayed from the equilibrium for display. The gaps of the two learners become negative before the combined readout does. The control is feasible and certified uniformly over the initial unit box, but we do not claim that it is globally optimal. Time is the physical alpha-scaled time of the certificate.](figures/paper_control.svg)

## A.7. The three-state cycle (Proposition 2)

The model is the cycle of Section 2.3 with $n=3$, $a=1/20$, $c=2$ and fair signs, so $\xi=Z\in\{-1,1\}^3$. The proof follows the same steps as for Theorem 1, and we only describe what changes.

*Stationary laws and moments.* The real and frozen maps are increasing, and they contract the sup norm with the factor $1-ab\alpha$ (Appendix B). Since $P$ is a permutation and the positive part is 1-Lipschitz, they contract the Euclidean norm with the same factor, and as in A.1 this gives $\mathbb E\|g_b-\mathbf 1\|_2^2\le3b\alpha/(2a-a^2b\alpha)$ at stationarity. So the stationary mass of $K=[0,2]^6$ is at least $1-180\alpha$. For the moments, the difference $\delta=g_R-g_F\ge0$ of the two models driven by the same past satisfies

$$
\delta^+=B_s\delta+s\gamma P(-g_R)_+,\qquad B_s=(1-s)I+s\gamma P\ge0,
$$

and the row sums of $B_s^j$ are $(1-as)^j$. So each coordinate of $\delta$ is again a weighted average of past negative parts with total weight $\gamma/a$, and the argument of A.2 applies with the frozen sub-Gaussian tail of each state gap. The Gaussian limit is the same for the two pairs, as in A.3.

*The frozen bound.* Let $M=I-\frac{19}{20}P$, $D=\mathrm{diag}(M,2M)$, $B=(I,2I)^\top$ and $H=(2I,-I)$. The frozen stationary pair is a linear filter of independent sign vectors, and $\log\mathbb Ee^{\langle\theta,Z\rangle}\le\|\theta\|_2^2/2$, so its exact covariance $C_\alpha$ is also a sub-Gaussian proxy. $C_\alpha/\alpha$ tends to the solution $C$ of $DC+CD^\top=BB^\top$, and an exact rational solution gives

$$
(HCH^\top)_{ii}=\frac{3461020}{1434231}\quad(i=0,1,2).
$$

Each frozen RR state gap has mean one. Chernoff's bound and a union bound over the three states give $p_F^\alpha\le3\exp[-1/(2v_\alpha)]$ with $v_\alpha=\alpha(HCH^\top)_{00}+o(\alpha)$, so

$$
\limsup_{\alpha\downarrow0}\alpha\log p_F^\alpha\le-L,\qquad L=\frac{1434231}{6922040}>0.2071977336 .
$$

The sub-Gaussian inequality is used as an inequality for binary rewards. We do not say that $L$ is the exact frozen exponent.

*The plain reference.* The frozen plain learner with the step $s$ has the covariance $s(M+M^\top)^{-1}+o(s)$, and the diagonal entries of $(M+M^\top)^{-1}$ are $210/59$ (this is $(1+aS_3)/(2an)$ of Theorem 5). With $s=\rho\alpha$ and $\rho=\frac{3461020}{1434231}\cdot\frac{59}{210}=\frac{346102}{510489}$, its state gaps have the leading variance $\alpha\,3461020/1434231$, the same as the RR state gaps, and the same Chernoff bound gives the same $L$. The real plain map is above the frozen one and both are increasing, so with the same past $g_R\ge g_F$ in every coordinate; a policy error of the real plain learner is then a policy error of the frozen one, and $\limsup\alpha\log p_P^\alpha\le-L$.

*The lower bound.* Lemma A.1 is used on the alphabet $\{-1,1\}^3$ with product laws: on each cell, the sign of state $i$ has mean $m_i$. The saved control has 2400 cells of length $1/10$ and three means per cell, rationals with denominator $10^9$; the largest one is $.0982$ in absolute value, so all the atoms have probability at least $(.45)^3$. The entropy of one round is $\sum_iD(m_i)$ with the series of A.6, and there are three terms, not six: the two learners share the three samples. Ten terms of the series, rounded upward, give $U\le.1533248892390145879$.

*The enclosure.* For a fixed mean vector the drift of learner $b$ is $b(1+\gamma)$-Lipschitz for the sup norm, and the Euler step contracts as in Appendix B. So a reference curve $y$ with residual $\dot y-F_b(y)$ satisfies

$$
\|x(t)-y(t)\|_\infty\le e^{-ab(t-t_0)}\|x(t_0)-y(t_0)\|_\infty+\int_{t_0}^te^{-ab(t-u)}\|\dot y(u)-F_b(y(u))\|_\infty\,du
$$

for every solution $x$. This inequality uses the Lipschitz property only, not a derivative of the max, so it stays true through all the switches. The reference is a rounded Euler polygon with nodes on a grid of step $10^{-15}$ and $10^4$ steps per time unit. Its residual is bounded at every step from the size of its increment, and this gives a recursion for a radius around the reference. The recursion starts with radius one at the point $(1,\dots,1)$, which covers $[0,2]^6$, and it is run for the $2.4\times10^6$ steps in integer arithmetic with outward rounding. At the end the radii are about $6\times10^{-5}$ and $8\times10^{-5}$, and

$$
\sup_{x\in K}h_0<-0.0138523,\qquad\inf_{x\in K}h_1>0.0490,\qquad\inf_{x\in K}h_2>0.0504 .
$$

Lemma A.1 gives $\liminf\alpha\log p_R^\alpha\ge-U$, and

$$
L-U=\frac{93227495922992865493171}{1730510000000000000000000}>0.0538 .
$$

Here is the radius update used in the certificate. Let $G=10^{15}$, $K=10^4$ and let $Y_b$ be the rounded reference nodes in grid units. On one step of length $1/K$, let $d_b$ be the largest absolute coordinate increment of $Y_b$. Rounding the Euler increment contributes at most $1/G$. The integrated drift residual contributes at most $b(1+\gamma)d_b/(2KG)$. Since $e^{-b/(20K)}\le20K/(20K+b)$, a valid radius update in grid units is

$$
R_b^+=\left\lceil\frac{20K}{20K+b}R_b\right\rceil+1+
\left\lceil\frac{39b\,d_b}{40K}\right\rceil.
$$

Initially $Y_b=G\mathbf1$ and $R_b=G$, so the enclosure covers the unit box. At the final node, the upper bound for state $i$ is $(2Y_{1,i}-Y_{2,i}+2R_1+R_2)/G$. The supplementary C++ source implements these outward-rounded integer operations. The saved output gives their exact values.

# Appendix B. Proof of Theorem 2

The setting is the class of Section 2.1. Throughout, $\|\cdot\|$ denotes the sup norm on $\mathbb R^d$ or on $\mathbb R^{2d}$, and $L_h>0$ is a Lipschitz bound for $h$ in this norm. Three properties of $G_m(Q)=\mathcal T_m(Q)-Q$ are used: $G_m(Q^*)=0$; $G_m$ is 2-Lipschitz; and, because $\mathcal T_m$ is a $\gamma$-contraction,

$$
\|Q+sG_m(Q)-\tilde Q-sG_m(\tilde Q)\|\le(1-as)\|Q-\tilde Q\|\qquad(0\le s\le1).
$$

After omitting constant terminal values, a gap is an affine function of the retained coordinates. Every gap is positive at $Q^*$. Let $\delta_0>0$ be the smallest optimal gap of $Q^*$. If $\|Q-Q^*\|<\delta_0/2$ then $\pi^*$ is greedy for $Q$, so $G_R(Q)=G_F(Q)=-M(Q-Q^*)$ with $M=I-\gamma P_{\pi^*}$. The matrix $M$ is invertible, since the spectral radius of $\gamma P_{\pi^*}$ is at most $\gamma$.

## B.1. A fixed window

**Lemma B.1.** For every $x$ and every continuous $\zeta$ with $\zeta(0)=0$, the integral equation has a unique solution, and
$\|\Psi_x(\zeta)-\Psi_{x'}(\zeta')\|_\infty\le e^{2cT}(\|x-x'\|+c\|\zeta-\zeta'\|_\infty)$.
For a fixed $\zeta$, the end map $x\mapsto\Psi_x(\zeta)(T)$ is a homeomorphism of $\mathbb R^{2d}$ and its inverse is $e^{2cT}$-Lipschitz.

*Proof.* $\chi_b=\varphi_b-b\zeta$ solves $\dot\chi_b=bG(\chi_b+b\zeta)$, an ordinary differential equation whose right side is continuous in $t$ and $2c$-Lipschitz in $\chi$. It can be solved forward and backward, and Gronwall's inequality gives the two estimates. $\square$

**Lemma B.2.** Start the chain at $q^*$. Let $X^\alpha$ be the polygonal interpolation of $(X_k)$ at the times $k\alpha$, and $\zeta^\alpha$ the polygonal function with $\zeta^\alpha(k\alpha)=\alpha\sum_{j<k}\xi_j$. For $t\le T$,

$$
\|X^\alpha(t)-\Psi_{q^*}(\zeta^\alpha)(t)\|\le C_T\,\alpha\max_{k\le T/\alpha}\|\xi_k\|,\qquad C_T=2c^2\big(2c(T+1)+1\big)Te^{2cT}.
$$

*Proof.* The contraction property and $G(Q^*)=0$ give $\|X_{k+1,b}-Q^*\|\le(1-ab\alpha)\|X_{k,b}-Q^*\|+b\alpha\|\xi_k\|$, so $\|X_k-q^*\|\le c(T+1)\max\|\xi\|$. On $[k\alpha,(k+1)\alpha]$ the two functions have the same noise slope $\xi_k$, so $e=X^\alpha-\varphi$ satisfies $\|\dot e\|\le2c\|e\|+2c\|X^\alpha(t)-X_k\|$, and $\|X^\alpha(t)-X_k\|\le c\alpha(2\|X_k-q^*\|+\|\xi_k\|)$. Gronwall. $\square$

**Lemma B.3 (window LDP).** For a fixed $T$, the paths $X^\alpha$ on $[0,T]$ started at $q^*$ satisfy the large deviation principle in the sup norm, with speed $1/\alpha$ and good rate function $I_T(\varphi)=\inf\{A_T(\zeta):\Psi_{q^*}(\zeta)=\varphi\}$.

*Proof.* (i) Mogulskii's theorem for the polygonal partial sums in $\mathbb R^d$, in the sup norm; this is where $\Lambda$ finite everywhere is needed [@dembo2010, Theorem 5.1.2]. The step and polygonal noise paths differ by at most $\alpha\max_k\|\xi_k\|$, which is super-exponentially small by the estimate below. The theorem is for an integer number $n$ of steps on $[0,1]$. Take $n=\lfloor T/\alpha\rfloor+1$ and $T_\alpha=n\alpha\in(T,T+\alpha]$, and let $\tilde Z_n$ be the polygonal process of the theorem, so that $\zeta^\alpha(t)=T_\alpha\tilde Z_n(t/T_\alpha)$. On $[0,T]$ the difference between $T_\alpha\tilde Z_n(\cdot/T_\alpha)$ and $T\tilde Z_n(\cdot/T)$ is at most $\alpha\|\tilde Z_n\|_\infty+T\max\|\xi_k\|/n$, which is super-exponentially small by the estimate below, and $n\alpha\to T$, so the speeds $n$ and $T/\alpha$ are equivalent. (ii) The contraction principle [@dembo2010, Theorem 4.2.1] with the continuous map $\Psi_{q^*}$ of Lemma B.1. (iii) Exponential equivalence [@dembo2010, Theorem 4.2.13]: by Lemma B.2 it is enough that, for every $\theta>0$,

$$
\alpha\log\mathbb P\Big(\alpha\max_{k\le T/\alpha}\|\xi_k\|>\eta\Big)\le\alpha\log\Big[\Big(\frac T\alpha+1\Big)e^{\Lambda_+(\theta)}\Big]-\theta\eta\longrightarrow-\theta\eta,
$$

where $\Lambda_+(s)=\log\mathbb Ee^{s\|\xi\|}$ is finite because $e^{s\|\xi\|}\le\sum_i(e^{s\xi_i}+e^{-s\xi_i})$. $\square$

Let $N=\lfloor T/\alpha\rfloor$. $X_N$ and $X^\alpha(T)$ differ by at most one increment, which is super-exponentially small in the same way. With

$$
V_T(\delta)=\inf\{I_T(\varphi):h(\varphi(T))\le\delta\},\qquad V_T^o(\delta)=\inf\{I_T(\varphi):h(\varphi(T))<\delta\},
$$

we get, for $\delta>0$,

$$
\limsup_{\alpha\downarrow0}\alpha\log\mathbb P_{q^*}(h(X_N)\le\delta)\le-V_T(2\delta),\qquad
\liminf_{\alpha\downarrow0}\alpha\log\mathbb P_{q^*}(h(X_N)<-\delta)\ge-V_T^o(-3\delta/2).
$$

## B.2. The sandwich

**Lemma B.4.** Two chains started at $x$ and $y$ and driven by the same noise satisfy $\|X_N(x)-X_N(y)\|\le(1-a\alpha)^N\|x-y\|\le e^ae^{-aT}\|x-y\|$. The chain started in the infinite past defines the unique stationary law $\pi_m^\alpha$.

**Lemma B.5 (tail).** $\limsup_{\alpha\downarrow0}\alpha\log\pi_m^\alpha(\|X-q^*\|>R)\le-\kappa(R)$, where $\kappa(R)=\sup_{\theta>0}[\theta R-\Lambda_+(c\theta)/a]\to\infty$ as $R\to\infty$.

*Proof.* By the one-step bound of Lemma B.2 and the coupling from the past, $\|X_b-Q^*\|\le\sum_{j\ge0}b\alpha(1-ab\alpha)^j\|\xi_j\|$ under $\pi_m^\alpha$, with IID $\xi_j$. $\Lambda_+$ is convex and increasing with $\Lambda_+(0)=0$, so $\Lambda_+(s)\le(s/S)\Lambda_+(S)$ for $s\le S$, and Chebyshev's inequality at scale $\theta/\alpha$ gives

$$
\alpha\log\mathbb P\Big(\sum_jb\alpha(1-ab\alpha)^j\|\xi_j\|>R\Big)\le-\theta R+\alpha\sum_j\Lambda_+\big(\theta b(1-ab\alpha)^j\big)\le-\theta R+\frac{\Lambda_+(\theta b)}{ab}.
$$

Use $1\le b\le c$, and the two values of $b$ together cost nothing in the exponent. $\square$

**Lemma B.6 (sandwich).** For $T,R>0$, $N=\lfloor T/\alpha\rfloor$ and $\delta_{T,R}=L_he^ae^{-aT}R$,

$$
\mathbb P_{q^*}(h(X_N)<-\delta_{T,R})\;\pi_m^\alpha(\|X-q^*\|\le R)\le p_m^\alpha\le\mathbb P_{q^*}(h(X_N)\le\delta_{T,R})+\pi_m^\alpha(\|X-q^*\|>R).
$$

*Proof.* Take $x$ with law $\pi_m^\alpha$, independent of the noise of the next $N$ steps. Then $X_N(x)$ has law $\pi_m^\alpha$, and by Lemma B.4, $|h(X_N(x))-h(X_N(q^*))|\le\delta_{T,R}$ when $\|x-q^*\|\le R$. The left inequality uses the independence of $x$ and the noise. $\square$

This holds for every $\alpha$. Here the contraction plays exactly the role that return times play in the general theory of @freidlin2012.

## B.3. From windows to the quasipotential

**Lemma B.7 (a priori bounds).** Let $\varphi=\Psi_x(\zeta)$ with $v=\dot\zeta$ and $A_T(\zeta)\le M_1$. Put $\kappa_1(\rho)=\inf_{\|v\|\ge\rho}\Lambda^*(v)/\|v\|$. Then $\kappa_1(\rho)>0$, and

1. $\sup_t\|\varphi_b(t)-Q^*\|\le\|x_b-Q^*\|+\rho/a+cM_1/\kappa_1(\rho)$ for every $\rho>0$;
2. if $\|\varphi(t)-q^*\|\ge\eta$ on an interval of length $\tau$ that starts at time $s$, then $\tau\le\frac2{a\eta}\big(W(s)+2M_1/\kappa_1(a\eta/4)\big)$, where $W=\sum_b\|\varphi_b-Q^*\|/b$.

*Proof.* $\Lambda^*$ is convex, lower semicontinuous, zero at $0$ and positive elsewhere, because $\xi$ is centered. So $\Lambda^*(tv)/t$ is nondecreasing in $t>0$, and $\kappa_1(\rho)$ is the minimum of $\Lambda^*/\rho$ on the sphere $\|v\|=\rho$, which is positive. The contraction property gives, for almost every $t$, $\frac{d}{dt}\|\varphi_b-Q^*\|\le-ab\|\varphi_b-Q^*\|+b\|v\|$. Write $\|v\|\le\rho+\|v\|\mathbf 1\{\|v\|\ge\rho\}$ and bound the last term by $\Lambda^*(v)/\kappa_1(\rho)$. Integrating with the factor $e^{abt}$ gives (1). For (2), $\dot W\le-a\sum_b\|\varphi_b-Q^*\|+2\|v\|\le-a\eta/2+2\|v\|\mathbf 1\{\|v\|\ge a\eta/4\}$ on the interval; integrate and use $W\ge0$. $\square$

The bound only uses the $L^1$ size of the large part of the control; it does not assume that the cost controls an $L^2$ norm.

**Lemma B.8 (local controllability; here $c\ne1$ is used).** There are $r_1,C_1>0$ such that every $y$ with $\|y-q^*\|\le r_1$ is the end point at time $1$ of a path $\Psi_{q^*}^m(\zeta)$, the same for $m=R$ and $m=F$, with $A_1(\zeta)\le C_1\|y-q^*\|^2$.

*Proof.* While $\|\varphi-q^*\|<\delta_0/2$, the deviation $z=\varphi-q^*\in\mathbb R^{2d}$ follows $\dot z=\mathcal Az+\mathcal Bv$ with

$$
\mathcal A=-\begin{pmatrix}M&0\\0&cM\end{pmatrix},\qquad\mathcal B=\begin{pmatrix}I\\cI\end{pmatrix}.
$$

This system is controllable. Indeed, let $(x_1,x_2)$ be a left eigenvector of $\mathcal A$ for an eigenvalue $\lambda$, with $(x_1,x_2)\mathcal B=x_1+cx_2=0$. Then $x_2\ne0$, and $x_2M=-\lambda x_2$ (from the first block and $x_1=-cx_2$) and $cx_2M=-\lambda x_2$ (from the second block). So $\lambda=\lambda/c$, hence $\lambda=0$ and $x_2M=0$, which is impossible because $M$ is invertible. By the Hautus test the pair $(\mathcal A,\mathcal B)$ is controllable, and the Gramian $\mathcal G=\int_0^1e^{\mathcal As}\mathcal B\mathcal B^\top e^{\mathcal A^\top s}ds$ is invertible. The control $v(s)=\mathcal B^\top e^{\mathcal A^\top(1-s)}\mathcal G^{-1}(y-q^*)$ steers $0$ to $y-q^*$, with $\sup\|v\|\le C_2\|y-q^*\|$ and $\sup\|z\|\le C_3\|y-q^*\|$. $\Lambda$ is smooth and its Hessian at $0$ is the covariance of $\xi$, which is positive definite; so there are $v_0,C_4>0$ with $\Lambda^*(v)\le C_4\|v\|^2$ for $\|v\|\le v_0$. Take $r_1=\min(\delta_0/(2C_3),v_0/C_2)$ and $C_1=C_4C_2^2$. $\square$

For $c=1$ the two learners coincide and only the diagonal can be reached. This is precisely where two different step sizes are needed.

**Lemma B.9 (open and closed values).** If $V_m<\infty$, then for every $\epsilon'>0$ there are $T$ and $\zeta$ with $h(\Psi_{q^*}(\zeta)(T))<0$ and $A_T(\zeta)\le V_m+\epsilon'$.

*Proof.* Take $\zeta$ on $[0,T]$ with $A_T(\zeta)\le V_m+\epsilon'/2$ and $y=\Psi_{q^*}(\zeta)(T)$, $h(y)\le0$. Choose a gap attaining $h(y)\le0$. As a function of the paired coordinates, this gap is affine and nonconstant: any constant gap is positive at $q^*$. Moving a small distance in its decreasing direction gives points $y_\eta$ with $h(y_\eta)<0$ and $\|y_\eta-y\|\le\eta$. By Lemma B.1 there is $x_\eta$ with $\Psi_{x_\eta}(\zeta)(T)=y_\eta$ and $\|x_\eta-q^*\|\le e^{2cT}\eta$. For $\eta$ small, Lemma B.8 brings $q^*$ to $x_\eta$ in time $1$ at cost at most $C_1e^{4cT}\eta^2$. Then use $\zeta$ unchanged: the path ends exactly at $y_\eta$. $\square$

This argument needs no margin at the end point, and no information on where the optimum is.

**Proposition B.10.** Let $T_n\to\infty$ and $\delta_n\to0$. Then (a) $\liminf_nV_{T_n}(\delta_n)\ge V_m$, and (b) $\limsup_nV_{T_n}^o(-\delta_n)\le V_m$.

*Proof of (a).* Assume the liminf is $M_1<\infty$; otherwise there is nothing to prove. Along a subsequence there are paths $\varphi_n=\Psi_{q^*}(\zeta_n)$ with $h(\varphi_n(T_n))\le\delta_n$ and $A_{T_n}(\zeta_n)\le M_1+1$, and with $\limsup A_{T_n}(\zeta_n)\le M_1$. Fix $0<\eta\le\min(r_1,h(q^*)/(2L_h))$. For large $n$ the end point is outside this ball. Let $\sigma_n$ be the last time where $\|\varphi_n-q^*\|\le\eta$. After $\sigma_n$ the path stays outside this ball, and $W(\sigma_n)\le2\eta$, so by Lemma B.7 (2),

$$
T_n-\sigma_n\le t_\eta:=\frac2{a\eta}\Big(2\eta+\frac{2(M_1+1)}{\kappa_1(a\eta/4)}\Big).
$$

Replace the part of the path before $\sigma_n$ by the path of Lemma B.8 from $q^*$ to $\varphi_n(\sigma_n)$, keep the increments of $\zeta_n$ after $\sigma_n$, and add a rest at $q^*$ at the beginning (zero control, zero cost), so that all the new paths have the length $\bar T=1+t_\eta$. They end at $\varphi_n(T_n)$ and cost at most $A_{T_n}(\zeta_n)+C_1\eta^2$. Now the window is fixed. The sublevel sets of $A_{\bar T}$ are compact for the sup norm, so a subsequence of the new drivers converges uniformly to some $\zeta$ with $A_{\bar T}(\zeta)\le M_1+C_1\eta^2$, and by Lemma B.1 the end points converge. So $h(\Psi_{q^*}(\zeta)(\bar T))\le0$ and $V_m\le M_1+C_1\eta^2$. Let $\eta\to0$.

*Proof of (b).* By Lemma B.9 there is a path of some length $T$ with $h<0$ at the end, say $h=-\eta'$, and cost at most $V_m+\epsilon'$. For $n$ large, $T_n\ge T$ and $\delta_n<\eta'$; add a rest at $q^*$ at the beginning. $\square$

If $V_m=\infty$, the proof of (a) shows that $V_{T_n}(\delta_n)\to\infty$.

**End of the proof of Theorem 2.** By Lemmas B.3 and B.6, for all $T$ and $R$,

$$
\limsup_{\alpha\downarrow0}\alpha\log p_m^\alpha\le\max\{-V_T(2\delta_{T,R}),-\kappa(R)\},\qquad
\liminf_{\alpha\downarrow0}\alpha\log p_m^\alpha\ge-V_T^o(-3\delta_{T,R}/2),
$$

since $\pi_m^\alpha(\|X-q^*\|\le R)\to1$ when $\kappa(R)>0$. Now let $T\to\infty$ with $R$ fixed: Proposition B.10 gives the upper bound $-\min\{V_m,\kappa(R)\}$ and the lower bound $-V_m$. Finally let $R\to\infty$. The equality of the open and closed values is Lemma B.9. $\square$

**Lemma B.11 (infinite horizon).** For a control $v$ on $(-\infty,0]$ with $\int\Lambda^*(v)<\infty$, there is a unique solution of $\dot\varphi_b=b[G_m(\varphi_b)+v]$ with $\varphi(t)\to q^*$ as $t\to-\infty$, and $V_m$ is the infimum of $\int_{-\infty}^0\Lambda^*(v)\,dt$ over the controls with $h(\varphi(0))\le0$.

*Proof.* Two solutions with the same control get closer at rate $a$. The solutions started at $q^*$ at time $-n$ stay in a fixed ball by Lemma B.7 (1), so they form a Cauchy sequence, uniformly on compact sets, and the limit is a solution. The bound of Lemma B.7 (1), used from $-\infty$ to $t$, gives $\|\varphi_b(t)-Q^*\|\le\rho/a+c\int_{-\infty}^t\Lambda^*(v)/\kappa_1(\rho)$, which tends to $\rho/a$ as $t\to-\infty$, for every $\rho>0$; so $\varphi(t)\to q^*$. Two such solutions are equal, because their distance decreases at rate $a$ and tends to zero at $-\infty$. A finite path is a control that is zero before its start, so $V_m$ is at least the infimum. Conversely, cut a control at time $-n$ and put zero before. The end point moves by at most $e^{-an}$ times a fixed bound and the cost does not increase, so Proposition B.10 (a) gives the other inequality. $\square$

# Appendix C. Proofs of Theorems 3, 4 and 5

In this appendix the model is the one-state example with Gaussian noise, in the normalized time of Section 5. By Lemma B.11, $V_m=ar^2K_m$, where $K_m$ is the infimum of $\frac12\|v\|^2$ over the controls $v\in L^2(-\infty,0]$ whose path, started from $(1,1)$ at $-\infty$, has $h_w\le0$ at time $0$.

**Proof of Theorem 3.** The frozen path is $g_b^{0,v}(\tau)=1+\int_{-\infty}^\tau be^{-b(\tau-s)}v(s)\,ds$, so its readout at time $0$ is $1+\langle k_w,v\rangle$. The frozen problem is the minimization of $\frac12\|v\|^2$ under one affine constraint, hence $v^*=-k_w/W_w$ and $K_F=1/(2W_w)$. Let $\beta^2=2K_F+2$. All the estimates below are on the ball $\|v\|\le\beta$.

*Step 1 (the real path).* For $\varepsilon<1$, write $g_b^{\varepsilon,v}=g_b^{0,v}+d_b$. Then

$$
d_b(\tau)=\varepsilon\int_{-\infty}^\tau
b e^{-b(\tau-s)}(-g_b^{0,v}(s)-d_b(s))_+ds .
$$

The right side is an $\varepsilon$-contraction for the sup norm, because $\int_{-\infty}^\tau be^{-b(\tau-s)}ds=1$. Its fixed point is nonnegative, so $(-g_b^{\varepsilon,v})_+\le(-g_b^{0,v})_+\le\rho_b:=\sup(-g_b^{0,v})_+$ and $\|d_b\|_\infty\le\varepsilon\rho_b$.

*Step 2 (bounds).* By Cauchy-Schwarz, $|g_b^{0,v}(\tau)-1|\le\sqrt{b/2}\,\|v\|$, so $\rho_b\le\sqrt{c/2}\,\beta$. The positive part is 1-Lipschitz, hence

$$
|D_b(v)-D_b(v')|\le\sqrt{b/2}\,\|v-v'\|,
\qquad |d_b(0)-\varepsilon D_b(v)|\le\varepsilon\|d_b\|_\infty\le\varepsilon^2\rho_b .
$$

So the real readout at time $0$ is $1+\langle k_w,v\rangle+\varepsilon\Delta(v)+R_\varepsilon(v)$, with

$$
|R_\varepsilon(v)|\le C_R\varepsilon^2,\quad C_R=(|1+w|+|w|)\sqrt{c/2}\,\beta,\qquad
|\Delta(v)-\Delta(v')|\le L\|v-v'\|,\quad L=\frac{|1+w|}{\sqrt2}+|w|\sqrt{\frac c2}.
$$

*Step 3 (upper bound).* Take $v_t=tv^*$ with $t=1+\varepsilon\Delta(v^*)+M\varepsilon^2$ and $M=2(L\|v^*\||\Delta(v^*)|+C_R)+1$. Since $\langle k_w,v^*\rangle=-1$, the real readout of $v_t$ is at most

$$
1-t+\varepsilon\Delta(v^*)+\varepsilon L|t-1|\|v^*\|+C_R\varepsilon^2\le\varepsilon^2\big(-M+L\|v^*\||\Delta(v^*)|+C_R+L\|v^*\|M\varepsilon\big)<0
$$

when $\varepsilon\le1/(4L\|v^*\|)$, and $v_t$ is in the ball for $\varepsilon$ small. So $K_R\le t^2K_F=K_F+\varepsilon\Delta(v^*)/W_w+O(\varepsilon^2)$, because $2K_F=1/W_w$. In particular $K_R\le K_F+1/2$ for $\varepsilon$ small, so the controls that are nearly optimal for the real problem are in the ball.

*Step 4 (lower bound).* Let $v=v^*+z$ be feasible for the real problem and in the ball. Feasibility says $\langle k_w,z\rangle\le-\varepsilon\Delta(v)-R_\varepsilon(v)\le-\varepsilon\Delta(v^*)+\varepsilon L\|z\|+C_R\varepsilon^2$. So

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

The quadratic term absorbs $\varepsilon L\|z\|$. No transversality assumption and no derivative of $D_b$ are used.

Steps 3 and 4 give $K_R=K_F+\varepsilon\Delta(v^*)/W_w+O(\varepsilon^2)$, and $\Delta(v^*)/W_w=-2K_FJ(c,w)$. The quantities $W_w$, $\|v^*\|=W_w^{-1/2}$, $\Delta(v^*)$, $L$ and $C_R$ are continuous in $(c,w)$ and $W_w>0$, so the constants are uniform on compact sets with $c>1$. $\square$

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

Replaying this control with the real dynamics for $c\in\{1.5,2,3,5\}$ and $\gamma$ up to .999 gives a nonpositive readout in all cases (`gamma_one_check.py`).

**Proof of Theorem 5.** The model is the cycle of Section 2.3 with Gaussian noise, so $\Lambda^*(v)=r^2\|v\|_2^2/2$ for $v\in\mathbb R^n$.

*Step 1 (variances).* $P$ is a circulant matrix with the eigenvalues $\omega^k$, $\omega=e^{2\pi i/n}$, and $M=I-\gamma P$ has the eigenvalues $\lambda_k=x_k-iy_k$; $M$ and $M^\top$ commute. In the time $t$ the frozen deviation of a learner with rate $b$ follows $\dot z_b=-bMz_b+bv$, so the leading covariance of two learners with rates $b,b'$, divided by $\alpha$, is

$$
\Sigma_{bb'}=\frac{bb'}{r^2}\int_0^\infty e^{-bMt}e^{-b'M^\top t}dt=\frac{bb'}{r^2}\,(bM+b'M^\top)^{-1},
\qquad
(\Sigma_{bb'})_{00}=\frac{bb'}{nr^2}\sum_{k=0}^{n-1}\frac1{b\lambda_k+b'\bar\lambda_k},
$$

because a diagonal entry of a circulant matrix is the mean of its eigenvalues. For the plain learner, $b=b'=\rho$ gives $\rho\sum_k1/(2x_k)/(nr^2)$, and $x_0=a$; this is the first formula of (a). For the RR gap of state 0 we need $[c^2\Sigma_{11}-c(\Sigma_{1c}+\Sigma_{c1})+\Sigma_{cc}]_{00}/(c-1)^2$. The term $k$ of this sum is

$$
\frac{c(c+1)}{2x_k}-\frac{2c^2(c+1)x_k}{(c+1)^2x_k^2+(c-1)^2y_k^2}
=\frac{c(c+1)(c-1)^2(x_k^2+y_k^2)}{2x_k[(c+1)^2x_k^2+(c-1)^2y_k^2]},
$$

divided by $nr^2(c-1)^2$. For $k=0$, $y_0=0$ and the term is $c/[2(c+1)a]$. This gives the second formula of (a). Since $(c-1)^2(x^2+y^2)\le(c+1)^2x^2+(c-1)^2y^2\le(c+1)^2(x^2+y^2)$, we get $\frac c{c+1}S_n\le T_n\le\frac{c(c+1)}{(c-1)^2}S_n$, and so the bounds on $\rho_n$. For $n\le2$ all the $y_k$ are zero and $\rho_n=c/(c+1)$. Finally $x_k\ge\gamma(1-\cos\theta_k)$ and $\sum_{k=1}^{n-1}(1-\cos\theta_k)^{-1}=(n^2-1)/6$ give $S_n\le(n^2-1)/(6\gamma)$. These are the variances of the frozen model. The real model has the same leading variances: the coupling of A.7 works for every $n$, with Gaussian tails for the frozen gaps in place of the bounded support, and the Cauchy-Schwarz inequality in place of the Lipschitz bound, so the real and frozen second moments differ by an exponentially small term.

*Step 2 (frozen exponents).* In the frozen model the readout at time $0$ of a control $v\in L^2((-\infty,0];\mathbb R^n)$ is affine: a gap $\ell$ has the value $1+\langle k_\ell,v\rangle$, and $\|k_\ell\|_2^2/r^2$ is the leading variance of this gap divided by $\alpha$, which we call $\sigma_\ell^2$. By Lemma B.11 and the Cauchy-Schwarz inequality, the frozen value for the error set $\{\ell\le0\}$ is $r^2/(2\|k_\ell\|^2)=1/(2\sigma_\ell^2)$, and for a union of such sets it is the minimum. By symmetry all the states have the same variance. With Step 1 this gives the frozen exponent of RR in (b), and the frozen exponent $anr^2/(1+aS_n)$ of a plain learner in its own step. By Corollary 1 and Theorem 2 (put the plain learner as the slow learner of any pair), this is also its real exponent, and the change of variable from the step $\rho\alpha$ to $\alpha$ divides it by $\rho$. This is (b).

*Step 3 (real RR).* Give to all the channels the control of the proof of Theorem 4: in the normalized time, $v_i(\tau)=-me^\tau$ for every $i$. Let $(g_1,g_c)$ be the one-state real path of this control. The path with $g_{b,i}=g_b$ for all $i$ solves the real equations of the cycle, because $a-g+\gamma g_+=F_R(g)$, and it tends to the equilibrium at $-\infty$. By the uniqueness in Lemma B.11 it is the path of this control. At time $0$ every RR state gap is $(cg_1(0)-g_c(0))/(c-1)\le0$ by the proof of Theorem 4. The cost is $\frac{ar^2}2\sum_i\int_{-\infty}^0 v_i(\tau)^2\,d\tau$, that is $n$ times the one-state cost $ar^2m^2/4$. This is (c).

The two displayed inequalities follow from (b) and (c), and the limits from the bounds on $S_n$ and $T_n$. $\square$

The script `cycle_family_check.py` compares the two variance formulas with a direct solution of the Lyapunov equation, and replays the synchronized control on the real cycle from a start that is not exactly symmetric, for $n$ up to 8.

**Scope of Theorem 5.** We make three remarks. First, the corrections are of order $(1-\gamma)n^2$, so the statement is for fixed $n$ and says nothing when $n$ grows like $(1-\gamma)^{-1/2}$ or faster. Second, we only match the leading variance of each state gap and not the covariance between states, and for $n\ge3$ the step $c\alpha/(c+1)$ matches the variance only in the limit $\gamma\to1$. Third, for $n\ge2$ we only prove an upper bound. The lower bound of Theorem 4 relies on the scalar structure, and we do not know whether the limit exists or equals $c/(c+1)$. The synchronized control is not optimal in general. At the parameters of Proposition 2 the certified control is not symmetric, and its cost is at most $.1533$ (with binary noise, and hence also with Gaussian noise of the same variance, which is not more expensive), less than $anr^2e^{2\kappa_c(1-\gamma)}\approx.1723$. RR can therefore lose more than the bound indicates.

The extension to a strongly convex non-Gaussian cost also needs a finite frozen KKT multiplier, and a neighborhood of the optimizer where the second derivative of the cost is bounded. For binary noise, uniformity has to stay at a positive distance inside the feasibility region. We do not claim uniformity up to its boundary.

# Appendix D. An extension with exactly matched covariances

Two nonterminal states alternate under A, with independent rewards $.06375\pm.01$, discount $7/8$, and reward $.5$ for the terminal action B. At each step one state-action pair is selected IID and uniformly. If we omit the B updates, which change nothing, the selected A state is uniform. The two learners share the selected state and the reward. Their normalized state gaps have equilibrium one.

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

This appendix only uses finite-control bounds; we do not claim the stationary variational theorem of Section 4 for asynchronous sampling.

# Appendix E. Models with sampled transitions

The student-dilemma and Garnet 72 models use IID state-action updates and sampled transitions, so they are outside Theorem 2. The first has seven states (three of them terminal), two actions and discount 0.8; Garnet 72 has six states, two actions, discount 0.9 and seed 72. Both models, together with the saved estimates and settings, are given in full in the supplement, and the estimates refer to one selected action gap. At $c=2$, the RR candidates for the student dilemma go from about .4970 with the frozen policy to .4859 with the smoothed real max, and for Garnet 72 from .4051 to .3726. In paired real/frozen simulations, the error ratios grow as the step size gets smaller. These comparisons are numerical only: with smoothing and a finite path search we do not obtain certified exponents for these models.

Choosing the weight is an application, not the subject of our theorems. In these examples the computed optimum of the real rate can differ both from RR and from the variance-optimal weight, and at practical finite steps, prefactors and bias also change the ranking. The examples thus show how a local prediction can fail, but they do not give a better rule for choosing the weight.

# Appendix F. Reproducibility and partial formalization

The anonymous supplementary ZIP contains the complete fixed rational controls for Theorem 1 and Proposition 2, the exact certificate programs and the reference outputs. After installing the listed dependencies with `python -m pip install -r requirements.txt`, running `python reproduce.py` from its root regenerates, deterministically, the rational bounds above 0.07315 and 0.0538 and the Appendix D certificate, and writes the exact results to `verification_output/`. These bounds need neither a path optimizer nor random simulation. Optional numerical checks and figure generation are documented in the supplement. The sampled-transition results are archived numerical illustrations, outside Theorem 2. Exact arithmetic certifies the numerical inequalities, while the probabilistic conclusions rest on the written proofs.

The supplement also includes a Lean project for selected arithmetic identities, the global log-cosh bound, the scalar RR entry argument, and auxiliary integral, perturbation and finite-product change-of-measure lemmas. Its README maps each module to the corresponding written argument and lists the remaining gaps. The complete stationary large-deviation proof and the fixed-control interval certificates are not formalized, and the Lean check is separate from the numerical certificate programs.
