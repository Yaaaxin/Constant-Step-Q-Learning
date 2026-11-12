# IID asynchronous sampling and covariance matching beyond every power

Proof draft, 12 November 2026. This extends the independently noisy two-state MDP of
[TWO_STATE.md](TWO_STATE.md) to standard IID single-pair updates. It also strengthens the
real single-learner comparison: the frozen covariance is matched exactly at finite alpha,
and the real covariance difference is exponentially small. The argument does not assume
that asynchronous sampling has the same stationary law as synchronous sampling.

## 1. Model, sampling and main statement

Keep gamma=7/8, A rewards .06375+/-.01, deterministic A transitions between states 0 and 1,
and terminal B rewards .5. The optimal A values are .51 and the gaps are .01 at both states.
At every update sample one state-action pair IID, uniformly among the four pairs. B's value
remains .5 when initialized there and is .5 at stationarity. Omitting these identity B updates
does not change the stationary A law. On the embedded A clock, I is uniform on {0,1}, Z is
a fair sign independent of I and the past, and only the selected coordinate is updated:

$$
g_{b,I}^+=g_{b,I}+b\alpha[a+Z-g_{b,I}+\gamma(g_{b,1-I})_+],\quad a=1/8,
\qquad g_{b,1-I}^+=g_{b,1-I},\quad b=1,2.
$$

Both learners receive the same (I,Z). The frozen update replaces the positive part by the
unclipped other-state value. Full-policy error is
$\{\min_i(2g_{1,i}-g_{2,i})<0\}$, with probabilities p_R,p_F. For each fixed alpha, use a
real plain learner of constant step

$$
\beta(\alpha)=
\frac{2\alpha(2-3\alpha+2\alpha^2)}{6-11\alpha+6\alpha^2},\qquad 0<\alpha\le1/2.
$$

Beta is constant throughout a run, with $2\alpha/3\le\beta\le\alpha$ and
$\beta/\alpha\to2/3$. Write p_C for this plain learner's stationary full-policy error.

**Theorem.** These processes have unique stationary laws. Real and frozen paired stationary
moments agree beyond every power of alpha. The real RR state-gap vector and the real
plain state-gap vector at beta(alpha) have means and covariance matrices differing by
O(exp(-kappa/alpha)), for a fixed kappa>0. Nevertheless,

$$
\liminf_{\alpha\downarrow0}\alpha\log(p_R^\alpha/p_F^\alpha)\ge\delta,
\qquad
\liminf_{\alpha\downarrow0}\alpha\log(p_R^\alpha/p_C^\alpha)\ge\delta,
\quad\delta=.0040337691194708\ldots>0.
$$

The earlier reference step 2alpha/3 also satisfies the same probability-ratio lower bound.
The exact covariance match applies to the frozen algorithms. For the two actual algorithms,
the exponentially small covariance difference is the assertion; equality of all higher
moments between RR and the plain learner is not claimed.

## 2. A covariance identity for each selected coordinate

For a symmetric positive definite drift matrix A with A_ii=1, let two frozen learners have
steps s,t in (0,1]. Define

$$
K_{\ell m}=\frac{s_\ell s_m}{s_\ell+s_m-s_\ell s_m},\quad(s_1,s_2)=(s,t),\qquad
\Sigma=K\otimes A^{-1}.
$$

K is positive semidefinite since
$K_{\ell m}=\sum_{j\ge0}s_\ell(1-s_\ell)^j s_m(1-s_m)^j$; it is positive definite
for distinct steps. Let E_i=e_i*e_i^T, B_i(s)=I-s E_i A, let B_i be the block diagonal
matrix with blocks B_i(s),B_i(t), and let v_i=(s e_i,t e_i). Direct multiplication gives

$$
B_i(s)A^{-1}B_i(t)^T
=A^{-1}-(s+t-st)E_i,
\qquad
B_i\Sigma B_i^T+v_i v_i^T=\Sigma.
$$

This is an identity for **each** coordinate, before averaging over sampling probabilities.
It applies to the deterministic two-state bootstrap matrix
$A=\begin{pmatrix}1&-\gamma\\-\gamma&1\end{pmatrix}$.
For general A it is a linear-SA algebraic statement; it does not replace sampled random
bootstrap transitions by their expectation in a general MDP.

If X is sub-Gaussian with proxy Sigma, independent of the new IID coordinate choice, and
the new scalar Z has log MGF at most theta^2/2, then conditional on I=i,

$$
\mathbb E\exp(p^T(B_iX+v_iZ))
\le\exp\{p^T(B_i\Sigma B_i^T+v_iv_i^T)p/2\}
=\exp(p^T\Sigma p/2).
$$

The same bound holds after averaging I, and inductively from X=0 to stationarity. Since
Var(Z)=1, Sigma is also the exact stationary frozen covariance, not merely a variance proxy.
Any fixed positive state-selection probabilities preserve this identity; the numerical
separation witness below uses the uniform selector.

For this general linear statement, mean-square stability under IID positive selection follows
from $B_i(s)^T A B_i(s)=A-s(2-s)A E_i A$. Averaging contracts the A-energy strictly, using
the positive minimum selection probability and the positive minimum eigenvalue of A. The
paired homogeneous recursion uses the sum of the two A-energies. Thus its common-past
linear filter converges in L2 and has the stated covariance. The real nonlinear stability
argument in Section 3 is specific to the two-state Bellman maps.

## 3. Stationarity, concentration and all-orders moment agreement

Let S swap the two states. The full real deterministic update
$\Psi_s(g)=(1-s)g+s(a\mathbf1+\gamma Sg_+)$ fixes the all-ones vector and is Lipschitz
with factor q=1-as in both infinity and Euclidean norms. One selected-coordinate update
is nonexpanding in infinity norm. Once both coordinates have been updated, every component
of the coupled distance is at most q times its previous full-cover distance: a component
already reduced to qD cannot exceed qD again while the others remain <=D, since q>=gamma.
IID positive selection yields infinitely many such covers almost surely. Bounded noise
gives a compact invariant box, so common-past coupling constructs the unique stationary law.
Here [-7/8,9] for every real coordinate and [-7,9] for every frozen coordinate are invariant.

For a uniform selector in two states, averaging the squared deterministic error gives

$$
\mathbb E_{I,Z}[\|g^+-\mathbf1\|_2^2\mid g]
\le\tfrac12(1+q^2)\|g-\mathbf1\|_2^2+s^2,
\qquad
\mathbb E_\pi\|g-\mathbf1\|_2^2\le\frac{2s}{2a-a^2s}.
$$

The s^2 term is the selected fresh noise variance, independent and centered. Thus the
stationary mass of the four-coordinate unit box K_4 tends to one at rate 1-O(alpha).

The real and frozen maps are increasing, with the real map pointwise larger. In their
common-past coupling g_R>=g_F. For one learner their difference satisfies

$$
\delta^+=B_I(s)\delta+\gamma s E_I S(-g_R)_+.
$$

The random products of B_I(s) are nonnegative and tend to zero after infinitely many covers.
Use $B_i\mathbf1=\mathbf1-as e_i$ to telescope their row sums. The stationary difference
at each coordinate is gamma/a times a weighted average of past negative parts, with
nonnegative pathwise weights summing to one.

The selected negative part $(-g_{R,k,1-I_k})_+$ is not independent of I_k. To make the
conditioning explicit, expand the filter over fixed coordinates j. Let
$\Phi_{0,k+1}=B_{I_{-1}}\cdots B_{I_{k+1}}$ for k<0 and define

$$
W_{k,j}^{(i)}=as[e_i^T\Phi_{0,k+1}E_{I_k}S]_j,\qquad
\delta_i=\frac\gamma a\sum_{k<0,j}W_{k,j}^{(i)}(-g_{R,k,j})_+,
\quad\sum_{k<0,j}W_{k,j}^{(i)}=1.
$$

All weights are nonnegative. Condition on the selectors $(I_k,\ldots,I_{-1})$. Each weight
is then fixed, whereas for each **fixed j**, g_{R,k,j} depends only on innovations before k,
independent of these selectors. Given I_k=i_0, the selected component is j=1-i_0, so its
conditional p-th negative-part moment is bounded by the maximum over the two fixed
coordinate moments. In particular, with $A_p=\max_j\mathbb E(-g_{R,k,j})_+^p$,
$\mathbb E[W_{k,j}^{(i)}(-g_{R,k,j})_+^p]\le\mathbb E[W_{k,j}^{(i)}]A_p$.
Apply Jensen pathwise to the normalized weights, then Tonelli and stationarity. This gives
for every fixed p>=1,

$$
\mathbb E\delta_i^p\le(\gamma M/a)^p\max_j\mathbb P(g_{R,j}<0)
\le(\gamma M/a)^p\max_j\exp[-1/(2\Sigma_{s,jj})],
\quad\Sigma_s=\frac{s}{2-s}A^{-1},
$$

where M bounds negative parts on the invariant box. For s=alpha,2alpha, or beta(alpha),
this is O(exp(-kappa/alpha)), uniformly for small alpha. Compact support transfers it to
every fixed polynomial difference between real and frozen vectors. It also proves the
mean/covariance comparison used in the theorem after the exact frozen match in Section 4.
The independence step would need a new argument for Q-dependent selection.

For the local Gaussian limit, condition on the entire selector history. The frozen centered
vector divided by sqrt(alpha) is $\sum_j a_{\alpha,j}(I)Z_{-1-j}$ with independent centered
innovations under this conditioning. Covariance telescoping gives
$\sum_j a_{\alpha,j}a_{\alpha,j}^T=\Sigma_\alpha/\alpha$. Nonnegative update products
have row norm at most one, so $\max_j\|a_{\alpha,j}\|\le C\sqrt\alpha$ uniformly in the
selector history. For any fixed u, the bounded-noise characteristic function has expansion
$\log\mathbb E e^{itZ}=-t^2/2+O(|t|^3)$ near zero. Therefore the conditional log
characteristic function of the projection is

$$
-\tfrac12u^T(\Sigma_\alpha/\alpha)u
+O\left(\max_j|u^Ta_{\alpha,j}|\sum_j|u^Ta_{\alpha,j}|^2\right)
=-\tfrac12u^T\Sigma_0u+o(1).
$$

The error is uniform in histories with infinitely many covers, and
$\Sigma_0=\left(\begin{smallmatrix}1/2&2/3\\2/3&1\end{smallmatrix}\right)\otimes A^{-1}$
for steps alpha,2alpha. The infinite products converge because the squared coefficients are
summable. Averaging over selectors and using characteristic-function convergence gives
the joint Gaussian limit. The exponentially small coupling difference divided by sqrt(alpha)
converges to zero in probability, so the real pair has the same limit.

## 4. Exact frozen covariance matching and the full-policy upper bound

For s=alpha,t=2alpha, the frozen RR state covariance is $k_\alpha A^{-1}$ with

$$
k_\alpha=\frac{4\alpha}{2-\alpha}+\frac{2\alpha}{2-2\alpha}
-\frac{8\alpha}{3-2\alpha}
=\frac{\alpha(2-3\alpha+2\alpha^2)}{(2-\alpha)(1-\alpha)(3-2\alpha)}.
$$

The frozen plain covariance is $\beta A^{-1}/(2-\beta)$. Choosing
$\beta=2k_\alpha/(1+k_\alpha)$ gives the formula in Section 1 and matches the **whole**
state covariance matrix at finite alpha. This step rule depends on alpha, without needing
gamma. It is at most alpha and tends to 2alpha/3 to first order.

The per-state proxy is $v_\alpha=k_\alpha/(1-\gamma^2)$. Chernoff and a union bound give

$$
p_F^\alpha\le2e^{-1/(2v_\alpha)},\qquad
p_C^\alpha\le p_{C,\,frozen}^\alpha\le2e^{-1/(2v_\alpha)}.
$$

Since k_alpha/alpha->1/3, both exponent lower bounds are
$L=(3/2)(1-\gamma^2)=.3515625$. The exact-match real algorithms have mean and covariance
differences smaller than every alpha power by Section 3. This statement controls their local
statistics, while the probability-ratio theorem controls a different, rare decision event.

For general c>1 the same identity gives a matching step
$\beta_c=2k_{\alpha,c}/(1+k_{\alpha,c})$ with
$k_{\alpha,c}=(c,-1)K(c,-1)^T/(c-1)^2$. Its leading ratio is c/(c+1), the same as in
GENERAL_C.md. The explicit two-state separation below is asserted at c=2.

There is also an explicit finite-alpha variance-optimal weight. Minimizing the exact frozen
variance of $(1+w)g_1-wg_c$ gives

$$
w_{var}(\alpha,c)=\frac{2-c\alpha}{2(c-1)},\quad
k_{min}=\frac{c\alpha}{2(1+c-c\alpha)},\quad
\beta_{var}=\frac{2c\alpha}{2(c+1)-c\alpha}.
$$

The last step matches the entire frozen covariance at the minimum. At c=2, w_var=1-alpha.
At c=2, the probability-ratio bound below also applies to this extrapolation and its beta_var plain
reference. The required moving-readout step is as follows. On a common compact invariant
box C, write $h=2g_1-g_2$ and $h_\alpha=(2-\alpha)g_1-(1-\alpha)g_2$. Then
$\sup_C|h_\alpha-h|\le C_h\alpha$. If the controlled h-endpoint is uniformly <=-m,
the fixed event $\{h<-m/2\}$ is reached under the control with probability tending to one.
For alpha<m/(2*C_h),
$\{h<-m/2\}\cap C\subset\{h_\alpha<0\}$. Apply the fixed-readout probability lemma
to h+m/2 and use this inclusion. The cost is unchanged, while k_min/alpha still tends to 1/3.
The two real readouts again match means/covariances beyond every alpha power. Moreover,
the population variance-minimizing weight for the real pair differs from the frozen optimum
by an exponentially small quantity divided by alpha: the covariances differ exponentially,
and the frozen variance curvature is a positive constant times alpha. Its limit is also RR,
so the same probability argument applies. The saved simulation uses RR weights; this
variance-optimal corollary is analytic and is not a separate simulated comparison.

## 5. Finite control and stationary probability lower bound

Retain eta=24/25 and the synchronous mean control u(tau) from TWO_STATE.md on [-96,0].
The asynchronous mean drift is half as fast, because each coordinate is selected with
probability 1/2. Use t in [-192,0] and tilt **only the selected reward** to mean u(t/2),
keeping I uniform. The controlled ODE is exactly the previous four-coordinate mean ODE
under the time change tau=t/2. Its terminal RR gaps, including finite-start and K_4 errors,
are bounded above by -.001154083...<0.

The per-A-update innovation law has four atoms (I,Z). Its entropy is D(u(t/2)), not 2D,
but its horizon is doubled. Consequently

$$
U_{async}=\int_{-192}^0D(u(t/2))dt
=2\int_{-96}^0D(u(\tau))d\tau
\le .3475287308805292\ldots<L.
$$

The finite-alphabet tracking/likelihood lemma of SEPARATION.md applies to the joint (I,Z)
innovation, uniformly over K_4. It gives liminf alpha*log(p_R)>=-U_async. The stationary
initialization costs no exponent, by Section 3. Combining with Section 4 yields the stated
delta=L-U_async for frozen RR, exact-covariance-matched real plain, and the leading-matched
real plain reference. No synchronous stationary-law approximation is used.

## 6. Reproduction and validation

```bash
python asynchronous_theory.py --output results/asynchronous_certificate.json
python paired_asynchronous.py --runs 256 --steps 1200000 --threads 2 --output results/paired_asynchronous.json
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_separation test_switching_theory test_asynchronous
```

The covariance identity and matching step are checked with exact fractions. Independent
checks solve the full random-scan covariance equation, replay native updates in original Q
units, verify that unselected coordinates do not change, and inspect conditional covariance
telescoping. Monte Carlo uses one IID selected state and one reward per A update, with the
same samples for every learner. Whole-run uncertainty is retained, as in the earlier files.
The simulator's "covmatched" label means exact frozen covariance, with exponentially small
real/frozen corrections; it does not claim identical finite-alpha real covariance.

The saved run uses 256 independent trajectories, 1200000 A updates each, burn 20000,
thin 10, seed 20261114. At alpha=.05, beta(alpha)=.03394327538883811 and both frozen
per-state variances equal .07366249398917285 in normalized gap units. Full-policy results:

| Comparison | Error ratio | Paired bootstrap 95% interval |
|---|---|---|
| Real RR / frozen RR | 7.008 | [6.456,7.629] |
| Real RR / covariance-matched real plain | 8.659 | [8.138,9.218] |
| Frozen RR / covariance-matched frozen plain | 1.068 | [1.022,1.117] |

Equal frozen covariance does not imply equal bounded-noise distributions or error
probabilities. The third row illustrates that distinction at this alpha. The much larger
real/frozen RR ratio is consistent with the internal-max mechanism established by the
certificate. The finite-alpha ratios do not identify the exact asymptotic exponent.

The argument covers this IID asynchronous MDP. General sampled random transition matrices,
non-symmetric bootstrap dynamics, Q-dependent behaviour and a general Markov-trajectory
theorem require additional work. The algebraic covariance identity by itself proves none
of those larger claims. SEPARATION.md Section 4 now gives a self-contained finite-alphabet
probability proof and checks the asynchronous hypotheses explicitly. The independent review
branch `review/independent-checks-20261112` checks the covariance algebra, ODE and simulation;
it does not constitute external specialist or machine-formal verification of that proof.
Additional models are deferred while the single-state switching criterion is investigated.
