# Local moment agreement and exponential decision separation

Proof draft, 12 November 2026. This file makes the additive-reward construction self-contained.
The fraction computations certify the endpoint and cost inequalities, not the probabilistic
lemmas. Those lemmas are proved below. The ODE integrations and simulations are independent
checks. This is a different MDP from the random-transition model in `toy2d.py`; its grid-based
subsolution and shooting rates are not used in this proof.
The extensions [GENERAL_C.md](GENERAL_C.md) and [TWO_STATE.md](TWO_STATE.md) establish an
all-real-c sign criterion and a four-coordinate, independently noisy full-policy example.
[ASYNCHRONOUS.md](ASYNCHRONOUS.md) covers IID single-pair sampling and a real plain
reference whose mean/covariance difference from real RR is smaller than every alpha power.

## 1. Model and statements

There is one nonterminal state and a terminal state. Action B terminates with reward
$b=1/2$. Action A returns to the state with reward $\mu+\sigma Z$, independently at
each sample. Fix $0<\gamma<1$, set $a=1-\gamma$, and suppose
$\Delta=\mu/a-b>0$. Write $r=\Delta/\sigma$, and normalize
$g=(Q_A-b)/\Delta$, so the optimal value is $g^*=1$.

Two learners share every sample and have steps $\alpha,2\alpha$, with
$0<\alpha\le1/2$. B's value is exactly b when initialized there; its stationary value
is also b. IID sampling of both actions with positive probabilities has the same stationary
A law as observing only A updates: its A transition kernel is $(1-\rho)\mathrm{Id}+\rho P_A$.
All clocks below count A updates. The two scalar maps are

$$
G_s(g,Z)=g+s[a+Z/r-g+\gamma g_+],\qquad
F_s(g,Z)=g+s[a+Z/r-ag].
$$

The real map uses the actual max; the frozen map always bootstraps on A. Define stationary
error probabilities $p_R^\alpha,p_F^\alpha$ for the real and frozen RR readouts
$h(g)=2g_1-g_2<0$. Let $p_P^\alpha$ be the real single learner's error probability
at step $\beta=2\alpha/3$. These are last-iterate readouts, without time averaging.

**Theorem 1 (local agreement).** For bounded, centered, variance-one noise satisfying
$\log\mathbb E e^{tZ}\le t^2/2$, each pair has a unique stationary law. Couple the real
and frozen pairs by their common infinite past. For every fixed polynomial P and every m,

$$
|\mathbb E P(g_{R,1},g_{R,2})-\mathbb E P(g_{F,1},g_{F,2})|=o(\alpha^m).
$$

Both pairs centered at the equilibrium $(1,1)$, divided by $\sqrt\alpha$, have the same Gaussian limit with
$\Sigma_{ij}=b_i b_j/[a r^2(b_i+b_j)]$, $(b_1,b_2)=(1,2)$.
Real RR and the real single learner at $2\alpha/3$ have the same leading variance
$\alpha/(3ar^2)$. This last comparison matches leading variance, not all moments.

**Theorem 2 (explicit bounded-reward examples).** Set
$(\gamma,\mu,\sigma,b)=(.8,.102,.01,.5)$, hence $\Delta=.01,r=1$.

| Noise Z | A rewards | Guaranteed lower bound on both probability-ratio exponents |
|---|---|---|
| Fair binary $\{-1,1\}$ | .092, .112 | $.3-16155111/58801600=.02526069018\ldots>.025$ |
| Sum of 64 fair signs, divided by 8 | 65 atoms in [.022,.182] | $.02925$ |

For either row, the guarantee means

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha}{p_F^\alpha}\ge\delta,
\qquad
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha}{p_P^\alpha}\ge\delta.
$$

All rewards lie in [0,1]; A is uniquely optimal. In this one-state MDP the error event is
also a full-policy error. The theorem needs neither existence of exact rate limits nor a
stationary LDP.

**Theorem 3 (an explicit parameter region).** Use fair binary Z, b=.5, sigma=.01,
$\Delta=r\sigma$, and $\mu=a(b+\Delta)$. If

$$
0<\gamma\le1/50,\qquad 0<r^2\le\gamma/16,
$$

the same two liminf expressions are at least $\gamma r^2/20>0$. Rewards remain in [0,1].
Fix gamma and r before taking alpha to zero. The guarantee tends to zero at the parameter
boundary; it is not a uniform positive constant over the entire region or a joint-limit theorem.

## 2. Stationarity, concentration and moments

For s<=1, the real deterministic map has slopes 1-s and 1-as, is increasing, and fixes 1.
Adding the common innovation leaves its contraction factor 1-as unchanged. The frozen map
has slope 1-as. Bounded noise supplies a compact invariant interval, independent of s. For
example, in Theorem 2 the binomial real interval [-7.8,41] and frozen interval [-39,41]
work. Common-past contraction constructs the unique stationary pair even though its
one-step noise is shared and its covariance is rank one.

Independence and centering of the fresh noise give, at stationarity,

$$
\mathbb E(g-1)^2\le(1-as)^2\mathbb E(g-1)^2+s^2/r^2
\quad\Longrightarrow\quad
\mathbb E(g-1)^2\le\frac{s}{r^2(2a-a^2s)}.
$$

Thus the stationary probability of $K=\{|g_i-1|\le1,i=1,2\}$ tends to one. The real
map dominates the frozen map pointwise; both are increasing, so the common-past stationary
coupling has $g_R\ge g_F$. With d=g_R-g_F,

$$
d^+=(1-as)d+\gamma s(-g_R)_+,
\quad
d=\frac\gamma a\sum_{j\ge0}as(1-as)^j(-g_{R,-1-j})_+.
$$

The frozen marginal is sub-Gaussian about 1 with proxy
$s/[r^2(2a-a^2s)]$. Consequently

$$
\mathbb P(g_R<0)\le\mathbb P(g_F<0)
\le\exp\{-r^2(2a-a^2s)/(2s)\}.
$$

The weights in the series for d sum to one. If M bounds the negative part on the invariant
interval, Jensen gives, for every fixed p>=1,

$$
\mathbb E d^p\le(\gamma M/a)^p\mathbb P(g_R<0).
$$

For s=alpha or 2alpha this is $C_p e^{-\kappa/\alpha}$ with fixed positive kappa for all
sufficiently small alpha. Polynomials are Lipschitz on the fixed compact joint support, which
proves the moment assertion. This is agreement beyond every power of alpha, not equality
of exact moments, and not the superexponential equivalence used in some LDP arguments.

Here is the CLT argument explicitly. Put b_1=1,b_2=2 and r_i=1-a*b_i*alpha. In the common
stationary past, the centered frozen vector divided by sqrt(alpha) is

$$
Y_\alpha=\sum_{j\ge0}v_{\alpha,j}Z_{-1-j},\qquad
v_{\alpha,j}=\frac{\sqrt\alpha}{r}(b_1r_1^j,b_2r_2^j)^T.
$$

For a fixed vector u, the scalar summands are independent and centered. Their largest
absolute size is at most
$\|Z\|_\infty\sqrt\alpha(|u_1|b_1+|u_2|b_2)/r$, which tends to zero. Their summed covariance is

$$
(S_\alpha)_{i\ell}=\frac{\alpha b_i b_\ell}{r^2(1-r_i r_\ell)}
\longrightarrow \Sigma_{i\ell}=\frac{b_i b_\ell}{a r^2(b_i+b_\ell)}.
$$

To use a finite triangular array, truncate the series at
$n_\alpha=\lceil\alpha^{-1}\log(1/\alpha)\rceil$. Its omitted squared L2 norm is bounded by
$C e^{-2a\alpha n_\alpha}\to0$. The retained summands satisfy Lindeberg's condition:
for each positive threshold, all of them are below that threshold for sufficiently small
alpha, by boundedness of Z and the preceding maximum-coefficient bound. Thus the scalar
finite-array CLT and the vanishing tail give $u^T Y_\alpha\Rightarrow N(0,u^T\Sigma u)$.
Cramer-Wold gives the joint Gaussian limit. Finally the coupling estimate above implies
$\mathbb E\|g_R-g_F\|/\sqrt\alpha\to0$; Markov's inequality and Slutsky transfer the same
limit to the real pair, centered at the equilibrium. For distinct fixed learner speeds Sigma
is positive definite; its determinant is $c(c-1)^2/[4a^2r^4(c+1)^2]$ for speeds 1,c.

## 3. Frozen RR and the variance-matched single learner

Let $X_i=g_{F,i}-1$, $r_1=1-a\alpha,r_2=1-2a\alpha$. Direct iteration gives

$$
2X_1-X_2=\frac{2\alpha}{r}\sum_{j\ge0}(r_1^j-r_2^j)Z_{-j},
\quad
v_\alpha=\frac{4\alpha^2}{r^2}
\left[\frac1{1-r_1^2}+\frac1{1-r_2^2}-\frac2{1-r_1r_2}\right].
$$

Sub-Gaussian Chernoff implies $p_F^\alpha\le e^{-1/(2v_\alpha)}$, and
$v_\alpha/\alpha\to1/(3ar^2)$. Hence
$\limsup\alpha\log p_F^\alpha\le-L$, with $L=3ar^2/2$.
The proxy is also the exact frozen variance because Var(Z)=1.

The frozen plain learner at beta has proxy $\beta/[r^2(2a-a^2\beta)]$. For
$\beta=2\alpha/3$, this has the same leading variance as RR. Monotone coupling bounds
its real error probability by its frozen probability, so
$\limsup\alpha\log p_P^\alpha\le-L$. Section 2 transfers the leading variances to the
real algorithms. Their local linear integrated response lags also coincide:
$\int_0^\infty(2e^{-at}-e^{-2at})dt=3/(2a)$ and
$\int_0^\infty e^{-(2/3)at}dt=3/(2a)$. Their full transient responses are different.

These probability upper bounds do not assert that L is the exact frozen rate.

## 4. A shared-control probability lemma

This lemma is proved here from finite-product probabilities and elementary martingale
estimates. It needs no path or stationary LDP. Its assumptions and quantifiers are:

1. Under the baseline law P, $X_{k+1}=X_k+\alpha F(X_k,Z_k)$, where the alphabet is finite,
   the innovations are IID with probabilities p_z>0, and F(.,z) is globally Lipschitz with
   a common finite constant. A single innovation can encode all shared samples or a random
   coordinate and its reward; different learners do not receive independent controls.
2. Fix a finite T>0, a compact initial set K, and an open-loop control q_z(t), t in [0,T],
   before taking alpha to zero. The probabilities q_z(t) are uniformly positive and Lipschitz
   in time. Write $\bar F(t,x)=\sum_zq_z(t)F(x,z)$ and let $\phi_x$ solve its ODE from x.
3. The readout h is Lipschitz on a compact region containing the finite-horizon paths. There
   is **one number m>0 independent of x and alpha** such that
   $\sup_{x\in K}h(\phi_x(T))\le-m$. Set $E=\{h<0\}$.
4. The baseline chain has an invariant law $\pi_\alpha$ and, for all sufficiently small alpha,
   $\pi_\alpha(K)\ge1-C_0\alpha$ for a fixed finite C_0. The concentration estimates in
   this paper establish this property for their explicitly specified unit boxes.

Define $U=\int_0^T\sum_zq_z(t)\log(q_z(t)/p_z)dt$. Then, writing
$p_R^\alpha=\pi_\alpha(E)$,

$$
\liminf_{\alpha\downarrow0}\alpha\log p_R^\alpha\ge-U.
$$

**Uniform path bound and constants.** Choose a Lipschitz upper bound L>=1 for F and put
$B_0=\max_z\|F(0,z)\|$, $R_K=\sup_{x\in K}\|x\|$. Every baseline or controlled discrete
path from K up to $N=\lfloor T/\alpha\rfloor$, and every controlled ODE path from K up to T,
lies in the ball D of radius $R=e^{LT}(R_K+TB_0)$. This follows from
$\|X_{k+1}\|\le(1+\alpha L)\|X_k\|+\alpha B_0$ and its ODE counterpart. Thus take
$B=\max\{1,B_0+LR\}$ as a common increment and ODE-speed bound. Let L_h>=1 bound the
Lipschitz constant of h on D, and let L_q satisfy
$\sum_z|q_z(t)-q_z(s)|\le L_q|t-s|$. The mean drift has time-Lipschitz constant H=B*L_q.
All these constants are finite, fixed, and uniform over x in K.
Use the Euclidean norm for the martingale estimates below; the boxes and endpoint bounds
in the constructions use the infinity norm. Finite-dimensional norm equivalence changes
only these auxiliary constants, not the terminal margin or the entropy cost.

**Tracking under Q.** Let t_k=k*alpha and, under Q_x, draw independent Z_k with law q(t_k),
starting at the same deterministic x. With the natural past filtration, define

$$
M_n=\alpha\sum_{k<n}[F(X_k,Z_k)-\bar F_{t_k}(X_k)].
$$

The differences are conditionally centered and their conditional second moments are at most
B^2. Orthogonality of martingale differences gives $\mathbb E_Q\|M_N\|^2\le TB^2\alpha$.
For completeness, the maximal probability estimate follows by setting tau to the first n<=N
with $\|M_n\|\ge v$. On each event {tau=n}, conditioning at n cancels the cross term in
$\|M_N\|^2=\|M_n+(M_N-M_n)\|^2$. Summing over n gives
$v^2Q(\max_{n\le N}\|M_n\|\ge v)\le\mathbb E_Q\|M_N\|^2$. No independence of the
state-dependent martingale differences is assumed.

The ODE local quadrature error is at most $(LB+H)\alpha^2/2$ per step, since its speed is
at most B. To expose the Gronwall step, put $e_n=X_n-\phi_x(t_n)$ and let r_k be that
quadrature error. Then
$e_n=M_n+\alpha\sum_{k<n}[\bar F(t_k,X_k)-\bar F(t_k,\phi_x(t_k))]-\sum_{k<n}r_k$.
Taking running maxima and using the spatial Lipschitz bound gives
$\max_{j\le n}\|e_j\|\le\max_{j\le N}\|M_j\|+T(LB+H)\alpha/2+
\alpha L\sum_{k<n}\max_{j\le k}\|e_j\|$.
Iterating this scalar inequality gives

$$
\|X_N-\phi_x(T)\|
\le e^{LT}\max_{n\le N}\|M_n\|+C_D\alpha,
\qquad C_D=e^{LT}T(LB+H)/2+B.
$$

The final B*alpha accounts for T-N*alpha. If alpha<=m/(2*L_h*C_D), failure of X_N in E
requires $\max\|M_n\|\ge m/(2L_he^{LT})$. Consequently, uniformly over K,

$$
\sup_{x\in K}Q_x(X_N\notin E)
\le C_T\alpha/m^2,\qquad C_T=4TB^2L_h^2e^{2LT}.
$$

**Likelihood, without a state-density assumption.** On the finite innovation product space,
put $\ell_N=\sum_{k<N}\log(q_{Z_k}(t_k)/p_{Z_k})$. Direct multiplication of atom probabilities
gives $dP_x/dQ_x=e^{-\ell_N}$ there, and therefore for any state-path event A,
$P_x(A)=\mathbb E_{Q_x}[\mathbf1_Ae^{-\ell_N}]$. The map from innovations to states need
not be one-to-one, and no density for the state process is needed.

Choose G>=1 bounding every $|\log(q_z(t)/p_z)|$. The entropy integrand is time-Lipschitz
with constant at most $(G+1)L_q$, by its gradient $1+\log(q_z/p_z)$. Hence

$$
|\alpha\mathbb E_Q\ell_N-U|\le C_E\alpha,
\quad C_E=T(G+1)L_q/2+G,\qquad
\operatorname{Var}_Q(\alpha\ell_N)\le TG^2\alpha.
$$

The last interval has length at most alpha. For any fixed epsilon>0, alpha<=epsilon/(2*C_E)
and Chebyshev give $Q(\alpha\ell_N>U+\varepsilon)\le4TG^2\alpha/\varepsilon^2$. This
estimate is independent of x, because the open-loop likelihood involves only innovations.
Using a union bound, for every x in K,

$$
P_x(X_N\in E)\ge e^{-(U+\varepsilon)/\alpha}
\left[1-C_T\alpha/m^2-4TG^2\alpha/\varepsilon^2\right].
$$

**Stationary initialization and limits.** Under P, start the chain with its baseline invariant
law, independently of future innovations. For the integer N=N(alpha), invariance gives exactly

$$
p_R^\alpha=\pi_\alpha(E)
=P_{\pi_\alpha}(X_N\in E)
=\int P_x(X_N\in E)\,\pi_\alpha(dx).
$$

Restrict the integral to K and use its baseline mass. For all sufficiently small alpha,

$$
p_R^\alpha\ge(1-C_0\alpha)e^{-(U+\varepsilon)/\alpha}
\left[1-C_T\alpha/m^2-4TG^2\alpha/\varepsilon^2\right].
$$

Both bracketed factors are at least 1/2 eventually. Taking alpha-scaled logarithms gives
liminf>=-U-epsilon. Let epsilon decrease to zero **after** this limit. T, K, q and m stay
fixed throughout; an infinite-past control is first truncated at one fixed sufficient T.
The examples' controls on [-T,0] are applied here by the time translation q(t)=nu(t-T).

This proof is a self-contained finite-alphabet argument. It is not a machine-formalized
probability proof or a claim of external specialist review. All its hypotheses, including a
uniform terminal margin and the stationary mass of K, are verified in the constructions.

Combining this lemma with Section 3 gives both ratio bounds with constant L-U.

**Fixed piecewise-constant controls.** The same result holds when q is right-continuous
and piecewise constant on a finite partition fixed before alpha tends to zero, with all
atom probabilities still bounded away from zero. More generally it suffices that q has
finite total variation $V_q$ in the alphabet's l1 norm. This is useful for the certified
finite control in PHASE.md; its control-cell length is not the algorithm's step alpha.

Here are the changes in the proof, including constants. The spatial quadrature error
summed over algorithm cells is at most $TLB\alpha/2$. For the time variation, on each
cell $[t_k,t_{k+1}]$,
$\int_{t_k}^{t_{k+1}}\|\bar F(s,\phi(s))-\bar F(t_k,\phi(s))\|ds$
is at most $B\alpha$ times q's variation on that cell. Summing gives at most
$BV_q\alpha$. A jump at a cell boundary has zero Lebesgue measure; right-continuous
values are used for sampling. Thus the same Gronwall argument works with
$C_D=e^{LT}(TLB/2+BV_q)+B$. The entropy integrand has total variation at most
$(G+1)V_q$, so its left-sum error, including the last fractional cell, is bounded by
$\alpha[(G+1)V_q+G]$. Replace C_E by that fixed constant. The martingale and likelihood
variance bounds do not change. All subsequent inequalities and the stationary integration
are identical. In particular, a fixed finite number of jumps introduces no exponent cost.

**Application checklist.** These are applications of the same lemma, not additional
large-deviation assumptions. The positive-part map is globally Lipschitz, so every fixed
innovation drift in the scalar, synchronous and selected-coordinate recursions is globally
Lipschitz. The joint innovation is sampled once per update and shared by the learners.
For the four-coordinate policy event use $h=\min_i(2g_{1,i}-g_{2,i})$, which is Lipschitz.

| Construction | Baseline alphabet and controlled law | Fixed horizon and uniform margin on K |
|---|---|---|
| Theorem 2, binary | Two signs, p=1/2; q(+1)=(1+u)/2, with q>=143/400 | T=60; m=1/125 is below the certified margin |
| Theorem 2, 65 atoms | Binomial p_z>0; q_z=p_z exp(theta*z)/sum p exp(theta*z), with q_z>=2^(-64) exp(-16d), d=.285 | T=60; m=3/500 is below the certified margin |
| Theorem 3 | Two signs; controlled mean r*u, with q>=1/4 | Choose T after fixing gamma,r; m=k*epsilon/4 |
| GENERAL_C.md | Two signs; controlled mean r*u, with q>=1/4 | Choose T after fixing c,gamma,r; m=k*epsilon/4 with that file's k |
| TWO_STATE.md | Four joint sign atoms, p=1/4; q is the product of two mean-u sign laws, q>=1681/10000 | T=96; each readout <=-.001154083..., so m=1/1000 |
| ASYNCHRONOUS.md | Four (I,Z) atoms, p=1/4; q(i,z)=(1+z*u(t/2))/4>=41/200 | T=192; the same m=1/1000 |

The time shift from [-T,0] to [0,T] is understood in this table. The controls are smooth;
their finite alphabets, positive lower probabilities and fixed parameters give finite L_q
and G. In the scalar cases the second-moment estimate gives
$1-\pi_\alpha(K)\le(1+c)\alpha/(ar^2)$ for small alpha (c=2 in Theorems 2--3).
For both four-coordinate cases it gives
$1-\pi_\alpha(K_4)\le6\alpha/a$. These are the required baseline stationary masses,
not masses under the controlled law. Entropy is charged once for the shared innovation:
D per scalar update, 2D per synchronous two-state round, and D per asynchronous A update.
The last case has twice the horizon. The moving variance-optimal readout is handled by
the fixed-event inclusion proved in ASYNCHRONOUS.md, not by assuming a fixed readout.

For standard reference points, see Rick Durrett, *Probability: Theory and Examples*, 5th
edition, [author's PDF](https://sites.math.duke.edu/~rtd/PTE/PTE5_011119.pdf), Theorem
3.4.10 (the finite-array CLT used in Section 2), Theorem 4.4.2 (the submartingale maximal
inequality), and Theorem 4.4.7 (orthogonality). The finite-product likelihood identity,
uniform tracking estimate and stationary initialization needed here have been proved
above, rather than delegated to an unspecified stationary-LDP theorem.

## 5. The certified endpoints for Theorem 2

Set a=1/5 and eta=19/20. On t<=0 choose the normalized mean input
$u(t)=-6a\eta(e^{at}-e^{2at})$, with $|u|\le d=.285$.
For the comparison ODE $\dot g_b=b[a+u-g_b+.8(g_b)_+]$, b=1,2, put z=e^{at}.
Starting at 1 in the infinite past, its first positive segment is

$$
P_b(z)=1-\frac{6\eta b}{1+b}z+\frac{6\eta b}{2+b}z^2.
$$

Let e_b be its first zero. In the negative segment the solution is

$$
N_b(z)=\frac15-\frac{6\eta b}{1+5b}z+\frac{6\eta b}{2+5b}z^2+C_bz^{-5b},
\quad C_b=-N_b^{\mathrm{part}}(e_b)e_b^{5b}.
$$

After its return zero r_b the solution is $P_b(z)-P_b(r_b)(r_b/z)^b$. The forcing
$1-6\eta z+6\eta z^2$ is negative at entry, has only one later sign change, and is
positive and increasing for z>=.8. Thus there is no earlier upcrossing followed by a
downcrossing; the root enclosed below is the unique return. The certificate checks these
signs and brackets roots using exact fractions.

| b | Return bracket r_b | Terminal bracket g_b(0) |
|---|---|---|
| 1 | [.8740647,.8740649] | [.08452943747,.08453052423] |
| 2 | [.8403834,.8403837] | [.17758962510,.17759153623] |

The RR output is in [-.00853266129,-.00852857665]. Both learners have recovered positive
gaps at the endpoint; their earlier negative segments changed their relative recovery.
This witness is feasible, with no assertion that it is the cheapest error path.

Truncate to [-60,0]. Since $e^{-12}<10^{-5}$, the omission of the infinite past changes
the output by at most $18\eta/10^5=.000171$. This follows from the explicit early P_b
and contraction; the bound deliberately ignores further contraction of the initial defect.
Allowing every starting point in K adds at most $3e^{-12}<.00003$.

For binary noise choose $\nu_t(Z=1)=(1+u(t))/2$. It realizes this mean exactly.
Its entropy is

$$
D(u)=\tfrac12[(1+u)\log(1+u)+(1-u)\log(1-u)]
\le u^2/2+u^4/[12(1-d^2)].
$$

The inequality follows by bounding the even power-series coefficients from degree four by
1/12. Since $\tfrac12\int u^2dt=(3a/2)\eta^2=.27075$ and u^4<=d^2 u^2,

$$
U\le .27075[1+d^2/(6(1-d^2))]=16155111/58801600<.275.
$$

The endpoint upper bound, including both finite-time errors, is -.00832757665. Section 4
and L=.3 prove the binary row of Theorem 2.

**Stronger certificate for the same binary example.** The simpler analytic control above
is retained as a short proof. [PHASE.md, Section 3.1](PHASE.md#31-a-validated-finite-control-separation-greater-than-007315)
now certifies a numerical-path-guided rational control, without assuming its optimality.
It is piecewise constant on 4000 fixed cells over [-80,0], with uniform terminal margin
greater than .0000327418 over K. Its entropy is at most .22999785855319478. A sixth-degree
global upper bound on log cosh gives frozen RR and frozen plain Chernoff exponent bounds
approximately .30315311760600916 and .30409772473177793, respectively. Scalar monotone
coupling transfers the latter to the real plain learner at 2alpha/3. The piecewise-constant
version of Section 4 therefore strengthens **both binary-row ratio bounds** to

$$
\liminf_{\alpha\downarrow0}\alpha\log(p_R^\alpha/p_{reference}^\alpha)
\ge\frac{2073951594147288206127542209}{28350000000000000000000000000}>.07315.
$$

The two references are frozen RR and real plain at 2alpha/3. This is still a one-sided
separation certificate, not existence or identification of the exact real rate. Run
`python certify_phase.py cert`; the saved rational control is the sole path input.

For the 65-atom noise use the natural tilt u(t):
$\Lambda(\theta)=64\log\cosh(\theta/8)$, mean $8\tanh(\theta/8)$.
Its mean differs from theta by at most $|\theta|^3/192$. Scalar input gain is at most 1/a=5,
so this changes the RR endpoint by at most $15d^3/192=.001808525390625$. The final upper
bound is therefore -.006519051265959537. Its entropy
$D(\theta)=\theta\Lambda'(\theta)-\Lambda(\theta)$ obeys $D\le\theta^2/2$, because
it is even and $D'(\theta)=\theta\operatorname{sech}^2(\theta/8)\le\theta$ for theta>=0.
Thus U<=.27075, giving the .02925 bound. The binary control uses prescribed mean u;
its natural tilt is atanh(u). These two notions must not be interchanged.

## 6. Proof of the explicit parameter region

Keep gamma,r fixed in Theorem 3's region. Set
$\epsilon=\gamma/a\le1/49$, $k=37/648$, $\eta=1-k\epsilon\in(0,1)$, and
$u(t)=-6a\eta(e^{at}-e^{2at})$. The binary controlled noise mean is **r u(t)**;
the normalized ODE thus receives u(t). Write tau=at and z=e^tau. The ODE becomes

$$
\frac{dg_b}{d\tau}=b[1-6\eta z(1-z)-g_b+\epsilon(-g_b)_+].
$$

At eta=1,epsilon=0, its infinite-past solutions are
$P_1=(1-z)(1-2z)$, $P_2=(1-z)(1-3z)$. Both are between -1/3 and 1.
For the actual eta, the frozen solution is $F_b=1-\eta+\eta P_b\ge P_b$, and
$\delta_b=g_b-F_b\ge0$ has the exact integral representation

$$
\delta_b(z)=\epsilon b z^{-b}\int_0^z y^{b-1}(-g_b(y))_+dy.
$$

Since g_b>=P_b, this gives $0\le\delta_b\le\epsilon/3$, and hence
$\sup|g_b-P_b|\le(4k+1)\epsilon/3$.
At z=1, the Lipschitz property of the positive part gives

$$
|\delta_b(1)-\epsilon D_b|\le(4k+1)\epsilon^2/3,
\quad D_b=b\int_0^1y^{b-1}(-P_b(y))_+dy.
$$

Direct polynomial integration gives $D_1=1/24,D_2=16/81$, so
$2D_1-D_2=-37/324=-2k$. The combined endpoint therefore satisfies

$$
h\le(1-\eta)+\epsilon(2D_1-D_2)+(4k+1)\epsilon^2
=-k\epsilon+(4k+1)\epsilon^2\le-k\epsilon/2<0.
$$

The last inequality holds because $k/2-(4k+1)/49=221/63504>0$.
This controls the remainder explicitly, without assuming the optimizer's geometry.

The common binary control is admissible since $|ru|\le(3/2)ar$ and
$(ru)^2\le(9/4)/800<1/4$. Using the entropy series above with d^2<=1/4 and
$\int u^4dt=(162/35)a^3\eta^4\le162/35$ gives

$$
U_\infty\le r^2(3a/2)\eta^2+(18/35)r^4.
$$

With L=3ar^2/2, $1-\eta^2\ge k\epsilon$, and r^2<=gamma/16,

$$
L-U_\infty\ge\gamma r^2(37/432-9/280)
=\gamma r^2\,809/15120>\gamma r^2/20.
$$

To finish the probability argument, choose a finite T after gamma,r are fixed. The infinite
controlled trajectory tends to (1,1) in its past. Starting instead at (1,1) at -T changes the
endpoint by a quantity tending to zero, by contraction. Starting anywhere in K adds at most
3e^{-aT}. Choose T large enough that their sum is less than k epsilon/4. The terminal margin
is then at least k epsilon/4, the finite cost is <=U_infinity, and control probabilities stay
bounded away from zero. Section 4 applies without a limiting control or an uncharged initial
offset. Combining it with Section 3 proves Theorem 3, for each fixed parameter pair.

The all-c extension uses the identity
$P_1-z^{c-1}P_c=(1-z^{c-1})[1-(c+1)(z-z^c)/(c-1)]>0$ to establish a signed memory
coefficient for every fixed c>1; see GENERAL_C.md. TWO_STATE.md then supplies a different
MDP with independent noise at two states, where the full-policy probability ratio has an
algebraically certified positive liminf lower bound. Its synchronous sampling is stated explicitly.

## 7. Numerical checks and reproduction

```bash
python separation_check.py cert --output results/separation_certificate_binomial64.json
python separation_check.py cert --noise binary --output results/separation_certificate_binary.json
python separation_check.py family --output results/separation_family_certificate.json
python separation_check.py ode --noise binary --output results/separation_ode_binary.json
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_separation
python paired_separation.py --noise binary --runs 256 --steps 600000 --burn 10000 --thin 5 --threads 2 --bootstrap 2000 --output results/separation_paired_binary.json
python paired_separation.py --noise binomial64 --runs 256 --steps 600000 --burn 10000 --thin 5 --threads 2 --bootstrap 2000 --output results/separation_paired_binomial64.json
```

Native simulation requires a C++17 compiler with OpenMP; CXX can select it. Each run has
a separate hashed seed; every scheme and alpha shares that run's innovations. The saved
per-run counts retain the pairing. There are 118000 recorded observations per run, which
are serially dependent. Probability intervals use run-level standard errors; ratio intervals
resample whole runs jointly across schemes. They are approximate Monte Carlo intervals,
not time-sample binomial intervals. If bootstrap probabilities include zero, a finite ratio
interval is omitted rather than reported conditional on successful resamples.

At alpha=.05 (256 runs, seed 20261112), the binary results are:

| Comparison | Error ratio | Paired bootstrap 95% interval |
|---|---|---|
| Real RR / frozen RR | 5.524 | [5.152,5.923] |
| Real RR / variance-matched real plain | 6.766 | [6.476,7.094] |

The corresponding binomial ratios are 5.341 [4.962,5.762] and 6.680 [6.361,7.005].
The saved alpha*log ratios, not adjacent finite-alpha slopes, are the quantities associated
with the liminf statements. The guaranteed constants are lower bounds, not predictions of
the exact asymptotic limit or finite-alpha ratios. The simulation does not locate optimal weights.

For the original random-transition toy, reproduce the repaired control independently:

```bash
python toy2d.py replay --angle 3.140616530481769 --output results/toy2d_replay.json
```

Omit --angle to redo the shooting search. The old exact-q* replay grazed the boundary while
remaining positive by about .00071. Merely continuing that Hamiltonian path did not fix it.
The repaired extraction truncates at the near-boundary minimum, interpolates probabilities
inside the simplex, and uses baseline probabilities after the finite control. Scaling log
likelihood ratios by 1.005 reaches gap -.005 at cost about .4401724, with independent RK4
endpoint checks at dt=.004,.002,.001. All control knots and failed attempts are saved.
The frozen subsolution there is still checked only on a grid; this is a numerical feasible
path, not a certified separation for that MDP.

Result files are written atomically before displaying output. Closing stdout early can truncate
the display, but cannot erase a completed certificate; numerical/assertion failures still fail.
In `print(json.dumps(certify()))`, Python completes certify and JSON serialization before
writing. A BrokenPipeError at that write is therefore not evidence that the arithmetic stopped.

## 8. Scope of the result and next research checks

The present contribution is a concrete Q-learning mechanism: all fixed polynomial stationary
moments can agree beyond every algebraic order while combined decisions disagree exponentially,
including a real baseline with matched leading variance and an explicit sufficient parameter
region. It does not invalidate existing bias/CLT theorems in their own regimes.

At gamma=0 the real and frozen maps coincide identically. For a single positive-weight learner,
monotone coupling instead gives real error <= frozen error. The opposite RR behavior requires
the signed combination. The weak-feedback region is sufficient, not a phase boundary; the
gamma=.8 example shows it is not necessary.

The independent checks on branch `review/independent-checks-20261112` cover the algebra,
controlled ODEs, covariance identities and simulations. Section 4 now supplies the full
finite-product probability argument and a model-by-model hypothesis check. This is a written
proof with explicit bounds, not external specialist or machine-formal verification.
Current research priority is the single-state (gamma,c,w) rate diagram and a precise
switching criterion, followed by related-work positioning; additional MDPs are deferred.
The original toy's global frozen certificate,
exact optimal rates, optimal-weight theory, Markov sampling and time averaging are separate
unfinished claims. None is silently assumed in Theorems 1--3.
