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

For the frozen pair, apply the triangular-array Lindeberg CLT to its linear-filter series:
after division by sqrt(alpha), the largest innovation coefficient tends to zero, and summing
their covariance gives the displayed Sigma. The exponentially small coupling difference,
divided by sqrt(alpha), tends to zero in probability, transferring the CLT to the real pair.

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

For this lemma, let the innovation alphabet be finite, with baseline probabilities p0>0.
Let the common innovation laws $\nu_t$, on [-T,0], be Lipschitz in time and uniformly
positive on that alphabet. Suppose their controlled ODE, started at any x in K, ends with
$h<-m<0$; its entropy cost is $U=\int_{-T}^0D(\nu_t\Vert p_0)dt$; and its
log likelihood ratios are bounded. The controls below satisfy these sufficient hypotheses.
Vector innovations on a finite product alphabet are allowed. Then

$$
\liminf_{\alpha\downarrow0}\alpha\log p_R^\alpha\ge-U.
$$

Proof: fix T,m and the control before sending alpha to zero. Take N=floor(T/alpha),
$t_k=-T+k\alpha$, and change only the common sample law at
step k to $\nu_{t_k}$. The two learners do not receive independent controls. Under this
product measure Q write the joint increment as F(x,Z), and its controlled expectation as
$\bar F_t(x)$. On a compact invariant region containing K, F is bounded and Lipschitz in x.
For the additive-noise constructions, bounded controls preserve such a region. Define

$$
M_n=\alpha\sum_{k<n}[F(X_k,Z_k)-\bar F_{t_k}(X_k)].
$$

Doob's inequality gives $\mathbb E_Q\max_{n\le N}\|M_n\|^2\le C_M T\alpha$, uniformly
over K. Comparing the recursion and the ODE at mesh times, discrete Gronwall bounds their
maximum distance by $e^{L_xT}(\max\|M_n\|+C_E\alpha)$. The constant C_E includes the
Euler quadrature error and the last interval of length at most alpha; time Lipschitzness
supplies this O(alpha) deterministic error. The readout is Lipschitz, so for sufficiently
small alpha, $\sup_{x\in K}Q_x(E^c)\le C_1\alpha/m^2$. All constants may depend on the
fixed model, control and T, but not on x or alpha. This proves the required uniform tracking.

For $\ell_\alpha=\sum_{k<N}\log[\nu_{t_k}(Z_k)/p_0(Z_k)]$, bounded independent summands
give $\alpha\mathbb E_Q\ell_\alpha=U+O(\alpha)$ and
$\operatorname{Var}_Q(\alpha\ell_\alpha)\le C_L T\alpha$. For every fixed epsilon>0,
Chebyshev then bounds $Q(\alpha\ell_\alpha>U+\varepsilon)$ by
$C_2\alpha/\varepsilon^2$ for sufficiently small alpha. This likelihood depends only on
the innovation sequence, so the same estimate holds for every initial point in K. Therefore,

$$
P_x(E)\ge e^{-(U+\varepsilon)/\alpha}
Q_x(E\cap\{\alpha\ell_\alpha\le U+\varepsilon\})
=e^{-(U+\varepsilon)/\alpha}(1-o(1)).
$$

Stationarity gives $p_R^\alpha=\int P_x(E)\pi_R^\alpha(dx)$; restrict this integral to K,
whose probability is at least $1-C_0\alpha$ by Section 2. More explicitly, for sufficiently
small alpha depending on the fixed T,m,epsilon,

$$
p_R^\alpha\ge(1-C_0\alpha)e^{-(U+\varepsilon)/\alpha}
\left[1-C_1\alpha/m^2-C_2\alpha/\varepsilon^2\right].
$$

The factors in brackets are positive eventually and contribute zero to the alpha-scaled
logarithm. Take liminf and then let epsilon go to zero. This also makes explicit that the
initial stationary mass has not been assigned a free exponential cost. No stationary
LDP, optimal-path uniqueness, ellipticity, or soft-max limit is used.

Combining this lemma with Section 3 gives both ratio bounds with constant L-U.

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

Before turning this into a submission: independently review the probability proof, all-c sign
argument, asynchronous covariance identity and parameter-region remainder; examine broader
sampled transition structures and finish related-work positioning. The original toy's global frozen certificate,
exact optimal rates, optimal-weight theory, Markov sampling and time averaging are separate
unfinished claims. None is silently assumed in Theorems 1--3.
