# Full-policy exponential separation with independent noise in two states

Proof draft, 12 November 2026. This is a structural extension of the one-state construction.
There are two genuinely random A values in each learner, excited by independent reward
samples. The paired stationary process has four coordinates. Its sampling is synchronous
with a generative model, so it is distinct from the IID single-pair sampling of `toy2d.py`.

## 1. MDP and synchronous update

States are 0,1 and a terminal state. At either nonterminal state, B terminates with reward .5.
A moves deterministically to the other state and receives an independent reward

$$
R_i=.06375+.01 Z_i,\qquad Z_0,Z_1\text{ independent fair signs},\qquad \gamma=7/8.
$$

Each update round obtains an independent sample for A at both states. Both targets use
the previous Q values. B's update remains .5. The two learners share both samples in the
round and have steps alpha and 2alpha, alpha<=1/2. The optimal A values are .51 at both
states, so A is uniquely optimal, and all rewards are in [0,1].

Normalize $g_{b,i}=100(Q_{b,i,A}-.5)$, with b=1,2 the learner speed and i=0,1 the state.
Writing a=1/8, the true and frozen updates are

$$
g_{b,i}^+=g_{b,i}+b\alpha[a+Z_i-g_{b,i}+\gamma(g_{b,1-i})_+],
\qquad
g_{b,i,F}^+=g_{b,i,F}+b\alpha[a+Z_i-g_{b,i,F}+\gamma g_{b,1-i,F}].
$$

Let $h_i=2g_{1,i}-g_{2,i}$. Full-policy error is $E=\{h_0<0\text{ or }h_1<0\}$.
Let p_R,p_F be its real and frozen stationary probabilities, and p_P the real single
learner's full-policy error at beta=2alpha/3.

**Theorem.** Each process has a unique stationary law. Real and frozen pairs agree in each
fixed polynomial moment beyond every power of alpha, with the same local Gaussian limit.
For both references,

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha}{p_{reference}^\alpha}
\ge .0040337691194708\ldots>0.
$$

The exact rational constant is stored in `results/switching_theory.json`. Real RR and the
real plain reference have the same leading covariance for their two state-gap readouts.
This includes the leading variance at each state, not just a scalar aggregate.

## 2. Stationarity and all-orders local agreement

Let S swap the two coordinates. For a fixed step s<=1, the real deterministic map
$T_s(g)=(1-s)g+s(a\mathbf1+\gamma Sg_+)$ is increasing and contracts both the infinity
and Euclidean norms with factor 1-as. Its fixed point is the all-ones vector. Adding bounded
independent reward samples preserves this contraction. A common infinite past therefore
constructs each unique invariant law on a compact box. At stationarity,

$$
\mathbb E\|g-\mathbf1\|_2^2
\le(1-as)^2\mathbb E\|g-\mathbf1\|_2^2+2s^2,
$$

so the stationary mass of
$K_4=\{\max_{b,i}|g_{b,i}-1|\le1\}$ tends to one. All unit balls below use this coordinatewise bound.

The real map dominates the frozen map under common past noise. Their difference obeys

$$
\delta^+=B_s\delta+s\gamma S(-g_R)_+,\qquad B_s=(1-s)I+s\gamma S\ge0.
$$

Each row sum of B_s^j is (1-as)^j. The stationary difference is a nonnegative sum of
past negative parts with row-wise total weight gamma/a. Each frozen coordinate has a
sub-Gaussian proxy of order s, as the exact linear filter below shows. Monotone coupling
therefore makes every real coordinate's negative probability O(exp(-kappa/s)). Jensen on
the normalized filter weights bounds each fixed moment of delta by the same exponential
order. Compact support transfers this to every fixed polynomial of the four coordinates.
The linear-filter Lindeberg CLT then transfers from the frozen pair to the real pair.

## 3. Frozen full-policy probability upper bound

The frozen drift matrix is A=I-gamma*S. Its orthonormal common and difference modes have
relaxation rates $\lambda_+=1-\gamma=1/8$ and $\lambda_-=1+\gamma=15/8$. At each time,
the innovation vector is jointly sub-Gaussian with identity covariance proxy:
$\log\mathbb E\exp(t_0Z_0+t_1Z_1)\le(t_0^2+t_1^2)/2$. An orthogonal change of
coordinates preserves this bound; independence between transformed modes is not required.

The exact per-state RR covariance proxy is half the sum of the scalar proxies at the two
relaxation rates:

$$
v_\alpha=\tfrac12\sum_{\lambda\in\{1/8,15/8\}}4\alpha^2
\left[\frac1{1-(1-\lambda\alpha)^2}
+\frac1{1-(1-2\lambda\alpha)^2}
-\frac2{1-(1-\lambda\alpha)(1-2\lambda\alpha)}\right].
$$

Its limit is $v_\alpha/\alpha=1/[3(1-\gamma^2)]+o(1)$. A union bound over the two
state errors gives p_F<=2*exp[-1/(2v_alpha)], hence

$$
\limsup\alpha\log p_F^\alpha\le-L,\qquad
L=\tfrac32(1-\gamma^2)=45/128=.3515625.
$$

The frozen plain learner at beta=2alpha/3 has the same leading covariance matrix as RR:
both equal $(\alpha/3)A^{-1}+o(\alpha)$. Monotone vector coupling bounds its real full-policy
error by its frozen error, giving the same L bound for p_P.
Their integrated local mean-response operators also both equal $(3/2)A^{-1}$:
integrate $2e^{-At}-e^{-2At}$ for RR, and $e^{-(2/3)At}$ for the plain reference.

## 4. Common mean path and two-stream entropy cost

Tilt each of the two independent binary reward laws to have mean

$$
u(t)=-6a\eta(e^{at}-e^{2at}),\quad \eta=24/25,\quad t\le0,
$$

with probabilities (1+/-u)/2. The two state innovations remain independent under the
control. Both learners still share each state's sample; there are two tilted streams, not
four separate learner controls. The entropy per unit time is consequently **2D(u)**.

On the symmetric mean path, each learner's coordinates coincide and solve
$\dot g_b=b[a+u-g_b+\gamma(g_b)_+]$. The explicit positive/negative solutions from
SEPARATION.md apply with kappa=1/a=8. Fraction arithmetic encloses both entry and return
zeros and certifies the RR endpoint below -.0013. Truncate at T=96, so a*T=12. Omitting
the infinite past adds at most 18*eta*10^(-5); starting anywhere in the four-coordinate unit
ball adds at most 3*10^(-5) to each state readout, by infinity-norm contraction. The resulting
certified upper bound for **each** terminal RR gap is -.001154083...<0.

Writing d=(3/2)*a*eta=.18, the binary entropy series gives

$$
U\le2\frac{3a}{2}\eta^2\left[1+\frac{d^2}{6(1-d^2)}\right]
=.3475287308805291\ldots<L.
$$

Under this finite common control, the four-dimensional recursion tracks the controlled ODE
uniformly over the initial unit ball. The two-stream log likelihood is the sum of bounded
independent per-round terms and concentrates after multiplication by alpha. The probability
lemma of SEPARATION.md, now for vector innovations, gives liminf alpha*log(p_R)>=-U.
Combining with Section 3 proves the theorem with L-U=.0040337691194708....

The mean witness is symmetric because both noise means are controlled equally. The actual
noise samples are independent, so the stationary stochastic process does not stay on that
symmetric subspace. The certificate does not depend on treating the two state values as
copies of one scalar random variable.

## 5. Numerical reproduction and boundaries

```bash
python switching_theory.py --output results/switching_theory.json
python paired_two_state.py --runs 256 --steps 600000 --threads 2 --output results/paired_two_state.json
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_separation test_switching_theory
```

The ODE cross-check integrates four coordinates, from both symmetric and asymmetric initial
points. The Monte Carlo simulation uses the original independent state innovations and real
max, and saves full-policy union counts as well as state-0 counts. Its reported moments are
state-0 gap moments, even in rows whose error count refers to the policy union. Whole-run
pairing and approximate confidence intervals are computed as in the one-state experiment.

The saved simulation uses 256 runs, 600000 rounds, burn 10000, thin 5, and seed 20261113.
At alpha=.05 the **full-policy** comparisons are:

| Comparison | Error ratio | Paired bootstrap 95% interval |
|---|---|---|
| Real RR / frozen RR | 8.304 | [7.388,9.363] |
| Real RR / matched real plain | 10.046 | [9.235,10.948] |

These finite-alpha ratios do not estimate the conservative liminf lower bound .00403377.
The latter is a guaranteed exponent gap, not an exact rate or finite-alpha ratio prediction.

At gamma=0, true and frozen maps coincide exactly: this supplies an implementation boundary
check. Their two-state difference mode is explicitly present in the frozen covariance check.
Reusing the gamma=.8,eta=.95 one-state mean path would give a two-stream entropy upper
bound above the two-state frozen lower bound; the proof needs both endpoint and cost checks.

The theorem in this file uses synchronous generative-model updates. The separate
[ASYNCHRONOUS.md](ASYNCHRONOUS.md) now proves the IID single-pair version using a covariance
identity preserved by each coordinate update and an explicit time change of the control.
It also strengthens the plain reference to an exact finite-alpha frozen-covariance match.
General sampled transition graphs and rate-optimal weights remain further work.
