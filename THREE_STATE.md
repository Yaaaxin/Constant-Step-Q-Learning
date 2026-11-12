# Certified decision-exponent separation in a four-state MDP

This example has **three active states on a directed cycle and one terminal state**.
All three active rewards have independent noise. Two learners share each round's three
samples, so the paired process has six random coordinates. The search optimizes three
different control channels; its resulting mean path is not constrained to a diagonal.

The new result is a full-policy real/frozen RR probability-ratio exponent **greater
than 0.0538**, with an integer endpoint enclosure and rational entropy/Chernoff bounds.
The certificate does not assert global optimality of a searched path or a computed rate.
The probability step uses the existing finite-control lemma in [SEPARATION.md](SEPARATION.md),
Section 4. The trajectory certificate here is numerical analysis with exact arithmetic,
not a Lean formalization of that probability lemma.

## 1. MDP, sampling, and theorem

The nonterminal states are 0, 1, 2. At state i:

- A leads deterministically to (i+1) mod 3, with reward 0.0255 + 0.01 Z_i.
- B terminates, with reward 0.5.

The Z_i are independent fair signs, fresh at every synchronous update round. Both
learners use all three old-state targets and the same three reward samples. Their
steps are alpha and 2 alpha, with 0 < alpha <= 1/2. Discount gamma=19/20. All rewards
are in [0,1]. The unique optimal policy is A at every active state, with Q_A*=0.51.
B's values are constant; the covariance of the three active reward noises is positive
definite. This is a member of manuscript Section 2.1, with d=3.

Normalize g_{b,i}=100(Q_{b,i,A}-0.5), where b=1,2. Put a=1/20 and let P be the cyclic
permutation with (Px)_i=x_{i+1 mod 3}. The synchronous updates are

$$
g_b^+=g_b+b\alpha[a\mathbf1+Z-g_b+\gamma P(g_b)_+],
\qquad
g_{b,F}^+=g_{b,F}+b\alpha[a\mathbf1+Z-g_{b,F}+\gamma P g_{b,F}].
$$

All six equilibrium gaps equal 1. Let h_i=2g_{1,i}-g_{2,i} and let
E={min_i h_i<0}, the full-policy error of the RR output. Denote its stationary
probabilities by p_R^alpha and p_F^alpha.

**Theorem.** Both stationary laws exist uniquely. Under common-past coupling, their
expectations of every fixed polynomial differ by o(alpha^m), for every m>0; their
centered joint Gaussian limits also agree. Nevertheless,

$$
\liminf_{\alpha\downarrow0}\alpha\log\frac{p_R^\alpha}{p_F^\alpha}
\ \ge\ \delta
=\frac{93227495922992865493171}{1730510000000000000000000}
>0.0538.
$$

The numerator and denominator of delta use the saved fixed rational control. With
the manuscript's Theorem 2, the ratio limit exists and equals V_F-V_R, so the same
bound holds for that difference. The separation bound itself does not require an
exact-rate theorem. No covariance-matched plain-reference claim is made here.

## 2. Numerical path, then a fixed rational control

[three_state_separation.py](three_state_separation.py) extends the forward/adjoint
method of [phase_direct.py](phase_direct.py) to the six coordinates. It minimizes the
sum of the three Bernoulli entropy costs, with a terminal penalty on h_0+0.025. It uses
both the existing scalar frozen-shape initializer and a matrix frozen-control initializer.
The three channels are free to differ during optimization. This is a local search of
a discretized nonconvex problem, not a globally certified rate calculation.

The chosen horizon is T=240 in physical alpha-scaled time; aT=12. The numerical grid
has 2400 cells of length 1/10. Each selected control mean is rounded to an integer over
10^9 and saved in [controls/three_state_control.json](controls/three_state_control.json).
Those means and cell boundaries are fixed before alpha tends to zero.

| Quantity | Result |
|---|---:|
| Euler search h_0 at its endpoint | about -0.0249982 |
| Independent continuous ODE replay h_0 | about -0.014046 |
| Certified h_0 upper, uniformly over [0,2]^6 | -0.013852331703960 |
| Certified h_1 lower, uniformly over [0,2]^6 | +0.049045039896620 |
| Certified h_2 lower, uniformly over [0,2]^6 | +0.050408374439913 |
| Entropy cost upper U | 0.1533248892390145879 |
| Frozen full-policy exponent lower L | 0.2071977336161016... |
| Guaranteed difference L-U | 0.0538728443770870... |

The difference between the Euler endpoint and continuous replay is material. The
certificate validates the actual piecewise-constant control in the continuous ODE;
no heuristic rescaling of its cost is used. It starts at the equilibrium reference
point and explicitly covers every initial point in the stationary unit box.

![Three distinct controls, constituent gaps, and RR readouts. The final 12 physical time units of numerical continuous-time replays are shown; the certificate and cost use all 240 units. The state-0 endpoint bound and entropy cost are certified separately.](figures/three_state_path.svg)

## 3. Integer endpoint enclosure, including every max switch

The controlled drift of learner b is

$$
F_b(x)=b[a\mathbf1+m-x+\gamma P x_+].
$$

For fixed m it is L_b=b(1+gamma)-Lipschitz in the sup norm. For 0<=s b<=1,

$$
\|x+sF_b(x)-y-sF_b(y)\|_\infty
\le(1-ab s)\|x-y\|_\infty.
$$

Consequently an absolutely continuous reference y with residual
r=dot y-F_b(y) obeys the tracking inequality

$$
\|x(t)-y(t)\|_\infty
\le e^{-ab(t-s)}\|x(s)-y(s)\|_\infty+
\int_s^t e^{-ab(t-u)}\|r(u)\|_\infty du.
$$

This follows by the upper-right derivative of the distance, using the preceding
one-step contraction. It uses Lipschitz continuity, not differentiability of max.

The reference nodes have grid denominator G=10^15. A certification step has length
h=1/K, K=10000, dividing every control cell. Take one rounded Euler **increment**;
rounding ties are away from zero. The increment-rounding error in each coordinate is
at most 1/G. Interpolate the rounded nodes linearly on the step. If d_b is the largest
absolute coordinate increment measured in grid units, the residual integral is at most

$$
\frac1G+\frac{L_b h d_b}{2G}.
$$

Indeed, the initial Euler defect has norm at most 1/(Gh), and the drift along the
linear interpolant changes by at most L_b u d_b/(Gh) at time u in the step. Integrate
and bound the exponential factor by one.

If R_b is a radius in grid units at the start, a valid integer radius at the next
node is therefore

$$
R_b^+=
\left\lceil\frac{20K}{20K+b}R_b\right\rceil+1+
\left\lceil\frac{39b\,d_b}{40K}\right\rceil.
$$

Here e^{-b/(20K)}<=20K/(20K+b), a=1/20 and 1+gamma=39/20. The reference starts at
(1,1,1) for each learner, and R_1=R_2=G, so it covers every initial point in [0,2]^6.
The recursion is applied for exactly 2,400,000 certification steps. Endpoint bounds are

$$
h_i(T)\in\frac1G\left[
2Y_{1,i}-Y_{2,i}-(2R_1+R_2),\quad
2Y_{1,i}-Y_{2,i}+(2R_1+R_2)\right].
$$

[certify_cycle.cpp](certify_cycle.cpp) uses signed 128-bit integer arithmetic, exact
integer divisions and outward ceilings; it uses no floating-point operations or
numerical exponentials. State/radius range guards and K<=10^6 keep all intermediates
strictly within signed 128-bit range. The saved endpoint radii are about 6.06e-5 and
8.18e-5. The enclosure remains valid through all policy switches.

The certificate also records nodes at which upper bounds for constituent gaps are
negative. In particular the slow state-0 gap and all three fast gaps have certified
negative witnesses. The actual stochastic process is not constrained to the mean path.

## 4. Exact entropy bound: three streams, paid once each

On each control cell, define the controlled innovation law on {-1,1}^3 by

$$
q(z)=\prod_{i=0}^2\frac{1+z_i m_i}{2},\qquad p(z)=1/8.
$$

The same vector z drives both learners. Thus the relative entropy per round is
sum_i D(m_i), where

$$
D(m)=\frac{1+m}{2}\log(1+m)+\frac{1-m}{2}\log(1-m)
=\sum_{k\ge1}\frac{m^{2k}}{(2k)(2k-1)}.
$$

All saved means have magnitude less than 1/2 (in fact the largest is 0.098217698),
so all controlled atom probabilities have one uniform positive lower bound. With N=10,

$$
D(m)\le\sum_{k=1}^{10}\frac{m^{2k}}{(2k)(2k-1)}
+\frac{m^{22}}{22\cdot21\cdot(3/4)}.
$$

Each cell/state bound is rounded upward to a multiple of 10^-18, summed, and
multiplied by the exact cell length 1/10. Fraction arithmetic gives

$$
\int_{-240}^0\sum_{i=0}^2D(m_i(t))dt
\le U=\frac{1533248892390145879}{10000000000000000000}.
$$

There are three controlled reward streams, not six learner controls and not one
shared scalar reward. No uncharged initial displacement or infinite-past segment
is used in the endpoint certificate.

## 5. Frozen full-policy Chernoff bound

Let M=I-(19/20)P, D=diag(M,2M), B=(I,2I)^T and H=(2I,-I). The frozen stationary
pair is a linear filter of independent sign vectors. Because
log E exp(<theta,Z>)<=||theta||_2^2/2, its exact covariance is also a joint sub-Gaussian
proxy. If C_alpha is that pair proxy, then C_alpha/alpha tends to C solving

$$
DC+CD^T=BB^T.
$$

This follows either from the discrete Lyapunov equation or the convergent filter
sum; the latter has an exponential bound uniform for small alpha. Exact rational
solution of this equation gives

$$
S=HCH^T=\frac1{1434231}
\begin{pmatrix}
3461020&3050260&3050260\\
3050260&3461020&3050260\\
3050260&3050260&3461020
\end{pmatrix}.
$$

The code checks the full rational Lyapunov residual and checks S_00 independently
from the common Fourier mode and the two complex modes of the directed cycle.
For each frozen readout, the mean is one and the variance proxy is
v_alpha=alpha S_00+o(alpha). Chernoff and a union bound give

$$
p_F^\alpha\le3\exp[-1/(2v_\alpha)],\qquad
\limsup_{\alpha\downarrow0}\alpha\log p_F^\alpha
\le-L,\quad L=\frac1{2S_{00}}=\frac{1434231}{6922040}.
$$

This is valid for the binary rewards. The sub-Gaussian bound is an inequality used
for a rigorous lower bound on the exponent, not a Gaussian approximation asserted
to give the exact exponent.

## 6. Probability lower bound and stationary local agreement

The baseline real maps are monotone and contract the sup norm with factor 1-ab alpha.
They also contract the Euclidean norm with this factor because P is a permutation
and positive clipping is 1-Lipschitz. Their bounded reward inputs give compact invariant
sets ([-19,21] for the frozen gaps and [-0.95,21] for the real gaps suffice). At stationarity,

$$
\mathbb E\|g_b-\mathbf1\|_2^2
\le\frac{3b\alpha}{2a-a^2b\alpha}.
$$

A union/Markov bound over the two learners therefore gives
pi_R^alpha([0,2]^6)>=1-180 alpha for all sufficiently small alpha.

Use the fixed finite control above on the alphabet {-1,1}^3. Its cell probabilities
are uniformly positive, its entropy cost is at most U, and the integer certificate
proves h_0(T)<-0.013 uniformly over the initial box. The finite-control lemma in
SEPARATION.md, Section 4, applies to this six-dimensional recursion with a fixed
finite number of jumps. It gives

$$
\liminf_{\alpha\downarrow0}\alpha\log p_R^\alpha\ge-U.
$$

Subtract the frozen upper bound to obtain the stated delta=L-U. In the frozen model
constant negative noise means can also force an error at finite cost, so both error
values are finite. If the general stationary theorem from the manuscript is used,
the actual probability-ratio limit exists with the same strict lower bound.

For local agreement, the real map dominates the frozen map, and their coupled
difference obeys delta^+=B_s delta+s gamma P(-g_R)_+, with
B_s=(1-s)I+s gamma P>=0. The row sums of B_s^j are (1-as)^j. Frozen sub-Gaussian tails
make each real negative part exponentially rare under monotone coupling. Jensen's
inequality on the normalized nonnegative filter weights bounds each fixed moment
of the difference exponentially. Compact support then transfers this to every
fixed polynomial of the six coordinates. The frozen triangular-array CLT and the
coupling give the common Gaussian limit C. This is the existing argument of
TWO_STATE.md with a three-cycle permutation; independence of the three state rewards
is retained throughout.

## 7. Reproduction, checks, and scope

```bash
OPENBLAS_NUM_THREADS=1 python three_state_separation.py search
python certify_three_state.py
OPENBLAS_NUM_THREADS=1 python validate_three_state.py
```

Requirements: Python, numpy, scipy, sympy, mpmath and a C++17 compiler. Builds go to tmp/.
The saved control can be certified without running the optimizer.

- [Search and continuous replay](results/three_state_search.json).
- [Rational/integer certificate and source hashes](results/three_state_certificate.json).
- [Independent checks](results/three_state_validation.json).

The focused checks compare adjoint gradients to finite differences through max switches;
compare C++ points/radii with arbitrary-precision Fraction arithmetic; compare the entropy
bound to 70-digit direct logarithms; verify the frozen covariance limit with the discrete
chain; and integrate the controlled ODE independently in the original Q units, including
extreme/asymmetric starting points. They do not substitute for the written probability
argument. No Monte Carlo rate estimate or global optimizer certificate is claimed.

This establishes separation in one new, genuinely coupled multi-state member. It does
not establish separation for every deterministic MDP, for asynchronous sampling, or for
sampled transitions. It does not extend the one-state RR-versus-slow lower bound or the
high-discount limit to this class.
