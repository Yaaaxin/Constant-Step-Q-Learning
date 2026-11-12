# Signed memory gives separation for every fixed step ratio c>1

Proof draft, 12 November 2026. This extends the one-state model of [SEPARATION.md](SEPARATION.md)
from c=2 to every fixed real c>1. The coefficient driving the result has a strict analytic
sign for the whole interval, rather than a sign inferred from a parameter scan.

## 1. Model and an explicit theorem

Use the same normalized real and frozen maps

$$
G_s(g,Z)=g+s[a+Z/r-g+\gamma g_+],\qquad
F_s(g,Z)=g+s[a+Z/r-ag],\quad a=1-\gamma,
$$

with fair binary Z, steps alpha and c alpha, and alpha<=1/c. The readout is the RR gap
$h_c=(cg_1-g_c)/(c-1)$. The reference algorithms are frozen RR and a real single learner
at step $\beta=c\alpha/(c+1)$. Parameters c,gamma,r are fixed before alpha tends to zero.
For an actual bounded MDP take B terminal reward b=.5, noise scale sigma=.01,
$\Delta=r\sigma$, and A self-loop reward $a(b+\Delta)+\sigma Z$.

Here are computable constants, involving only c and one-dimensional explicit functions.
Put

$$
P_1(z)=1-\frac{c+1}{c-1}z+\frac2{c-1}z^c,\quad
P_c(z)=1-\frac{2c}{c-1}z+\frac{c+1}{c-1}z^c,
$$

$$
D_b=b\int_0^1z^{b-1}(-P_b(z))_+dz,\qquad
J(c)=\frac{D_c-cD_1}{c-1}.
$$

Section 2 proves $J(c)>0$ for every c>1. Choose any certified $0<j\le J(c)$ and define

$$
k=j/2,\quad W=\frac{c+1}{c-1},\quad C=W(2k+1),\quad
\epsilon_* =\min\{1/(2k),k/(2C)\},\quad \gamma_* =\epsilon_* /(1+\epsilon_*).
$$

Also define

$$
H_4(c)=\left[\frac{2(c+1)}{c-1}\right]^4
\int_0^1\frac{(z-z^c)^4}{z}dz
=\left[\frac{2(c+1)}{c-1}\right]^4
\sum_{i=0}^4\frac{(-1)^i\binom4i}{4+i(c-1)},\qquad E=H_4(c)/9,
$$

$$
\rho_* =\frac{(c+1)k}{2cE},\qquad B=\frac{(c+1)k}{2c}>0.
$$

**Theorem.** If $0<\gamma\le\gamma_*$ and
$0<r^2\le\min\{1/16,\rho_*\gamma\}$, both references satisfy

$$
\liminf_{\alpha\downarrow0}\alpha\log
\frac{p_{RR,\,real}^{\alpha}}{p_{reference}^{\alpha}}
\ge B\gamma r^2>0.
$$

The real and frozen pairs have the same all-orders local moment agreement as in Theorem 1
of SEPARATION.md. Real RR and the real plain reference have the same leading variance and
local integrated response lag. The rewards above lie in [0,1], and A is uniquely optimal.
The constants deteriorate in the limit c->1; this is a theorem for fixed c>1.

## 2. The sign of the memory correction

Let $v=z-z^c>0$ and $t=z^{c-1}$. The two reference trajectories obey $P_c=P_1-v$ and
the following identity:

$$
P_1(z)-tP_c(z)
=(1-t)\left[1-\frac{c+1}{c-1}(z-z^c)\right].
$$

The largest value of the subtracted term is

$$
Q_c=\frac{c+1}{c}c^{-1/(c-1)}<1.
$$

Indeed, $\log(1+1/c)<1/c$ and $\log c>1-1/c$ imply
$\log Q_c=\log(1+1/c)-\log c/(c-1)<0$. Thus the displayed identity is strictly
positive for 0<z<1. Wherever P_1<0 it implies
$t(-P_c)>-P_1$; elsewhere $t(-P_c)_+\ge0=(-P_1)_+$. The region P_1<0 has positive
length, since P_1(1)=0 and P_1'(1)=1. Integration yields

$$
D_c/c>D_1,\qquad J(c)>0.
$$

This is the sign needed for separation. Both scalar clipping corrections are nonnegative;
the fast learner's weighted memory is large enough that their signed RR combination is negative.

An entirely closed-form positive lower bound is available if root isolation is inconvenient.
Let $z_0=c/(c+1)$. Then P_1(z_0)<0: this is equivalent to $(1+1/c)^c>2$, whose left
side is strictly increasing for c>1 and equals 2 at c=1. Hence

$$
J(c)\ge\underline J(c):=
\frac{c}{c-1}(1-Q_c)
\left[(1-z_0)-\frac{1-z_0^c}{c}\right]>0.
$$

This gives one explicit choice of j for every real c>1. Tighter values can be certified from
the first interior roots e_1,e_c of the P functions. Direct integration and the root equations give

$$
D_1=\tfrac12(1-e_1)\left[e_1-\frac{c-1}{c+1}\right],\quad
D_c=\tfrac12(1-e_c^c)\left[e_c^c+\frac{c-1}{c+1}\right].
$$

For rational c=p/q, the substitution y=z^(1/q) turns both root equations into rational
polynomials. They have one interior minimum and a simple first root. `switching_theory.py`
isolates those roots with fraction arithmetic and bounds J without numerical integration.
The implementation limits polynomial sizes; the analytic theorem has no rational-c restriction.

## 3. Endpoint and entropy bounds

Choose $\epsilon=\gamma/a$, $\eta=1-k\epsilon\in[1/2,1)$, and the common mean input

$$
u(t)=-\frac{2a(c+1)}{c-1}\eta(e^{at}-e^{cat}),\qquad t\le0.
$$

The controlled binary noise has mean r*u(t), so the normalized ODE receives u(t). Write
$\tau=at,z=e^\tau$. Its scalar equations are

$$
\frac{dg_b}{d\tau}=b[1-\frac{2(c+1)}{c-1}\eta(z-z^c)-g_b+\epsilon(-g_b)_+].
$$

The eta=1,epsilon=0 paths are P_1,P_c. The actual frozen paths are
$F_b=1-\eta+\eta P_b\ge P_b$. Monotone comparison gives g_b>=F_b. Moreover,
$-1\le P_b\le1$: P_c is below P_1, and at its minimum P_c equals 1-2*z_min>=-1.
Both are at most 1 directly from their coefficients and z^c<=z. Consequently

$$
0\le\delta_b(z):=g_b-F_b
=\epsilon b z^{-b}\int_0^z y^{b-1}(-g_b(y))_+dy\le\epsilon,
$$

$$
\sup|g_b-P_b|\le(2k+1)\epsilon,\qquad
|\delta_b(1)-\epsilon D_b|\le(2k+1)\epsilon^2.
$$

At the endpoint, both frozen gaps equal 1-eta. Applying the RR weights and J>=2k gives

$$
h_c(0)\le k\epsilon-J(c)\epsilon+C\epsilon^2
\le-k\epsilon+C\epsilon^2\le-k\epsilon/2<0.
$$

The common mean input satisfies $|u|\le2a\eta Q_c<2$, so r^2<=1/16 makes
the controlled binary probabilities $(1\pm ru)/2$ admissible, with |ru|<=1/2. The entropy
bound from SEPARATION.md gives

$$
U_\infty\le r^2\frac{a(c+1)}c\eta^2+Er^4,
$$

because $\int u^2/2=a(c+1)\eta^2/c$ and
$\int u^4=a^3\eta^4 H_4(c)\le H_4(c)$. With $L=a(c+1)r^2/c$,

$$
L-U_\infty\ge\frac{c+1}{c}k\gamma r^2-Er^4
\ge B\gamma r^2.
$$

Truncate the infinite path after fixing c,gamma,r. Its initial defect tends to zero, while
the difference from every initial point in the unit ball contracts by e^(-aT); the readout
has fixed coefficient norm W. Choose T so their endpoint sum is smaller than k*epsilon/4.
The finite control has cost <=U_infinity and a strict negative endpoint. The shared-control
probability lemma in SEPARATION.md gives the real stationary lower bound.

For completeness, the rewards specified above are valid throughout the region. Since
$D_c\le1$ and D_1>=0, k<=1/[2(c-1)], and the gamma condition implies gamma<1/9.
Also r<=1/4. Thus the A rewards lie strictly inside [0,1].

## 4. Frozen bound and the variance criterion

The frozen RR kernel is

$$
\frac{c\alpha}{(c-1)r}
\left[(1-a\alpha)^j-(1-ac\alpha)^j\right].
$$

Its variance divided by alpha tends to $c/[2a(c+1)r^2]$. Chernoff therefore gives the
frozen exponent lower bound $L=a(c+1)r^2/c$. The real plain reference is bounded by its
frozen counterpart by monotone coupling; its step beta=c*alpha/(c+1) has exactly the same
leading variance and exponent lower bound. The two response lags both equal (c+1)/(ca).

For a general weight w, the leading variance of (1+w)g_1-wg_c has its unique minimum at
w=1/(c-1): the coefficient of w^2 is (c-1)^2/[2a(c+1)r^2], and its linear coefficient is
-(c-1)/[a(c+1)r^2]. Thus this theorem applies to the leading-variance-optimal extrapolation
weight itself, compared with a variance-matched single learner. It does not locate the real
rate-optimal extrapolation weight.

## 5. Reproduction and evidence status

```bash
python switching_theory.py --output results/switching_theory.json
```

The saved checks use c=6/5,3/2,2,3,5. For each c, fractions bound J and the constants;
an independent ODE integration at a point inside its certified region checks the endpoint.
The universal reference bound M=1 makes these general conditions conservative; the sharper
c=2 bound M=1/3 in SEPARATION.md retains its larger explicit region gamma<=1/50.

The sign identity and the sufficient-region proof are mathematical arguments. Numerical
agreement is a cross-check and does not establish optimality or a phase boundary. The
all-real-c proof and the probability lemma still need independent review before submission.
