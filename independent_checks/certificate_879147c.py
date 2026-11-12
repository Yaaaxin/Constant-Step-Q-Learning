# Second check of the certificate of commit 879147c (PHASE.md section 3.1), with other code.
# The user's tests already replay each step of the flow with logarithmic crossing times, so here I
# check other things:
#   1. the model: the deterministic discrete recursion of the algorithm (noise replaced by the tilted
#      mean of each cell) at small alpha converges to the end point of the certificate (units, lambda);
#   2. uniformity over K = [0, 2]^2: 2000 random starting points, mpmath, 30 digits;
#   3. the cost with D(m) computed by logarithms in mpmath, not by the series;
#   4. log cosh x <= x^2/2 - x^4/12 + x^6/45 on a dense grid and for large x;
#   5. the moments M_2, M_4, M_6 by numerical integration of the kernels and the two Chernoff bounds;
#   6. the stationary frozen exponents by direct optimisation over theta (how far the bounds are from them).
import json
import os
from fractions import Fraction as F

import mpmath as mp
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ctl = json.load(open(os.path.join(ROOT, "controls", "one_state_binary_rr.json")))
cert = json.load(open(os.path.join(ROOT, "results", "one_state_rr_improved_certificate.json")))
dt = float(F(ctl["dt"]))
m = np.array(ctl["mean_numerators"], dtype=float) / ctl["mean_denominator"]
a, gam = 0.2, 0.8
print(f"control: {len(m)} cells of length {dt}, means in [{m.min():.6f}, {m.max():.3e}]")

print("\n1. discrete recursion of the algorithm with the tilted mean, real max, steps alpha and 2 alpha")
def discrete(alpha, g0=(1.0, 1.0)):
    g = np.array(g0, dtype=float)
    s = np.array([alpha, 2 * alpha])
    n_per = dt / alpha
    assert abs(n_per - round(n_per)) < 1e-9
    for mj in m:
        for _ in range(int(round(n_per))):
            g = g + s * (a + mj - g + gam * np.maximum(g, 0))
    return g
for alpha in (0.02, 0.005, 0.001, 0.0002):
    g = discrete(alpha)
    print(f"   alpha = {alpha}: end g = {g}, 2 g1 - g2 = {2 * g[0] - g[1]:+.4e}")
lo = np.array(cert["terminal_boxes"])
print(f"   certificate boxes: g1 in {lo[0]}, g2 in {lo[1]}; read-out <= {cert['certified_terminal_upper']:+.4e}")

print("\n2. exact cell-by-cell flow in mpmath (30 digits) from 300 random points of K, the 4 corners and (1, 1)")
mp.mp.dps = 30
A = mp.mpf(1) / 5
def flow(x, v, b, h):
    lam = A if (x > 0 or (x == 0 and v >= 0)) else mp.mpf(1)
    y = v / lam + (x - v / lam) * mp.e ** (-b * lam * h)
    if (x > 0 and y >= 0) or (x < 0 and y <= 0) or x == 0:
        return y
    tc = mp.log(1 - lam * x / v) / (b * lam)        # crossing time inside the cell
    other = mp.mpf(1) if lam == A else A
    return v / other * (1 - mp.e ** (-b * other * (h - tc)))
ms = [mp.mpf(n) / ctl["mean_denominator"] for n in ctl["mean_numerators"]]
H = mp.mpf(1) / 50
def run(x1, x2):
    g = [mp.mpf(x1), mp.mpf(x2)]
    for mj in ms:
        g = [flow(g[0], A + mj, 1, H), flow(g[1], A + mj, 2, H)]
    return g
rng = np.random.default_rng(1)
starts = [(0, 0), (2, 2), (0, 2), (2, 0), (1, 1)] + [tuple(rng.uniform(0, 2, 2)) for _ in range(300)]
worst = -mp.inf
for x in starts:
    g = run(*x)
    worst = max(worst, 2 * g[0] - g[1])
print(f"   largest 2 g1 - g2 at the end over {len(starts)} starts: {mp.nstr(worst, 12)} (certified < -3.27418e-5)")

print("\n3. cost with logarithms")
D = lambda mm: ((1 + mm) * mp.log(1 + mm) + (1 - mm) * mp.log(1 - mm)) / 2
U = H * mp.fsum(D(mm) for mm in ms)
print(f"   int D = {mp.nstr(U, 16)}; certified enclosure [{float(F(cert['cost_enclosure_exact'][0])):.16f}, {cert['real_exponent_upper']:.16f}]")

print("\n4. log cosh x <= x^2/2 - x^4/12 + x^6/45")
xs = np.linspace(0.2, 50, 400001)
gap = xs ** 2 / 2 - xs ** 4 / 12 + xs ** 6 / 45 - (xs + np.log1p(np.exp(-2 * xs)) - np.log(2))
mp.mp.dps = 60
small = [mp.mpf(k) / 10000 for k in range(1, 2001)]
gs = [x ** 2 / 2 - x ** 4 / 12 + x ** 6 / 45 - mp.log(mp.cosh(x)) for x in small]
ratio = [g / x ** 8 for g, x in zip(gs, small)]
mp.mp.dps = 30
print(f"   smallest difference on [0.2, 50] (floating point, 400001 points): {gap.min():.3e}")
print(f"   on (0, 0.2] (60 digits, 2000 points): smallest difference / x^8 = {mp.nstr(min(ratio), 8)} (Taylor: 17/2520 = {17 / 2520:.8f})")

print("\n5. moments and Chernoff bounds, numerical integration")
kR = lambda t: 2 * (mp.e ** (-t / 5) - mp.e ** (-2 * t / 5))
kP = lambda t: mp.mpf(2) / 3 * mp.e ** (-2 * t / 15)
for name, k, th, ref in (("RR", kR, mp.mpf(6127) / 10000, (F(5, 3), F(2, 7), F(40, 693))), ("plain 2a/3", kP, mp.mpf(3083) / 5000, (F(5, 3), F(10, 27), F(80, 729)))):
    M = [mp.quad(lambda t: k(t) ** n, [0, 20, 100, mp.inf]) for n in (2, 4, 6)]
    L = th - th ** 2 * M[0] / 2 + th ** 4 * M[1] / 12 - th ** 6 * M[2] / 45
    exact = mp.findroot(lambda T: 1 - mp.quad(lambda t: k(t) * mp.tanh(T * k(t)), [0, 20, 100, mp.inf]), 0.6)
    Lex = exact - mp.quad(lambda t: mp.log(mp.cosh(exact * k(t))), [0, 20, 100, mp.inf])
    print(f"   {name}: M = {[mp.nstr(x, 12) for x in M]} vs {[float(x) for x in ref]}; bound L = {mp.nstr(L, 15)}; "
          f"exact Chernoff exponent of the limit filter {mp.nstr(Lex, 12)} at theta {mp.nstr(exact, 8)}")
print(f"\n   certified ratio bound {cert['ratio_liminf_lower']:.12f} = {cert['frozen_chernoff_bounds']['RR']['lower']:.12f} - {cert['real_exponent_upper']:.12f}")
