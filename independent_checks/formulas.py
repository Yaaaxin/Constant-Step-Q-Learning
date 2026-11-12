# Second implementation of the checks for SEPARATION.md, GENERAL_C.md and TWO_STATE.md (constants, end points, costs).
# Nothing is imported from the other files of the repository: the point is to compute the same numbers
# with other code (scipy integrators, numpy simulation in the original Q units) and compare.
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

def Dbin(m):  # KL of a +-1 law with mean m against the fair one
    return 0.5 * ((1 + m) * np.log1p(m) + (1 - m) * np.log1p(-m))

print("== A. sign of J(c), closed forms, closed-form lower bound")
def P1(z, c): return 1 - (c + 1) / (c - 1) * z + 2 / (c - 1) * z ** c
def Pc(z, c): return 1 - 2 * c / (c - 1) * z + (c + 1) / (c - 1) * z ** c
worst = 1e9
for c in [1.001, 1.01, 1.05, 1.2, 2 ** 0.5, 1.5, 2, np.e, 3, np.pi, 5, 10, 50, 500]:
    zs = np.linspace(1e-9, 1 - 1e-9, 400001)
    ident = P1(zs, c) - zs ** (c - 1) * Pc(zs, c)
    rhs = (1 - zs ** (c - 1)) * (1 - (c + 1) / (c - 1) * (zs - zs ** c))
    D1 = quad(lambda z: max(-P1(z, c), 0), 0, 1, limit=400, points=[0.5, 0.9])[0]
    Dc = c * quad(lambda z: z ** (c - 1) * max(-Pc(z, c), 0), 0, 1, limit=400, points=[0.5, 0.9])[0]
    e1 = brentq(lambda z: P1(z, c), 1e-6, c ** (-1 / (c - 1)) * ((c + 1) / 2) ** (1 / (c - 1)) if False else 0.999999 * ((c + 1) / (2 * c)) ** (1 / (c - 1)))
    ec = brentq(lambda z: Pc(z, c), 1e-6, (2 / (c + 1)) ** (1 / (c - 1)))
    D1f = 0.5 * (1 - e1) * (e1 - (c - 1) / (c + 1)); Dcf = 0.5 * (1 - ec ** c) * (ec ** c + (c - 1) / (c + 1))
    J = (Dc - c * D1) / (c - 1)
    Qc = (c + 1) / c * c ** (-1 / (c - 1)); z0 = c / (c + 1)
    Jlow = c / (c - 1) * (1 - Qc) * ((1 - z0) - (1 - z0 ** c) / c)
    worst = min(worst, ident.min())
    print(f"c={c:8.4f}: identity err {np.abs(ident - rhs).max():.1e}, min(P1 - t Pc) {ident.min():+.2e}, D1 {D1:.6f} (closed {D1f:.6f}), "
          f"Dc {Dc:.6f} (closed {Dcf:.6f}), J {J:.6f}, closed lower bound {Jlow:.6f}  {'OK' if 0 < Jlow <= J + 1e-9 else 'PROBLEM'}")

print("\n== B. general-c theorem at the corner of its region (real ODE, own integrator)")
def run_c(c, j=None, corner=True):
    D1 = quad(lambda z: max(-P1(z, c), 0), 0, 1, limit=400)[0]
    Dc = c * quad(lambda z: z ** (c - 1) * max(-Pc(z, c), 0), 0, 1, limit=400)[0]
    J = (Dc - c * D1) / (c - 1)
    Qc = (c + 1) / c * c ** (-1 / (c - 1)); z0 = c / (c + 1)
    if j is None: j = c / (c - 1) * (1 - Qc) * ((1 - z0) - (1 - z0 ** c) / c)
    k = j / 2; W = (c + 1) / (c - 1); C = W * (2 * k + 1)
    eps = min(1 / (2 * k), k / (2 * C)); gam = eps / (1 + eps); a = 1 - gam
    H4 = (2 * (c + 1) / (c - 1)) ** 4 * sum((-1) ** i * [1, 4, 6, 4, 1][i] / (4 + i * (c - 1)) for i in range(5))
    H4q = (2 * (c + 1) / (c - 1)) ** 4 * quad(lambda z: (z - z ** c) ** 4 / z, 0, 1)[0]
    E = H4 / 9; rho = (c + 1) * k / (2 * c * E); B = (c + 1) * k / (2 * c)
    r2 = min(1 / 16, rho * gam); r = r2 ** 0.5; eta = 1 - k * eps
    u = lambda tau: -2 * a * (c + 1) / (c - 1) * eta * (np.exp(tau) - np.exp(c * tau))
    f = lambda tau, g: np.array([1, c]) * (1 + u(tau) / a - g + eps * np.maximum(-g, 0))
    T = 45.0
    s = solve_ivp(f, [-T, 0], [1 - (c + 1) / (c - 1) * eta * np.exp(-T), 1 - 2 * c / (c - 1) * eta * np.exp(-T)], rtol=1e-11, atol=1e-13, max_step=0.01)
    g1, gc = s.y[:, -1]; h = (c * g1 - gc) / (c - 1)
    U = quad(lambda tau: Dbin(r * u(tau)) / a, -T, 0, limit=400)[0]
    L = a * (c + 1) * r2 / c
    print(f"c={c:6.3f}: J {J:.5f}, j used {j:.5f}, gamma* {gam:.3e}, r^2 {r2:.3e} | end h = {h:+.4e} (theorem: <= {-k * eps / 2:+.4e}) "
          f"min g1 {s.y[0].min():+.3f} min gc {s.y[1].min():+.3f} | L-U = {L - U:.4e} (theorem: >= {B * gam * r2:.4e}) H4 {H4:.4f}/{H4q:.4f} "
          f"{'OK' if h <= -k * eps / 2 and L - U >= B * gam * r2 else 'PROBLEM'}")
for c in [1.2, 2 ** 0.5, 2.0, np.e, 5.0, 12.0]:
    run_c(c)
    run_c(c, j=0.999 * (lambda D1, Dc: (Dc - c * D1) / (c - 1))(quad(lambda z: max(-P1(z, c), 0), 0, 1, limit=400)[0], c * quad(lambda z: z ** (c - 1) * max(-Pc(z, c), 0), 0, 1, limit=400)[0]))

print("\n== C. Theorem 3 of SEPARATION.md at the corner gamma = 1/50, r^2 = gamma/16 and inside")
for gam, fr in [(1 / 50, 1.0), (1 / 50, 0.3), (1 / 200, 1.0), (1e-3, 1.0)]:
    a = 1 - gam; eps = gam / a; k = 37 / 648; eta = 1 - k * eps; r2 = fr * gam / 16; r = r2 ** 0.5
    u = lambda tau: -6 * a * eta * (np.exp(tau) - np.exp(2 * tau))
    f = lambda tau, g: np.array([1, 2]) * (1 + u(tau) / a - g + eps * np.maximum(-g, 0))
    T = 45.0
    s = solve_ivp(f, [-T, 0], [1 - 3 * eta * np.exp(-T), 1 - 4 * eta * np.exp(-T)], rtol=1e-11, atol=1e-13, max_step=0.01)
    h = 2 * s.y[0, -1] - s.y[1, -1]
    U = quad(lambda tau: Dbin(r * u(tau)) / a, -T, 0, limit=400)[0]; L = 1.5 * a * r2
    print(f"gamma={gam:.4f}, r^2={r2:.2e}: h = {h:+.4e} (<= {-k * eps / 2:+.4e}; first order {-k * eps:+.4e}), L-U = {L - U:.4e} (>= {gam * r2 / 20:.4e}) "
          f"{'OK' if h <= -k * eps / 2 and L - U >= gam * r2 / 20 else 'PROBLEM'}")

print("\n== D. Theorem 2 (gamma = 0.8) binary control, and the two-state path (4 coordinates, asymmetric start)")
a, eta = 0.2, 0.95
u = lambda t: -6 * a * eta * (np.exp(a * t) - np.exp(2 * a * t))
f = lambda t, g: np.array([1, 2]) * (a + u(t) - g + 0.8 * np.maximum(g, 0))
for g0 in ([1, 1], [0, 0], [2, 2], [0, 2], [2, 0]):
    s = solve_ivp(f, [-60, 0], g0, rtol=1e-11, atol=1e-13, max_step=0.02)
    print(f"  one state, start {g0}: 2 g1 - g2 = {2 * s.y[0, -1] - s.y[1, -1]:+.6f}")
U = quad(lambda t: Dbin(u(t)), -60, 0, limit=400)[0]
print(f"  binary cost {U:.6f} (certified upper bound 0.274739), frozen lower bound 0.3, so gap >= {0.3 - U:.5f}")
a, gam, eta = 1 / 8, 7 / 8, 24 / 25
u = lambda t: -6 * a * eta * (np.exp(a * t) - np.exp(2 * a * t))
def f4(t, g):  # g = (g10, g11, g20, g21)
    g = g.reshape(2, 2); out = np.empty((2, 2))
    for b in (0, 1):
        out[b] = (b + 1) * (a + u(t) - g[b] + gam * np.maximum(g[b][::-1], 0))
    return out.ravel()
rng = np.random.default_rng(0)
worst = -1
for g0 in [np.ones(4), np.zeros(4), 2 * np.ones(4), np.array([0, 2, 2, 0.]), np.array([2, 0, 0, 2.])] + [rng.uniform(0, 2, 4) for _ in range(6)]:
    s = solve_ivp(f4, [-96, 0], g0, rtol=1e-11, atol=1e-13, max_step=0.05)
    g = s.y[:, -1].reshape(2, 2); h = 2 * g[0] - g[1]; worst = max(worst, h.max())
print(f"  two states: largest terminal RR gap over 11 starts in the box = {worst:+.6f} (certified < -0.001154)")
U2 = 2 * quad(lambda t: Dbin(u(t)), -96, 0, limit=400)[0]
print(f"  two-stream cost {U2:.6f} (certified upper bound 0.347529), frozen lower bound {1.5 * (1 - gam ** 2):.7f}, gap >= {1.5 * (1 - gam ** 2) - U2:.5f}")
