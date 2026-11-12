# Second implementation of the checks for ASYNCHRONOUS.md (covariance identity, matched step, simulation, slopes).
# Nothing is imported from the other files of the repository: the point is to compute the same numbers
# with other code (scipy integrators, numpy simulation in the original Q units) and compare.
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import json, numpy as np
from fractions import Fraction as F
print("== covariance identity, per coordinate, random symmetric A with unit diagonal (dimension 2..5)")
rng = np.random.default_rng(1); worst = 0
for _ in range(200):
    n = rng.integers(2, 6); M = rng.uniform(-1, 1, (n, n)); A = np.eye(n) + 0.9 * (M + M.T) / (2 * n); np.fill_diagonal(A, 1)
    s, t = rng.uniform(0.01, 1, 2); st = [s, t]
    K = np.array([[x * y / (x + y - x * y) for y in st] for x in st]); Sig = np.kron(K, np.linalg.inv(A))
    for i in range(n):
        E = np.zeros((n, n)); E[i, i] = 1
        B = np.block([[np.eye(n) - s * E @ A, np.zeros((n, n))], [np.zeros((n, n)), np.eye(n) - t * E @ A]])
        v = np.concatenate([s * np.eye(n)[i], t * np.eye(n)[i]])
        worst = max(worst, np.abs(B @ Sig @ B.T + np.outer(v, v) - Sig).max())
print(f"   largest residual of B_i Sigma B_i^T + v_i v_i^T - Sigma: {worst:.1e}")
print("== k_alpha, beta(alpha), w_var: exact fractions")
ok = True
for al in [F(1, 2), F(1, 3), F(1, 10), F(1, 20), F(7, 1000)]:
    K = lambda x, y: x * y / (x + y - x * y)
    k = 4 * K(al, al) - 4 * K(al, 2 * al) + K(2 * al, 2 * al)
    ok &= k == al * (2 - 3 * al + 2 * al ** 2) / ((2 - al) * (1 - al) * (3 - 2 * al))
    be = 2 * k / (1 + k); ok &= be == 2 * al * (2 - 3 * al + 2 * al ** 2) / (6 - 11 * al + 6 * al ** 2); ok &= F(2, 3) * al <= be <= al
    for c in [F(2), F(3, 2), F(5)]:
        if c * al > 1: continue
        K11, K1c, Kcc = K(al, al), K(al, c * al), K(c * al, c * al)
        w = (K1c - K11) / (K11 - 2 * K1c + Kcc)                      # minimiser of (1+w)^2 K11 - 2 w (1+w) K1c + w^2 Kcc
        kmin = (1 + w) ** 2 * K11 - 2 * w * (1 + w) * K1c + w * w * Kcc
        ok &= w == (2 - c * al) / (2 * (c - 1)); ok &= kmin == c * al / (2 * (1 + c - c * al))
        ok &= 2 * kmin / (1 + kmin) == 2 * c * al / (2 * (c + 1) - c * al)
print("   all formulas equal:", ok)
print("== own simulation, original Q units, one uniformly chosen (state, action) pair per step, B updates included")
def sim(al, runs=4000, T=320000, burn=20000, seed=9):
    rng = np.random.default_rng(seed); gam, b = 7 / 8, 0.5
    k = al * (2 - 3 * al + 2 * al ** 2) / ((2 - al) * (1 - al) * (3 - 2 * al)); be = 2 * k / (1 + k)
    steps = np.array([al, 2 * al])[:, None]
    QR = np.full((2, 2, runs), 0.51); QF = QR.copy(); QP = np.full((2, runs), 0.51); idx = np.arange(runs)
    cnt = np.zeros(3); n = 0; m1 = 0.0; m2 = 0.0
    for t in range(T):
        pair = rng.integers(0, 4, runs); st = pair % 2; isA = pair < 2          # B updates leave Q_B = 0.5 (reward 0.5, terminal)
        rew = 0.06375 + 0.01 * rng.choice([-1.0, 1.0], size=runs)
        for Q, real, s in ((QR, True, steps), (QF, False, steps)):
            cur = Q[:, st, idx]; oth = Q[:, 1 - st, idx]
            tgt = rew + gam * (np.maximum(oth, b) if real else oth)
            Q[:, st, idx] = np.where(isA, cur + s * (tgt - cur), cur)
        cur = QP[st, idx]; oth = QP[1 - st, idx]
        QP[st, idx] = np.where(isA, cur + be * (rew + gam * np.maximum(oth, b) - cur), cur)
        if t >= burn and t % 4 == 0:
            hF = 2 * QF[0] - QF[1]
            cnt += [np.sum((2 * QR[0] - QR[1] < b).any(0)), np.sum((hF < b).any(0)), np.sum((QP < b).any(0))]; n += runs
            x = 100 * (hF[0] - 0.51); m1 += x.sum(); m2 += (x * x).sum()
    return cnt / n, m2 / n - (m1 / n) ** 2, k / (1 - gam ** 2), be
d = json.load(open(R + "paired_asynchronous.json")); print("   saved schemes:", d["schemes"])
rows = {r["alpha"]: r["probabilities"] for r in d["rows"]}
for al in (0.15, 0.1):
    p, var, vth, be = sim(al)
    names = [k for k in rows[al] if "policy" in k]
    print(f"   alpha={al} (beta={be:.6f}): mine RR real {p[0]:.4e}, RR frozen {p[1]:.4e}, plain real {p[2]:.4e}; frozen RR gap variance {var:.5f} (formula {vth:.5f})")
    print("      saved:", {k: f'{rows[al][k]["mean"]:.4e}' for k in names}, flush=True)
print("== slopes of log(ratio) in 1/alpha from the saved files (last two alphas), against the proved lower bounds")
for f, ks, bound in [("separation_paired_binary.json", ["RR_real/RR_frozen", "RR_real/plain_2a/3_real"], 0.02526), ("separation_paired_binomial64.json", ["RR_real/RR_frozen", "RR_real/plain_2a/3_real"], 0.02925),
                     ("paired_two_state.json", ["RR_real/RR_frozen_policy", "RR_real/plain_matched_real_policy"], 0.00403), ("paired_asynchronous.json", None, 0.00403)]:
    d = json.load(open(R + f)); rr = sorted(d["rows"], key=lambda r: -r["alpha"])
    ks = ks or [k for k in rr[0]["ratios"] if k.startswith("RR_real") and "policy" in k]
    for k in ks:
        a1, a2 = rr[-2]["alpha"], rr[-1]["alpha"]; x1, x2 = rr[-2]["ratios"][k]["point"], rr[-1]["ratios"][k]["point"]
        print(f"   {f[:-5]:32s} {k:40s} alpha*log(ratio) at {a2}: {a2 * np.log(x2):.4f}; slope between {a1} and {a2}: {np.log(x2 / x1) / (1 / a2 - 1 / a1):.4f}; proved >= {bound}")
