# Second implementation of the checks for the paired simulations (one state and two states, synchronous).
# Nothing is imported from the other files of the repository: the point is to compute the same numbers
# with other code (scipy integrators, numpy simulation in the original Q units) and compare.
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import json, numpy as np
def one_state(al, runs=4000, T=80000, burn=5000, seed=5):
    rng = np.random.default_rng(seed); gam = 0.8; b = 0.5
    s = np.array([al, 2 * al])[:, None]
    QR = np.full((2, runs), 0.51); QF = QR.copy(); QP = np.full(runs, 0.51); be = 2 * al / 3
    cnt = np.zeros(3); n = 0
    for t in range(T):
        rew = 0.102 + 0.01 * rng.choice([-1.0, 1.0], size=runs)
        QR += s * (rew + gam * np.maximum(QR, b) - QR)        # real: max over (A, B), Q_B = 0.5
        QF += s * (rew + gam * QF - QF)                         # frozen: bootstrap on A
        QP += be * (rew + gam * np.maximum(QP, b) - QP)
        if t >= burn:
            cnt += [np.sum(2 * QR[0] - QR[1] < b), np.sum(2 * QF[0] - QF[1] < b), np.sum(QP < b)]; n += runs
    return cnt / n
def two_state(al, runs=4000, T=80000, burn=5000, seed=6):
    rng = np.random.default_rng(seed); gam = 7 / 8; b = 0.5
    s = np.array([al, 2 * al])[:, None, None]
    QR = np.full((2, 2, runs), 0.51); QF = QR.copy(); QP = np.full((2, runs), 0.51); be = 2 * al / 3
    cnt = np.zeros(3); n = 0
    for t in range(T):
        rew = 0.06375 + 0.01 * rng.choice([-1.0, 1.0], size=(2, runs))   # independent rewards at the two states
        QR = QR + s * (rew + gam * np.maximum(QR[:, ::-1], b) - QR)        # A sends to the other state; synchronous
        QF = QF + s * (rew + gam * QF[:, ::-1] - QF)
        QP = QP + be * (rew + gam * np.maximum(QP[::-1], b) - QP)
        if t >= burn:
            cnt += [np.sum((2 * QR[0] - QR[1] < b).any(0)), np.sum((2 * QF[0] - QF[1] < b).any(0)), np.sum((QP < b).any(0))]; n += runs
    return cnt / n
d1 = {r["alpha"]: r["probabilities"] for r in json.load(open(R + "separation_paired_binary.json"))["rows"]}
d2 = {r["alpha"]: r["probabilities"] for r in json.load(open(R + "paired_two_state.json"))["rows"]}
for al in (0.15, 0.1):
    p = one_state(al); ref = [d1[al][k]["mean"] for k in ("RR_real", "RR_frozen", "plain_2a/3_real")]
    print(f"one state  alpha={al}: mine RR real {p[0]:.4e} frozen {p[1]:.4e} plain {p[2]:.4e} | saved {ref[0]:.4e} {ref[1]:.4e} {ref[2]:.4e} | rel diff {np.round(p / ref - 1, 3)}", flush=True)
    p = two_state(al); ref = [d2[al][k]["mean"] for k in ("RR_real_policy", "RR_frozen_policy", "plain_matched_real_policy")]
    print(f"two states alpha={al}: mine RR real {p[0]:.4e} frozen {p[1]:.4e} plain {p[2]:.4e} | saved {ref[0]:.4e} {ref[1]:.4e} {ref[2]:.4e} | rel diff {np.round(p / ref - 1, 3)}", flush=True)
