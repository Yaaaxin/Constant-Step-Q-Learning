# The "student dilemma" MDP (example 2.14 of the RL course at UVSQ), gamma = 0.8.
# Taken from my course project (ex32_etudiant.py), only the model part. I kept the french names
# so the code stays the same as in the project.
#
# States 1..7, 5 6 7 are absorbing. Actions R (rest) and W (work).
# The reward r(s') is received when arriving in s', and after an absorbing state everything is 0.

import numpy as np

GAMMA = 0.8
ETATS = [1, 2, 3, 4, 5, 6, 7]
ABSORBANTS = {5, 6, 7}
ACTIONS = ["R", "W"]
NON_ABS = [1, 2, 3, 4]
r = {1: 0, 2: 1, 3: -1, 4: -10, 5: -10, 6: 100, 7: -1000}

# P[(s, a)] = {next state: proba}
P = {
    (1, "R"): {1: 0.5, 2: 0.5},
    (1, "W"): {1: 0.5, 3: 0.5},
    (2, "R"): {2: 0.6, 5: 0.4},
    (2, "W"): {1: 0.3, 3: 0.7},
    (3, "R"): {2: 0.4, 3: 0.6},
    (3, "W"): {3: 0.5, 4: 0.5},
    (4, "R"): {6: 0.9, 4: 0.1},
    (4, "W"): {7: 1.0},
}


def r_barre(s, a):
    return sum(p * r[s2] for s2, p in P[(s, a)].items())


def valeur_exacte(politique):
    """v = R_pi + gamma P_pi v on states 1..4 (v = 0 on the absorbing ones)"""
    idx = {s: i for i, s in enumerate(NON_ABS)}
    A = np.eye(4)
    b = np.zeros(4)
    for s in NON_ABS:
        a = politique[s]
        b[idx[s]] = r_barre(s, a)
        for s2, p in P[(s, a)].items():
            if s2 not in ABSORBANTS:
                A[idx[s], idx[s2]] -= GAMMA * p
    v = np.linalg.solve(A, b)
    return {s: float(v[idx[s]]) for s in NON_ABS}


def q_depuis_v(v):
    vv = dict(v)
    vv.update({s: 0.0 for s in ABSORBANTS})
    return {(s, a): r_barre(s, a) + GAMMA * sum(p * vv[s2] for s2, p in P[(s, a)].items())
            for s in NON_ABS for a in ACTIONS}


def iteration_politique(depart):
    """policy iteration with the model, gives pi*, v* and q* exactly"""
    pol = dict(depart)
    while True:
        v = valeur_exacte(pol)
        q = q_depuis_v(v)
        nouv = {}
        for s in NON_ABS:
            meilleure = max(ACTIONS, key=lambda a: q[(s, a)])
            nouv[s] = pol[s] if np.isclose(q[(s, meilleure)], q[(s, pol[s])]) else meilleure
        if nouv == pol:
            return pol, v, q
        pol = nouv


if __name__ == "__main__":
    pol, v, q = iteration_politique({s: "W" for s in NON_ABS})
    print("pi* =", pol)
    print("v*  =", {s: round(x, 3) for s, x in v.items()})
