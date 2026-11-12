# Three ways to choose the weight w of  Q_alpha + w (Q_alpha - Q_c.alpha)  for decisions:
#   RR        : w = 1 / (c - 1), cancels the bias of the values
#   variance  : w that minimises the leading order variance of the combined gap (Gaussian criterion)
#   rate      : w that maximises the exact large deviation rate
# and one check that the theory needs: along the optimal path of the combined event, does one of the
# two learners already have a wrong greedy action in state 1 (its own gap below 0)? If yes, the
# linearisation "the max picks pi*" is not valid for this learner on this path.
#
# python compare_weights.py

import json
import os

import numpy as np
from scipy.optimize import minimize_scalar

import pilot as P
import rate as R
import rr as RR
from extrapolate import direction, load, save

n = R.n


def analyse(c):
    jm = RR.JointModel(c)
    a, b = np.concatenate([R.D, 0 * R.D]), np.concatenate([R.D, -R.D])
    w_var = float(-(a @ jm.SIG @ b) / (b @ jm.SIG @ b))
    cache = {}

    def info(w):
        if w not in cache:
            Dv = direction(w)
            I, _, sol = jm.instanton(Dv, -R.GAP)
            g1 = R.D @ sol.y[:n]            # gap deviation of Q_alpha along the path
            g2 = R.D @ sol.y[n:2 * n]       # same for Q_{c alpha}
            cache[w] = {"w": w, "u": w * (c - 1), "I": I, "I_gauss": float(R.GAP ** 2 / (2 * Dv @ jm.SIG @ Dv)),
                        "end_g1": float(g1[-1]), "end_g2": float(g2[-1]), "min_g1": float(g1.min()), "min_g2": float(g2.min()),
                        "switch_1": bool(g1.min() < -R.GAP), "switch_2": bool(g2.min() < -R.GAP)}
        return cache[w]

    res = minimize_scalar(lambda w: -info(round(float(w), 4))["I"], bounds=(0.4 / (c - 1), 1.0 / (c - 1)), method="bounded",
                          options={"xatol": 0.01 / (c - 1)})
    w_rate = round(float(res.x), 4)
    out = {"w_var": w_var, "w_rate": w_rate, "points": {}}
    for name, w in (("plain", 0.0), ("RR", 1 / (c - 1)), ("variance", round(w_var, 4)), ("rate", w_rate)):
        d = info(w)
        out["points"][name] = d
        print(f"c = {c} {name:9s} w = {d['w']:.3f} (u = {d['u']:.3f}): I = {d['I']:.4f}  Gaussian {d['I_gauss']:.4f} | end of the path: "
              f"gap dev Q_alpha {d['end_g1']:+.2f}, Q_c.alpha {d['end_g2']:+.2f} (wrong below {-R.GAP:.2f}) | switch before the "
              f"event: learner 1 {d['switch_1']}, learner 2 {d['switch_2']}", flush=True)
    return out


if __name__ == "__main__":
    out = load().get("compare", {})
    for c in (2.0, 1.5, 1.2):
        out[str(c)] = analyse(c)
        save("compare", out)
