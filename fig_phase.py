# Figure for PHASE.md: exact exponents of the one-state model against the weight, and the path of the bounded example
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import phase

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "phase_results.json")))
fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.8))

c = 2.0
us = np.linspace(0, 3, 301)
KF = [phase.OneState(0.0, c, u / (c - 1)).frozen_gauss() for u in us]
ax[0].plot(us, KF, color="k", lw=2, label="frozen policy (formula)")
gams = sorted({float(k.split("|")[1]) for k in d["diagram"] if k.startswith(f"{c}|")})
cols = plt.cm.viridis(np.linspace(0.15, 0.9, len(gams)))
for gam, col in zip(gams, cols):
    pts = sorted((float(k.split("|")[2]), v) for k, v in d["diagram"].items() if k.startswith(f"{c}|{gam}|"))
    x = [p[0] for p in pts]
    ax[0].plot(x, [p[1]["KR"] for p in pts], "o-", color=col, ms=4, label=f"real max, $\\gamma$ = {gam}")
    ax[1].plot(x, [100 * (p[1]["KF"] - p[1]["KR"]) / p[1]["KF"] for p in pts], "o-", color=col, ms=4, label=f"$\\gamma$ = {gam}")
g0 = gams[0]
ax[1].plot(us, [100 * 2 * g0 / (1 - g0) * phase.D_first(c, u / (c - 1))[0] for u in us], "--", color=cols[0], lw=1.2,
           label=f"first order $2\\varepsilon J(c,w)$, $\\gamma$ = {g0}")
for a in ax[:2]:
    a.axvline(1.0, color="gray", ls=":", lw=1)
    a.axvline(2.0, color="gray", ls=":", lw=1)
    a.set_xlabel("weight, $u = w\\,(c-1)$   ($u = 1$: Richardson-Romberg, $u_c = 2$: no crossing above)")
ax[0].set_ylabel("exponent / $(a\\,r^2)$")
ax[0].set_title("c = 2: exponent of the wrong decision")
ax[0].legend(fontsize=8)
ax[1].set_ylabel("exponent lost because of the max (%)")
ax[1].set_title("relative difference frozen / real")
ax[1].legend(fontsize=8)

ex = d["example"]
for name, eps, col in (("frozen", 0.0, "tab:blue"), ("real", 4.0, "tab:red")):
    m = phase.OneState(eps, 2.0, 1.0, a=0.2, r=1.0, noise="binary")
    cost, s = m.path(ex[name]["sign"], ex[name]["kappa"])          # the best path again, to draw it with many points
    tt = np.linspace(0, min(s.t[-1], 12.0), 6000)
    Y = s.sol(tt)
    hh = 2 * Y[0] - Y[1]                                    # the best path only touches h = 0: cut it there
    stop = np.where(hh < 2e-4)[0]
    stop = stop[0] if len(stop) else int(np.argmin(hh))
    tt, Y = tt[:stop + 1], Y[:, :stop + 1]
    t = (tt - tt[-1]) / 0.2                                 # back to the time of the algorithm (1 unit = 1/alpha updates)
    ax[2].plot(t, Y[0], color=col, lw=1.8, label=f"{name}: slow learner (exponent {ex[name]['rate']:.3f})")
    ax[2].plot(t, Y[1], color=col, lw=1.8, ls="--", label=f"{name}: fast learner")
ax[2].axhline(0, color="k", lw=0.8)
ax[2].set_xlim(-16, 0.3)
ax[2].set_ylim(-0.4, 1.05)
ax[2].set_xlabel("time before the wrong decision (units of 1/$\\alpha$ updates)")
ax[2].set_ylabel("gap of each learner (1 = equilibrium)")
ax[2].set_title("bounded example ($\\gamma$ = 0.8): cheapest paths to an RR error")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "phase.png"), dpi=140)
print("figures/phase.png")
