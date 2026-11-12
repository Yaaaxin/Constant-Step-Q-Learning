# Figure of part 4 (reads results/extrapolate_results.json, no computation).
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pilot as P

d = json.load(open(os.path.join(P.RES, "extrapolate_results.json")))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

# (a) rates against the weight
cols = {"2.0": "tab:blue", "1.5": "tab:green", "1.2": "tab:red"}
for c, col in cols.items():
    r = d["rate"][c]
    us = sorted(float(u) for u in r if u != "w_gauss_opt")
    ax[0].plot(us, [r[str(u)]["I"] for u in us], "-o", ms=3, color=col, label=f"linearised, c = {c}")
    ax[0].plot(us, [r[str(u)]["I_gauss"] for u in us], ":", color=col, lw=1)
mp = {0.0: d["maxpath"]["2.0"]["plain"], 1.0: d["maxpath"]["2.0"]["RR"],
      d["maxpath"]["2.0"]["variance"]["w"]: d["maxpath"]["2.0"]["variance"], d["maxpath"]["2.0"]["rate"]["w"]: d["maxpath"]["2.0"]["rate"]}
pts = {u: min(v for k, v in row.items() if k.startswith("I_max") and v is not None) for u, row in mp.items()}
for u, row in d.get("maxpath_scan", {}).get("2.0", {}).items():
    pts[float(u)] = min(v for k, v in row.items() if k.startswith("I_max") and v is not None)
us = sorted(pts)
ax[0].plot(us, [pts[u] for u in us], "s--", color="k", ms=5, label="with the real max, c = 2")
ax[0].axvline(1, color="gray", lw=0.8)
ax[0].text(1.02, 0.36, "Richardson-\nRomberg", fontsize=8, color="gray")
ax[0].set_xlabel("u = w (c - 1)      (0 = plain Q-learning)")
ax[0].set_ylabel("rate I,   P(wrong) ~ exp(-I / alpha)")
ax[0].set_title("(a) rate of the combined learner (dotted: Gaussian rate)", fontsize=10)
ax[0].legend(fontsize=8)

# (b) real Q-learning
s2 = d["sim2"]
U = np.array(s2["u"])
for a, col in zip(("0.15", "0.1", "0.07", "0.05"), ("tab:purple", "tab:blue", "tab:green", "tab:red")):
    for c, ls in (("2.0", "-"), ("1.2", "--")):
        p = np.array(s2["res"][c][a]["p_wrong"])
        ax[1].plot(U, p, ls, marker="o", ms=3, color=col, label=f"alpha = {a}, c = {c}")
        i = int(np.argmin(p))
        ax[1].plot(U[i], p[i], "*", ms=11, color=col)
ax[1].axvline(1, color="gray", lw=0.8)
ax[1].set_yscale("log")
ax[1].set_xlabel("u = w (c - 1)")
ax[1].set_ylabel("measured P(wrong decision in state 1)")
ax[1].set_title("(b) real Q-learning, one trajectory (star = best weight)", fontsize=10)
ax[1].legend(fontsize=7, ncol=2)

# (c) which weight is best
fw = d["finite_alpha_weights"]
for c, col in (("2.0", "tab:blue"), ("1.2", "tab:red")):
    al = sorted((float(a) for a in fw[c]), reverse=True)
    inv = 1 / np.array(al)
    ax[2].plot(inv, [fw[c][str(a)]["u_measured"] for a in al], "-o", color=col, label=f"measured best u, c = {c}")
    ax[2].plot(inv, [fw[c][str(a)]["u_gauss_bias_aware"] for a in al], "--s", mfc="none", color=col,
               label=f"Gaussian (exact mean and variance), c = {c}")
    ax[2].axhline(d["compare"][c]["w_rate"] * (float(c) - 1), color=col, lw=0.8, ls=":")
ax[2].axhline(1, color="gray", lw=0.8)
ax[2].text(7, 1.01, "Richardson-Romberg", fontsize=8, color="gray")
ax[2].text(7, 0.78, "dotted: best linearised rate (alpha -> 0)", fontsize=8)
ax[2].set_xlabel("1 / alpha")
ax[2].set_ylabel("u")
ax[2].set_ylim(0.2, 1.08)
ax[2].set_title("(c) the Gaussian criterion chooses a weight too small", fontsize=10)
ax[2].legend(fontsize=7.5, loc="lower right")
for a_ in ax:
    a_.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(P.FIG, "extrapolate.png"), dpi=200)
