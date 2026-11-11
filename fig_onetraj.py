# Figure for the one-trajectory results (reads the json of rate_markov.py and rr.py, no computation).
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pilot as P

rm = json.load(open(os.path.join(P.RES, "rate_markov_results.json")))
rr = json.load(open(os.path.join(P.RES, "rr_results.json")))
schemes = [s for s in ("markov", "egreedy") if s in rm]

fig, ax = plt.subplots(1, len(schemes) + 1, figsize=(5.8 * (len(schemes) + 1), 4.7))
titles = {"markov": "(a) one trajectory, uniform random actions",
          "egreedy": "(b) one trajectory, eps-greedy (eps = 0.1)"}
for a_, scheme in zip(ax, schemes):
    d = rm[scheme]["pred"]
    al = sorted(float(a) for a in d)
    inv = 1 / np.array(al)
    a_.errorbar(inv, [d[str(a)]["measured"] for a in al], yerr=[2 * d[str(a)]["se"] for a in al], fmt="o", color="k",
                ms=4, label="Q-learning (measured)")
    a_.plot(inv, [d[str(a)]["gauss"] for a in al], "--", color="tab:blue", label="Gaussian, exact mean and variance")
    a_.plot(inv, [d[str(a)]["hybrid2"] for a in al], "-", color="tab:red", lw=1.8,
            label="exact mean and variance + exact rate")
    if scheme == "egreedy":
        a_.plot(inv, [d[str(a)]["hybrid2_measured_mean"] for a in al], ":", color="tab:red", lw=1.8,
                label="same, but with the measured mean gap")
    a_.set_yscale("log")
    a_.set_xlabel("1 / alpha")
    a_.set_title(titles[scheme], fontsize=10)
    a_.legend(fontsize=8)
ax[0].set_ylabel("P(greedy action wrong in state 1)")

# Richardson-Romberg
a_ = ax[-1]
d = rr["pred"]
al = sorted(float(a) for a in d)
inv = 1 / np.array(al)
for name, col, lab in (("alpha", "tab:blue", "Q_alpha"), ("RR", "tab:orange", "2 Q_alpha - Q_2alpha")):
    a_.plot(inv, [d[str(a)][name]["hybrid2"] for a in al], "-", color=col, lw=1.8, label=f"{lab}: predicted")
    m = [(1 / a, d[str(a)][name]["measured"]) for a in al if "measured" in d[str(a)][name]]
    a_.plot(*zip(*m), "o", color=col, ms=6, label=f"{lab}: measured")
a_.set_yscale("log")
a_.set_xlabel("1 / alpha")
a_.set_title(f"({'abc'[len(schemes)]}) Richardson-Romberg: worse first, then much better", fontsize=10)
a_.legend(fontsize=8)
for a_ in ax:
    a_.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(P.FIG, "one_trajectory.png"), dpi=200)
