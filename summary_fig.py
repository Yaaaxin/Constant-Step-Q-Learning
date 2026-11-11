# One figure with the three things the pilot showed (reads the json files, no simulation).
import json
import os

import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pilot as P

HERE = os.path.dirname(os.path.abspath(__file__))
r1 = json.load(open(os.path.join(P.RES, "pilot_results.json")))
r2 = json.load(open(os.path.join(P.RES, "pilot2_results.json")))
alphas = r1["alphas"]
d = np.zeros(P.NX)
d[P.idx(1, "W")], d[P.idx(1, "R")] = 1, -1

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

# (a) markov sampling: measured vs Gaussian, with and without the measured bias of the gap
sim = r1["schemes"]["markov"]["sim"]
mu = np.array(r1["schemes"]["markov"]["mu"])
inv = 1 / np.array(alphas)
meas = [sim[str(a)]["p_wrong_state1"] for a in alphas]
se = [sim[str(a)]["se_state1"] for a in alphas]
sds = [np.sqrt(d @ P.cov_second_moment(a, mu) @ d) for a in alphas]
g_no = [norm.cdf(-P.gaps[0] / s) for s in sds]
g_b = [norm.cdf(-sim[str(a)]["mean_gap_state1"] / s) for a, s in zip(alphas, sds)]
ax[0].errorbar(inv, meas, yerr=2 * np.array(se), fmt="o", color="k", label="measured")
ax[0].plot(inv, g_no, "--", color="tab:blue", label="Gaussian, exact variance, no bias")
ax[0].plot(inv, g_b, "-", color="tab:red", label="Gaussian, exact variance + measured bias")
ax[0].set_yscale("log")
ax[0].set_xlabel("1 / alpha")
ax[0].set_ylabel("P(greedy action wrong in state 1)")
ax[0].set_title("(a) one trajectory: the Gaussian misses the tail", fontsize=10)
ax[0].legend(fontsize=8)

# (b) iid: same mean and same variance, different tail
g = r2["gap_iid"]["0.05"]
ax[1].bar(["Gaussian with\nmeasured mean and sd", "Gaussian with\npredicted sd", "measured"],
          [g["p_gauss_measured_sd"], g["p_gauss_predicted_sd"], g["p_wrong"]],
          color=["tab:blue", "tab:cyan", "k"])
ax[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax[1].set_title(f"(b) iid, alpha = 0.05: sd predicted {g['sd_predicted']:.3f}, measured {g['sd_measured']:.3f}",
                fontsize=10)
ax[1].set_ylabel("P(wrong in state 1)")

# (c) Richardson-Romberg: values better, decisions not always
rr = r2["rr"]
al = sorted(map(float, rr))
x = np.arange(len(al))
w = 0.38
ax[2].bar(x - w / 2, [rr[str(a)]["p_wrong_alpha"] for a in al], w, label="Q_alpha")
ax[2].bar(x + w / 2, [rr[str(a)]["p_wrong_RR"] for a in al], w, label="2 Q_alpha - Q_2alpha (RR)")
ax[2].set_xticks(x, [f"alpha = {a}" for a in al])
ax[2].set_yscale("log")
ax[2].set_ylabel("P(greedy action wrong in state 1)")
ax[2].set_title("(c) RR removes the bias of the values, but decisions...", fontsize=10)
ax[2].legend(fontsize=8)
for a_ in ax:
    a_.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(P.FIG, "pilot_summary.png"), dpi=200)
print([round(m / b, 2) for m, b in zip(meas, g_b)])
