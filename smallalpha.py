# Longer simulations at smaller alpha (0.04, 0.035, 0.03), to test the rate of rate.py where the
# 4-cumulant saddlepoint and the instanton prediction start to disagree.
# 1000 runs of 3 million steps for each alpha, iid sampling, for the linearised recursion and for
# the real Q-learning. It's long (~25 min each, I run both at the same time).
#
# python smallalpha.py linear
# python smallalpha.py qlearning

import json
import os
import sys
import time

import pilot as P
import pilot3 as P3

ALPHAS = [0.04, 0.035, 0.03]

if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    if which == "linear":
        res = P3.simulate_linear(ALPHAS, runs=1000, T=3_000_000, burn=100_000, seed=21)
    else:
        res = P.simulate("iid", ALPHAS, runs=1000, T=3_000_000, burn=100_000, seed=22)
    f = os.path.join(P.RES, "smallalpha_results.json")
    allres = json.load(open(f)) if os.path.exists(f) else {}
    allres[which] = res
    with open(f, "w") as fh:
        json.dump(allres, fh, indent=1)
    print(which, res, f"{time.time() - t0:.0f}s")
