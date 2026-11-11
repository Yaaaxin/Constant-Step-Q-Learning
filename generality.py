# Is the heavy tail of the student dilemma something general, or just this one MDP?
#
# ensemble : many random Garnet MDPs. For each one, the most likely wrong decision (smallest
#            Gaussian rate), its exact rate I, and the rate I_add of the "additive-only" model where
#            the randomness of the bootstrap term gamma*Q(s', pi*(s')) is replaced by its mean.
#            If my explanation is right, I_add stays close to the Gaussian and I does not.
# loop     : take one Garnet and put a self-loop of probability q on the greedy action of the
#            critical state (or on the wrong action, to compare). The rate should react to the first.
# lake     : FrozenLake 4x4 (slippery).
# sim      : real Q-learning on a few of them, against the predictions.
#
# python generality.py ensemble | loop | lake | sim | plot

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

import tabular as TB

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
CONFIGS = {"S6_A2_b3_g0.9": (6, 2, 3, 0.9), "S8_A3_b2_g0.8": (8, 3, 2, 0.8), "S10_A2_b4_g0.95": (10, 2, 4, 0.95)}


def save(name, obj):
    f = os.path.join(RES, "generality_results.json")
    allres = json.load(open(f)) if os.path.exists(f) else {}
    allres[name] = obj
    with open(f, "w") as fh:
        json.dump(allres, fh, indent=1)


def describe(mdp, lm, s, a):
    """a few numbers about the critical event, to see what the ratio depends on"""
    ast = mdp.pi[s]
    P = mdp.P
    # noise of the greedy pair: rho for each next state
    rho = mdp.R[s, ast] + mdp.gamma * mdp.v - mdp.q[s, ast]
    return {"p_loop_greedy": float(P[s, ast, s]), "p_loop_wrong": float(P[s, a, s]),
            "rho_loop_greedy": float(rho[s]) if P[s, ast, s] > 0 else None,
            "sd_rho_greedy": float(np.sqrt(P[s, ast] @ rho ** 2))}


def one_garnet(args):
    """the most likely wrong decision of one random MDP. The actual gap can be anything (sometimes
    so small that errors are not rare at all), so the tail is looked at a standard depth: the level
    where the Gaussian rate is 1/2 (z = 1, the student dilemma is at z = 0.985). Then the Gaussian
    says P ~ exp(-0.5 / alpha) and the truth is exp(-J1 / alpha)."""
    cfg, seed = args
    S, A, b, g = CONFIGS[cfg]
    mdp = TB.garnet(S, A, b, g, np.random.default_rng(seed))
    lm = TB.LinModel(mdp)
    ev = lm.events()
    if not ev:
        return None
    IG, s, a, gap = ev[0]
    Dv = lm.D(s, a)
    c2 = float(Dv @ lm.SIG @ Dv)
    ca, cm = lm.c3(Dv)
    out = {"cfg": cfg, "seed": seed, "s": s, "a": a, "gap": gap, "I_gauss": float(IG), "z0": float(np.sqrt(2 * IG)),
           "c2": c2, "skew_add": ca / c2 ** 1.5, "skew_mult": cm / c2 ** 1.5}
    out.update(describe(mdp, lm, s, a))
    for key, add in (("J1", False), ("J1_add", True)):
        try:   # one direct try with a small mesh limit, if it fails this MDP is counted as "not solved"
            out[key] = lm.instanton(Dv, -np.sqrt(c2), 0.01, add, max_nodes=6000)[0]
        except Exception:   # noqa
            out[key] = None
    return out


def ensemble(cfgs, n_per=100):
    """results are appended to a jsonl file one by one, so it can be stopped and started again"""
    f = os.path.join(RES, "generality_ensemble.jsonl")
    done = set()
    if os.path.exists(f):
        done = {(r["cfg"], r["seed"]) for r in map(json.loads, open(f))}
    jobs = [(cfg, seed) for cfg in cfgs for seed in range(n_per) if (cfg, seed) not in done]
    t0 = time.time()
    with Pool(2) as pool, open(f, "a") as fh:
        for k, r in enumerate(pool.imap_unordered(one_garnet, jobs, chunksize=1)):
            if r is not None:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
            if k % 20 == 0:
                print(f"{k}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    res = [json.loads(l) for l in open(f)]
    ok = [r for r in res if r["J1"] is not None and r["J1_add"] is not None]
    print(f"{len(res)} MDPs, {len(ok)} solved")
    for cfg in CONFIGS:
        rr = np.array([2 * r["J1"] for r in ok if r["cfg"] == cfg])
        ra = np.array([2 * r["J1_add"] for r in ok if r["cfg"] == cfg])
        if len(rr):
            print(f"{cfg}: n = {len(rr)}  rate/Gaussian median {np.median(rr):.3f}  [10%, 90%] = [{np.quantile(rr, 0.1):.3f}, "
                  f"{np.quantile(rr, 0.9):.3f}]  min {rr.min():.3f} max {rr.max():.3f} | additive only: median "
                  f"{np.median(ra):.3f} [{np.quantile(ra, 0.1):.3f}, {np.quantile(ra, 0.9):.3f}]")


def with_loop(mdp, s, a, q):
    """same MDP but (s, a) comes back to s with probability q (the rest keeps its proportions)"""
    P = mdp.P.copy()
    rest = P[s, a].copy()
    rest[s] = 0.0
    P[s, a] = (1 - q) * rest / rest.sum()
    P[s, a, s] = q
    return TB.TabularMDP(P, mdp.R, mdp.gamma)


def loop(seeds=range(30), qs=(0.0, 0.15, 0.3, 0.45, 0.6)):
    """self-loop of probability q on the greedy action of the critical state, or on the wrong one.
    Everything at the standard depth z = 1 (the MDP changes with q, so the actual gap is not comparable)."""
    S, A, b, g = CONFIGS["S6_A2_b3_g0.9"]
    out = []
    for seed in seeds:
        base = TB.garnet(S, A, b, g, np.random.default_rng(1000 + seed))
        _, s, a, _ = TB.LinModel(base).events()[0]
        ast = int(base.pi[s])
        for which, act in (("greedy", ast), ("wrong", a)):
            for q in qs:
                mdp = with_loop(base, s, act, q)
                if mdp.pi[s] != ast or mdp.min_tie() < 1e-8:
                    continue        # the optimal action changed, not the same question anymore
                lm = TB.LinModel(mdp)
                Dv = lm.D(s, a)
                c2 = float(Dv @ lm.SIG @ Dv)
                ca, cm = lm.c3(Dv)
                try:
                    J = lm.instanton(Dv, -np.sqrt(c2), 0.01, max_nodes=6000)[0]
                    Ja = lm.instanton(Dv, -np.sqrt(c2), 0.01, True, max_nodes=6000)[0]
                except Exception:   # noqa
                    continue
                v_next = float(mdp.P[s, act] @ mdp.v)
                out.append({"seed": seed, "which": which, "q": q, "ratio": 2 * J, "ratio_add": 2 * Ja,
                            "skew_add": ca / c2 ** 1.5, "skew_mult": cm / c2 ** 1.5,
                            "stay_minus_mean": float(mdp.v[s] - v_next)})
        print(seed, len(out), flush=True)
        save("loop", out)


def lake():
    """FrozenLake. Two things make it a bad test for the theory, and I prefer to say it:
    state 6 (between two holes) has two optimal actions by symmetry, so pi* is not unique there,
    and the gaps are so small that wrong decisions are not rare events for any usual alpha.
    Still, the shape of the tail can be computed at the standard depth for the other states."""
    out = {}
    for g in (0.9, 0.95):
        mdp = TB.frozen_lake(g)
        lm = TB.LinModel(mdp)
        qs = np.sort(mdp.q[mdp.states], axis=1)
        tied = [int(s) for s, d in zip(mdp.states, qs[:, -1] - qs[:, -2]) if d < 1e-10]
        ev = [e for e in lm.events() if e[1] not in tied]
        print(f"FrozenLake gamma={g}: {mdp.n} pairs, states with two optimal actions: {tied}", flush=True)
        rows = []
        for (IG, s, a, gap) in ev[:4]:
            Dv = lm.D(s, a)
            c2 = float(Dv @ lm.SIG @ Dv)
            ca, cm = lm.c3(Dv)
            t0 = time.time()
            row = {"s": s, "a": a, "gap": gap, "I_gauss": float(IG), "skew_add": ca / c2 ** 1.5, "skew_mult": cm / c2 ** 1.5,
                   "alpha_for_3sd": float(2 * IG / 9)}
            for key, add in (("ratio", False), ("ratio_add", True)):
                try:
                    row[key] = 2 * lm.instanton(Dv, -np.sqrt(c2), 0.01, add, max_nodes=8000)[0]
                except Exception:   # noqa
                    row[key] = None
            rows.append(row)
            print(f"   state {s} action {a} (pi* = {mdp.pi[s]}): gap {gap:.4f}  Gaussian rate {IG:.5f}  -> gap = 3 sd needs "
                  f"alpha = {2 * IG / 9:.5f} | at z = 1: ratio {row['ratio']}  additive only {row['ratio_add']}  "
                  f"skew add {row['skew_add']:+.3f} mult {row['skew_mult']:+.3f}  {time.time() - t0:.0f}s", flush=True)
        out[str(g)] = {"tied_states": tied, "events": rows}
    save("lake", out)


def predict_and_sim(name, mdp, alphas, runs, T, seed):
    lm = TB.LinModel(mdp)
    IG, s, a, gap = lm.events()[0]
    Dv = lm.D(s, a)
    c2 = float(Dv @ lm.SIG @ Dv)
    I = lm.rate(Dv, gap)
    curve = lm.curve(Dv, -gap * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]))
    cgf, smin = TB.cgf_from_curve(curve)
    pred = {}
    for al in alphas:
        k2 = lm.exact_var(al, Dv)
        pred[str(al)] = {"gauss": float(norm.cdf(-gap / np.sqrt(k2))), "hybrid2": TB.hybrid2(al, cgf, smin, c2, k2, gap)}
    t0 = time.time()
    sim = TB.simulate(mdp, alphas, s, a, runs=runs, T=T, seed=seed)
    print(f"{name}: state {s}, wrong action {a}, gap {gap:.4f}, I {I:.4f}, I_gauss {IG:.4f} ({I / IG:.3f})  "
          f"sim {time.time() - t0:.0f}s", flush=True)
    for al in alphas:
        m, p = sim[str(al)], pred[str(al)]
        print(f"   alpha {al}: measured {m['p_wrong']:.3e} +- {m['se']:.1e}   Gaussian {p['gauss']:.3e} "
              f"(x{m['p_wrong'] / p['gauss']:.2f})   exact var + exact rate {p['hybrid2']:.3e} (x{m['p_wrong'] / p['hybrid2']:.2f})",
              flush=True)
    return {"s": s, "a": a, "gap": gap, "I": I, "I_gauss": float(IG), "pred": pred, "sim": sim}


def sim(which):
    """alphas are chosen so that gap/sd goes from about 2 to 4"""
    todo = json.load(open(os.path.join(RES, "generality_sim_plan.json")))
    for name in which:
        d = todo[name]
        if d["kind"] == "lake":
            mdp = TB.frozen_lake(d["gamma"])
        else:
            S, A, b, g = CONFIGS[d["cfg"]]
            mdp = TB.garnet(S, A, b, g, np.random.default_rng(d["seed"]))
        save("sim_" + name, predict_and_sim(name, mdp, d["alphas"], d["runs"], d["T"], d["sim_seed"]))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(RES, "generality_results.json")))
    ens = [json.loads(l) for l in open(os.path.join(RES, "generality_ensemble.jsonl"))]
    ens = [r for r in ens if r["J1"] is not None]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

    # (a) ensemble
    groups = (("no self-loop on the greedy action", "tab:gray", lambda r: r["p_loop_greedy"] == 0),
              ("self-loop, staying is the bad outcome", "tab:red", lambda r: r["p_loop_greedy"] > 0 and r["rho_loop_greedy"] < 0),
              ("self-loop, staying is the good outcome", "tab:blue", lambda r: r["p_loop_greedy"] > 0 and r["rho_loop_greedy"] > 0))
    for lab, col, cond in groups:
        g = [r for r in ens if cond(r)]
        ax[0].scatter([1 + (r["skew_add"] + r["skew_mult"]) / 3 for r in g], [2 * r["J1"] for r in g], s=16, color=col,
                      alpha=0.75, label=f"{lab} ({len(g)})")
    ax[0].plot([0.4, 2.2], [0.4, 2.2], "k-", lw=0.7)
    ax[0].axhline(1, color="k", lw=0.5, ls=":")
    ax[0].set_xlim(0.4, 2.2)
    ax[0].set_ylim(0.5, 2.9)
    ax[0].set_xlabel("first order formula  1 + skewness / 3")
    ax[0].set_ylabel("exact rate / Gaussian rate   (at depth z = 1)")
    ax[0].set_title(f"(a) {len(ens)} random Garnet MDPs: the Gaussian is wrong in both directions", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper left")

    # (b) self-loop experiment
    lp = [d for d in res["loop"] if d["which"] == "greedy"]
    for seed in sorted({d["seed"] for d in lp}):
        d = sorted((x for x in lp if x["seed"] == seed), key=lambda x: x["q"])
        if len(d) < 3:
            continue
        bad = d[-1]["stay_minus_mean"] < 0
        ax[1].plot([x["q"] for x in d], [x["ratio"] - x["ratio_add"] for x in d], "-o", ms=3, lw=1, alpha=0.6,
                   color="tab:red" if bad else "tab:blue")
    ax[1].plot([], [], "-o", color="tab:red", label="staying is the bad outcome")
    ax[1].plot([], [], "-o", color="tab:blue", label="staying is the good outcome")
    ax[1].axhline(0, color="k", lw=0.5, ls=":")
    ax[1].set_xlabel("probability q of the self-loop put on the greedy action")
    ax[1].set_ylabel("ratio (full model)  -  ratio (bootstrap term averaged)")
    ax[1].set_title("(b) same MDP, more and more self-loop", fontsize=10)
    ax[1].legend(fontsize=8)

    # (c) simulations
    cols = ["tab:red", "tab:orange", "tab:green", "tab:blue", "tab:purple"]
    names = sorted((k for k in res if k.startswith("sim_")), key=lambda k: res[k]["I"] / res[k]["I_gauss"])
    for k, col in zip(names, cols):
        d = res[k]
        al = sorted((float(a) for a in d["sim"]), reverse=True)
        inv = 1 / np.array(al)
        m = np.array([d["sim"][str(a)]["p_wrong"] for a in al])
        ax[2].plot(inv, [d["pred"][str(a)]["gauss"] for a in al] / m, "--s", color=col, ms=4, mfc="none")
        ax[2].plot(inv, [d["pred"][str(a)]["hybrid2"] for a in al] / m, "-o", color=col, ms=4,
                   label=f"{k[4:]}: rate / Gaussian rate = {d['I'] / d['I_gauss']:.2f}")
    ax[2].plot([], [], "k--s", mfc="none", label="dashed: Gaussian with the exact variance")
    ax[2].plot([], [], "k-o", label="full: exact variance + exact rate")
    ax[2].axhline(1, color="k", lw=0.6)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("1 / alpha")
    ax[2].set_ylabel("predicted / measured  P(wrong decision)")
    ax[2].set_title("(c) real Q-learning on 4 of them", fontsize=10)
    ax[2].legend(fontsize=7.5)
    for a_ in ax:
        a_.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "generality.png"), dpi=200)


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "plot":
        plot()
    if part == "ensemble":
        ensemble(sys.argv[2:] or list(CONFIGS))
    elif part == "loop":
        loop()
    elif part == "lake":
        lake()
    elif part == "sim":
        sim(sys.argv[2:])
