"""Fast paired simulation; uncertainty is computed across independent runs, not time samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.stats import t as student_t
from result_io import atomic_json, display_safely

ROOT = Path(__file__).resolve().parent
SCHEMES = ["real_u0", "frozen_u0", "real_u0.5", "frozen_u0.5", "RR_real", "RR_frozen",
           "plain_2a/3_real", "plain_2a/3_frozen"]


def build_native(destination, source=None):
    source = ROOT / "separation_sim.cpp" if source is None else Path(source)
    subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-fopenmp",
                    str(source), "-o", str(destination)], check=True)
    return Path(destination)


def summarize(raw, bootstrap=3000, bootstrap_seed=71, *, schemes=None, ratios=None,
              theory=None, frozen_variance=None):
    names=SCHEMES if schemes is None else schemes
    comparisons=ratios if ratios is not None else [
        ("real/frozen_u0",0,1),("real/frozen_u0.5",2,3),
        ("RR_real/RR_frozen",4,5),("RR_real/plain_2a/3_real",4,6)]
    n = raw["samples_per_run"]
    counts = np.array([[r["counts"] for r in run] for run in raw["records"]], float)
    sums = np.array([[r["sum"] for r in run] for run in raw["records"]], float)
    squares = np.array([[r["sq"] for r in run] for run in raw["records"]], float)
    p = counts / n
    runs = len(p)
    if runs < 2 or bootstrap < 100:
        raise ValueError("at least two independent runs and 100 bootstrap draws are required")
    q = float(student_t.ppf(.975, runs-1))
    rng = np.random.default_rng(bootstrap_seed)
    index = rng.integers(runs, size=(bootstrap, runs))
    # Resample whole runs, jointly over alphas and schemes.
    bp = np.stack([p[idx].mean(axis=0) for idx in index])
    if p.shape[2]!=len(names):
        raise ValueError("scheme labels do not match simulation records")
    out = {"config": {k:v for k,v in raw.items() if k != "records"}, "schemes": names,
           "uncertainty": {"unit": "independent run", "probability_ci": "Student t, 95%",
                           "ratio_ci": "paired percentile bootstrap, 95%; omitted if any resample has a zero probability", "bootstrap": bootstrap,
                           "bootstrap_seed": bootstrap_seed},
           "theory": theory if theory is not None else "0.02925 (binomial64) / 0.025 (binary) are asymptotic liminf bounds for alpha*log(ratio), not finite-alpha slopes",
           "rows": [], "per_run": raw["records"]}
    for j, alpha in enumerate(raw["alphas"]):
        row = {"alpha": alpha, "probabilities": {}, "ratios": {}, "moments": {}}
        for k,name in enumerate(names):
            mean = float(p[:,j,k].mean()); se = float(p[:,j,k].std(ddof=1)/np.sqrt(runs))
            boundary=bool(mean==0 or mean==1)
            row["probabilities"][name] = {"mean": mean, "se": se,
                "ci95": None if boundary else [max(0.,mean-q*se), min(1.,mean+q*se)],
                "wrong_observations": int(counts[:,j,k].sum()),"boundary_estimate":boundary}
            gm = float(sums[:,j,k].mean()/n)
            second = float(squares[:,j,k].mean()/n)
            row["moments"][name] = {"mean_gap": gm, "second_moment": second,
                                    "variance": second-gm*gm}
        for name,num,den in comparisons:
            pn,pd = p[:,j,num].mean(), p[:,j,den].mean()
            valid = (bp[:,j,num]>0) & (bp[:,j,den]>0)
            ratio = bp[valid,j,num]/bp[valid,j,den]
            diff = p[:,j,num]-p[:,j,den]
            dm = float(diff.mean()); ds = float(diff.std(ddof=1)/np.sqrt(runs))
            reliable=bool(valid.all())
            entry = {"point": float(pn/pd) if pd>0 else None,
                     "ci95": np.quantile(ratio,[.025,.975]).tolist() if reliable else None,
                     "valid_bootstrap_draws": int(valid.sum()),
                     "paired_difference": dm, "paired_difference_ci95": [dm-q*ds,dm+q*ds],
                     "alpha_log_ratio": float(alpha*np.log(pn/pd)) if pn>0 and pd>0 else None,
                     "alpha_log_ratio_ci95": (alpha*np.quantile(np.log(ratio),[.025,.975])).tolist() if reliable else None}
            row["ratios"][name] = entry
        if frozen_variance is None:
            r1,r2 = 1-.2*alpha,1-.4*alpha
            beta=2*alpha/3
            row["exact_frozen_variance"] = {"RR": 4*alpha**2*(1/(1-r1*r1)+1/(1-r2*r2)-2/(1-r1*r2)),
                                             "plain_2a/3": beta/(.4-.04*beta)}
        else:
            row["exact_frozen_variance"]=frozen_variance(alpha)
        out["rows"].append(row)
    return out


def run_simulation(noise="binomial64", alphas=(.15,.1,.07,.05), runs=256, steps=500000,
                   burn=10000, thin=5, seed=20261112, threads=4, bootstrap=3000):
    if noise not in ("binomial64", "binary"):
        raise ValueError("unknown noise")
    with tempfile.TemporaryDirectory(prefix="paired-separation-") as directory:
        executable=build_native(Path(directory)/"simulate")
        output=Path(directory)/"raw.json"
        subprocess.run([str(executable),"--noise",noise,"--alphas",",".join(map(str,alphas)),
            "--runs",str(runs),"--steps",str(steps),"--burn",str(burn),"--thin",str(thin),
            "--seed",str(seed),"--threads",str(threads),"--output",str(output)],check=True)
        raw=json.loads(output.read_text())
    result=summarize(raw,bootstrap=bootstrap)
    result["source_sha256"]={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                              for name in ("separation_sim.cpp","paired_separation.py","result_io.py")}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise",choices=["binary","binomial64"],default="binomial64")
    parser.add_argument("--alphas",type=float,nargs="+",default=[.15,.1,.07,.05])
    parser.add_argument("--runs",type=int,default=256)
    parser.add_argument("--steps",type=int,default=500000)
    parser.add_argument("--burn",type=int,default=10000)
    parser.add_argument("--thin",type=int,default=5)
    parser.add_argument("--seed",type=int,default=20261112)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--bootstrap",type=int,default=3000)
    parser.add_argument("--output",default="results/separation_paired.json")
    args=vars(parser.parse_args()); output=args.pop("output")
    result=run_simulation(**args);atomic_json(output,result)
    for row in result["rows"]:
        r=row["ratios"]["RR_real/RR_frozen"];p=row["ratios"]["RR_real/plain_2a/3_real"]
        fmt=lambda v: "unobserved denominator" if v is None else f"{v:.3f}"
        print(f"alpha={row['alpha']}: RR real/frozen={fmt(r['point'])}, paired 95% CI {r['ci95']}; "
              f"RR real/matched plain={fmt(p['point'])}, paired 95% CI {p['ci95']}",flush=True)
    print(f"Saved {output}")


if __name__=="__main__":
    display_safely(main)
