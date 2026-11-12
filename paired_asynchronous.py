"""Paired full-policy errors with IID single-state updates and an exact frozen-covariance match."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from asynchronous_theory import frozen_variance, matched_step
from paired_separation import build_native, summarize
from result_io import atomic_json, display_safely

ROOT=Path(__file__).resolve().parent
BASE=["RR_real","RR_frozen","plain_leading_real","plain_leading_frozen","plain_covmatched_real","plain_covmatched_frozen"]
SCHEMES=[name+"_policy"for name in BASE]+[name+"_state0"for name in BASE]
RATIOS=[("RR_real/RR_frozen_policy",0,1),("RR_real/plain_leading_real_policy",0,2),
        ("RR_real/plain_covmatched_real_policy",0,4),("RR_frozen/plain_covmatched_frozen_policy",1,5),
        ("RR_real/RR_frozen_state0",6,7),("RR_real/plain_covmatched_real_state0",6,10)]


def simulate(alphas=(.15,.1,.07,.05),runs=256,steps=1200000,burn=20000,thin=10,
             seed=20261114,threads=2,gamma=7/8,bootstrap=2000):
    with tempfile.TemporaryDirectory(prefix="paired-asynchronous-")as directory:
        exe=build_native(Path(directory)/"simulate",source=ROOT/"asynchronous_sim.cpp")
        output=Path(directory)/"raw.json"
        subprocess.run([str(exe),"--runs",str(runs),"--steps",str(steps),"--burn",str(burn),"--thin",str(thin),
                        "--seed",str(seed),"--threads",str(threads),"--gamma",str(gamma),
                        "--alphas",",".join(map(str,alphas)),"--output",str(output)],check=True)
        raw=json.loads(output.read_text())
    theory=("At gamma=7/8, IID asynchronous single-state sampling: liminf alpha*log(full-policy ratio)>=0.0040337691194708. "
            "Exact matching refers to frozen covariance; real covariance differences are beyond every alpha power.")
    if gamma!=7/8:theory="Boundary/check configuration; the gamma=7/8 separation certificate is not invoked."
    result=summarize(raw,bootstrap=bootstrap,schemes=SCHEMES,ratios=RATIOS,theory=theory,
                     frozen_variance=lambda alpha:frozen_variance(alpha,gamma))
    for row in result["rows"]:
        row["plain_leading_step"]=2*row["alpha"]/3
        row["plain_covmatched_step"]=matched_step(row["alpha"])
    result["moment_readout"]="state 0 gap; policy counts use the union of both state errors"
    result["source_sha256"]={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                             for p in ("asynchronous_sim.cpp","asynchronous_theory.py","paired_asynchronous.py","paired_separation.py","result_io.py")}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alphas",type=float,nargs="+",default=[.15,.1,.07,.05])
    for key,default in (("runs",256),("steps",1200000),("burn",20000),("thin",10),
                        ("seed",20261114),("threads",2),("bootstrap",2000)):
        parser.add_argument("--"+key,type=int,default=default)
    parser.add_argument("--gamma",type=float,default=7/8)
    parser.add_argument("--output",default="results/paired_asynchronous.json")
    args=vars(parser.parse_args());output=args.pop("output");result=simulate(**args);atomic_json(output,result)
    for row in result["rows"]:
        r=row["ratios"]["RR_real/RR_frozen_policy"];p=row["ratios"]["RR_real/plain_covmatched_real_policy"]
        print(f"alpha={row['alpha']}: RR real/frozen policy={r['point']}, CI={r['ci95']}; "
              f"RR real/covariance-matched plain policy={p['point']}, CI={p['ci95']}",flush=True)
    print(f"Saved {output}")


if __name__=="__main__":display_safely(main)
