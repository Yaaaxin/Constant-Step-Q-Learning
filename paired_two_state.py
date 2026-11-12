"""Paired full-policy error simulation for the independently noisy two-state construction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from paired_separation import build_native, summarize
from result_io import atomic_json, display_safely

ROOT=Path(__file__).resolve().parent
SCHEMES=["RR_real_policy","RR_frozen_policy","plain_matched_real_policy","plain_matched_frozen_policy",
         "RR_real_state0","RR_frozen_state0","plain_matched_real_state0","plain_matched_frozen_state0"]
RATIOS=[("RR_real/RR_frozen_policy",0,1),("RR_real/plain_matched_real_policy",0,2),
        ("RR_real/RR_frozen_state0",4,5),("RR_real/plain_matched_real_state0",4,6)]


def frozen_variance(alpha,gamma=7/8):
    beta=2*alpha/3;rr=0.;plain=0.
    for lam in (1-gamma,1+gamma):
        r1,r2=1-lam*alpha,1-2*lam*alpha
        rr+=2*alpha**2*(1/(1-r1*r1)+1/(1-r2*r2)-2/(1-r1*r2))
        plain+=beta/(2*(2*lam-lam*lam*beta))
    return {"RR_state0":rr,"plain_matched_state0":plain}


def simulate(alphas=(.15,.1,.07,.05),runs=256,steps=600000,burn=10000,thin=5,
             seed=20261113,threads=2,gamma=7/8,bootstrap=2000):
    with tempfile.TemporaryDirectory(prefix="paired-two-state-")as directory:
        executable=build_native(Path(directory)/"simulate",source=ROOT/"two_state_sim.cpp")
        output=Path(directory)/"raw.json"
        subprocess.run([str(executable),"--runs",str(runs),"--steps",str(steps),"--burn",str(burn),
                        "--thin",str(thin),"--seed",str(seed),"--threads",str(threads),"--gamma",str(gamma),
                        "--alphas",",".join(map(str,alphas)),"--output",str(output)],check=True)
        raw=json.loads(output.read_text())
    theory=("At gamma=7/8, liminf alpha*log(full-policy probability ratio)>=0.00403376911947; "
            "synchronous updates with independent reward noise at the two states.")
    if gamma!=7/8:
        theory="Gamma boundary/control check only; the fixed gamma=7/8 certificate is not invoked."
    result=summarize(raw,bootstrap=bootstrap,schemes=SCHEMES,ratios=RATIOS,theory=theory,
                     frozen_variance=lambda alpha:frozen_variance(alpha,gamma))
    result["moment_readout"]="state 0 combined gap for every scheme; policy counts use the union of both state errors"
    result["source_sha256"]={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                             for p in ("two_state_sim.cpp","paired_two_state.py","paired_separation.py","result_io.py")}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alphas",type=float,nargs="+",default=[.15,.1,.07,.05])
    for key,default in (("runs",256),("steps",600000),("burn",10000),("thin",5),
                        ("seed",20261113),("threads",2),("bootstrap",2000)):
        parser.add_argument("--"+key,type=int,default=default)
    parser.add_argument("--gamma",type=float,default=7/8)
    parser.add_argument("--output",default="results/paired_two_state.json")
    args=vars(parser.parse_args());output=args.pop("output");result=simulate(**args);atomic_json(output,result)
    for row in result["rows"]:
        r=row["ratios"]["RR_real/RR_frozen_policy"];p=row["ratios"]["RR_real/plain_matched_real_policy"]
        print(f"alpha={row['alpha']}: RR real/frozen policy={r['point']}, CI={r['ci95']}; "
              f"RR real/matched plain policy={p['point']}, CI={p['ci95']}",flush=True)
    print(f"Saved {output}")


if __name__=="__main__":
    display_safely(main)
