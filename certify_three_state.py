"""Exact arithmetic certificate for one fixed three-state RR control.

The C++ trajectory enclosure uses signed 128-bit integer arithmetic only. The
entropy and frozen-proxy computations below use Fraction/SymPy rational arithmetic.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import subprocess

import sympy as sp
from result_io import atomic_json

ROOT=Path(__file__).resolve().parent
CONTROL=ROOT/'controls/three_state_control.json'


def frozen_bound():
    p=sp.Matrix([[0,1,0],[0,0,1],[1,0,0]])
    m=sp.eye(3)-sp.Rational(19,20)*p
    big=sp.diag(m,2*m);b=sp.eye(3).col_join(2*sp.eye(3));q=b*b.T
    operator=sp.kronecker_product(big,sp.eye(6))+sp.kronecker_product(sp.eye(6),big)
    vec=operator.inv()*sp.Matrix(list(q))
    covariance=sp.Matrix(6,6,list(vec));h=(2*sp.eye(3)).row_join(-sp.eye(3))
    proxy=h*covariance*h.T
    assert covariance==covariance.T
    assert big*covariance+covariance*big.T==q
    assert len(set(proxy[i,i] for i in range(3)))==1
    bound=F(1/(2*proxy[0,0]))
    # Independent scalar Fourier-mode expression, including the two complex modes.
    gamma=F(19,20);a=1-gamma;x=1+gamma/2;y2=3*gamma*gamma/4
    scalar=(1/(3*a)+2*3*(x*x+y2)/(x*(9*x*x+y2)))/3
    assert scalar==F(proxy[0,0])
    return {'leading_pair_covariance':[[str(x) for x in row] for row in covariance.tolist()],
            'leading_RR_covariance':[[str(x) for x in row] for row in proxy.tolist()],
            'per_state_proxy':str(F(proxy[0,0])),
            'full_policy_exponent_lower':str(bound),'display':float(bound)}


def entropy_upper(raw,terms=10,tick_den=10**18):
    den=raw['mean_denominator'];tot=0;maximum=0
    for row in raw['mean_numerators']:
        for numerator in row:
            assert abs(numerator)*2<den
            maximum=max(maximum,abs(numerator));m2=F(numerator,den)**2
            power=m2;value=F(0)
            for k in range(1,terms+1):
                value+=power/((2*k)*(2*k-1));power*=m2
            # |m|<1/2: the positive even-series remainder has this common bound.
            value+=power/((2*terms+2)*(2*terms+1)*F(3,4))
            scaled=value*tick_den
            tot+=(scaled.numerator+scaled.denominator-1)//scaled.denominator
    total=F(raw['cell_dt'])*F(tot,tick_den)
    return total,{'terms':terms,'cell_entropy_rounding_denominator':tick_den,
                  'sum_entropy_upper_ticks':tot,'maximum_mean_numerator':maximum,
                  'mean_denominator':den,'cost_upper':str(total),'display':float(total)}


def endpoint(raw,step_den=10000):
    if raw['gamma']!='19/20' or raw['states']!=3 or raw['speeds']!=[1,2] or raw['T']!=240 or raw['cell_dt']!='1/10':
        raise ValueError('wrong model metadata')
    means=raw['mean_numerators']
    if len(means)!=2400 or any(len(row)!=3 for row in means):raise ValueError('wrong control shape')
    path=ROOT/'tmp/three_state_control.txt';path.parent.mkdir(exist_ok=True)
    path.write_text(f"{len(means)} {raw['mean_denominator']}\n"+
                    '\n'.join(' '.join(str(x) for x in row) for row in means)+'\n')
    source=ROOT/'certify_cycle.cpp';binary=ROOT/'tmp/certify_cycle'
    if not binary.exists() or binary.stat().st_mtime<source.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3',str(source),'-o',str(binary)],check=True)
    run=subprocess.run([str(binary),str(path),str(step_den)],text=True,capture_output=True)
    if run.returncode not in (0,2):raise RuntimeError(run.stderr)
    result=json.loads(run.stdout);g=result['grid']
    rr_error=2*result['radius'][0]+result['radius'][1]
    result['RR_lower_numerators']=[2*result['point'][j]-result['point'][3+j]-rr_error for j in range(3)]
    result['RR_lower_exact']=[str(F(x,g)) for x in result['RR_lower_numerators']]
    result['RR_lower_display']=[float(F(x,g)) for x in result['RR_lower_numerators']]
    result['RR_upper_exact']=[str(F(x,g)) for x in result['RR_upper_numerators']]
    result['RR_upper_display']=[float(F(x,g)) for x in result['RR_upper_numerators']]
    return result


def certify(output=ROOT/'results/three_state_certificate.json',step_den=10000):
    raw=json.loads(CONTROL.read_text());end=endpoint(raw,step_den)
    if not end['error_set_reached_uniformly'] or end['RR_upper_numerators'][0]>=0:raise ArithmeticError('control did not reach the error set with a certified margin')
    U,entropy=entropy_upper(raw);frozen=frozen_bound();L=F(frozen['full_policy_exponent_lower'])
    if not U<L:raise ArithmeticError('no strict exponent separation')
    result={'model':'three active states on a directed cycle plus one terminal state',
            'sampling':'synchronous; independent fair signs at each state; shared by the learner pair',
            'initial_box':'[0,2]^6, covered uniformly',
            'endpoint':end,'entropy':entropy,'frozen':frozen,
            'ratio_exponent_liminf_lower_exact':str(L-U),
            'ratio_exponent_liminf_lower_display':float(L-U),
            'scope':'one feasible finite control; no global numerical optimality claim',
            'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [CONTROL,ROOT/'certify_cycle.cpp',Path(__file__).resolve()]}}
    atomic_json(output,result)
    print(json.dumps({'terminal_RR_upper':end['RR_upper_display'],'U_upper':float(U),
                      'L_lower':float(L),'strict_gap':float(L-U),'exact_gap':str(L-U)},indent=2),flush=True)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--step-den',type=int,default=10000)
    parser.add_argument('--output',type=Path,default=ROOT/'results/three_state_certificate.json')
    args=parser.parse_args();certify(args.output,args.step_den)
