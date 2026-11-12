"""RR / asymptotic variance / frozen-policy rate: an independent paired comparison.

Run phases in order: rates, predict, simulate, audit, report.
The data-dependent finite-alpha optimum is deliberately NOT used to choose
the three primary weights. Simulation uses an independent, fixed seed.
"""
import argparse
import itertools
import json
import gzip
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, t as student_t

import pilot as P
import rate as R
import rate_markov as RM
import rr as RR
from joint_paths import JointPaths, direction, verify_derivatives

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
PREFIX = 'weight_comparison_'
BASE_COMMIT = 'c89e3949833905c08e1d41fd675b10a1186887d6'
ALPHAS = [.2, .1, .07, .05]


def save(name, data):
    target = RES / (PREFIX + name + '.json')
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(target)


def load(name):
    return json.loads((RES / (PREFIX + name + '.json')).read_text())


def read_runs():
    path=RES/(PREFIX+'runs.jsonl')
    text=path.read_text() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes()).decode()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def snapshot(sol, weight, name):
    np.savez_compressed(RES / (PREFIX + 'path_' + name + '.npz'),
                        x=sol.x, y=sol.y, T=sol.p, weight=weight)


def rates():
    start = time.time()
    check = verify_derivatives()
    model = JointPaths()
    a, b = np.r_[R.D, 0*R.D], np.r_[R.D, -R.D]
    wvar = float(-(a@model.SIG@b)/(b@model.SIG@b))
    cache, solutions = {}, {}

    def calculate(w):
        key = round(float(w), 10)
        if key not in cache:
            guess = None
            if solutions:
                nearest = min(solutions, key=lambda v: abs(v-key))
                old = solutions[nearest]
                guess = old.x, old.y.copy(), old.p[0]
            try:
                I, _, sol = model.instanton(direction(w), -R.GAP, guess=guess, tol=2e-8)
            except RuntimeError:
                I, _, sol = model.instanton(direction(w), -R.GAP, tol=2e-8)
            cache[key], solutions[key] = I, sol
            print(f'rate w={w:.8f}: I={I:.10f}, nodes={len(sol.x)}, elapsed={time.time()-start:.1f}s', flush=True)
        return cache[key]

    calculate(wvar)
    optimum = minimize_scalar(lambda w: -calculate(w), bounds=(.6, .85),
                              method='bounded', options={'xatol': 1e-4})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    weights = {'RR': 1.0, 'variance': wvar, 'rate': float(optimum.x), 'plain': 0.0}
    methods = {}
    for name, w in weights.items():
        I = calculate(w)
        sol = solutions[round(w, 10)]
        D = direction(w)
        c2 = float(D@model.SIG@D)
        H, _ = model.derivatives(sol.y[:2*R.n].T, sol.y[2*R.n:4*R.n].T)
        entry = {'w': w, 'frozen_policy_rate': I, 'leading_variance': c2,
                 'gaussian_rate': R.GAP**2/(2*c2),
                 'nodes': len(sol.x), 'max_abs_H': float(abs(H).max()),
                 'boundary_residual': float(D@sol.y[:2*R.n, -1]+R.GAP),
                 'max_bvp_residual': float(sol.rms_residuals.max())}
        if name != 'plain':
            I_other, _, _ = model.instanton(D, -R.GAP, eps=.01, tol=2e-8,
                                            guess=(sol.x, sol.y, sol.p[0]))
            entry['origin_cutoff_sensitivity'] = abs(I_other-I)
        methods[name] = entry
        snapshot(sol, w, name)
    delta = methods['rate']['frozen_policy_rate']-methods['variance']['frozen_policy_rate']
    out = {'base_commit': BASE_COMMIT, 'ratio': 2.0, 'event': 'wrong greedy action in state 1',
           'model': 'frozen optimal policy; numerical quasipotential, not a nonlinear Q-learning theorem',
           'search_interval': [.6, .85], 'search_note': 'local bounded refinement supported by the existing coarse scan, not a certified global optimum',
           'derivative_verification': check, 'methods': methods,
           'rate_gain_over_variance': delta,
           'exponent_only_variance_to_rate_ratio': {str(a): float(np.exp(delta/a)) for a in ALPHAS+[.03,.02]},
           'evaluations': [{'w': w, 'I': I} for w,I in sorted(cache.items())]}
    save('rates', out)
    return out


def predict():
    start = time.time()
    data, model = load('rates'), JointPaths()
    alphas = ALPHAS+[.04,.03,.02]
    moments = {}
    previous = load('prediction') if (RES/(PREFIX+'prediction.json')).exists() else None
    for alpha in alphas:
        if previous and str(alpha) in previous['moments']:
            row=previous['moments'][str(alpha)]
            mean,cov=np.array(row['mean']),np.array(row['covariance'])
        else:
            mean,cov=RR.exact_joint(alpha)
        moments[alpha]=mean,cov
    Dfull = np.zeros(P.NX)
    Dfull[P.idx(1, 'W')], Dfull[P.idx(1, 'R')] = 1.0,-1.0
    out = previous or {'base_commit': BASE_COMMIT,
           'caution': 'finite-alpha hybrid saddlepoint approximation of the frozen-policy model; not exact nonlinear tail probabilities',
           'methods': {}, 'moments': {str(a): {'mean': m.tolist(),'covariance': c.tolist()} for a,(m,c) in moments.items()}}
    for name, item in data['methods'].items():
        w, c2 = item['w'], item['leading_variance']
        if name in out['methods'] and np.isclose(out['methods'][name]['w'],w,rtol=0,atol=1e-10):
            continue
        D, vf = direction(w), np.r_[(1+w)*Dfull,-w*Dfull]
        if name == 'plain':
            curve = np.array(json.loads((RES/'rate_markov_results.json').read_text())['markov']['curve'])
        elif name == 'RR':
            # Existing curve is independently recomputed at the event below.
            curve = np.array(json.loads((RES/'rr_results.json').read_text())['curve_RR'])
        else:
            curve = model.rate_curve(D, -np.array([.5,1,2,3,4,5,6]), eps=.005)
            if len(curve)!=7:
                raise RuntimeError(f'{name}: missing a required rate-curve level')
        cgf = R.CGF(curve, (c2,0,0))
        rows = {}
        for alpha,(mean,cov) in moments.items():
            k1, k2 = float(vf@mean),float(vf@cov@vf)
            hybrid = RM.hybrid2(alpha,cgf,c2,k1,k2)
            if not 0 < hybrid < 1:
                raise ValueError((name,alpha,hybrid))
            rows[str(alpha)] = {'mean_gap': R.GAP+k1,'variance_gap': k2,
                                'gaussian': float(norm.cdf(-(R.GAP+k1)/np.sqrt(k2))),
                                'hybrid': hybrid}
        out['methods'][name] = {'w': w,'curve': curve.tolist(),'predictions': rows}
        save('prediction',out)
        print(f'predictions {name}: elapsed={time.time()-start:.1f}s',flush=True)
    return out


def simulation_config(path, weights, alphas, runs, steps, burn, every, seed, threads):
    values = [runs,steps,burn,every,seed,threads,P.GAMMA,2.0,len(alphas),len(weights),
              *alphas,*weights,*P.q_star,*P.P1,*P.NEXT.ravel(),*P.REW.ravel(),
              *P.ABS.astype(int),*P.opt]
    path.write_text(' '.join(str(x) for x in values)+'\n')


def build_simulator():
    target = HERE / '.weight_sim'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp',str(HERE/'weight_sim.cpp'),'-o',str(target)],check=True)
    return target


def ci(mean, se, df):
    t = float(student_t.ppf(.975,df))
    return [float(mean-t*se),float(mean+t*se)]


def summarise_simulation(raw, names):
    out = {}
    for alpha in sorted({r['alpha'] for r in raw},reverse=True):
        rows = [r for r in raw if r['alpha']==alpha]
        obs = np.array([r['observations'] for r in rows])
        entry = {'runs':len(rows),'observations_per_run':int(obs[0]),'models':{}}
        for model in ['real','linear']:
            counts = np.array([r[model+'_count'] for r in rows])
            values = counts/obs[:,None]
            mean = values.mean(axis=0)
            se = values.std(axis=0,ddof=1)/np.sqrt(len(rows))
            methods = {n:{'p':float(mean[j]),'se':float(se[j]),
                          'ci95':ci(mean[j],se[j],len(rows)-1),
                          'observed_wrong_samples':int(counts[:,j].sum()),
                          'observed_error_entries':sum(r[model+'_entries'][j] for r in rows),
                          'runs_with_errors':int(np.count_nonzero(counts[:,j]))}
                       for j,n in enumerate(names)}
            pairs = {}
            for base,method in [('variance','rate'),('RR','variance'),('RR','rate')]:
                ib,im = names.index(base),names.index(method)
                diff = values[:,im]-values[:,ib]
                dm,ds = diff.mean(),diff.std(ddof=1)/np.sqrt(len(rows))
                ratio = mean[im]/mean[ib] if mean[ib] else None
                influence = (values[:,im]-ratio*values[:,ib])/mean[ib] if ratio is not None else None
                ratio_se = float(influence.std(ddof=1)/np.sqrt(len(rows))) if influence is not None else None
                pairs[method+'_minus_'+base] = {'difference':float(dm),'se':float(ds),
                   'ci95':ci(dm,ds,len(rows)-1),'probability_ratio':float(ratio) if ratio is not None else None,
                   'ratio_ci95_delta_method':ci(ratio,ratio_se,len(rows)-1) if ratio is not None else None,
                   'note':'paired independent-run Student CI; ratio CI is a delta-method approximation'}
            moments = np.array([r[model+'_moments_sum'] for r in rows])/obs[:,None]
            entry['models'][model] = {'methods':methods,'paired':pairs,'raw_gap_moments':moments.mean(axis=0).tolist()}
        out[str(alpha)] = entry
    return out


def simulate(args):
    data = load('rates')
    names = ['RR','variance','rate','plain']
    weights = [data['methods'][n]['w'] for n in names]
    executable = build_simulator()
    rawpath = RES / (PREFIX+'runs.jsonl')
    start = time.time()
    raw, budgets = [], []
    groups = [([a for a in args.alphas if a>.05],args.runs,args.steps),
              ([a for a in args.alphas if a<=.05],args.rare_runs,args.rare_steps)]
    for index,(alphas,runs,steps) in enumerate(groups):
        if not alphas:
            continue
        config = RES / (PREFIX+f'simulation_config_{index}.txt')
        part = RES / (PREFIX+f'runs_{index}.jsonl')
        seed = args.seed+index
        simulation_config(config,weights,alphas,runs,steps,args.burn,args.every,seed,args.threads)
        subprocess.run([str(executable),str(config),str(part)],check=True)
        raw.extend(json.loads(line) for line in part.read_text().splitlines() if line.strip())
        budgets.append({'alphas':alphas,'runs':runs,'steps':steps,'seed':seed})
        print('simulation group completed',budgets[-1],time.time()-start,'seconds',flush=True)
    rawtext=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in raw)
    rawpath.write_text(rawtext)
    rawpath.with_suffix('.jsonl.gz').write_bytes(gzip.compress(rawtext.encode(),mtime=0))
    out = {'base_commit':BASE_COMMIT,'budgets':budgets,
           'burn':args.burn,'every':args.every,'weights':dict(zip(names,weights)),
           'rng':'std::mt19937_64, independent deterministic seed per (alpha,run)',
           'initialisation':'both learners at q*, then burn-in; one uniform-action trajectory, uniform restart after absorption',
           'sampling':'all weights and both real/linear models share each trajectory; uncertainty over independent runs',
           'wall_seconds':time.time()-start,'results':summarise_simulation(raw,names)}
    save('simulation',out)
    print('simulation completed',out['wall_seconds'],'seconds',flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['rates','predict','simulate'])
    p.add_argument('--alphas',type=float,nargs='+',default=ALPHAS)
    p.add_argument('--runs',type=int,default=512)
    p.add_argument('--steps',type=int,default=3_000_000)
    p.add_argument('--rare-runs',type=int,default=1024)
    p.add_argument('--rare-steps',type=int,default=12_000_000)
    p.add_argument('--burn',type=int,default=100_000)
    p.add_argument('--every',type=int,default=1)
    p.add_argument('--seed',type=int,default=20261112)
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args()
    {'rates':rates,'predict':predict,'simulate':lambda:simulate(args)}[args.phase]()


if __name__=='__main__':
    main()
