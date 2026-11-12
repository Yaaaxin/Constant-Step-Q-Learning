"""Check every learner's policy cell along each frozen-policy instanton.

Zeros and minima are computed from the continuous collocation interpolant,
not from a sparsely sampled plot. Passing this check is necessary local
consistency, not a proof of the nonlinear invariant-measure rate.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PPoly

import bias as BI
import pilot as P
import rate as R
from joint_paths import JointPaths
from paired_weight_comparison import RES, PREFIX, load, save


def polynomial_summary(poly, duration):
    critical = poly.derivative().roots(extrapolate=False)
    critical = np.asarray(critical)
    candidates = np.r_[0.0,1.0,critical[(critical>=0)&(critical<=1)]]
    values = poly(candidates)
    index = int(np.argmin(values))
    roots = poly.roots(extrapolate=False)
    roots = sorted(float(x) for x in roots if 0<=x<=1+1e-10)
    # Strictly negative margin, not a roundoff-sized tie at the endpoint.
    negative = bool(values[index] < -1e-7)
    first = next((r for r in roots if r<1-1e-8),None) if negative else None
    return {'initial_gap':float(poly(0)), 'endpoint_gap':float(poly(1)),
            'minimum_gap':float(values[index]),
            'time_of_minimum_before_output':float((candidates[index]-1)*duration),
            'early_switch':first is not None,
            'first_zero_time_before_output':float((first-1)*duration) if first is not None else None,
            'all_zero_times_before_output':[float((r-1)*duration) for r in roots]}


def full_hamiltonian(model,phi,p):
    """Nonlinear max targets evaluated on the frozen path (diagnostic only)."""
    rows,_ = BI.chain('markov')
    n=R.n
    q1=np.tile(P.q_star,(len(phi),1));q2=q1.copy()
    q1[:,R.KEEP]+=phi[:,:n];q2[:,R.KEEP]+=phi[:,n:]
    updates=[]
    for q in [q1,q2]:
        pieces=[]
        for z,k,_,_,_ in rows:
            s2=P.NEXT[z,k]
            v=np.zeros(len(phi)) if P.ABS[s2] else q[:,2*(s2-1):2*s2].max(axis=1)
            pieces.append(P.REW[z,k]+P.GAMMA*v-q[:,z])
        updates.append(np.array(pieces).T)
    p1=p[:,:n]@model.EX.T;p2=p[:,n:]@model.EX.T
    e=p1*updates[0]+model.c*p2*updates[1]
    shift=e.max(axis=1)
    K=np.einsum('no,ozw->nzw',np.exp(e-shift[:,None]),model.b.W)
    return np.log(np.linalg.eigvals(K).real.max(axis=1))+shift


def audit():
    model=JointPaths()
    result={'scope':'all four nonterminal states, both learners; c=2; continuous frozen-policy paths',
            'caution':'cell validity is a necessary local check, not certification of the global nonlinear stationary rate',
            'methods':{}}
    n=2*R.n
    for name in ['RR','variance','rate']:
        path=np.load(RES/(PREFIX+'path_'+name+'.npz'))
        x,y,T,w=path['x'],path['y'],float(path['T'][0]),float(path['weight'])
        H,g=model.derivatives(y[:n].T,y[n:2*n].T)
        dy=T*np.vstack([g[:,n:].T,-g[:,:n].T,np.einsum('ni,ni->n',y[n:2*n].T,g[:,n:])])
        solver=CubicHermiteSpline(x,y.T,dy.T,axis=0)
        transforms=[]
        labels=[]
        baselines=[]
        for learner in range(2):
            for s in P.STATES:
                good=P.idx(s,P.ACTS[P.opt[s-1]])
                bad=P.idx(s,P.ACTS[1-P.opt[s-1]])
                direction=np.zeros(n)
                if good in R.pos:direction[learner*R.n+R.pos[good]]=1
                if bad in R.pos:direction[learner*R.n+R.pos[bad]]=-1
                transforms.append(direction);baselines.append(P.q_star[good]-P.q_star[bad])
                labels.append(f'Q_{"alpha" if learner==0 else "2alpha"}_state{s}')
        matrix=np.array(transforms)
        gap_coefs=np.einsum('kin,ln->kli',solver.c[:,:,:n],matrix)
        gap_coefs[-1]+=np.array(baselines)[:,None]
        probe=np.array([.123,.456,.789])
        direct=solver(probe)[:,:n]@matrix.T+baselines
        interpolated=np.array([PPoly(gap_coefs[:,j,:],x)(probe) for j in range(8)]).T
        interpolation_error=float(abs(direct-interpolated).max())
        assert interpolation_error<1e-10
        margins={label:polynomial_summary(PPoly(gap_coefs[:,j,:],x),T)
                 for j,label in enumerate(labels)}
        combined=polynomial_summary(PPoly((1+w)*gap_coefs[:,0,:]-w*gap_coefs[:,4,:],x),T)
        dense=np.linspace(0,1,3001)
        yy=solver(dense)
        hh=full_hamiltonian(model,yy[:,:n],yy[:,n:2*n])
        output=(1+w)*(yy[:,:n]@matrix[0])+(-w)*(yy[:,:n]@matrix[4])+P.gaps[0]
        entry={'w':w,'duration':T,'margins':margins,
               'gap_interpolation_max_abs_error':interpolation_error,
               'any_early_switch':any(m['early_switch'] for m in margins.values()),
               'combined_gap':combined,
               'max_abs_frozen_H':float(abs(H).max()),
               'max_abs_nonlinear_H_on_frozen_path':float(abs(hh).max()),
               'output_gap_at_endpoint':float(output[-1])}
        # A projection of the continuous path sufficient to reproduce the plot.
        plot_x=np.unique(np.r_[np.linspace(max(0,1-100/T),1,1201),0])
        plot_y=solver(plot_x)
        gaps=plot_y[:,:n]@matrix.T+baselines
        target=RES/(PREFIX+'path_'+name+'.csv')
        with target.open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['time_before_output',*labels,'combined_state1_gap'])
            for ti,gi in zip((plot_x-1)*T,gaps):
                writer.writerow([ti,*gi,(1+w)*gi[0]-w*gi[4]])
        result['methods'][name]=entry
        print(name,'early_switch',entry['any_early_switch'],
              'endpoint gaps',margins['Q_alpha_state1']['endpoint_gap'],margins['Q_2alpha_state1']['endpoint_gap'],flush=True)
    save('audit',result)
    return result


if __name__=='__main__':
    audit()
