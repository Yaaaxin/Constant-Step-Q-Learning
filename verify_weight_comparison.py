"""Verification of the new numerical derivatives and compiled simulator.

The replay deliberately starts with a wrong greedy action and covers terminal
rewards, resets, and all 15 transition outcomes. No simulation statistics are
treated as independent time samples.
"""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import pilot as P
import paired_weight_comparison as C
from joint_paths import verify_derivatives
from audit_weight_paths import polynomial_summary,full_hamiltonian,JointPaths
from scipy.interpolate import PPoly
import rate as R


def verify_replay():
    exe=C.build_simulator()
    with tempfile.TemporaryDirectory() as directory:
        config,raw=Path(directory)/'config.txt',Path(directory)/'runs.jsonl'
        C.simulation_config(config,[0,1,.638,.72],[.2],1,512,0,1,20261112,1)
        values=config.read_text().split()
        start=10+1+4
        values[start+1]=str(float(P.q_star[0]-20))
        config.write_text(' '.join(values)+'\n')
        result=subprocess.run([str(exe),str(config),str(raw),'--trace'],
                              capture_output=True,text=True,check=True)
        initial=np.array([float(x) for x in values[start:start+8]])
        qs={key:initial.copy() for key in ['qa','qb','la','lb']}
        max_error=0.;transitions=set();switches=0
        expected_counts=np.zeros(4,int)
        expected_linear=np.zeros(4,int)
        for line in result.stderr.splitlines():
            row=json.loads(line)
            s,x,k,s2=[row[z] for z in ['s','x','k','s2']]
            assert x//2==s-1 and P.NEXT[x,k]==s2
            transitions.add((x,k))
            for name,q in qs.items():
                if P.ABS[s2]:
                    value=0.
                else:
                    pi,base=P.opt[s2-1],2*(s2-1)
                    value=q[base+pi] if name.startswith('l') else max(q[base],q[base+1])
                    switches+=int(q[base+pi]<q[base+1-pi])
                step=.4 if name.endswith('b') else .2
                q[x]+=step*(P.REW[x,k]+P.GAMMA*value-q[x])
                max_error=max(max_error,float(np.max(abs(q-row[name]))))
            for i,w in enumerate([0,1,.638,.72]):
                a,b=qs['qa'][1]-qs['qa'][0],qs['qb'][1]-qs['qb'][0]
                l,m=qs['la'][1]-qs['la'][0],qs['lb'][1]-qs['lb'][0]
                expected_counts[i]+=a+w*(a-b)<0
                expected_linear[i]+=l+w*(l-m)<0
        assert max_error<1e-10 and len(transitions)==15 and switches>0
        recorded=json.loads(raw.read_text())
        assert recorded['real_count']==expected_counts.tolist()
        assert recorded['linear_count']==expected_linear.tolist()
        # Thread count must not affect random streams or results.
        C.simulation_config(config,[0,1,.638,.72],[.2],8,2000,100,1,20261112,1)
        subprocess.run([str(exe),str(config),str(raw)],check=True)
        serial=raw.read_bytes()
        C.simulation_config(config,[0,1,.638,.72],[.2],8,2000,100,1,20261112,4)
        subprocess.run([str(exe),str(config),str(raw)],check=True)
        assert serial==raw.read_bytes()
        return {'replayed_steps':512,'all_transition_outcomes_covered':len(transitions),
                'nonoptimal_bootstrap_visits':switches,'max_abs_Q_error':max_error,
                'paired_event_counts_match':True,'thread_count_invariance':True}


if __name__=='__main__':
    dip=polynomial_summary(PPoly(np.array([[0.],[1.],[-1.],[.24]]),[0.,1.]),10.)
    tie=polynomial_summary(PPoly(np.array([[-1.],[1.]]),[0.,1.]),10.)
    assert dip['early_switch'] and abs(dip['minimum_gap']+.01)<1e-12
    assert abs(dip['first_zero_time_before_output']+6)<1e-12
    assert not tie['early_switch']
    model=JointPaths()
    rng=np.random.default_rng(71)
    phi=np.zeros((4,2*R.n));p=rng.normal(scale=.01,size=phi.shape)
    hf,_=model.derivatives(phi,p)
    assert np.max(abs(hf-full_hamiltonian(model,phi,p)))<1e-12
    result={'derivatives':verify_derivatives(),'simulation_replay':verify_replay(),
            'path_audit':{'interior_negative_margin_detected':True,'endpoint_tie_not_a_switch':True,
                          'nonlinear_and_frozen_H_match_at_q_star':True}}
    C.save('verification',result)
    print(json.dumps(result,indent=2))
