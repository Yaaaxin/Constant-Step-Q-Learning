"""Direct-control search on a three-state deterministic cycle, with independent signs.

The forward/adjoint method extends phase_direct.py. Search results are numerical
candidates; certify_three_state.py separately validates the quantized control.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import subprocess
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize

import phase_direct
from result_io import atomic_json

ROOT=Path(__file__).resolve().parent
GAMMA=19/20
A=1-GAMMA
T=240
DT=1/10
N=2400
MEAN_DEN=10**9


def backend():
    source=ROOT/'cycle_direct.cpp';library=ROOT/'tmp/cycle_direct.so'
    library.parent.mkdir(exist_ok=True)
    if not library.exists() or library.stat().st_mtime<source.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(library)],check=True)
    lib=ctypes.CDLL(str(library));fun=lib.cycle_objective
    ptr=ctypes.POINTER(ctypes.c_double)
    fun.argtypes=[ctypes.c_int,ctypes.c_double,ctypes.c_double,ptr,
                  ctypes.c_double,ctypes.c_double,ctypes.c_int,ptr,ptr]
    fun.restype=ctypes.c_double
    return lib,fun


def evaluate(u,penalty,margin,frozen=False,dt=DT):
    u=np.ascontiguousarray(u,dtype=np.float64).reshape(-1)
    grad=np.empty_like(u);end=np.empty(6)
    value=FUN(len(u)//3,dt,GAMMA,u.ctypes.data_as(PTR),penalty,margin,int(frozen),
              grad.ctypes.data_as(PTR),end.ctypes.data_as(PTR))
    return value,grad,end


def initial_controls():
    # Existing one-state frozen-control initializer, copied to all three noise channels.
    symmetric=A*phase_direct.frozen_control(2,1,A*T,N,scale=.92)
    yield 'existing_frozen_shape_symmetric',np.repeat(symmetric[:,None],3,axis=1)
    # The matrix version excites three independent channels and targets only state 0.
    p=np.roll(np.eye(3),1,axis=1);m=np.eye(3)-GAMMA*p
    age=T-(np.arange(N)+.5)*DT
    kernel=np.array([2*(expm(-m*t)-expm(-2*m*t))[0] for t in age])
    big=np.block([[m,np.zeros((3,3))],[np.zeros((3,3)),2*m]])
    b=np.vstack([np.eye(3),2*np.eye(3)]);h=np.hstack([2*np.eye(3),-np.eye(3)])
    covariance=solve_continuous_lyapunov(big,b@b.T)
    variance=(h@covariance@h.T)[0,0]
    yield 'matrix_frozen_control',-1.06*kernel/variance


def replay(u,initial=None):
    u=np.asarray(u).reshape(-1,3);n=len(u);dt=T/n
    def rhs(t,g):
        index=min(max(int((t+T)/dt),0),n-1)
        x=g.reshape(2,3)
        return ((A+u[index]-x+GAMMA*np.maximum(np.roll(x,-1,axis=1),0))*np.array([1.,2.])[:,None]).ravel()
    sol=solve_ivp(rhs,(-T,0),np.ones(6) if initial is None else initial,
                  method='DOP853',rtol=2e-10,atol=2e-12,max_step=dt/3,dense_output=True)
    if not sol.success:raise RuntimeError(sol.message)
    trace=sol.sol(np.linspace(-T,0,1201)).reshape(2,3,-1)
    x=sol.y[:,-1].reshape(2,3)
    return {'terminal':x.tolist(),'RR_gaps':(2*x[0]-x[1]).tolist(),
            'min_constituent_gaps':trace.min(axis=2).tolist(),
            'times':np.linspace(-T,0,1201).tolist(),'gaps':trace.tolist(),
            'rtol':2e-10,'atol':2e-12,'max_step':dt/3}


def search(output):
    records=[];best=None
    for name,start in initial_controls():
        u=start.ravel().copy();started=time.monotonic();stages=[]
        for penalty in (100.,1000.,10000.,100000.):
            def fun(x):
                val,grad,_=evaluate(x,penalty,.025)
                return val,grad
            res=minimize(fun,u,jac=True,method='L-BFGS-B',bounds=[(-.45,.45)]*len(u),
                         options={'maxiter':2500,'maxfun':6000,'maxls':40,'ftol':2e-13,'gtol':1e-8})
            u=res.x
            cost,_,end=evaluate(u,0,0)
            row={'penalty':penalty,'iterations':int(res.nit),'success':bool(res.success),
                 'message':str(res.message),'entropy_cost':cost,'Euler_RR_gaps':(2*end[:3]-end[3:]).tolist()}
            stages.append(row)
            print(name,row,flush=True)
        rounded=np.rint(u.reshape(-1,3)*MEAN_DEN).astype(np.int64)
        cost,_,end=evaluate(rounded/MEAN_DEN,0,0)
        rec={'seed':name,'stages':stages,'rounded_Euler_cost':cost,
             'rounded_Euler_RR_gaps':(2*end[:3]-end[3:]).tolist(),'elapsed_seconds':time.monotonic()-started}
        records.append(rec)
        if best is None or cost<best[0]:best=(cost,rounded.copy(),name)
        atomic_json(output,{'model':'three-state cycle','gamma':'19/20','T':T,'cell_dt':'1/10',
                            'records':records,'scope':'numerical discretized candidates, not global minima'})
    _,means,name=best
    control={'gamma':'19/20','states':3,'speeds':[1,2],'T':T,'cell_dt':'1/10',
             'mean_denominator':MEAN_DEN,'mean_numerators':means.tolist(),'source_seed':name}
    atomic_json(ROOT/'controls/three_state_control.json',control)
    result=json.loads(Path(output).read_text());result['selected_seed']=name
    result['replay']=replay(means/MEAN_DEN)
    result['control_sha256']=hashlib.sha256((ROOT/'controls/three_state_control.json').read_bytes()).hexdigest()
    atomic_json(output,result)
    print('independent replay:',result['replay']['RR_gaps'],flush=True)


LIB,FUN=backend()
PTR=ctypes.POINTER(ctypes.c_double)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['search','replay'])
    parser.add_argument('--output',default=str(ROOT/'results/three_state_search.json'))
    opts=parser.parse_args()
    if opts.command=='search':search(opts.output)
    else:
        c=json.loads((ROOT/'controls/three_state_control.json').read_text())
        atomic_json(opts.output,replay(np.array(c['mean_numerators'])/c['mean_denominator']))
