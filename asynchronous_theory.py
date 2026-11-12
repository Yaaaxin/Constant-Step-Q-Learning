"""Exact random-scan covariance certificate and asynchronous decision-separation witness."""
import argparse
from fractions import Fraction as F
import json

import numpy as np
from scipy.integrate import quad, solve_ivp

from result_io import atomic_json, display_safely
from switching_theory import two_state_certificate


def _matmul(a,b):
    return [[sum((a[i][k]*b[k][j] for k in range(len(b))),F(0))
             for j in range(len(b[0]))] for i in range(len(a))]


def _transpose(a):return [list(row) for row in zip(*a)]


def frozen_coefficients(alpha,c=2):
    """Coefficient matrix K such that frozen paired covariance is K tensor A^{-1}.

    Works with floats or Fractions. Diagonal entries of A must equal one.
    """
    steps=(alpha,c*alpha)
    return [[s*t/(s+t-s*t) for t in steps] for s in steps]


def rr_covariance_coefficient(alpha,c=2):
    K=frozen_coefficients(alpha,c)
    w=(c/(c-1),-1/(c-1))
    # Convert the weights to exact fractions when the input is rational.
    if isinstance(alpha,F):w=(F(c)/(F(c)-1),-F(1)/(F(c)-1))
    return sum((w[i]*K[i][j]*w[j] for i in range(2) for j in range(2)),0)


def matched_step(alpha,c=2):
    """Match the entire frozen state-gap covariance at finite alpha, not just its leading term."""
    k=rr_covariance_coefficient(alpha,c)
    return 2*k/(1+k)


def covariance_certificate(alpha=F(1,20),gamma=F(7,8),c=F(2)):
    alpha,gamma,c=F(alpha),F(gamma),F(c)
    if not 0<alpha<=1/c or not 0<=gamma<1 or not c>1:
        raise ValueError("require 0<alpha<=1/c, 0<=gamma<1, c>1")
    A=[[F(1),-gamma],[-gamma,F(1)]]
    inv=[[F(1)/(1-gamma**2),gamma/(1-gamma**2)],
         [gamma/(1-gamma**2),F(1)/(1-gamma**2)]]
    K=frozen_coefficients(alpha,c)
    assert K[0][0]>0 and K[0][0]*K[1][1]-K[0][1]**2>0
    sigma=[[K[i//2][j//2]*inv[i%2][j%2] for j in range(4)]for i in range(4)]
    for coordinate in range(2):
        B=[[F(i==j) for j in range(4)]for i in range(4)]
        v=[F(0) for _ in range(4)]
        for learner,s in enumerate((alpha,c*alpha)):
            row=2*learner+coordinate
            v[row]=s
            for j in range(2):B[row][2*learner+j]-=s*A[coordinate][j]
        updated=_matmul(_matmul(B,sigma),_transpose(B))
        assert all(updated[i][j]+v[i]*v[j]==sigma[i][j] for i in range(4)for j in range(4))
    coeff=rr_covariance_coefficient(alpha,c);beta=matched_step(alpha,c)
    R=[[F(c)/(c-1) if i==j else -F(1)/(c-1) if i+2==j else F(0)
        for j in range(4)]for i in range(2)]
    rr=_matmul(_matmul(R,sigma),_transpose(R))
    assert all(rr[i][j]==beta/(2-beta)*inv[i][j] for i in range(2)for j in range(2))
    return {"alpha":str(alpha),"c":str(c),"gamma":str(gamma),
            "identity":"B_i Sigma B_i^T + v_i v_i^T = Sigma for EACH coordinate i",
            "identity_residual":"exactly zero (Fractions)",
            "K":[[str(x)for x in row]for row in K],
            "RR_covariance_coefficient":str(coeff),"matched_plain_step":str(beta),
            "matched_plain_step_display":float(beta),
            "RR_state_covariance":[[str(x)for x in row]for row in rr]}


def frozen_variance(alpha,gamma=7/8,c=2):
    k=rr_covariance_coefficient(alpha,c);beta=matched_step(alpha,c)
    diag=1/(1-gamma*gamma)
    return {"RR_state0":k*diag,"plain_covmatched_state0":beta/(2-beta)*diag,
            "plain_leading_state0":(c*alpha/(c+1))/(2-c*alpha/(c+1))*diag}


def control_crosscheck():
    """Random-scan mean dynamics have half the synchronous speed; double the control horizon."""
    gamma=7/8;a=1/8;eta=24/25;T=192.
    def u(t):
        z=np.exp(a*t/2)
        return -6*a*eta*z*(1-z)
    def rhs(t,y):
        g=y.reshape(2,2)
        return (np.array([.5,1.])[:,None]*(a+u(t)-g+gamma*np.maximum(g[:,::-1],0))).ravel()
    paths=[]
    for initial in ([1.,1.,1.,1.],[0.,2.,2.,0.],[2.,0.,0.,2.]):
        sol=solve_ivp(rhs,(-T,0),initial,method="DOP853",rtol=1e-11,atol=1e-13,max_step=.08)
        if not sol.success:raise RuntimeError(sol.message)
        g=sol.y[:,-1].reshape(2,2)
        paths.append({"initial":initial,"terminal_states":g.tolist(),"RR_gaps":(2*g[0]-g[1]).tolist()})
    entropy=lambda t:((1+u(t))*np.log1p(u(t))+(1-u(t))*np.log1p(-u(t)))/2
    cost=quad(entropy,-T,0,epsabs=1e-12,epsrel=1e-12)[0]
    return {"A_update_horizon":T,"entropy_cost":cost,"paths":paths,
            "clock":"one randomly selected A state per step; unselected state does not move"}


def certificate():
    base=two_state_certificate()
    return {"model":"same bounded two-state MDP, IID single-state asynchronous A updates",
            "state_selection":"independent uniform choice of state 0 or 1 at each A update",
            "gamma":7/8,"A_rewards":[.05375,.07375],"B_value":.5,
            "asynchronous_A_update_horizon":192,
            "certified_terminal_RR_upper":base["certified_terminal_RR_upper"],
            "control_cost_upper":base["control_cost_upper"],
            "frozen_full_policy_exponent_lower":base["frozen_full_policy_exponent_lower"],
            "stationary_full_policy_ratio_liminf_lower":base["stationary_full_policy_ratio_liminf_lower"],
            "stationary_full_policy_ratio_liminf_lower_exact":base["stationary_full_policy_ratio_liminf_lower_exact"],
            "covariance_match":"finite-alpha frozen covariances match exactly; true covariances differ beyond every alpha power",
            "references":["frozen RR","real plain step 2alpha/3","real plain step beta(alpha) with exact frozen covariance match"],
            "covariance_identities":[covariance_certificate(alpha)for alpha in (F(1,10),F(1,20),F(1,100))],
            "control_ode":control_crosscheck(),
            "scope":"fraction endpoint/cost and covariance algebra; probability proof in ASYNCHRONOUS.md"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/asynchronous_certificate.json")
    args=parser.parse_args();result=certificate();atomic_json(args.output,result)
    print(f"asynchronous: terminal upper={result['certified_terminal_RR_upper']:.9f}, "
          f"U={result['control_cost_upper']:.9f}, L={result['frozen_full_policy_exponent_lower']:.9f}, "
          f"ratio gain={result['stationary_full_policy_ratio_liminf_lower']:.9f}")
    print(f"Saved {args.output}")


if __name__=="__main__":display_safely(main)
