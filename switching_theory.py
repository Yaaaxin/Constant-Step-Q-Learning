"""Rational checks and deterministic cross-checks for GENERAL_C.md and TWO_STATE.md.

The probabilistic conclusions use the written change-of-measure proof in SEPARATION.md.
This module certifies algebra and supplies independently integrated witnesses.
"""
import argparse
from fractions import Fraction as F
import json
import math

import numpy as np
from scipy.integrate import quad, solve_ivp

from result_io import atomic_json, display_safely
from separation_check import Interval


def _first_root(polynomial, iterations=80):
    """Bracket the first zero of a polynomial with one interior minimum, using rational signs."""
    left=F(0);right=None
    assert polynomial(left)>0
    for j in range(1,100):
        candidate=1-F(1,2**j)
        if polynomial(candidate)<0:
            right=candidate
            break
    if right is None:
        raise ArithmeticError("no negative witness before the root at one")
    for _ in range(iterations):
        mid=(left+right)/2
        if polynomial(mid)>0:
            left=mid
        else:
            right=mid
    return Interval(left,right)


def general_c_certificate(c):
    """An explicit, rational sufficient region for any rational c>1.

    Analytic positivity of the memory coefficient holds for EVERY real c>1; see GENERAL_C.md.
    For rational c=p/q, substituting y=z^(1/q) makes root isolation polynomial and exact.
    """
    c=F(c)
    if not 1<c<=100 or c.numerator>200 or c.denominator>100:
        raise ValueError("certificate implementation: 1<c<=100, numerator<=200, denominator<=100")
    p,q=c.numerator,c.denominator
    k1=(c+1)/(c-1);l1=2/(c-1)
    kc=2*c/(c-1);lc=(c+1)/(c-1)
    e1_y=_first_root(lambda y:1-k1*y**q+l1*y**p)
    ec_y=_first_root(lambda y:1-kc*y**q+lc*y**p)
    e1=e1_y**q;vc=ec_y**p;ratio=(c-1)/(c+1)
    d1=F(1,2)*(1-e1)*(e1-ratio)
    dc=F(1,2)*(1-vc)*(vc+ratio)
    j=(dc-c*d1)/(c-1)
    assert j.lo>0
    # Use a short rational lower bound, without pretending that rounded displays are certified.
    j_lower=F((j.lo*10**8).numerator//(j.lo*10**8).denominator,10**8)
    assert 0<j_lower<=j.lo
    k=j_lower/2
    # The universal reference-path bound -1<=P_b<=1 avoids a numerical extrema search.
    weight_norm=(c+1)/(c-1)
    remainder=weight_norm*(2*k+1)
    epsilon_max=min(F(1,1)/(2*k),k/(2*remainder))
    gamma_max=epsilon_max/(1+epsilon_max)
    assert k*epsilon_max<1
    fourth=(2*(c+1)/(c-1))**4*sum(
        (F((-1)**i*math.comb(4,i),1)/(4+i*(c-1)) for i in range(5)),F(0))
    assert fourth>0
    entropy_extra=fourth/9  # |r*u|<=1/2: fourth-order entropy remainder <= (r*u)^4/9
    r2_over_gamma=(c+1)*k/(2*c*entropy_extra)
    gain=(c+1)*k/(2*c)
    return {"c":str(c),"arithmetic":"rational root brackets; exact fractions except displayed intervals",
            "entry_z_slow":e1.approx(),"entry_z_fast":(ec_y**q).approx(),
            "D_slow":d1.approx(),"D_fast":dc.approx(),"J_interval":j.approx(),
            "J_lower":str(j_lower),"k":str(k),"gamma_max":float(gamma_max),
            "gamma_max_exact":str(gamma_max),"r_squared_cap":"1/16",
            "r_squared_over_gamma_max":float(r2_over_gamma),
            "r_squared_over_gamma_max_exact":str(r2_over_gamma),
            "exponent_gain_over_gamma_r_squared":float(gain),
            "exponent_gain_over_gamma_r_squared_exact":str(gain),
            "fourth_control_integral_upper_coefficient":str(fourth),
            "matched_plain_step_over_alpha":str(c/(c+1)),
            "claim":"for fixed parameters in the stated region, liminf alpha*log(p_RR_real/p_reference) >= gain*gamma*r^2",
            "reference":["RR_frozen","real_plain_step_calpha/(c+1)"],
            "scope":"algebraic constants; analytic all-real-c sign proof in GENERAL_C.md"}


def _controlled_scalar(gamma,eta,*,horizon=24.,c=2.,rtol=2e-12):
    """Independent integration in tau=(1-gamma)t, avoiding a stiff clock near gamma=1."""
    a=1-gamma;epsilon=gamma/a
    amplitude=2*(c+1)/(c-1)
    def rhs(tau,g):
        z=np.exp(tau)
        return np.array([1.,c])*(1-amplitude*eta*(z-z**c)-g+epsilon*np.maximum(-g,0))
    sol=solve_ivp(rhs,(-horizon,0),[1.,1.],method="DOP853",rtol=rtol,
                  atol=rtol/100,max_step=.02,dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    g=sol.y[:,-1]
    return {"g_slow":float(g[0]),"g_fast":float(g[1]),
            "RR":float((c*g[0]-g[1])/(c-1)),"tau_horizon":horizon,
            "max_step_tau":.02,"rtol":rtol}


def general_c_crosscheck(c,gamma,r):
    cert=general_c_certificate(c);c=float(F(c));k=float(F(cert["k"]))
    if not 0<gamma<=cert["gamma_max"] or not 0<r*r<=min(1/16,cert["r_squared_over_gamma_max"]*gamma):
        raise ValueError("test point outside the certified sufficient region")
    a=1-gamma;epsilon=gamma/a;eta=1-k*epsilon
    ode=_controlled_scalar(gamma,eta,c=c)
    norm=(c+1)/(c-1);analytic_endpoint=-k*epsilon+norm*(2*k+1)*epsilon**2
    base=a*(c+1)/c*r*r
    extra=float(F(cert["fourth_control_integral_upper_coefficient"]))/9*r**4
    cost=base*eta**2+extra
    gain=cert["exponent_gain_over_gamma_r_squared"]*gamma*r*r
    assert ode["RR"]<0 and ode["RR"]<=analytic_endpoint+1e-9
    assert base-cost>=gain-1e-14
    return {"c":c,"gamma":gamma,"r":r,"eta":eta,"ode":ode,
            "analytic_endpoint_upper":analytic_endpoint,"frozen_exponent_lower":base,
            "control_cost_upper":cost,"guaranteed_ratio_liminf":gain}


def two_state_certificate():
    """Independent reward noise on a deterministic two-state A cycle, synchronous updates.

    gamma=7/8, eta=24/25. The controlled mean path is symmetric, but the stochastic chain
    has independent noise at the two states and four coordinates for the coupled pair.
    """
    gamma=F(7,8);a=1-gamma;eta=F(24,25);kappa=8
    ends=[];rows=[]
    for b in (1,2):
        p1=-6*eta*b/F(1+b);p2=6*eta*b/F(2+b)
        positive=lambda z:1+p1*z+p2*z*z
        entry=_first_root(positive)
        negative_particular=lambda z:F(1,kappa)-6*eta*b*z/F(1+b*kappa)+6*eta*b*z*z/F(2+b*kappa)
        coefficient=-negative_particular(entry)*entry**(b*kappa)
        assert coefficient.lo>0
        forcing=1-6*eta*entry+6*eta*entry**2
        assert forcing.hi<0
        def negative(z):
            z=Interval.cast(z)
            return negative_particular(z)+coefficient/(z**(b*kappa))
        lo,hi=F(4,5),F(1)
        assert negative(lo).hi<0 and negative(hi).lo>0
        assert 1-6*eta*lo+6*eta*lo**2>0
        # Root enclosure remains rational even though entry is algebraic.
        for _ in range(60):
            mid=(lo+hi)/2;value=negative(mid)
            if value.hi<0:
                lo=mid
            elif value.lo>0:
                hi=mid
            else:
                break
        ret=Interval(lo,hi)
        assert hi-lo<F(1,10**12)
        end=(1-eta)-positive(ret)*ret**b
        ends.append(end)
        rows.append({"speed":b,"entry_z":entry.approx(),"return_z":ret.approx(),"terminal_gap":end.approx()})
    output=2*ends[0]-ends[1]
    assert output.hi<F(-13,10000)
    # a*T=12, T=96. Bound tail omission, and every coordinate in the initial unit ball.
    assert sum((F(12)**j/F(math.factorial(j)) for j in range(31)),F(0))>10**5
    finite_start=18*eta/F(10**5);initial=F(3,10**5)
    endpoint=output.hi+finite_start+initial
    assert endpoint<F(-11,10000)
    d=F(3,2)*a*eta
    per_state_cost=F(3,2)*a*eta**2*(1+d*d/(6*(1-d*d)))
    cost=2*per_state_cost  # TWO independent reward streams: entropy costs add.
    lower=F(3,2)*(1-gamma*gamma)
    assert cost<lower
    return {"model":"two states, A swaps states, B terminates at .5, independent binary A rewards, synchronous Q-learning",
            "gamma":float(gamma),"eta":float(eta),"A_reward_mean":.51*float(a),
            "A_rewards":[.51*float(a)-.01,.51*float(a)+.01],
            "optimal_Q_A":.51,"B_value":.5,"paths":rows,
            "infinite_control_RR_endpoint":output.approx(),"T":96,
            "finite_start_output_error_upper":float(finite_start),"initial_ball_output_error_upper":float(initial),
            "certified_terminal_RR_upper":float(endpoint),
            "control_cost_upper":float(cost),"control_cost_upper_exact":str(cost),
            "frozen_full_policy_exponent_lower":float(lower),"frozen_full_policy_exponent_lower_exact":str(lower),
            "stationary_full_policy_ratio_liminf_lower":float(lower-cost),
            "stationary_full_policy_ratio_liminf_lower_exact":str(lower-cost),
            "scope":"rational endpoint and entropy certificate; stationary proof in TWO_STATE.md"}


def two_state_crosscheck():
    """Four-coordinate mean dynamics, not a scalar integration copied to both states."""
    gamma=7/8;a=1-gamma;eta=24/25;T=96.
    def mean(t):
        z=np.exp(a*t)
        return -6*a*eta*z*(1-z)
    def rhs(t,g):
        # Order: slow state0/state1, fast state0/state1. Evaluate all targets at old g.
        x=g.reshape(2,2)
        drift=a+mean(t)-x+gamma*np.maximum(x[:,::-1],0)
        return (np.array([1.,2.])[:,None]*drift).ravel()
    out=[]
    for initial in ([1.,1.,1.,1.],[0.,2.,2.,0.],[2.,0.,0.,2.]):
        sol=solve_ivp(rhs,(-T,0),initial,method="DOP853",rtol=1e-11,atol=1e-13,max_step=.04)
        if not sol.success:
            raise RuntimeError(sol.message)
        x=sol.y[:,-1].reshape(2,2);h=2*x[0]-x[1]
        out.append({"initial":initial,"terminal_states":x.tolist(),"RR_gaps":h.tolist()})
    entropy=lambda t:((1+mean(t))*np.log1p(mean(t))+(1-mean(t))*np.log1p(-mean(t)))/2
    cost=2*quad(entropy,-T,0,epsabs=1e-12,epsrel=1e-12)[0]
    return {"true_binary_entropy_cost_two_streams":cost,"paths":out}


def run_checks():
    certificates=[];checks=[]
    for c in ("6/5","3/2","2","3","5"):
        cert=general_c_certificate(c);certificates.append(cert)
        gamma=.8*cert["gamma_max"]
        r2=min(1/32,.5*cert["r_squared_over_gamma_max"]*gamma)
        checks.append(general_c_crosscheck(c,gamma,math.sqrt(r2)))
    return {"general_c_certificates":certificates,"general_c_ode_checks":checks,
            "two_state_certificate":two_state_certificate(),"two_state_ode":two_state_crosscheck()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/switching_theory.json")
    options=parser.parse_args();result=run_checks();atomic_json(options.output,result)
    for row in result["general_c_certificates"]:
        print(f"c={row['c']}: J>={row['J_lower']}, gamma<={row['gamma_max']:.6g}, gain coefficient={row['exponent_gain_over_gamma_r_squared']:.6g}")
    row=result["two_state_certificate"]
    print(f"two states: terminal upper={row['certified_terminal_RR_upper']:.9f}, U={row['control_cost_upper']:.9f}, L={row['frozen_full_policy_exponent_lower']:.9f}, ratio gain={row['stationary_full_policy_ratio_liminf_lower']:.9f}")
    print(f"Saved {options.output}")


if __name__=="__main__":
    display_safely(main)
