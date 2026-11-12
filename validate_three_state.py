"""Focused independent checks of the new model, adjoint and integer certificate.

No Monte Carlo simulation or pre-existing numerical test suite is rerun.
"""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_discrete_lyapunov

import certify_three_state as cert
import three_state_separation as search
from result_io import atomic_json

ROOT=Path(__file__).resolve().parent
REPORT={}


def rounded_fraction(q):
    if q>=0:return (2*q.numerator+q.denominator)//(2*q.denominator)
    return -rounded_fraction(-q)


def rational_reference(raw,K=100):
    """Arbitrary-precision Fraction implementation, independent of signed C++ division."""
    G=10**15;y=[G]*6;rad=[G,G]
    for row in raw['mean_numerators']:
        m=[F(x,raw['mean_denominator']) for x in row]
        for _ in range(K//10):
            prev=y.copy()
            for b in (1,2):
                for j in range(3):
                    i=3*(b-1)+j;nxt=3*(b-1)+(j+1)%3
                    drift=b*(F(1,20)+m[j]-F(prev[i],G)+F(19,20)*max(F(prev[nxt],G),0))
                    y[i]=prev[i]+rounded_fraction(F(G,K)*drift)
                jump=max(abs(y[3*(b-1)+j]-prev[3*(b-1)+j]) for j in range(3))
                x=F(20*K,20*K+b)*rad[b-1]
                q=F(39*b*jump,40*K)
                rad[b-1]=-(-x.numerator//x.denominator)+1-(-q.numerator//q.denominator)
    return y,rad


class ThreeStateValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=json.loads(cert.CONTROL.read_text())
        cls.means=np.asarray(cls.raw['mean_numerators'],dtype=float)/cls.raw['mean_denominator']
        cls.result=cert.certify()

    def test_adjoint_across_max_switches(self):
        n=120;grid=np.arange(n)[:,None];j=np.arange(3)[None,:]
        u=(-.18+.04*np.sin(grid/9+j)).ravel()
        val,grad,end=search.evaluate(u,20,.5,dt=.1)
        rng=np.random.default_rng(1203);errors=[]
        for _ in range(4):
            direction=rng.normal(size=u.size);direction/=np.linalg.norm(direction)
            h=1e-6
            fd=(search.evaluate(u+h*direction,20,.5,dt=.1)[0]-
                search.evaluate(u-h*direction,20,.5,dt=.1)[0])/(2*h)
            exact=grad@direction;errors.append(abs(fd-exact))
            self.assertLess(abs(fd-exact),2e-7)
        self.assertLess(end.min(),0)
        REPORT['directional_gradient_max_abs_error']=max(errors)

    def test_integer_engine_against_arbitrary_precision(self):
        cpp=cert.endpoint(self.raw,step_den=100)
        y,rad=rational_reference(self.raw,100)
        self.assertEqual(y,cpp['point']);self.assertEqual(rad,cpp['radius'])
        REPORT['independent_fraction_replay']={'steps':24000,'all_points_and_radii_identical':True}

    def test_entropy_bound_against_high_precision_logs(self):
        mp.mp.dps=70;value=mp.mpf(0);den=self.raw['mean_denominator']
        for row in self.raw['mean_numerators']:
            for numerator in row:
                m=mp.mpf(numerator)/den
                value+=((1+m)*mp.log1p(m)+(1-m)*mp.log1p(-m))/2
        value/=10
        U=F(self.result['entropy']['cost_upper']);upper=mp.mpf(U.numerator)/U.denominator
        self.assertGreater(upper,value);self.assertLess(upper-value,mp.mpf('1e-11'))
        REPORT['entropy_direct_log_sum']=str(value)
        REPORT['entropy_certificate_excess']=str(upper-value)

    def test_frozen_leading_covariance_from_discrete_chain(self):
        p=np.array([[0,1,0],[0,0,1],[1,0,0.]])
        m=np.eye(3)-.95*p;big=np.block([[m,np.zeros((3,3))],[np.zeros((3,3)),2*m]])
        B=np.vstack([np.eye(3),2*np.eye(3)])
        expected=np.array([[float(F(x)) for x in row] for row in self.result['frozen']['leading_pair_covariance']])
        errors=[]
        for alpha in (.02,.01,.005):
            cov=solve_discrete_lyapunov(np.eye(6)-alpha*big,alpha**2*(B@B.T))/alpha
            errors.append(float(np.linalg.norm(cov-expected,np.inf)))
        self.assertLess(errors[-1],errors[0]/3)
        self.assertLess(errors[-1]/np.linalg.norm(expected,np.inf),.002)
        REPORT['discrete_covariance_convergence_errors']=errors

    def test_original_Q_replays_inside_uniform_enclosure(self):
        result=self.result['endpoint'];G=result['grid']
        point=np.array(result['point'])/G
        radius=np.repeat(np.array(result['radius'])/G,3)
        out=[]
        for initial in ([1]*6,[2,2,2,0,0,0],[0,0,0,2,2,2],[0,2,0,2,0,2]):
            def rhs(t,q):
                index=min(max(int((t+240)*10),0),2399)
                x=q.reshape(2,3)
                target=.0255+.01*self.means[index]+.95*np.maximum(np.roll(x,-1,axis=1),.5)
                return (np.array([1.,2.])[:,None]*(target-x)).ravel()
            sol=solve_ivp(rhs,(-240,0),.5+.01*np.array(initial),method='DOP853',
                          rtol=5e-12,atol=2e-14,max_step=1/30)
            self.assertTrue(sol.success)
            gap=(sol.y[:,-1]-.5)*100
            self.assertTrue(np.all(np.abs(gap-point)<=radius+2e-7))
            h=2*gap[:3]-gap[3:]
            self.assertLess(h[0],0);self.assertGreater(min(h[1:]),0)
            out.append({'initial_normalized':initial,'terminal_normalized':gap.tolist(),'RR_gaps':h.tolist()})
        self.assertLess(F(result['RR_upper_exact'][0]),0)
        self.assertGreater(min(F(x) for x in result['RR_lower_exact'][1:]),0)
        self.assertGreater(F(self.result['ratio_exponent_liminf_lower_exact']),F(538,10000))
        self.assertGreater(np.linalg.norm(self.means[:,0]-self.means[:,1]),.1)
        REPORT['independent_original_Q_ODE_replays']=out


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ThreeStateValidation)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    REPORT['tests_run']=result.testsRun;REPORT['passed']=result.wasSuccessful()
    atomic_json(ROOT/'results/three_state_validation.json',REPORT)
    raise SystemExit(0 if result.wasSuccessful() else 1)
