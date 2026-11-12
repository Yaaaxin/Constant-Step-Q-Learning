"""Independent checks for the general-c proof and the four-dimensional two-state transfer."""
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.linalg import block_diag, solve_discrete_lyapunov
from scipy.optimize import brentq

from paired_separation import build_native
from paired_two_state import frozen_variance
from switching_theory import (general_c_certificate,general_c_crosscheck,
                              two_state_certificate,two_state_crosscheck)

ROOT=Path(__file__).resolve().parent


class GeneralRatioProofChecks(unittest.TestCase):
    def test_memory_coefficient_against_independent_quadrature(self):
        for ratio in ("6/5","3/2","2","3","5"):
            cert=general_c_certificate(ratio);c=float(F(ratio))
            def p(z,fast):
                if z==0:return 1.
                return 1-z+(c+1 if fast else 2)*z*np.expm1((c-1)*np.log(z))/(c-1)
            e1=brentq(lambda z:p(z,False),1e-12,1-1e-10)
            ec=brentq(lambda z:p(z,True),1e-12,1-1e-10)
            d1=quad(lambda z:-p(z,False),e1,1,epsabs=1e-13)[0]
            dc=c*quad(lambda z:-z**(c-1)*p(z,True),ec,1,epsabs=1e-13)[0]
            j=(dc-c*d1)/(c-1)
            self.assertLess(abs(j-float(F(cert["J_lower"]))),1.0001e-8)
            self.assertLessEqual(cert["J_interval"][0]-2e-12,j)
            self.assertGreaterEqual(cert["J_interval"][1]+2e-12,j)
            if ratio=="2":self.assertAlmostEqual(j,37/324,places=13)

    def test_global_identity_and_closed_lower_bound(self):
        for c in (1.01,1.2,2.,5.,20.):
            z=np.linspace(.001,.999,500)
            p1=1-(c+1)/(c-1)*z+2/(c-1)*z**c
            pc=1-2*c/(c-1)*z+(c+1)/(c-1)*z**c
            identity=(1-z**(c-1))*(1-(c+1)/(c-1)*(z-z**c))
            np.testing.assert_allclose(p1-z**(c-1)*pc,identity,atol=2e-13,rtol=2e-12)
            self.assertTrue((identity>0).all())
            q=(c+1)/c*c**(-1/(c-1));z0=c/(c+1)
            lower=c/(c-1)*(1-q)*((1-z0)-(1-z0**c)/c)
            self.assertGreater(lower,0)
            self.assertLess(1-(c+1)/(c-1)*z0+2/(c-1)*z0**c,0)

    def test_explicit_region_and_singular_boundary(self):
        for c in ("6/5","3"):
            cert=general_c_certificate(c);gamma=.6*cert["gamma_max"]
            r=np.sqrt(.4*cert["r_squared_over_gamma_max"]*gamma)
            row=general_c_crosscheck(c,gamma,r)
            self.assertLess(row["ode"]["RR"],0)
            self.assertGreater(row["guaranteed_ratio_liminf"],0)
        with self.assertRaises(ValueError):general_c_certificate("1")


class TwoStateProofChecks(unittest.TestCase):
    def test_endpoint_from_asymmetric_initial_points_and_entropy(self):
        cert=two_state_certificate();ode=two_state_crosscheck()
        self.assertLess(cert["certified_terminal_RR_upper"],-.0011)
        self.assertGreater(cert["stationary_full_policy_ratio_liminf_lower"],.004)
        self.assertLess(ode["true_binary_entropy_cost_two_streams"],cert["control_cost_upper"])
        for row in ode["paths"]:
            self.assertTrue((np.array(row["RR_gaps"])<cert["certified_terminal_RR_upper"]).all())

    def test_frozen_variance_against_full_matrix_lyapunov(self):
        gamma=7/8;A=np.array([[1.,-gamma],[-gamma,1.]])
        for alpha in (.15,.05,.001):
            B=block_diag(np.eye(2)-alpha*A,np.eye(2)-2*alpha*A)
            D=np.vstack((alpha*np.eye(2),2*alpha*np.eye(2)))
            S=solve_discrete_lyapunov(B,D@D.T)
            R=np.hstack((2*np.eye(2),-np.eye(2)))
            rr=R@S@R.T
            beta=2*alpha/3
            plain=solve_discrete_lyapunov(np.eye(2)-beta*A,beta**2*np.eye(2))
            formula=frozen_variance(alpha)
            self.assertAlmostEqual(formula["RR_state0"],rr[0,0],places=12)
            self.assertAlmostEqual(formula["plain_matched_state0"],plain[0,0],places=12)
            if alpha==.001:
                np.testing.assert_allclose(rr/alpha,np.linalg.inv(A)/3,rtol=.002,atol=.001)
                np.testing.assert_allclose(rr,plain,rtol=.002,atol=1e-6)


class TwoStateNativeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.directory=Path(cls.temp.name)
        cls.executable=build_native(cls.directory/"simulate",source=ROOT/"two_state_sim.cpp")

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def native(self,*args):
        output=self.directory/"raw.json"
        subprocess.run([str(self.executable),"--runs","8","--steps","500","--burn","50", "--thin","3",
                        "--alphas",".15,.05","--output",str(output),*args],check=True)
        return json.loads(output.read_text())

    def test_independent_original_q_updates_use_old_targets(self):
        raw=self.native("--trace","400","--initial","-.5")
        q=np.full((2,6,2),.5-.005);steps=np.array([1,2,1,2,2/3,2/3])[:,None]
        asymmetric=False
        for row in raw["trace"]:
            word=int(row["word_hex"],16)
            z=np.array([1 if word&1 else -1,1 if word&2 else -1])
            for j,alpha in enumerate((.15,.05)):
                old=q[j].copy();targets=np.maximum(old[:,::-1],.5)
                targets[[2,3,5]]=old[[2,3,5],::-1]
                q[j]+=alpha*steps*(.06375+.01*z+.875*targets-old)
            np.testing.assert_allclose(100*(q-.5),row["states"],rtol=4e-12,atol=4e-12)
            asymmetric|=bool(np.max(np.abs(q[:,:,0]-q[:,:,1]))>1e-4)
        self.assertTrue(asymmetric)

    def test_gamma_zero_and_full_policy_union(self):
        trace=self.native("--gamma","0","--trace","40","--initial","-.5")
        for row in trace["trace"]:
            states=np.array(row["states"])
            for real,frozen in ((0,2),(1,3),(4,5)):
                np.testing.assert_array_equal(states[:,real],states[:,frozen])
        raw=self.native("--gamma","0","--threads","1")
        for run in raw["records"]:
            for row in run:
                counts=row["counts"]
                self.assertEqual(counts[0],counts[1]);self.assertEqual(counts[2],counts[3])
                for k in range(4):self.assertGreaterEqual(counts[k],counts[k+4])
        one=self.native("--threads","1");two=self.native("--threads","2")
        self.assertEqual(one["records"],two["records"])


if __name__=="__main__":unittest.main()
