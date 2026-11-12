"""Independent checks for random-scan covariance preservation and asynchronous Q updates."""
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.linalg import block_diag

from asynchronous_theory import (certificate,covariance_certificate,frozen_coefficients,
                                  matched_step,rr_covariance_coefficient)
from paired_separation import build_native

ROOT=Path(__file__).resolve().parent


def matrices(alpha,gamma=7/8):
    A=np.array([[1.,-gamma],[-gamma,1.]])
    sigma=np.kron(frozen_coefficients(alpha),np.linalg.inv(A));kernels=[]
    for i in range(2):
        E=np.zeros((2,2));E[i,i]=1.
        B=block_diag(np.eye(2)-alpha*E@A,np.eye(2)-2*alpha*E@A)
        v=np.r_[alpha*E[:,i],2*alpha*E[:,i]]
        kernels.append((B,v))
    return A,sigma,kernels


class AsynchronousProofChecks(unittest.TestCase):
    def test_exact_fraction_identity_and_covariance_match(self):
        for alpha,gamma,c in ((F(1,20),F(7,8),F(2)),(F(1,10),F(1,2),F(3))):
            row=covariance_certificate(alpha,gamma,c)
            self.assertIn("exactly zero",row["identity_residual"])
        for alpha in np.linspace(.001,.5,100):
            beta=matched_step(alpha)
            self.assertGreaterEqual(beta,2*alpha/3-1e-14)
            self.assertLessEqual(beta,alpha+1e-14)
            self.assertAlmostEqual(rr_covariance_coefficient(alpha),beta/(2-beta),places=13)

    def test_covariance_from_random_scan_equation_and_unequal_selection(self):
        for alpha in (.15,.05):
            A,sigma,kernels=matrices(alpha)
            for probs in ((.5,.5),(.2,.8)):
                operator=sum(p*np.kron(B,B)for p,(B,v)in zip(probs,kernels))
                noise=sum(p*np.outer(v,v)for p,(B,v)in zip(probs,kernels))
                exact=np.linalg.solve(np.eye(16)-operator,noise.ravel(order="F")).reshape((4,4),order="F")
                np.testing.assert_allclose(exact,sigma,rtol=2e-12,atol=2e-13)
                R=np.hstack((2*np.eye(2),-np.eye(2)));beta=matched_step(alpha)
                np.testing.assert_allclose(R@exact@R.T,beta/(2-beta)*np.linalg.inv(A),rtol=2e-12,atol=2e-13)

    def test_finite_alpha_variance_optimum_and_its_plain_match(self):
        for c in (F(6,5),F(2),F(3)):
            alpha=F(1,20);K=frozen_coefficients(alpha,c)
            curvature=K[0][0]+K[1][1]-2*K[0][1]
            optimum=(K[0][1]-K[0][0])/curvature
            self.assertEqual(optimum,(2-c*alpha)/(2*(c-1)))
            weights=(1+optimum,-optimum)
            variance=sum(weights[i]*K[i][j]*weights[j]for i in range(2)for j in range(2))
            self.assertEqual(variance,c*alpha/(2*(1+c-c*alpha)))
            beta=2*c*alpha/(2*(c+1)-c*alpha)
            self.assertEqual(variance,beta/(2-beta))

    def test_conditional_covariance_telescoping(self):
        A,sigma,kernels=matrices(.05)
        sequence=[0]*70+[1]*120+[0,1]*50+[1]*20
        covariance=np.zeros((4,4));product=np.eye(4)
        for i in sequence:
            B,v=kernels[i]
            covariance=B@covariance@B.T+np.outer(v,v);product=B@product
        np.testing.assert_allclose(covariance,sigma-product@sigma@product.T,rtol=1e-12,atol=1e-13)

    def test_asynchronous_control_cost_and_asymmetric_endpoints(self):
        row=certificate()
        self.assertGreater(row["stationary_full_policy_ratio_liminf_lower"],.004)
        self.assertLess(row["control_ode"]["entropy_cost"],row["control_cost_upper"])
        self.assertEqual(row["asynchronous_A_update_horizon"],192)
        for path in row["control_ode"]["paths"]:
            self.assertTrue((np.array(path["RR_gaps"])<row["certified_terminal_RR_upper"]).all())


class AsynchronousNativeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.directory=Path(cls.temp.name)
        cls.executable=build_native(cls.directory/"simulate",source=ROOT/"asynchronous_sim.cpp")

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def native(self,*args):
        output=self.directory/"raw.json"
        subprocess.run([str(self.executable),"--runs","8","--steps","500","--burn","50","--thin","3",
                        "--alphas",".15,.05","--output",str(output),*args],check=True)
        return json.loads(output.read_text())

    def test_original_q_updates_and_unchanged_unselected_state(self):
        raw=self.native("--trace","400","--initial","-.5")
        q=np.full((2,8,2),.5-.005);last=np.full((2,8,2),-.5)
        for row in raw["trace"]:
            word=int(row["word_hex"],16);i=word&1;z=1 if word&2 else -1
            for j,alpha in enumerate((.15,.05)):
                beta=matched_step(alpha);steps=np.array([alpha,2*alpha,alpha,2*alpha,2*alpha/3,2*alpha/3,beta,beta])
                old=q[j].copy();target=np.maximum(old[:,1-i],.5)
                target[[2,3,5,7]]=old[[2,3,5,7],1-i]
                q[j,:,i]+=steps*(.06375+.01*z+.875*target-old[:,i])
            native=np.array(row["states"])
            np.testing.assert_allclose(100*(q-.5),native,rtol=4e-12,atol=4e-12)
            np.testing.assert_array_equal(native[:,:,1-i],last[:,:,1-i]);last=native

    def test_gamma_zero_union_and_thread_reproducibility(self):
        raw=self.native("--gamma","0","--trace","40","--initial","-.5")
        for row in raw["trace"]:
            x=np.array(row["states"])
            for real,frozen in ((0,2),(1,3),(4,5),(6,7)):
                np.testing.assert_array_equal(x[:,real],x[:,frozen])
        one=self.native("--threads","1");two=self.native("--threads","2")
        self.assertEqual(one["records"],two["records"])
        for run in one["records"]:
            for row in run:
                for k in range(6):self.assertGreaterEqual(row["counts"][k],row["counts"][k+6])


if __name__=="__main__":unittest.main()
