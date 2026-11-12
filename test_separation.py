"""Focused scientific regressions: independent algebra, native replay and feasible controls.

Run: OPENBLAS_NUM_THREADS=1 python -m unittest -v test_separation
"""
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from paired_separation import build_native, summarize
from replay_controls import fixed_step_endpoint, replay_control, validate_control
import separation_check as sep
import toy2d

ROOT=Path(__file__).resolve().parent


class ProofChecks(unittest.TestCase):
    def test_certificates_and_explicit_family(self):
        binomial=sep.certify();binary=sep.certify("binary");family=sep.family_certificate()
        self.assertLess(binomial["certified_terminal_upper_with_all_perturbations"],-.006)
        self.assertEqual(binomial["stationary_log_probability_ratio_liminf_lower"],.02925)
        self.assertLess(binary["certified_terminal_upper_with_all_perturbations"],-.008)
        self.assertGreater(binary["stationary_log_probability_ratio_liminf_lower"],.025)
        self.assertGreater(F(family["gain_coefficient"]),F(1,20))

    def test_entropy_bounds_against_actual_distributions(self):
        # Direct finite-support calculation, independent of log-cosh / Bernoulli shortcuts.
        from math import comb
        z=np.arange(-64,65,2)/8
        p=np.array([comb(64,j)/2**64 for j in range(65)])
        for theta in np.linspace(-.285,.285,31):
            q=p*np.exp(theta*z);q/=q.sum()
            cost=float(np.dot(q,np.log(q/p)))
            self.assertLessEqual(cost,theta*theta/2+1e-14)
            mean=float(q@z)
            self.assertAlmostEqual(mean,8*np.tanh(theta/8),places=14)
            q2=np.array([(1-theta)/2,(1+theta)/2])
            d=float(q2@np.log(2*q2))
            self.assertLessEqual(d,theta**2/2+theta**4/(12*(1-.285**2))+1e-14)

    def test_frozen_variance_and_leading_match(self):
        # Sum the impulse response, including its slow tail, rather than reuse the closed form.
        for alpha in (.15,.05,.005):
            r1,r2=1-.2*alpha,1-.4*alpha
            j=np.arange(int(150/alpha))
            v=float(np.sum((2*alpha*(r1**j-r2**j))**2))
            exact=4*alpha**2*(1/(1-r1*r1)+1/(1-r2*r2)-2/(1-r1*r2))
            self.assertAlmostEqual(v,exact,places=12)
            if alpha==.005:
                beta=2*alpha/3;plain=beta/(.4-.04*beta)
                self.assertLess(abs(v/plain-1),.003)

    def test_weak_feedback_remainder_with_independent_ode(self):
        k=37/648
        for gamma in (.02,.01,.005):
            a=1-gamma;epsilon=gamma/a;eta=1-k*epsilon
            # z=exp(a*t); solve in tau=a*t so the small-feedback limit stays well conditioned.
            def rhs(tau,g):
                z=np.exp(tau)
                return np.array([1,2])*(1-6*eta*z*(1-z)-g+epsilon*np.maximum(-g,0))
            sol=solve_ivp(rhs,(-32,0),[1.,1.],method="DOP853",rtol=2e-12,atol=2e-14,max_step=.02)
            h=2*sol.y[0,-1]-sol.y[1,-1]
            self.assertLessEqual(h,-k*epsilon+(4*k+1)*epsilon**2+1e-10)
            self.assertLess(h,0)


class ReplayChecks(unittest.TestCase):
    def test_baseline_and_zero_probability_cost(self):
        ts=[0.,1.]
        baseline=np.tile(toy2d.P0,(2,1))
        row=replay_control(1,ts,baseline,extra=2.)
        self.assertEqual(row["status"],"did_not_reach_margin")
        self.assertAlmostEqual(row["cost"],0.,places=14)
        np.testing.assert_allclose(row["learner_gaps"],toy2d.DELTA,atol=1e-13)
        deterministic=np.array([[1.,0.,0.],[1.,0.,0.]])
        short=[0.,.1]  # stop before the error event; otherwise the replay correctly stops early
        row=replay_control(0,short,deterministic,extra=0.)
        self.assertTrue(np.isfinite(row["cost"]))
        self.assertAlmostEqual(row["cost"],.1*np.log(4),places=10)
        # A finite control is followed by zero-cost baseline recovery, not a held extreme tilt.
        later=replay_control(0,short,deterministic,extra=3.)
        self.assertAlmostEqual(later["cost"],row["cost"],places=10)
        for invalid in ([[.7,.4],[.3,.2]], [[-.1,.5],[.3,.2]]):
            with self.assertRaises(ValueError):
                validate_control(ts,invalid)

    def test_saved_repair_from_exact_qstar(self):
        saved=json.loads((ROOT/"results/toy2d_replay.json").read_text())
        knots=np.array(saved["control_knots"])
        row=replay_control(saved["w"],knots[:,0],knots[:,1:],max_step=.01)
        self.assertEqual(row["status"],"numerical_feasible_path")
        self.assertLess(row["cost"],.442)
        self.assertLess(row["terminal_gap"],-.00499)
        fixed=fixed_step_endpoint(saved["w"],knots[:,0],knots[:,1:],row["time"],.002)
        self.assertLess(fixed["terminal_gap"],-.00499)
        self.assertAlmostEqual(fixed["cost"],row["cost"],places=7)

    def test_closed_stdout_preserves_completed_certificate(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/"certificate.json"
            process=subprocess.Popen([sys.executable,str(ROOT/"separation_check.py"),"cert",
                                      "--output",str(output)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            process.stdout.close()  # model a consumer that closes before reading; no head pipeline
            error=process.stderr.read().decode()
            code=process.wait(timeout=30);process.stderr.close()
            self.assertEqual(code,0,error)
            self.assertEqual(json.loads(output.read_text())["stationary_log_probability_ratio_liminf_lower"],.02925)


class NativeSimulationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.directory=Path(cls.temp.name)
        cls.executable=build_native(cls.directory/"simulate")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def native(self,*extra):
        output=self.directory/"raw.json"
        subprocess.run([str(self.executable),"--runs","8","--steps","500","--burn","50",
                        "--thin","3","--alphas",".15,.05","--output",str(output),*extra],check=True)
        return json.loads(output.read_text())

    def test_native_matches_q_update_in_original_units(self):
        for noise in ("binary","binomial64"):
            raw=self.native("--trace","400","--initial","-.5","--noise",noise)
            q=np.full((2,6),.5-.005);steps=np.array([1,2,1,2,2/3,2/3])
            for entry in raw["trace"]:
                word=int(entry["word_hex"],16)
                z=(1 if word&1 else -1) if noise=="binary" else (2*word.bit_count()-64)/8
                for j,alpha in enumerate((.15,.05)):
                    targets=np.maximum(q[j],.5)
                    targets[[2,3,5]]=q[j,[2,3,5]]
                    q[j]+=alpha*steps*(.102+.01*z+.8*targets-q[j])
                np.testing.assert_allclose(100*(q-.5),entry["states"],rtol=2e-12,atol=2e-12)

    def test_thread_count_does_not_change_runs(self):
        one=self.native("--threads","1")
        two=self.native("--threads","2")
        self.assertEqual(one["records"],two["records"])
        self.assertEqual(one["samples_per_run"],150)
        self.assertNotEqual(one["records"][0],one["records"][1])

    def test_paired_bootstrap_keeps_perfect_ratio(self):
        raw={"samples_per_run":100,"alphas":[.1],"records":[]}
        for count in range(2,12):
            counts=[count]*8;counts[4]=2*count;counts[5]=count;counts[6]=count
            raw["records"].append([{"counts":counts,"sum":[100]*8,"sq":[200]*8}])
        row=summarize(raw,bootstrap=200)["rows"][0]
        np.testing.assert_allclose(row["ratios"]["RR_real/RR_frozen"]["ci95"],[2,2])
        np.testing.assert_allclose(row["ratios"]["RR_real/RR_frozen"]["alpha_log_ratio_ci95"],.1*np.log(2))
        for run in raw["records"]:
            run[0]["counts"][5]=0
        row=summarize(raw,bootstrap=200)["rows"][0]
        self.assertIsNone(row["probabilities"]["RR_frozen"]["ci95"])
        self.assertIsNone(row["ratios"]["RR_real/RR_frozen"]["ci95"])


if __name__=="__main__":
    unittest.main()
