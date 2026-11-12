"""Independent arithmetic/ODE checks for the improved finite binary RR certificate."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import json
from math import exp
from pathlib import Path
import unittest

from scipy.integrate import quad

import certify_phase as cert


def decimal_fraction(x):
    x = F(x)
    return D(x.numerator)/D(x.denominator)


def reference_flow(x, v, speed, dt):
    """Independent high-precision solution via logarithmic crossing TIMES.

    The certifier eliminates those times by integer powers / roots instead.
    """
    x, v, b, h = map(decimal_fraction, (x, v, speed, dt))
    a = D(1)/5
    lam = a if x > 0 or (x == 0 and v >= 0) else D(1)
    y = v/lam + (x-v/lam)*(-b*lam*h).exp()
    if x*y >= 0 or x == 0:
        return y
    hit = (1-lam*x/v).ln()/(b*lam)
    assert 0 <= hit <= h
    other = D(1) if lam == a else a
    return v/other*(1-(-b*other*(h-hit)).exp())


class ImprovedCertificateChecks(unittest.TestCase):
    def test_exact_flow_encloses_independent_crossing_time_solution(self):
        cases = [(F(1,10), F(-1,2)), (F(-1,10), F(1,2)),
                 (F(1,100), F(-1,2)), (F(-1,100), F(1,2)),
                 (F(0), F(-1,5)), (F(0), F(1,5)),
                 (F(1), F(0)), (F(-1), F(0)),
                 (F(2), F(-4,5)), (F(-4,5), F(6,5))]
        with localcontext() as ctx:
            ctx.prec = 90
            for speed in (1,2):
                for dt in (F(1,50), F(1,2)):
                    ep = cert.exp_negative(speed*cert.A*dt)
                    en = cert.exp_negative(speed*dt)
                    # Deliberately put the uncertain end point across a zero,
                    # exercising the hull case rather than only clear crossings.
                    em = sum(ep)/2
                    vm = F(-1,10)
                    tangent_down = -vm/cert.A*(1-em)/em
                    em2 = sum(en)/2
                    vp = F(1,10)
                    tangent_up = vp*(1-1/em2)
                    for x,v in cases+[(tangent_down,vm),(tangent_up,vp)]:
                        lo,hi = cert.flow_point(x,v,ep,en)
                        ref = reference_flow(x,v,speed,dt)
                        self.assertLessEqual(decimal_fraction(lo), ref)
                        self.assertGreaterEqual(decimal_fraction(hi), ref)

    def test_entropy_series_against_direct_logs(self):
        with localcontext() as ctx:
            ctx.prec = 90
            for m in (F(0),F(1,1000000),F(-1,3),F(4,5),F(-99,100)):
                lo,hi = cert.entropy_bounds(m)
                v = decimal_fraction(m)
                actual = ((1+v)*(1+v).ln()+(1-v)*(1-v).ln())/2
                self.assertLessEqual(decimal_fraction(lo),actual)
                self.assertGreaterEqual(decimal_fraction(hi),actual)

    def test_impulse_moments_from_independent_quadrature(self):
        rows = cert.frozen_bounds()
        for name,kernel in (
            ("RR",lambda t:2*(exp(-t/5)-exp(-2*t/5))),
            ("plain_2alpha_over_3",lambda t:2/3*exp(-2*t/15)),
        ):
            for n in (2,4,6):
                value = quad(lambda t:kernel(t)**n,0,float("inf"),epsabs=1e-13)[0]
                self.assertAlmostEqual(value,float(F(rows[name][f"M{n}"])),places=11)

    def test_uniform_certificate_and_independent_full_replay(self):
        result = cert.certify()
        self.assertLess(F(result["real_exponent_upper_exact"]),F(23,100))
        self.assertGreater(F(result["ratio_liminf_lower_exact"]),F(731,10000))
        self.assertLess(result["certified_terminal_upper"],-3e-5)
        raw = json.loads(cert.CONTROL.read_text())
        with localcontext() as ctx:
            ctx.prec = 80
            g = [[D(0),D(2)],[D(0),D(2)]]
            for n in raw["mean_numerators"]:
                v = cert.A+F(n,raw["mean_denominator"])
                for j,speed in enumerate((1,2)):
                    for i in (0,1):
                        g[j][i] = reference_flow(F(g[j][i]),v,speed,F(raw["dt"]))
            for row,box in zip(g,result["terminal_boxes_exact"]):
                self.assertLessEqual(decimal_fraction(F(box[0])),row[0])
                self.assertGreaterEqual(decimal_fraction(F(box[1])),row[1])
            self.assertLess(2*g[0][1]-g[1][0],D(0))

    def test_saved_certificate_provenance_and_exact_inequalities(self):
        saved = json.loads(cert.RESULT.read_text())
        recomputed = cert.certify()
        self.assertEqual(saved,recomputed)
        self.assertEqual(F(saved["T_exact"]),80)
        self.assertEqual(saved["control_intervals"],4000)


if __name__ == "__main__":
    unittest.main()
