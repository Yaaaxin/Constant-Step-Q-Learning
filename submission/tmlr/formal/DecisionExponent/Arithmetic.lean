import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

set_option autoImplicit false
namespace DecisionExponent

/-- The rational evaluation after the two clipping integrals are supplied. -/
theorem j_two_rational_identity :
    (16 : ℝ) / 81 - 2 * (1 / 24) = 37 / 324 := by norm_num

theorem j_two_positive : (0 : ℝ) < 37 / 324 := by norm_num

/-- This polynomial is the forcing in the tanh comparison ODE. -/
theorem comparison_polynomial_nonnegative (x : ℝ) :
    0 ≤ x ^ 6 * (85 - 20 * x ^ 2 + 4 * x ^ 4) / 225 := by
  have h : 0 ≤ 4 * (x ^ 2 - 5 / 2) ^ 2 + 60 := by positivity
  have heq : 85 - 20 * x ^ 2 + 4 * x ^ 4 =
      4 * (x ^ 2 - 5 / 2) ^ 2 + 60 := by ring
  rw [heq]
  positivity

theorem comparison_polynomial_identity (x : ℝ) :
    (1 - x ^ 2 + 2 * x ^ 4 / 3) - 1 +
      (x - x ^ 3 / 3 + 2 * x ^ 5 / 15) ^ 2 =
      x ^ 6 * (85 - 20 * x ^ 2 + 4 * x ^ 4) / 225 := by ring

/-- Algebraic factorization; the analytic relation t=z^(c-1) is a separate input. -/
theorem rr_factorization (c z t : ℝ) (hc : c ≠ 1) :
    (1 - (c + 1) / (c - 1) * z + 2 / (c - 1) * (z * t)) -
        t * (1 - 2 * c / (c - 1) * z + (c + 1) / (c - 1) * (z * t)) =
      (1 - t) * (1 - (c + 1) / (c - 1) * (z - z * t)) := by
  field_simp [sub_ne_zero.mpr hc]
  ring

/-- The same factorization with actual real powers, for every c different from one. -/
theorem rr_factorization_real_power (c z : ℝ) (hc : c ≠ 1) (hz : 0 < z) :
    (1 - (c + 1) / (c - 1) * z + 2 / (c - 1) * z ^ c) -
        z ^ (c - 1) * (1 - 2 * c / (c - 1) * z + (c + 1) / (c - 1) * z ^ c) =
      (1 - z ^ (c - 1)) * (1 - (c + 1) / (c - 1) * (z - z ^ c)) := by
  have hp : z ^ c = z * z ^ (c - 1) := by
    calc
      z ^ c = z ^ ((c - 1) + 1) := by congr 1; ring
      _ = z ^ (c - 1) * z := by rw [Real.rpow_add hz, Real.rpow_one]
      _ = z * z ^ (c - 1) := mul_comm _ _
  rw [hp]
  exact rr_factorization c z (z ^ (c - 1)) hc

noncomputable def chernoffPolynomial (theta m2 m4 m6 : ℝ) : ℝ :=
  theta - theta ^ 2 * m2 / 2 + theta ^ 4 * m4 / 12 - theta ^ 6 * m6 / 45

theorem rr_chernoff_rational_lower :
    (3031531176 : ℝ) / 10000000000 <
      chernoffPolynomial (6127 / 10000) (5 / 3) (2 / 7) (40 / 693) := by
  norm_num [chernoffPolynomial]

theorem plain_chernoff_rational_lower :
    (3040977247 : ℝ) / 10000000000 <
      chernoffPolynomial (3083 / 5000) (5 / 3) (10 / 27) (80 / 729) := by
  norm_num [chernoffPolynomial]

/-- The displayed entropy upper bound leaves the claimed common separation margin. -/
theorem common_gap_from_entropy (U : ℝ) (hU : U ≤ 2299978586 / 10000000000) :
    (1463 : ℝ) / 20000 <
      chernoffPolynomial (6127 / 10000) (5 / 3) (2 / 7) (40 / 693) - U := by
  have h := rr_chernoff_rational_lower
  linarith

#print axioms j_two_rational_identity
#print axioms rr_factorization
#print axioms rr_chernoff_rational_lower
end DecisionExponent
