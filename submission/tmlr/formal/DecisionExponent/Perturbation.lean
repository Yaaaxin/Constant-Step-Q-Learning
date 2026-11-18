import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

set_option autoImplicit false
open scoped InnerProductSpace RealInnerProductSpace
namespace DecisionExponent

/-- The completion-of-the-square step. No ODE estimate is assumed implicitly. -/
theorem quadratic_perturbation_lower
    (epsilon lambda L C t d d0 s K0 E R : ℝ)
    (he : 0 ≤ epsilon) (hlambda : 0 ≤ lambda)
    (hlip : d0 - L * t ≤ d)
    (hremainder : -C * epsilon ^ 2 ≤ R)
    (hfeasible : s + epsilon * d + R ≤ 0)
    (henergy : E = K0 - lambda * s + t ^ 2 / 2) :
    K0 + epsilon * lambda * d0 -
      epsilon ^ 2 * (lambda ^ 2 * L ^ 2 / 2 + lambda * C) ≤ E := by
  have hd := mul_le_mul_of_nonneg_left hlip he
  have hs : s ≤ -epsilon * d0 + epsilon * L * t + C * epsilon ^ 2 := by
    nlinarith
  have hs' := mul_le_mul_of_nonneg_left hs hlambda
  nlinarith [sq_nonneg (t - epsilon * lambda * L)]

/-- Exact Hilbert-space energy expansion at a scalar multiple of k. -/
theorem frozen_energy_expansion
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (k z : H) (lambda : ℝ) :
    ‖(-lambda) • k + z‖ ^ 2 / 2 =
      ‖(-lambda) • k‖ ^ 2 / 2 - lambda * ⟪k, z⟫_ℝ + ‖z‖ ^ 2 / 2 := by
  rw [norm_add_sq_real, real_inner_smul_left]
  ring

/-- The core lower bound in an arbitrary real inner product space. -/
theorem hilbert_perturbation_lower
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (k z : H) (epsilon lambda L C d d0 R : ℝ)
    (he : 0 ≤ epsilon) (hlambda : 0 ≤ lambda)
    (hlip : d0 - L * ‖z‖ ≤ d)
    (hremainder : -C * epsilon ^ 2 ≤ R)
    (hfeasible : ⟪k, z⟫_ℝ + epsilon * d + R ≤ 0) :
    ‖(-lambda) • k‖ ^ 2 / 2 + epsilon * lambda * d0 -
        epsilon ^ 2 * (lambda ^ 2 * L ^ 2 / 2 + lambda * C) ≤
      ‖(-lambda) • k + z‖ ^ 2 / 2 := by
  exact quadratic_perturbation_lower epsilon lambda L C ‖z‖ d d0 ⟪k, z⟫_ℝ
    (‖(-lambda) • k‖ ^ 2 / 2) (‖(-lambda) • k + z‖ ^ 2 / 2) R
    he hlambda hlip hremainder hfeasible (frozen_energy_expansion k z lambda)

/-- Exact upper-candidate expansion, before bounding its quadratic coefficient. -/
theorem scaled_candidate_identity (K epsilon delta M : ℝ) :
    K * (1 + epsilon * delta + M * epsilon ^ 2) ^ 2 =
      K + 2 * K * epsilon * delta + epsilon ^ 2 * K *
        (delta ^ 2 + 2 * M + 2 * epsilon * delta * M + epsilon ^ 2 * M ^ 2) := by
  ring

/-- The paper's scaled control is strictly feasible, with its explicit M choice.
K represents L times the frozen optimizer norm. -/
theorem scaled_candidate_feasible (epsilon K C delta d R h M : ℝ)
    (he : 0 < epsilon) (hK : 0 ≤ K) (hC : 0 ≤ C)
    (hM : M = 2 * (K * |delta| + C) + 1)
    (hsmall : epsilon * K ≤ 1 / 4)
    (hlip : |d - delta| ≤ K * |epsilon * delta + M * epsilon ^ 2|)
    (hR : R ≤ C * epsilon ^ 2)
    (hdef : h = -(epsilon * delta + M * epsilon ^ 2) + epsilon * d + R) :
    h < 0 := by
  have hM0 : 0 ≤ M := by nlinarith [mul_nonneg hK (abs_nonneg delta)]
  have habs : |epsilon * delta + M * epsilon ^ 2| ≤
      epsilon * |delta| + M * epsilon ^ 2 := by
    calc
      _ ≤ |epsilon * delta| + |M * epsilon ^ 2| := abs_add _ _
      _ = _ := by rw [abs_mul, abs_of_pos he, abs_of_nonneg (mul_nonneg hM0 (sq_nonneg epsilon))]
  have hd : d - delta ≤ K * (epsilon * |delta| + M * epsilon ^ 2) :=
    (abs_le.mp hlip).2.trans (mul_le_mul_of_nonneg_left habs hK)
  have hsmallM := mul_le_mul_of_nonneg_right hsmall hM0
  have hb : -M + K * |delta| + C + K * M * epsilon < 0 := by nlinarith
  have hupper : h ≤ epsilon ^ 2 * (-M + K * |delta| + C + K * M * epsilon) := by
    nlinarith [mul_le_mul_of_nonneg_left hd (le_of_lt he)]
  exact hupper.trans_lt (mul_neg_of_pos_of_neg (pow_pos he 2) hb)

#print axioms hilbert_perturbation_lower
#print axioms scaled_candidate_feasible
end DecisionExponent
