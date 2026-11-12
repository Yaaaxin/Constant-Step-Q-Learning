import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

set_option autoImplicit false
set_option linter.unnecessarySeqFocus false
open MeasureTheory
namespace DecisionExponent

/-- The first clipping integral at c=2, including its zero/nonzero split. -/
theorem d_one_exact :
    (∫ z in (0 : ℝ)..1, max (-(1 - 3 * z + 2 * z ^ 2)) 0) = 1 / 24 := by
  let f : ℝ → ℝ := fun z => max (-(1 - 3 * z + 2 * z ^ 2)) 0
  have hcont : Continuous f := by dsimp [f]; fun_prop
  have hlo : (∫ z in (0 : ℝ)..(1 / 2), f z) = 0 := by
    calc
      _ = ∫ _z in (0 : ℝ)..(1 / 2), (0 : ℝ) := by
        apply intervalIntegral.integral_congr
        intro z hz
        have hz' : 0 ≤ z ∧ z ≤ 1 / 2 := by simpa [Set.uIcc_of_le (show (0 : ℝ) ≤ 1 / 2 by norm_num)] using hz
        dsimp [f]
        apply max_eq_right
        have hp := mul_nonneg (show 0 ≤ 1 - z by linarith) (show 0 ≤ 1 - 2 * z by linarith)
        nlinarith
      _ = 0 := by simp
  have hhi : (∫ z in (1 / 2 : ℝ)..1, f z) = 1 / 24 := by
    have hc : (∫ z in (1 / 2 : ℝ)..1, f z) =
        ∫ z in (1 / 2 : ℝ)..1, (-1 + 3 * z - 2 * z ^ 2) := by
      apply intervalIntegral.integral_congr
      intro z hz
      have hz' : 1 / 2 ≤ z ∧ z ≤ 1 := by
        rw [Set.uIcc_of_le (by norm_num : (1 / 2 : ℝ) ≤ 1)] at hz
        exact hz
      dsimp [f]
      rw [max_eq_left (show 0 ≤ -(1 - 3 * z + 2 * z ^ 2) by
        nlinarith [mul_nonneg (show 0 ≤ 1 - z by linarith) (show 0 ≤ 2 * z - 1 by linarith)])]
      ring
    rw [hc]
    have hd : ∀ z : ℝ, HasDerivAt (fun t => -t + 3 * t ^ 2 / 2 - 2 * t ^ 3 / 3)
        (-1 + 3 * z - 2 * z ^ 2) z := by
      intro z
      convert (((hasDerivAt_id z).neg.add
        ((((hasDerivAt_id z).pow 2).const_mul 3).div_const 2)).sub
        ((((hasDerivAt_id z).pow 3).const_mul 2).div_const 3)) using 1 <;> simp only [id_eq] <;> ring
    have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (1 / 2 : ℝ)) (b := 1)
      (fun z _ => hd z) ((by fun_prop : Continuous (fun z : ℝ => -1 + 3 * z - 2 * z ^ 2)).intervalIntegrable (1 / 2) 1)
    norm_num at h
    exact h
  have hs := intervalIntegral.integral_add_adjacent_intervals (μ := volume)
    (hcont.intervalIntegrable (a := (0 : ℝ)) (b := 1 / 2))
    (hcont.intervalIntegrable (a := (1 / 2 : ℝ)) (b := 1))
  change (∫ z in (0 : ℝ)..1, f z) = 1 / 24
  rw [← hs, hlo, hhi]
  norm_num

/-- The second clipping integral at c=2, with its extra factor 2z. -/
theorem d_two_exact :
    (∫ z in (0 : ℝ)..1, 2 * z * max (-(1 - 4 * z + 3 * z ^ 2)) 0) = 16 / 81 := by
  let f : ℝ → ℝ := fun z => 2 * z * max (-(1 - 4 * z + 3 * z ^ 2)) 0
  have hcont : Continuous f := by dsimp [f]; fun_prop
  have hlo : (∫ z in (0 : ℝ)..(1 / 3), f z) = 0 := by
    calc
      _ = ∫ _z in (0 : ℝ)..(1 / 3), (0 : ℝ) := by
        apply intervalIntegral.integral_congr
        intro z hz
        have hz' : 0 ≤ z ∧ z ≤ 1 / 3 := by simpa [Set.uIcc_of_le (show (0 : ℝ) ≤ 1 / 3 by norm_num)] using hz
        dsimp [f]
        rw [max_eq_right (show -(1 - 4 * z + 3 * z ^ 2) ≤ 0 by
          nlinarith [mul_nonneg (show 0 ≤ 1 - z by linarith) (show 0 ≤ 1 - 3 * z by linarith)])]
        ring
      _ = 0 := by simp
  have hhi : (∫ z in (1 / 3 : ℝ)..1, f z) = 16 / 81 := by
    have hc : (∫ z in (1 / 3 : ℝ)..1, f z) =
        ∫ z in (1 / 3 : ℝ)..1, 2 * z * (-1 + 4 * z - 3 * z ^ 2) := by
      apply intervalIntegral.integral_congr
      intro z hz
      have hz' : 1 / 3 ≤ z ∧ z ≤ 1 := by
        rw [Set.uIcc_of_le (by norm_num : (1 / 3 : ℝ) ≤ 1)] at hz
        exact hz
      dsimp [f]
      rw [max_eq_left (show 0 ≤ -(1 - 4 * z + 3 * z ^ 2) by
        nlinarith [mul_nonneg (show 0 ≤ 1 - z by linarith) (show 0 ≤ 3 * z - 1 by linarith)])]
      ring
    rw [hc]
    have hd : ∀ z : ℝ, HasDerivAt (fun t => -t ^ 2 + 8 * t ^ 3 / 3 - 3 * t ^ 4 / 2)
        (2 * z * (-1 + 4 * z - 3 * z ^ 2)) z := by
      intro z
      have h1 := ((hasDerivAt_id z).pow 2).neg
      have h2 := (((hasDerivAt_id z).pow 3).const_mul 8).div_const 3
      have h3 := (((hasDerivAt_id z).pow 4).const_mul 3).div_const 2
      convert (h1.add h2).sub h3 using 1 <;> simp only [id_eq] <;> ring
    have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (1 / 3 : ℝ)) (b := 1)
      (fun z _ => hd z) ((by fun_prop : Continuous (fun z : ℝ => 2 * z * (-1 + 4 * z - 3 * z ^ 2))).intervalIntegrable (1 / 3) 1)
    norm_num at h
    exact h
  have hs := intervalIntegral.integral_add_adjacent_intervals (μ := volume)
    (hcont.intervalIntegrable (a := (0 : ℝ)) (b := 1 / 3))
    (hcont.intervalIntegrable (a := (1 / 3 : ℝ)) (b := 1))
  change (∫ z in (0 : ℝ)..1, f z) = 16 / 81
  rw [← hs, hlo, hhi]
  norm_num

theorem j_two_integral_exact :
    (∫ z in (0 : ℝ)..1, 2 * z * max (-(1 - 4 * z + 3 * z ^ 2)) 0) -
      2 * (∫ z in (0 : ℝ)..1, max (-(1 - 3 * z + 2 * z ^ 2)) 0) = 37 / 324 := by
  rw [d_one_exact, d_two_exact]
  norm_num

#print axioms j_two_integral_exact
end DecisionExponent
