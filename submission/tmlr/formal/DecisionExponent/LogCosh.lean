import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic

set_option autoImplicit false
set_option linter.unnecessarySeqFocus false
namespace DecisionExponent

private theorem nonneg_from_derivative (f f' : ℝ → ℝ)
    (hf : ∀ x, HasDerivAt f (f' x) x) (hzero : f 0 = 0)
    (hpos : ∀ x, 0 ≤ x → 0 ≤ f' x) (x : ℝ) (hx : 0 ≤ x) : 0 ≤ f x := by
  have hd : Differentiable ℝ f := fun x => (hf x).differentiableAt
  have hm : MonotoneOn f (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0) hd.continuous.continuousOn
      hd.differentiableOn (fun y hy => by
        rw [(hf y).deriv]
        exact hpos y (interior_subset hy))
  have h := hm (show (0 : ℝ) ∈ Set.Ici 0 by simp) hx hx
  simpa [hzero] using h

private theorem tanh_derivative (x : ℝ) :
    HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hcosh : Real.cosh x ≠ 0 := ne_of_gt (Real.cosh_pos x)
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hcosh
  convert h using 1
  · ext y
    exact Real.tanh_eq_sinh_div_cosh y
  · rw [Real.tanh_eq_sinh_div_cosh]
    field_simp [hcosh]
    nlinarith [Real.cosh_sq_sub_sinh_sq x]

private theorem tanh_nonnegative (x : ℝ) (hx : 0 ≤ x) : 0 ≤ Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (Real.sinh_nonneg_iff.mpr hx) (le_of_lt (Real.cosh_pos x))

private theorem tanh_le_x (x : ℝ) (hx : 0 ≤ x) : Real.tanh x ≤ x := by
  have h := nonneg_from_derivative (fun t => t - Real.tanh t)
    (fun t => Real.tanh t ^ 2)
    (fun t => by convert (hasDerivAt_id t).sub (tanh_derivative t) using 1 <;> (try simp only [id_eq]) <;> ring)
    (by simp) (fun t _ => sq_nonneg _) x hx
  try dsimp only at h
  linarith

private theorem tanh_lower_cubic (x : ℝ) (hx : 0 ≤ x) :
    x - x ^ 3 / 3 ≤ Real.tanh x := by
  have hf : ∀ t : ℝ, HasDerivAt (fun s => Real.tanh s - s + s ^ 3 / 3)
      (t ^ 2 - Real.tanh t ^ 2) t := by
    intro t
    convert ((tanh_derivative t).sub (hasDerivAt_id t)).add
      (((hasDerivAt_id t).pow 3).div_const 3) using 1 <;> (try simp only [id_eq]) <;> ring
  have h := nonneg_from_derivative _ _ hf (by simp) (fun t ht => by
    have h0 := tanh_nonnegative t ht
    have h1 := tanh_le_x t ht
    nlinarith [mul_nonneg (sub_nonneg.mpr h1) (add_nonneg ht h0)]) x hx
  try dsimp only at h
  linarith

private theorem tanh_upper_quintic (x : ℝ) (hx : 0 ≤ x) :
    Real.tanh x ≤ x - x ^ 3 / 3 + 2 * x ^ 5 / 15 := by
  have hf : ∀ t : ℝ, HasDerivAt
      (fun s => s - s ^ 3 / 3 + 2 * s ^ 5 / 15 - Real.tanh s)
      (-t ^ 2 + 2 * t ^ 4 / 3 + Real.tanh t ^ 2) t := by
    intro t
    convert (((hasDerivAt_id t).sub (((hasDerivAt_id t).pow 3).div_const 3)).add
      ((((hasDerivAt_id t).pow 5).const_mul 2).div_const 15)).sub
      (tanh_derivative t) using 1 <;> (try simp only [id_eq]) <;> ring
  have h := nonneg_from_derivative _ _ hf (by simp) (fun t ht => by
    by_cases hsmall : t ^ 2 ≤ 3 / 2
    · have h0 := tanh_nonnegative t ht
      have h1 := tanh_lower_cubic t ht
      have hlower : 0 ≤ t - t ^ 3 / 3 := by
        nlinarith [mul_nonneg ht (show 0 ≤ 1 - t ^ 2 / 3 by nlinarith)]
      have hs := mul_nonneg (sub_nonneg.mpr h1) (add_nonneg h0 hlower)
      nlinarith [sq_nonneg (t ^ 3)]
    · have hp := mul_nonneg (sq_nonneg t) (show 0 ≤ 2 * t ^ 2 / 3 - 1 by linarith)
      nlinarith [sq_nonneg (Real.tanh t)]) x hx
  try dsimp only at h
  linarith

/-- Global analytic inequality, not only a rational evaluation of its polynomial. -/
theorem log_cosh_le_sixth (x : ℝ) :
    Real.log (Real.cosh x) ≤ x ^ 2 / 2 - x ^ 4 / 12 + x ^ 6 / 45 := by
  have hnonneg : ∀ t : ℝ, 0 ≤ t →
      Real.log (Real.cosh t) ≤ t ^ 2 / 2 - t ^ 4 / 12 + t ^ 6 / 45 := by
    intro t ht
    have hf : ∀ y : ℝ, HasDerivAt
        (fun s => s ^ 2 / 2 - s ^ 4 / 12 + s ^ 6 / 45 - Real.log (Real.cosh s))
        (y - y ^ 3 / 3 + 2 * y ^ 5 / 15 - Real.tanh y) y := by
      intro y
      convert (((((hasDerivAt_id y).pow 2).div_const 2).sub
        (((hasDerivAt_id y).pow 4).div_const 12)).add
        (((hasDerivAt_id y).pow 6).div_const 45)).sub
        ((Real.hasDerivAt_cosh y).log (ne_of_gt (Real.cosh_pos y))) using 1
      rw [Real.tanh_eq_sinh_div_cosh]
      simp only [id_eq]
      ring
    have h := nonneg_from_derivative _ _ hf (by simp)
      (fun y hy => sub_nonneg.mpr (tanh_upper_quintic y hy)) t ht
    try dsimp only at h
    linarith
  by_cases hx : 0 ≤ x
  · exact hnonneg x hx
  · have h := hnonneg (-x) (by linarith)
    rw [Real.cosh_neg] at h
    convert h using 1 <;> ring

#print axioms log_cosh_le_sixth
end DecisionExponent
