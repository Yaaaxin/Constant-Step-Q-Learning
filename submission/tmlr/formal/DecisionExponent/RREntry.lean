import Mathlib.Data.Real.Basic
import Mathlib.Tactic

set_option autoImplicit false
namespace DecisionExponent

/-- Exact cancellation, for an arbitrary scalar drift written as a-psi. -/
theorem rr_innovation_cancels (c alpha a xi x y : ℝ) (psi : ℝ → ℝ) :
    c * (x + alpha * (a - psi x + xi)) -
        (y + c * alpha * (a - psi y + xi)) - (c * x - y) =
      c * alpha * (psi y - psi x) := by ring

/-- Pure entry algebra. t is c*alpha; no probabilistic hypothesis is involved. -/
theorem rr_entry_core (c t x y : ℝ) (psi : ℝ → ℝ)
    (hc : 1 < c) (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hmono : Monotone psi)
    (hlip : ∀ a b : ℝ, a < b → psi b - psi a ≤ b - a)
    (hold : 0 ≤ c * x - y)
    (hnew : c * x - y + t * (psi y - psi x) < 0) :
    y < x ∧ x < 0 := by
  have hyx : y < x := by
    by_contra h
    have hxy : x ≤ y := le_of_not_gt h
    have hp : 0 ≤ t * (psi y - psi x) :=
      mul_nonneg ht0 (sub_nonneg.mpr (hmono hxy))
    linarith
  have hb := mul_le_mul_of_nonneg_left (hlip y x hyx) ht0
  have hx : x < 0 := by
    by_contra h
    have hx0 : 0 ≤ x := le_of_not_gt h
    have hp := mul_nonneg (sub_nonneg.mpr (le_of_lt hc)) hx0
    have hq := mul_nonneg (sub_nonneg.mpr ht1) (sub_nonneg.mpr (le_of_lt hyx))
    nlinarith
  exact ⟨hyx, hx⟩

/-- The actual max drift has slopes between zero and one. -/
theorem max_drift_slopes (gamma x y : ℝ) (hg0 : 0 ≤ gamma) (hg1 : gamma ≤ 1)
    (hxy : x ≤ y) :
    0 ≤ (y - gamma * max y 0) - (x - gamma * max x 0) ∧
      (y - gamma * max y 0) - (x - gamma * max x 0) ≤ y - x := by
  have hm : max x 0 ≤ max y 0 := max_le_max hxy le_rfl
  have hd : max y 0 - max x 0 ≤ y - x := by
    have h := abs_max_sub_max_le_abs y x 0
    simpa only [abs_of_nonneg (sub_nonneg.mpr hm), abs_of_nonneg (sub_nonneg.mpr hxy)] using h
  have hprod := mul_nonneg hg0 (sub_nonneg.mpr hm)
  have hscale := mul_le_mul_of_nonneg_left hd hg0
  have hrem := mul_nonneg (sub_nonneg.mpr hg1) (sub_nonneg.mpr hxy)
  constructor <;> nlinarith

/-- RR entry for the original max updates, including the common sample. -/
theorem real_rr_entry (c alpha gamma a xi x y : ℝ)
    (hc : 1 < c) (halpha : 0 ≤ alpha) (hstep : c * alpha ≤ 1)
    (hg0 : 0 ≤ gamma) (hg1 : gamma ≤ 1)
    (hold : 0 ≤ c * x - y)
    (hnew : c * (x + alpha * (a - x + gamma * max x 0 + xi)) -
      (y + c * alpha * (a - y + gamma * max y 0 + xi)) < 0) :
    y < x ∧ x < 0 := by
  let psi : ℝ → ℝ := fun z => z - gamma * max z 0
  have hm : Monotone psi := fun u v huv => by
    dsimp [psi]
    linarith [(max_drift_slopes gamma u v hg0 hg1 huv).1]
  have hl : ∀ u v : ℝ, u < v → psi v - psi u ≤ v - u :=
    fun u v huv => (max_drift_slopes gamma u v hg0 hg1 (le_of_lt huv)).2
  have hn : c * x - y + c * alpha * (psi y - psi x) < 0 := by
    dsimp [psi]
    nlinarith
  exact rr_entry_core c (c * alpha) x y psi hc
    (mul_nonneg (by linarith) halpha) hstep hm hl hold hn

#print axioms rr_entry_core
#print axioms real_rr_entry
end DecisionExponent
