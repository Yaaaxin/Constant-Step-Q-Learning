import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

set_option autoImplicit false
namespace DecisionExponent

/-- Atomwise finite-product likelihood identity: it needs no state density. -/
theorem product_likelihood_identity
    {I A : Type*} [Fintype I] (p q : I → A → ℝ)
    (hp : ∀ i a, 0 < p i a) (hq : ∀ i a, 0 < q i a) (omega : I → A) :
    Real.exp (-(∑ i, Real.log (q i (omega i) / p i (omega i)))) *
      (∏ i, q i (omega i)) = ∏ i, p i (omega i) := by
  rw [← Finset.sum_neg_distrib, Real.exp_sum, ← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro i _
  rw [Real.exp_neg, Real.exp_log (div_pos (hq i _) (hp i _))]
  field_simp [ne_of_gt (hq i (omega i)), ne_of_gt (hp i (omega i))]

noncomputable def atomMass {O : Type*} (p : O → ℝ) (E : O → Prop) (omega : O) : ℝ := by
  classical
  exact if E omega then p omega else 0

noncomputable def finiteMass {O : Type*} [Fintype O]
    (p : O → ℝ) (E : O → Prop) : ℝ := ∑ omega, atomMass p E omega

/-- The finite change-of-measure and union-bound step. Probability estimates for the
failure event and the likelihood tail are separate, explicit inputs. -/
theorem finite_change_of_measure_lower
    {O : Type*} [Fintype O] (p q ell : O → ℝ) (E : O → Prop) (L : ℝ)
    (hp : ∀ omega, 0 ≤ p omega) (hq : ∀ omega, 0 ≤ q omega)
    (hsum : ∑ omega, q omega = 1)
    (hRN : ∀ omega, p omega = Real.exp (-(ell omega)) * q omega) :
    Real.exp (-L) * (1 - finiteMass q (fun omega => ¬E omega) -
      finiteMass q (fun omega => L < ell omega)) ≤ finiteMass p E := by
  classical
  let G : O → Prop := fun omega => E omega ∧ ell omega ≤ L
  have hpoint : ∀ omega, q omega - atomMass q (fun o => ¬E o) omega -
      atomMass q (fun o => L < ell o) omega ≤ atomMass q G omega := by
    intro omega
    by_cases he : E omega <;> by_cases hl : L < ell omega
    all_goals simp [atomMass, G, he, hl, not_le_of_gt, le_of_not_gt] <;> linarith [hq omega]
  have hgood : 1 - finiteMass q (fun omega => ¬E omega) -
      finiteMass q (fun omega => L < ell omega) ≤ finiteMass q G := by
    have h := Finset.sum_le_sum (s := Finset.univ) (fun omega _ => hpoint omega)
    simpa only [finiteMass, Finset.sum_sub_distrib, hsum] using h
  have hpointRN : ∀ omega,
      Real.exp (-L) * atomMass q G omega ≤ atomMass p E omega := by
    intro omega
    by_cases he : E omega
    · by_cases hl : ell omega ≤ L
      · simp only [atomMass, G, he, hl, and_self, ↓reduceIte]
        rw [hRN omega]
        exact mul_le_mul_of_nonneg_right
          (Real.exp_le_exp.mpr (neg_le_neg hl)) (hq omega)
      · simp [atomMass, G, he, hl, hp omega]
    · simp [atomMass, G, he]
  have htransfer : Real.exp (-L) * finiteMass q G ≤ finiteMass p E := by
    have h := Finset.sum_le_sum (s := Finset.univ) (fun omega _ => hpointRN omega)
    simpa only [finiteMass, Finset.mul_sum] using h
  exact (mul_le_mul_of_nonneg_left hgood (le_of_lt (Real.exp_pos _))).trans htransfer

/-- Substitution of independently obtained failure and likelihood-tail estimates. -/
theorem finite_change_of_measure_with_failures
    {O : Type*} [Fintype O] (p q ell : O → ℝ) (E : O → Prop) (L A B : ℝ)
    (hp : ∀ omega, 0 ≤ p omega) (hq : ∀ omega, 0 ≤ q omega)
    (hsum : ∑ omega, q omega = 1)
    (hRN : ∀ omega, p omega = Real.exp (-(ell omega)) * q omega)
    (hfail : finiteMass q (fun omega => ¬E omega) ≤ A)
    (htail : finiteMass q (fun omega => L < ell omega) ≤ B) :
    Real.exp (-L) * (1 - A - B) ≤ finiteMass p E := by
  have hgood : 1 - A - B ≤ 1 - finiteMass q (fun omega => ¬E omega) -
      finiteMass q (fun omega => L < ell omega) := by linarith
  exact (mul_le_mul_of_nonneg_left hgood (le_of_lt (Real.exp_pos _))).trans
    (finite_change_of_measure_lower p q ell E L hp hq hsum hRN)

/-- Finite product distributions are normalized; no normalization axiom is added. -/
theorem product_mass_one {I A : Type*} [Fintype I] [Fintype A] [DecidableEq I]
    (q : I → A → ℝ) (hqsum : ∀ i, ∑ a, q i a = 1) :
    (∑ omega : I → A, ∏ i, q i (omega i)) = 1 := by
  classical
  rw [← Fintype.prod_sum]
  simp only [hqsum, Finset.prod_const_one]

/-- The lower bound specialized to the actual finite innovation product space. -/
theorem finite_product_event_lower
    {I A : Type*} [Fintype I] [Fintype A] [DecidableEq I] (p q : I → A → ℝ)
    (hp : ∀ i a, 0 < p i a) (hq : ∀ i a, 0 < q i a)
    (hqsum : ∀ i, ∑ a, q i a = 1) (E : (I → A) → Prop) (L : ℝ) :
    Real.exp (-L) *
      (1 - finiteMass (fun (omega : I → A) => ∏ i, q i (omega i)) (fun (omega : I → A) => ¬E omega) -
        finiteMass (fun (omega : I → A) => ∏ i, q i (omega i))
          (fun (omega : I → A) => L < ∑ i, Real.log (q i (omega i) / p i (omega i)))) ≤
      finiteMass (fun (omega : I → A) => ∏ i, p i (omega i)) E := by
  apply finite_change_of_measure_lower
  · intro omega
    exact le_of_lt (Finset.prod_pos (fun i _ => hp i (omega i)))
  · intro omega
    exact le_of_lt (Finset.prod_pos (fun i _ => hq i (omega i)))
  · exact product_mass_one q hqsum
  · intro omega
    exact (product_likelihood_identity p q hp hq omega).symm

#print axioms product_likelihood_identity
#print axioms finite_product_event_lower
end DecisionExponent
