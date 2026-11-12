import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

set_option autoImplicit false
open MeasureTheory
open scoped InnerProductSpace RealInnerProductSpace
namespace DecisionExponent

/-- Positive clipping is one-Lipschitz, including at the switching point. -/
theorem clip_negative_lipschitz (x y : ℝ) :
    |max (-x) 0 - max (-y) 0| ≤ |x - y| := by
  have h := abs_max_sub_max_le_abs (-x) (-y) 0
  simpa only [neg_sub_neg, abs_sub_comm] using h

/-- Integration against a probability kernel preserves this Lipschitz bound. -/
theorem clipping_integral_lipschitz
    {S : Type*} [MeasurableSpace S] (mu : Measure S) [IsProbabilityMeasure mu]
    (g h : S → ℝ) (C : ℝ)
    (hg : Integrable (fun s => max (-(g s)) 0) mu)
    (hh : Integrable (fun s => max (-(h s)) 0) mu)
    (hbound : ∀ s, |g s - h s| ≤ C) :
    |(∫ s, max (-(g s)) 0 ∂mu) - (∫ s, max (-(h s)) 0 ∂mu)| ≤ C := by
  rw [← integral_sub hg hh]
  have hb : ∀ s, ‖max (-(g s)) 0 - max (-(h s)) 0‖ ≤ C := by
    intro s
    rw [Real.norm_eq_abs]
    exact (clip_negative_lipschitz (g s) (h s)).trans (hbound s)
  have hi := norm_integral_le_of_norm_le_const (μ := mu) (Filter.Eventually.of_forall hb)
  simpa [Real.norm_eq_abs] using hi

/-- Abstract Hilbert-kernel form of D_b's bound. Kernel-norm and integrability
hypotheses are explicit; no estimate for D itself is a hypothesis. -/
theorem clipping_memory_lipschitz
    {H S : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [MeasurableSpace S] (mu : Measure S) [IsProbabilityMeasure mu]
    (k : S → H) (K : ℝ) (hk : ∀ s, ‖k s‖ ≤ K) (u v : H)
    (hu : Integrable (fun s => max (-(1 + ⟪k s, u⟫_ℝ)) 0) mu)
    (hv : Integrable (fun s => max (-(1 + ⟪k s, v⟫_ℝ)) 0) mu) :
    |(∫ s, max (-(1 + ⟪k s, u⟫_ℝ)) 0 ∂mu) -
      (∫ s, max (-(1 + ⟪k s, v⟫_ℝ)) 0 ∂mu)| ≤ K * ‖u - v‖ := by
  apply clipping_integral_lipschitz mu _ _ _ hu hv
  intro s
  calc
    |(1 + ⟪k s, u⟫_ℝ) - (1 + ⟪k s, v⟫_ℝ)| = |⟪k s, u - v⟫_ℝ| := by
      rw [inner_sub_right]
      congr 1
      ring
    _ ≤ ‖k s‖ * ‖u - v‖ := abs_real_inner_le_norm _ _
    _ ≤ K * ‖u - v‖ := mul_le_mul_of_nonneg_right (hk s) (norm_nonneg _)

/-- A positive Volterra fixed point has the sharp order bound used in Theorem B.
The measures encode the positive unit-mass exponential kernels. -/
theorem fixed_point_order_bound
    {S : Type*} [MeasurableSpace S] (mu : S → Measure S)
    (hprob : ∀ t, IsProbabilityMeasure (mu t))
    (g d : S → ℝ) (epsilon rho : ℝ) (he : 0 ≤ epsilon)
    (hi : ∀ t, Integrable (fun s => max (-(g s) - d s) 0) (mu t))
    (hfixed : ∀ t, d t = epsilon * ∫ s, max (-(g s) - d s) 0 ∂(mu t))
    (hrho : ∀ s, max (-(g s)) 0 ≤ rho) :
    ∀ t, 0 ≤ d t ∧ d t ≤ epsilon * rho := by
  have hd : ∀ t, 0 ≤ d t := by
    intro t
    rw [hfixed t]
    exact mul_nonneg he (integral_nonneg (fun s => le_max_right _ _))
  intro t
  letI : IsProbabilityMeasure (mu t) := hprob t
  refine ⟨hd t, ?_⟩
  have hint : (∫ s, max (-(g s) - d s) 0 ∂(mu t)) ≤ rho := by
    have h := integral_mono (hi t) (integrable_const rho) (fun s =>
      (max_le_max (sub_le_self _ (hd s)) le_rfl).trans (hrho s))
    simpa using h
  rw [hfixed t]
  exact mul_le_mul_of_nonneg_left hint he

/-- Uniform quadratic remainder, directly from the fixed-point equation. -/
theorem fixed_point_quadratic_remainder
    {S : Type*} [MeasurableSpace S] (mu : S → Measure S)
    (hprob : ∀ t, IsProbabilityMeasure (mu t))
    (g d : S → ℝ) (epsilon rho : ℝ) (he : 0 ≤ epsilon)
    (hi : ∀ t, Integrable (fun s => max (-(g s) - d s) 0) (mu t))
    (hg : ∀ t, Integrable (fun s => max (-(g s)) 0) (mu t))
    (hfixed : ∀ t, d t = epsilon * ∫ s, max (-(g s) - d s) 0 ∂(mu t))
    (hrho : ∀ s, max (-(g s)) 0 ≤ rho) (t : S) :
    |d t - epsilon * (∫ s, max (-(g s)) 0 ∂(mu t))| ≤ epsilon ^ 2 * rho := by
  letI : IsProbabilityMeasure (mu t) := hprob t
  have hd := fixed_point_order_bound mu hprob g d epsilon rho he hi hfixed hrho
  have hbound : ∀ s, |(g s + d s) - g s| ≤ epsilon * rho := by
    intro s
    simpa only [add_sub_cancel_left, abs_of_nonneg (hd s).1] using (hd s).2
  have hi' : Integrable (fun s => max (-(g s + d s)) 0) (mu t) := by
    simpa only [neg_add_rev, add_comm, sub_eq_add_neg] using hi t
  have hdiff := clipping_integral_lipschitz (mu t) (fun s => g s + d s) g
    (epsilon * rho) hi' (hg t) hbound
  rw [hfixed t]
  have heq : (∫ s, max (-(g s) - d s) 0 ∂(mu t)) =
      (∫ s, max (-(g s + d s)) 0 ∂(mu t)) := by
    congr 1
    ext s
    congr 1
    ring
  rw [heq, ← mul_sub, abs_mul, abs_of_nonneg he]
  nlinarith [mul_le_mul_of_nonneg_left hdiff he]

#print axioms clipping_memory_lipschitz
#print axioms fixed_point_quadratic_remainder
end DecisionExponent
