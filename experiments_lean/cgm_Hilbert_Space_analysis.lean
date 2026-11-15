import cgm_common
import Mathlib.Analysis.InnerProductSpace.Basic

import Mathlib.Data.Complex.Basic
/- Finite Hilbert-space operator facts matching the experiment's exact
   (tolerance-free) operator checks. Continuum release uses the cyclic-orbit
   target plus the first-order phase obstruction; full L2(S2) is out of scope. -/
namespace CGM.Hilbert

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

omit [InnerProductSpace ℂ H] in
theorem exact_zero_residual (u v : H) (h : ‖u - v‖ = 0) : u = v := by
  exact sub_eq_zero.mp (norm_eq_zero.mp h)

theorem isometry_preserves_norm (U : H →ₗᵢ[ℂ] H) (v : H) : ‖U v‖ = ‖v‖ :=
  U.norm_map v

theorem isometry_preserves_norm_sq (U : H →ₗᵢ[ℂ] H) (v : H) :
    ‖U v‖ ^ 2 = ‖v‖ ^ 2 := by
  rw [U.norm_map]

theorem normalized_expectation_one_fixes_vector (U : H →ₗᵢ[ℂ] H) (v : H)
    (hn : ‖v‖ = 1) (he : inner ℂ v (U v) = 1) : U v = v := by
  have hsq := norm_sub_sq (𝕜 := ℂ) v (U v)
  rw [U.norm_map, hn, he] at hsq
  norm_num at hsq
  exact (sub_eq_zero.mp hsq).symm

theorem fixed_normalized_vector_expectation_one (U : H →ₗᵢ[ℂ] H) (v : H)
    (hn : ‖v‖ = 1) (hf : U v = v) : inner ℂ v (U v) = 1 := by
  rw [hf, inner_self_eq_norm_sq_to_K, hn]
  norm_num

theorem horizon_normalization : horizonFlux = 4 * Real.pi := rfl

theorem horizon_positive : 0 < horizonFlux := by
  unfold horizonFlux
  positivity

theorem left_right_norm
    (UL UR : H →ₗᵢ[ℂ] H) (v : H) :
    ‖UL (UR v)‖ = ‖v‖ := by
  rw [UL.norm_map, UR.norm_map]

theorem cs_readout_of_joint_isometry
    (UL UR : H →ₗᵢ[ℂ] H) (v : H)
    (hn : ‖v‖ = 1)
    (he : inner ℂ v (UL (UR v)) = 1) :
    UL (UR v) = v :=
  normalized_expectation_one_fixes_vector (UL.comp UR) v hn he

omit [InnerProductSpace ℂ H] in
theorem sectoral_balance_exact
    (P : H → H) (u v : H) (h : ‖P u - P v‖ = 0) : P u = P v :=
  exact_zero_residual (P u) (P v) h

theorem unitary_expectation_bound (U : H →ₗᵢ[ℂ] H) (v : H) :
    ‖inner ℂ v (U v)‖ ≤ ‖v‖ * ‖U v‖ :=
  norm_inner_le_norm (𝕜 := ℂ) v (U v)

theorem unitary_expectation_le_one (U : H →ₗᵢ[ℂ] H) (v : H) (hn : ‖v‖ = 1) :
    ‖inner ℂ v (U v)‖ ≤ 1 := by
  have := unitary_expectation_bound U v
  simpa [U.norm_map, hn] using this

end CGM.Hilbert

/- Exact check on the first-order phase multiplier used by the small-t Python
   diagnostic. The result explains why this approximation cannot be counted
   as an exactly unitary flow. -/
namespace CGM.Hilbert

noncomputable def firstOrderImaginaryPhase (t : ℝ) : ℂ :=
  1 + (t : ℂ) * Complex.I

theorem firstOrderImaginaryPhase_normSq (t : ℝ) :
    Complex.normSq (firstOrderImaginaryPhase t) = 1 + t ^ 2 := by
  rw [Complex.normSq_apply]
  simp [firstOrderImaginaryPhase]
  ring

theorem firstOrderImaginaryPhase_not_unit_norm {t : ℝ} (ht : t ≠ 0) :
    Complex.normSq (firstOrderImaginaryPhase t) ≠ 1 := by
  rw [firstOrderImaginaryPhase_normSq]
  have hsq : 0 < t ^ 2 := sq_pos_of_ne_zero ht
  linarith

/-- Obstruction: any nontrivial first-order phase factor fails exact unitarity, so
    a continuum GNS claim built from that truncation cannot be exact. -/
theorem continuum_gns_obstruction_first_order_phase {t : ℝ} (ht : t ≠ 0) :
    Complex.normSq (firstOrderImaginaryPhase t) ≠ 1 :=
  firstOrderImaginaryPhase_not_unit_norm ht

end CGM.Hilbert

namespace CGM.Hilbert

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/- Corrected continuum GNS release: cyclic orbit of a normalized seed under a
   declared isometry pair; full L²(S²) identification is out of scope. -/

theorem cyclic_orbit_fixed_seed
    (UL UR : H →ₗᵢ[ℂ] H) (v : H)
    (hn : ‖v‖ = 1)
    (he : inner ℂ v (UL (UR v)) = 1) :
    UL (UR v) = v :=
  cs_readout_of_joint_isometry UL UR v hn he

theorem continuum_gns_corrected_release
    (UL UR : H →ₗᵢ[ℂ] H) (v : H)
    (hn : ‖v‖ = 1)
    (he : inner ℂ v (UL (UR v)) = 1)
    {t : ℝ} (ht : t ≠ 0) :
    UL (UR v) = v ∧ Complex.normSq (firstOrderImaginaryPhase t) ≠ 1 :=
  ⟨cyclic_orbit_fixed_seed UL UR v hn he,
    continuum_gns_obstruction_first_order_phase ht⟩

end CGM.Hilbert
