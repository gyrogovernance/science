import cgm_axiomatization_data
import cgm_axiomatization_analysis
import cgm_constants_analysis
import cgm_3D_6DoF_analysis
import cgm_Hilbert_Space_analysis
import cgm_holonomy_analysis
import hqvm_kernel_analysis
import hqvm_ym_gap_analysis
import cgm_pedigree_collapse_analysis
import hqvm_gyroscopic_dynamics_analysis

/- The runner audits every theorem's axioms in cgm_lean_analysis_axioms.lean.
   Runtime correspondence remains separately recorded in the conversion report. -/

/- Named top-level release packaging theorems. Each re-exports a closed
   claim so the umbrella inventory surfaces the delivery surface. -/
namespace CGM.Release

theorem modal_representation :
    (∀ bits : BitVec 21, CGM.Modal.a1A2ImpliesA5At3 bits) ∧
      (CGM.Modal.serialFinite CGM.Modal.a1_a2_without_a5 ∧
        CGM.Modal.nonemptyFinite CGM.Modal.a1_a2_without_a5 ∧
        CGM.Modal.holdsFinite CGM.Modal.a1_a2_without_a5 .A1 ∧
        CGM.Modal.holdsFinite CGM.Modal.a1_a2_without_a5 .A2 ∧
        ¬ CGM.Modal.holdsFinite CGM.Modal.a1_a2_without_a5 .A5) :=
  ⟨CGM.Modal.a1_a2_implies_a5_at_3, CGM.Modal.a1_a2_without_a5_certificate⟩

theorem finite_action_correspondence :
    Module.finrank ℂ HQVM.StateHilbert = 4096 :=
  HQVM.stateHilbert_finrank

theorem gns_cyclic_realization
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (UL UR : H →ₗᵢ[ℂ] H) (v : H)
    (hn : ‖v‖ = 1)
    (he : inner ℂ v (UL (UR v)) = 1)
    {t : ℝ} (ht : t ≠ 0) :
    UL (UR v) = v ∧ Complex.normSq (CGM.Hilbert.firstOrderImaginaryPhase t) ≠ 1 :=
  CGM.Hilbert.continuum_gns_corrected_release UL UR v hn he ht

theorem geometry_release :
    CGM.Geometry.motionDimension 3 = 6 ∧
      CGM.Geometry.su2NegOne ≠ (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧
      CGM.Geometry.su2NegOne * CGM.Geometry.su2NegOne = 1 :=
  ⟨CGM.Geometry.three_dimensions_have_six_dof, CGM.Geometry.su2_neg_one_ne_one,
    CGM.Geometry.su2_neg_one_sq⟩

theorem aperture_quantization :
    (5 : ℝ) / 256 < CGM.apertureGap ∧ HQVM.apertureGapQ256 = 5 :=
  ⟨CGM.Holonomy.dyadic_aperture_below_gap, CGM.Holonomy.frozen_hqvm_aperture_tick_is_five⟩

theorem ym_aperture_gap_release :
    0 < CGM.apertureGap ∧
      HQVM.YMGap.grade2ChannelCount = 15 ∧
      (2 ^ HQVM.YMGap.payloadDimension) * (2 ^ HQVM.YMGap.payloadDimension) = 4096 :=
  ⟨HQVM.YMGap.aperture_gap_pos, HQVM.YMGap.grade2_channel_count,
    HQVM.YMGap.omega_cardinality_from_transport⟩

theorem pedigree_collapse_kernel :
    ((Finset.univ : Finset (Fin 256 × Fin 256)).filter (fun w =>
        HQVM.route w.1 w.2 HQVM.rest = HQVM.rest)).card = 16 ∧
      HQVM.meanMeetingDistinct 4096 128 4 = (16900096 : ℚ) / 4095 ∧
      ((List.map HQVM.shellCount [0, 1, 2, 3, 4, 5, 6]).foldl
        (fun acc x => acc + x ^ 2) 0 : ℕ) = 4096 * 924 ∧
      Fintype.card HQVM.State = 4096 :=
  ⟨HQVM.closing_word_count HQVM.rest, HQVM.full_rank_mean_meeting,
    HQVM.shell_collision_mass, HQVM.omega_cardinality_pc⟩

end CGM.Release
