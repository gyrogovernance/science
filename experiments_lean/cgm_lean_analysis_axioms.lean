import cgm_lean_analysis
import Batteries.Tactic.OpenPrivate

#print axioms CGM.Geometry.six_dof_selects_three_dimensions
#print axioms CGM.Geometry.three_dimensions_have_six_dof
#print axioms CGM.Geometry.depth4_second_difference
#print axioms CGM.Geometry.global_second_balance_forces_commutation
#print axioms CGM.Geometry.noncommutation_obstructs_global_second_balance
#print axioms CGM.Geometry.projected_second_balance
#print axioms CGM.Geometry.bch_third_difference_is_commutator
#print axioms CGM.Geometry.depth4_bch_third_difference
#print axioms CGM.Geometry.global_bch_third_balance_forces_commutation
#print axioms CGM.Geometry.projected_bch_third_balance
#print axioms CGM.Geometry.su2_neg_one_sq
#print axioms CGM.Geometry.su2_neg_one_ne_one
#print axioms CGM.Geometry.su2_neg_one_det
#print axioms CGM.Geometry.su2_neg_one_unitary
#print axioms CGM.Geometry.su2_neg_one_central
#print axioms CGM.Geometry.six_dof_compatible_with_spin_kernel
#print axioms CGM.Geometry.operational_3d_6dof_release
#print axioms CGM.Modal.equalityAt_satisfies_formula
#print axioms CGM.Modal.oppositionAt_satisfies_formula
#print axioms CGM.Modal.balanceAt_satisfies_formula
#print axioms CGM.Modal.A1_satisfies_formula
#print axioms CGM.Modal.A2_satisfies_formula
#print axioms CGM.Modal.A3_satisfies_formula
#print axioms CGM.Modal.A4_satisfies_formula
#print axioms CGM.Modal.A5_satisfies_formula
#print axioms CGM.Modal.dual_balance_reconstructs
#print axioms CGM.Modal.prior_conditions_imply_ingress
#print axioms CGM.Modal.nonnecessity_has_witness
#print axioms CGM.Modal.una_has_unequal_successor
#print axioms CGM.Modal.ona_has_equal_successor
#print axioms CGM.Modal.omega_swap_rest
#print axioms CGM.Modal.omega_complement_rest
#print axioms CGM.Modal.omega_swap_eq_complement_at_rest
#print axioms CGM.Modal.omega_complement_rest_ne_rest
#print axioms CGM.Modal.omega_frame_not_A1
#print axioms CGM.Modal.omega_frame_source_unique
#print axioms CGM.Modal.omega_frame_status
#print axioms CGM.Modal.byte_frame_source
#print axioms CGM.Modal.byte_frame_successors
#print axioms CGM.Modal.byte_frame_distinct_successors
#print axioms CGM.Modal.byte_frame_right_leaves_source
#print axioms CGM.Modal.translation_bytes_unequal_q
#print axioms CGM.Modal.byte_frame_translation_distinct
#print axioms CGM.Modal.holdsBitFrame_iff_Atomic_holds
#print axioms CGM.Modal.chirality_right_of_source
#print axioms CGM.Modal.chirality_not_left_of_source
#print axioms CGM.Modal.a1_right_successor_source
#print axioms CGM.Modal.a1_not_rls_of_source
#print axioms CGM.Modal.a1_equality_iff_not_lrs
#print axioms CGM.Modal.a1_lrs_of_not_equality
#print axioms CGM.Modal.a1_left_exits_source
#print axioms CGM.Modal.a1_forbids_universal_source
#print axioms CGM.Modal.fin3_third
#print axioms CGM.Modal.false_of_egress_not_ona_unique_source
#print axioms CGM.Modal.false_of_egress_not_ona_two_sources
#print axioms CGM.Modal.egress_implies_ona_on_three
#print axioms CGM.Modal.a1_a2_implies_a5_on_three
#print axioms CGM.Modal.a1_a2_implies_a5_at_3
#print axioms CGM.Modal.full_system_certificate
#print axioms CGM.Modal.a1_a2_without_a5_certificate
#print axioms CGM.Modal.pre_bu_without_egress_certificate
#print axioms CGM.Modal.egress_without_ingress_certificate
#print axioms CGM.Modal.cs_without_una_certificate
#print axioms CGM.Modal.una_without_ona_certificate
#print axioms CGM.Modal.cs_egress_without_ona_certificate
#print axioms CGM.Modal.entailment_table_certificates
#print axioms CGM.unity_angle
#print axioms CGM.stage_closure
#print axioms CGM.aperture_positive
#print axioms CGM.aperture_square
#print axioms CGM.flux_aperture_invariant
#print axioms CGM.chirality_aperture_invariant
#print axioms CGM.closure_gap_sum
#print axioms CGM.aperture_partition
#print axioms CGM.Hilbert.exact_zero_residual
#print axioms CGM.Hilbert.isometry_preserves_norm
#print axioms CGM.Hilbert.isometry_preserves_norm_sq
#print axioms CGM.Hilbert.normalized_expectation_one_fixes_vector
#print axioms CGM.Hilbert.fixed_normalized_vector_expectation_one
#print axioms CGM.Hilbert.horizon_normalization
#print axioms CGM.Hilbert.horizon_positive
#print axioms CGM.Hilbert.left_right_norm
#print axioms CGM.Hilbert.cs_readout_of_joint_isometry
#print axioms CGM.Hilbert.sectoral_balance_exact
#print axioms CGM.Hilbert.unitary_expectation_bound
#print axioms CGM.Hilbert.unitary_expectation_le_one
#print axioms CGM.Hilbert.firstOrderImaginaryPhase_normSq
#print axioms CGM.Hilbert.firstOrderImaginaryPhase_not_unit_norm
#print axioms CGM.Hilbert.continuum_gns_obstruction_first_order_phase
#print axioms CGM.Hilbert.cyclic_orbit_fixed_seed
#print axioms CGM.Hilbert.continuum_gns_corrected_release
#print axioms CGM.Holonomy.palindrome_conjugation
#print axioms CGM.Holonomy.path_composite_assoc
#print axioms CGM.Holonomy.path_inverse_composite
#print axioms CGM.Holonomy.conjugation_preserves_nonidentity
#print axioms CGM.Holonomy.path_retraced_identity
#print axioms CGM.Holonomy.conjugation_preserves_trace
#print axioms CGM.Holonomy.positive_dual_angle
#print axioms CGM.Holonomy.half_radius_positive
#print axioms CGM.Holonomy.ona_inside_speed_ball
#print axioms CGM.Holonomy.aperture_inside_speed_ball
#print axioms CGM.Holonomy.declared_dual_angle_positive
#print axioms CGM.Holonomy.positive_opening_iff
#print axioms CGM.Holonomy.arctan_lt_self
#print axioms CGM.Holonomy.arctan_gt_sqrt_ratio
#print axioms CGM.Holonomy.tw_orthogonal_collapse
#print axioms CGM.Holonomy.dual_pole_eq_double_orthogonal_wigner
#print axioms CGM.Holonomy.ona_half_radius_lt_49_100
#print axioms CGM.Holonomy.four_k_ona_lt_one_add_sqrt_ma
#print axioms CGM.Holonomy.dual_pole_lt_aperture
#print axioms CGM.Holonomy.positive_opening
#print axioms CGM.Holonomy.half_radius_strictMonoOn
#print axioms CGM.Holonomy.half_radius_at_pi_d4_lt
#print axioms CGM.Holonomy.ona_half_radius_lt_4853_10000
#print axioms CGM.Holonomy.dyadic_gap_iff
#print axioms CGM.Holonomy.dyadic_aperture_below_gap
#print axioms CGM.Holonomy.dyadic_aperture_above_gap
#print axioms CGM.Holonomy.dyadic_aperture_unique_nearest
#print axioms CGM.Holonomy.scaled_aperture_gap_interval
#print axioms CGM.Holonomy.aperture_tick_absolute_error_lt_half_tick
#print axioms CGM.Holonomy.aperture_tick_relative_error_lt_tenth
#print axioms CGM.Holonomy.aperture_tick_five_is_unique_nearest
#print axioms CGM.Holonomy.frozen_hqvm_aperture_tick_is_five
#print axioms CGM.Holonomy.frozen_hqvm_aperture_tick_is_unique_nearest
#print axioms CGM.Holonomy.rotor_x_unitary
#print axioms CGM.Holonomy.rotor_y_unitary
#print axioms CGM.Holonomy.rotor_x_determinant
#print axioms CGM.Holonomy.rotor_y_determinant
#print axioms CGM.Holonomy.rotor_commutator_trace
#print axioms CGM.Holonomy.half_angle_sine_square
#print axioms CGM.Holonomy.threshold_su2_half_trace
#print axioms CGM.Holonomy.threshold_su2_closed_form
#print axioms CGM.Holonomy.arctan_taylor_lower
#print axioms CGM.Holonomy.arctan_taylor_upper
#print axioms CGM.Holonomy.arctan_taylor_lower_seventh
#print axioms CGM.geometricMeanAction_exact
#print axioms CGM.geometricZeta_aperture_form
#print axioms CGM.sqrt_ratio_identity
#print axioms CGM.geometricZeta_closed_form
#print axioms CGM.sqrt_two_pi_certified_bounds
#print axioms CGM.aperture_certified_interval
#print axioms CGM.scaled_aperture_gap_decimal_interval
#print axioms CGM.canonicalCurvatureRatio_eq_formula
#print axioms CGM.canonicalCurvatureRatio_certified_interval
#print axioms CGM.canonicalCurvatureRatio_source_decimal_error
#print axioms CGM.measured_alpha_uses_canonical_curvature_ratio
#print axioms CGM.alphaBase_rho_form
#print axioms CGM.alpha_base_zeta_invariant
#print axioms CGM.commutator_residual_relation
#print axioms CGM.alpha_correction_chain_expands
#print axioms CGM.corrected_alpha_aperture_form
#print axioms CGM.Release.modal_representation
#print axioms CGM.Release.finite_action_correspondence
#print axioms CGM.Release.gns_cyclic_realization
#print axioms CGM.Release.geometry_release
#print axioms CGM.Release.aperture_quantization
#print axioms CGM.Release.ym_aperture_gap_release
#print axioms CGM.Release.pedigree_collapse_kernel
#print axioms HQVM.state_xor_zero
#print axioms HQVM.state_xor_assoc
#print axioms HQVM.chirality_xor
#print axioms HQVM.byteSignature_odd
#print axioms HQVM.wordSignature_parity_eq_decide
#print axioms HQVM.xor_eq_self_iff_right_zero
#print axioms HQVM.even_signature_fixed_iff
#print axioms HQVM.odd_signature_fixed_iff
#print axioms HQVM.chirality_recover_b
#print axioms HQVM.chirality_recover_a
#print axioms HQVM.chirality_recover_chi
#print axioms HQVM.chirality_step
#print axioms HQVM.foldl_xor_q
#print axioms HQVM.runWord_chirality
#print axioms HQVM.rest_chirality
#print axioms HQVM.swap_gate_identity
#print axioms HQVM.complement_gate_identity
#print axioms HQVM.swap_then_complement_word_is_identity
#print axioms HQVM.gate_F_not_byte_realizable
#print axioms HQVM.gate_F_odd_word_impossible
#print axioms HQVM.gate_F_palindrome_realizable
#print axioms HQVM.gate_F_no_fixed_point
#print axioms HQVM.gate_F_complement
#print axioms HQVM.orientedTriangles_two
#print axioms HQVM.orientedTriangles_three
#print axioms HQVM.orientedTriangles_four
#print axioms HQVM.orientedTriangles_profile
#print axioms HQVM.inverse_two_step
#print axioms HQVM.inverse_two_step_iff
#print axioms HQVM.inverse_partner_iff_swapped_realized
#print axioms HQVM.diagonal_byte_self_inverse
#print axioms HQVM.inverse_two_step_offset_ne
#print axioms HQVM.translation_preserves_chirality
#print axioms HQVM.translation_reaches_max_shell
#print axioms HQVM.route_eq_step
#print axioms HQVM.route_closes_iff
#print axioms HQVM.route_closes_q
#print axioms HQVM.palindrome_signature
#print axioms HQVM.palindrome_chirality_neutral
#print axioms HQVM.palindrome_is_translation
#print axioms HQVM.tauA_horizon
#print axioms HQVM.tauFiber_00
#print axioms HQVM.tauFiber_63
#print axioms HQVM.tauFiber_0_63
#print axioms HQVM.tauFiber_63_0
#print axioms HQVM.partnerCountF_of_00
#print axioms HQVM.partnerCountF_of_63
#print axioms HQVM.partnerCountF_of_0_63
#print axioms HQVM.partnerCountF_of_63_0
#print axioms HQVM.partnerCountF_of_closing
#print axioms HQVM.partnerCountF_of_nonclosing
#print axioms HQVM.closing_class_card
#print axioms HQVM.sum_partnerCountF
#print axioms HQVM.closing_finset_card
#print axioms HQVM.closing_pair_count_list
#print axioms HQVM.closing_first_bytes
#print axioms HQVM.closing_partner_count_two
#print axioms HQVM.closing_word_count
#print axioms HQVM.omega_cardinality_pc
#print axioms HQVM.xor_eq_translateBoth
#print axioms HQVM.parental_route_commutator_eq_translateBoth
#print axioms HQVM.coalescence_loop_preserves_chirality
#print axioms HQVM.shared_byte_preserves_distinct
#print axioms HQVM.full_rank_mean_meeting
#print axioms HQVM.binary_collision_stationary
#print axioms HQVM.shell_collision_mass
#print axioms HQVM.thermal_partition_Z
#print axioms HQVM.thermal_collision_C
#print axioms HQVM.byte_depth_two_reaches_all
#print axioms HQVM.route_multiplicity_exponent_pos
#print axioms HQVM.xor_left_comm
#print axioms HQVM.xor_cancel_left
#print axioms HQVM.skew_shape
#print axioms HQVM.skew_fibre
#print axioms HQVM.fibre_velocity
#print axioms HQVM.fibre_static_iff
#print axioms HQVM.epsA_two_valued
#print axioms HQVM.static_at_zero
#print axioms HQVM.static_at_mask
#print axioms HQVM.mirror_involution
#print axioms HQVM.step_mirror
#print axioms HQVM.wTwo_shape_step
#print axioms HQVM.wTwo_cycle_closes
#print axioms HQVM.runWord_append
#print axioms HQVM.familyWord_step
#print axioms HQVM.zTwo_cycle_closes
#print axioms HQVM.cycle_time_zero
#print axioms HQVM.zmod_two_hom_eq_zero
#print axioms HQVM.aperture_identity
#print axioms HQVM.horizon_location
#print axioms HQVM.surface_gravity_ratio
#print axioms HQVM.lift_clock_exists
#print axioms HQVM.membrane_poisson
#print axioms HQVM.membrane_volume
#print axioms HQVM.torsion_constant
#print axioms HQVM.cycle_factor
#print axioms HQVM.alpha_base_form
#print axioms HQVM.mass_anchor_degeneracy
#print axioms HQVM.inverse_step
#print axioms HQVM.step_inverse
#print axioms HQVM.step_is_injective
#print axioms HQVM.byte_transport_certificate
#print axioms HQVM.chirality_transport
#print axioms HQVM.swap_involution
#print axioms HQVM.complement_involution
#print axioms HQVM.gates_commute
#print axioms HQVM.complement_swap_involution
#print axioms HQVM.signature_composition
#print axioms HQVM.byte_signature_correct
#print axioms HQVM.word_signature_correct
#print axioms HQVM.omega_cardinality
#print axioms HQVM.translation_byte_certificate
#print axioms HQVM.depth_two_reachability
#print axioms HQVM.frozen_swap_gate
#print axioms HQVM.frozen_complement_gate
#print axioms HQVM.frozen_complement_swap_gate
#print axioms HQVM.byte_commutator_defect
#print axioms HQVM.commutator_projection_closes
#print axioms HQVM.simultaneous_translation_distance
#print axioms HQVM.commutator_hamming_displacement
#print axioms HQVM.byte_commutation_iff_transport_equal
#print axioms HQVM.even_word_signature_involution
#print axioms HQVM.two_step_involution
#print axioms HQVM.four_step_involution
#print axioms HQVM.shell_distribution
#print axioms HQVM.uniform_q_cover
#print axioms HQVM.uniform_signature_shadow
#print axioms HQVM.fold_distribution
#print axioms HQVM.shell_partition
#print axioms HQVM.wordEquiv_apply
#print axioms HQVM.stateHilbert_finrank
#print axioms HQVM.inverseSignature_left
#print axioms HQVM.inverseSignature_right
#print axioms HQVM.frozenGateHilbert_single
#print axioms HQVM.frozenGateHilbert_preserves_inner
#print axioms HQVM.stepHilbert_apply
#print axioms HQVM.stepHilbert_single
#print axioms HQVM.stepHilbert_norm
#print axioms HQVM.stepHilbert_inner
#print axioms HQVM.frozenByteHilbert_single
#print axioms HQVM.frozenByteHilbert_preserves_inner
#print axioms HQVM.wordHilbert_single
#print axioms HQVM.wordHilbert_inner
#print axioms HQVM.YMGap.grade2_channel_count
#print axioms HQVM.YMGap.omega_cardinality_from_transport
#print axioms HQVM.YMGap.shell_count
#print axioms HQVM.YMGap.byte_alphabet_size
#print axioms HQVM.YMGap.aperture_gap_pos
#print axioms HQVM.YMGap.gap_floor_dyadic_bound
#print axioms HQVM.YMGap.wilson_grade2_lock
#print axioms HQVM.YMGap.k4_order
#print axioms HQVM.YMGap.q8_order
#print axioms HQVM.YMGap.q8_is_z2_extension_of_k4
#print axioms HQVM.YMGap.oriented_gi_sector_size
#print axioms HQVM.YMGap.aperture_kernel_tick_identity
#print axioms HQVM.YMGap.delta_ruler_identity
#print axioms HQVM.YMGap.clay_interface_finite_gap
#print axioms HQVM.YMGap.continuum_transfer_requires_os_hypotheses


/- Machine-readable inventory from Lean's compiled environment, grouped by the
   module that owns each declaration. This includes private names and compiler
   auxiliaries that a source text scan cannot discover. -/
open Lean Elab Command

private def projectModules : Array Name := #[
  `cgm_common,
  `cgm_constants_analysis,
  `cgm_axiomatization_analysis,
  `cgm_axiomatization_data,
  `cgm_3D_6DoF_analysis,
  `cgm_Hilbert_Space_analysis,
  `cgm_holonomy_analysis,
  `hqvm_common,
  `hqvm_data,
  `hqvm_kernel_analysis,
  `hqvm_ym_gap_analysis,
  `cgm_pedigree_collapse_analysis,
  `hqvm_gyroscopic_dynamics_analysis,
  `cgm_lean_analysis
]

run_cmd do
  let env ← getEnv
  liftIO <| IO.println "CGM_ENV_BEGIN"
  for moduleName in projectModules do
    let some moduleIdx := env.moduleIdxForModule? moduleName
      | throwError "compiled environment is missing project module {moduleName}"
    let declarations := env.declsInModuleIdx moduleIdx
    liftIO <| IO.println s!"CGM_ENV_MODULE\t{moduleName}\t{declarations.length}"
    for declarationName in declarations do
      let kind := match env.find? declarationName with
        | none => "compiler_auxiliary"
        | some (.axiomInfo _) => "axiom"
        | some (.thmInfo _) => "theorem"
        | some (.defnInfo _) => "definition"
        | some (.opaqueInfo _) => "opaque"
        | some (.quotInfo _) => "quotient"
        | some (.inductInfo _) => "inductive"
        | some (.ctorInfo _) => "constructor"
        | some (.recInfo _) => "recursor"
      liftIO <| IO.println s!"CGM_ENV_DECL\t{moduleName}\t{kind}\t{declarationName}"
      if kind == "theorem" || kind == "opaque" || kind == "axiom" then
        let dependencies ← Lean.collectAxioms declarationName
        let axiomNames := String.intercalate "," (dependencies.toList.map toString)
        liftIO <| IO.println s!"CGM_ENV_AXIOMS\t{moduleName}\t{declarationName}\t{axiomNames}"
  liftIO <| IO.println "CGM_ENV_END"
