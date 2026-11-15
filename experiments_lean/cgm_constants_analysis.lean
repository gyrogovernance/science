import cgm_common

namespace CGM

theorem unity_angle : thetaUNA = Real.pi / 4 := by
  unfold thetaUNA unityAmplitude
  rw [show 1 / Real.sqrt 2 = Real.cos (Real.pi / 4) by
    rw [Real.cos_pi_div_four]
    have hs : (Real.sqrt (2 : ℝ)) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hn : Real.sqrt (2 : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by norm_num))
    field_simp
    nlinarith]
  exact Real.arccos_cos (by positivity) (by nlinarith [Real.pi_pos])

theorem stage_closure : stageDefect = 0 := by
  rw [stageDefect, unity_angle]
  unfold thetaCS thetaONA
  ring

theorem aperture_positive : 0 < aperture := by
  unfold aperture
  positivity

theorem aperture_square : aperture ^ 2 = 1 / (8 * Real.pi) := by
  unfold aperture
  have hs : (Real.sqrt (2 * Real.pi)) ^ 2 = 2 * Real.pi :=
    Real.sq_sqrt (by positivity)
  rw [div_pow, mul_pow, hs]
  ring

theorem flux_aperture_invariant : horizonFlux * aperture ^ 2 = (1 / 2 : ℝ) := by
  rw [aperture_square]
  unfold horizonFlux
  field_simp
  ring

theorem chirality_aperture_invariant : thetaCS / aperture ^ 2 = 4 * Real.pi ^ 2 := by
  rw [aperture_square]
  unfold thetaCS
  field_simp
  ring

theorem closure_gap_sum : closureRatio + apertureGap = 1 := by
  unfold apertureGap
  ring

theorem aperture_partition : dualPoleAngle + aperture * apertureGap = aperture := by
  unfold apertureGap closureRatio
  field_simp [ne_of_gt aperture_positive]
  ring

end CGM
