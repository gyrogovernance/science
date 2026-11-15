import cgm_constants_analysis
import hqvm_data
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv

namespace CGM.Holonomy

/- Path transport cancels retraced legs by conjugation. This result holds in
   any group; a numerical rotation-angle comparison is not a premise. -/
theorem palindrome_conjugation {G : Type*} [Group G] (A E I : G) :
    A⁻¹ * I * E * A = A⁻¹ * (I * E) * A := by simp [mul_assoc]

/- Path identity: retracing a leg then conjugating recovers the conjugated
   composite; left-to-right and right-to-left composites remain distinct names. -/
theorem path_composite_assoc {G : Type*} [Group G] (A B C : G) :
    (A * B) * C = A * (B * C) :=
  mul_assoc A B C

theorem path_inverse_composite {G : Type*} [Group G] (A B : G) :
    (A * B)⁻¹ = B⁻¹ * A⁻¹ :=
  mul_inv_rev A B

theorem conjugation_preserves_nonidentity {G : Type*} [Group G] (A H : G) :
    A⁻¹ * H * A = 1 ↔ H = 1 := by
  constructor
  · intro h
    have hh := congrArg (fun x => A * x * A⁻¹) h
    simpa [mul_assoc] using hh
  · intro h
    simp [h]

/-- Conjugation by a retraced leg preserves identity of the transported holonomy. -/
theorem path_retraced_identity {G : Type*} [Group G] (A H : G) :
    A⁻¹ * H * A = 1 ↔ H = 1 :=
  conjugation_preserves_nonidentity A H

theorem conjugation_preserves_trace {n : Type*} [Fintype n] [DecidableEq n]
    (A H B : Matrix n n ℝ) (hBA : B * A = 1) :
    Matrix.trace (A * H * B) = Matrix.trace H := by
  rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, hBA, Matrix.one_mul]

theorem positive_dual_angle (h1 : 0 < halfRapidityRadius thetaONA)
    (h2 : 0 < halfRapidityRadius aperture) : 0 < dualPoleAngle := by
  unfold dualPoleAngle
  exact mul_pos (by norm_num) (Real.arctan_pos.mpr (mul_pos h1 h2))

theorem half_radius_positive (beta : ℝ) (h : 0 < beta) :
    0 < halfRapidityRadius beta := by
  unfold halfRapidityRadius
  exact div_pos h (by positivity)

theorem ona_inside_speed_ball : 0 < thetaONA ∧ thetaONA < 1 := by
  unfold thetaONA
  constructor
  · positivity
  · linarith [Real.pi_lt_four]

theorem aperture_inside_speed_ball : 0 < aperture ∧ aperture < 1 := by
  refine ⟨aperture_positive, ?_⟩
  have hs := aperture_square
  have hp := Real.pi_gt_three
  have hu : aperture ^ 2 < 1 := by
    rw [hs]
    exact (div_lt_one (by positivity)).mpr (by linarith)
  nlinarith [aperture_positive]

theorem declared_dual_angle_positive : 0 < dualPoleAngle :=
  positive_dual_angle (half_radius_positive _ ona_inside_speed_ball.1)
    (half_radius_positive _ aperture_positive)

theorem positive_opening_iff : 0 < apertureGap ↔ dualPoleAngle < aperture := by
  unfold apertureGap closureRatio
  rw [sub_pos, div_lt_one aperture_positive]

/- For positive arguments, arctan lies strictly below the identity. -/
theorem arctan_lt_self {x : ℝ} (hx : 0 < x) : Real.arctan x < x := by
  have hpos : 0 < Real.arctan x := Real.arctan_pos.mpr hx
  have hlt : Real.arctan x < Real.pi / 2 := Real.arctan_lt_pi_div_two x
  have := Real.lt_tan hpos hlt
  rwa [Real.tan_arctan x] at this

/- A sharper lower bound, obtained from sin (arctan x) < arctan x. -/
theorem arctan_gt_sqrt_ratio {x : ℝ} (hx : 0 < x) :
    x / Real.sqrt (1 + x ^ 2) < Real.arctan x := by
  have hy : 0 < Real.arctan x := Real.arctan_pos.mpr hx
  have hsin : Real.sin (Real.arctan x) < Real.arctan x := Real.sin_lt hy
  rw [Real.sin_arctan] at hsin
  exact hsin

/- Orthogonal Thomas-Wigner angle (Python tw_angle_unequal). -/
noncomputable def twAngleUnequal (beta1 beta2 theta : ℝ) : ℝ :=
  let z := halfRapidityRadius beta1 * halfRapidityRadius beta2
  2 * Real.arctan (Real.sin theta * z / (1 + Real.cos theta * z))

theorem tw_orthogonal_collapse (beta1 beta2 : ℝ) :
    twAngleUnequal beta1 beta2 (Real.pi / 2) =
      2 * Real.arctan (halfRapidityRadius beta1 * halfRapidityRadius beta2) := by
  unfold twAngleUnequal
  simp [Real.sin_pi_div_two, Real.cos_pi_div_two]

/- The dual-pole angle is twice the orthogonal Wigner half-angle. -/
theorem dual_pole_eq_double_orthogonal_wigner :
    dualPoleAngle = 2 * twAngleUnequal thetaONA aperture (Real.pi / 2) := by
  rw [tw_orthogonal_collapse]
  unfold dualPoleAngle
  ring

/- k(π/4) < 49/100 by clearing the radical and squaring. -/
theorem ona_half_radius_lt_49_100 : halfRapidityRadius thetaONA < (49 : ℝ) / 100 := by
  unfold halfRapidityRadius thetaONA
  have hden : 0 < 1 + Real.sqrt (1 - (Real.pi / 4) ^ 2) := by positivity
  rw [div_lt_iff₀ hden]
  have hπu : Real.pi < (315 : ℝ) / 100 := by
    have := Real.pi_lt_d2; norm_num at this ⊢; exact this
  have hπl : (314 : ℝ) / 100 < Real.pi := by
    have := Real.pi_gt_d2; norm_num at this ⊢; exact this
  have hpos : 0 < (25 : ℝ) * Real.pi / 49 - 1 := by
    have : (49 : ℝ) / 25 < Real.pi := by linarith [hπl]
    linarith
  -- Equivalent after multiplying by 100/49: π/4 < (49/100)(1+sqrt)
  -- iff 25π/49 - 1 < sqrt(1-(π/4)²)
  have htarget : (25 : ℝ) * Real.pi / 49 - 1 < Real.sqrt (1 - (Real.pi / 4) ^ 2) := by
    rw [← Real.sqrt_sq hpos.le]
    apply Real.sqrt_lt_sqrt (by positivity)
    -- (25π/49 - 1)² < 1 - π²/16
    nlinarith [hπu, hπl, sq_nonneg (Real.pi - 3), sq_nonneg (Real.pi - 16 / 5)]
  linarith [htarget]

/- 4 k(π/4) < 1 + sqrt(1 - m_a²). -/
theorem four_k_ona_lt_one_add_sqrt_ma :
    4 * halfRapidityRadius thetaONA < 1 + Real.sqrt (1 - aperture ^ 2) := by
  have hk : 4 * halfRapidityRadius thetaONA < (196 : ℝ) / 100 := by
    linarith [ona_half_radius_lt_49_100]
  have hma2 : aperture ^ 2 < (1 : ℝ) / 25 := by
    rw [aperture_square]
    have hπ : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
    have : (1 : ℝ) / (8 * Real.pi) < 1 / 25 := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    exact this
  have hrest : (24 : ℝ) / 25 < 1 - aperture ^ 2 := by linarith
  have hsqrt : Real.sqrt ((24 : ℝ) / 25) < Real.sqrt (1 - aperture ^ 2) :=
    Real.sqrt_lt_sqrt (by positivity) hrest
  -- sqrt(24/25) > 24/25, hence 1 + sqrt(24/25) > 196/100
  have hstrict : (96 : ℝ) / 100 < Real.sqrt ((24 : ℝ) / 25) := by
    have hlt : ((96 : ℝ) / 100) ^ 2 < (24 : ℝ) / 25 := by norm_num
    have hnn : 0 ≤ (96 : ℝ) / 100 := by norm_num
    rw [← Real.sqrt_sq hnn]
    exact Real.sqrt_lt_sqrt (by positivity) hlt
  linarith

theorem dual_pole_lt_aperture : dualPoleAngle < aperture := by
  set z := halfRapidityRadius thetaONA * halfRapidityRadius aperture with hz_def
  have hz0 : 0 < z :=
    mul_pos (half_radius_positive _ ona_inside_speed_ball.1)
      (half_radius_positive _ aperture_positive)
  have htan : dualPoleAngle < 4 * z := by
    unfold dualPoleAngle z
    linarith [arctan_lt_self (mul_pos
      (half_radius_positive _ ona_inside_speed_ball.1)
      (half_radius_positive _ aperture_positive))]
  have hden : 0 < 1 + Real.sqrt (1 - aperture ^ 2) := by
    have : aperture ^ 2 < 1 :=
      (sq_lt_one_iff₀ aperture_positive.le).mpr aperture_inside_speed_ball.2
    positivity
  have : 4 * z < aperture := by
    have hkma : z = halfRapidityRadius thetaONA * aperture /
        (1 + Real.sqrt (1 - aperture ^ 2)) := by
      unfold z halfRapidityRadius; ring
    rw [hkma, mul_div_assoc', div_lt_iff₀ hden]
    nlinarith [four_k_ona_lt_one_add_sqrt_ma, aperture_positive]
  linarith

theorem positive_opening : 0 < apertureGap :=
  positive_opening_iff.mpr dual_pole_lt_aperture

/- k(β) is increasing on (0,1). -/
theorem half_radius_strictMonoOn :
    StrictMonoOn halfRapidityRadius (Set.Ioo 0 1) := by
  intro a ha b hb hab
  unfold halfRapidityRadius
  have ha0 : 0 < a := ha.1
  have ha1 : a < 1 := ha.2
  have hb0 : 0 < b := hb.1
  have hb1 : b < 1 := hb.2
  have hdena : 0 < 1 + Real.sqrt (1 - a ^ 2) := by positivity
  have hdenb : 0 < 1 + Real.sqrt (1 - b ^ 2) := by positivity
  rw [div_lt_div_iff₀ hdena hdenb]
  -- a (1 + sqrt(1-b²)) < b (1 + sqrt(1-a²))
  have hsq : Real.sqrt (1 - b ^ 2) < Real.sqrt (1 - a ^ 2) := by
    apply Real.sqrt_lt_sqrt (by nlinarith [hb1])
    nlinarith [ha0, hab]
  nlinarith [ha0, hb0, hab, hsq]

/- At the Mathlib upper bound π < 3.1416, k(π/4) < 4853/10000 by pure rationals. -/
theorem half_radius_at_pi_d4_lt :
    halfRapidityRadius ((3.1416 : ℝ) / 4) < (4853 : ℝ) / 10000 := by
  unfold halfRapidityRadius
  have hden : 0 < 1 + Real.sqrt (1 - ((3.1416 : ℝ) / 4) ^ 2) := by
    norm_num
    positivity
  rw [div_lt_iff₀ hden]
  -- 7854/10000 < 4853/10000 * (1 + sqrt(1 - (7854/10000)^2))
  have hpos : 0 < (7854 : ℝ) / 4853 - 1 := by norm_num
  have htarget : (7854 : ℝ) / 4853 - 1 <
      Real.sqrt (1 - ((3.1416 : ℝ) / 4) ^ 2) := by
    rw [← Real.sqrt_sq hpos.le]
    apply Real.sqrt_lt_sqrt (by positivity)
    norm_num
  -- rearrange
  have : (3.1416 : ℝ) / 4 = (7854 : ℝ) / 10000 := by norm_num
  rw [this] at htarget ⊢
  nlinarith [htarget]

theorem ona_half_radius_lt_4853_10000 :
    halfRapidityRadius thetaONA < (4853 : ℝ) / 10000 := by
  have hπ : Real.pi < (3.1416 : ℝ) := by
    have := Real.pi_lt_d4
    exact this
  have hθ : thetaONA = Real.pi / 4 := rfl
  have hlt : Real.pi / 4 < (3.1416 : ℝ) / 4 := by linarith [hπ]
  have hmem1 : thetaONA ∈ Set.Ioo (0 : ℝ) 1 := by
    exact ⟨ona_inside_speed_ball.1, ona_inside_speed_ball.2⟩
  have hmem2 : (3.1416 : ℝ) / 4 ∈ Set.Ioo (0 : ℝ) 1 := by
    constructor <;> norm_num
  have := half_radius_strictMonoOn hmem1 hmem2 (by rw [hθ]; exact hlt)
  exact lt_trans this half_radius_at_pi_d4_lt

theorem dyadic_gap_iff :
    (5 : ℝ) / 256 < apertureGap ↔
      dualPoleAngle < (251 : ℝ) / 256 * aperture := by
  unfold apertureGap closureRatio
  constructor
  · intro h
    have : dualPoleAngle / aperture < (251 : ℝ) / 256 := by linarith
    exact (div_lt_iff₀ aperture_positive).mp this
  · intro h
    have : dualPoleAngle / aperture < (251 : ℝ) / 256 :=
      (div_lt_iff₀ aperture_positive).mpr h
    linarith

/- 5/256 < apertureGap via arctan < id and tight rational enclosures. -/
theorem dyadic_aperture_below_gap : (5 : ℝ) / 256 < apertureGap := by
  refine dyadic_gap_iff.mpr ?_
  have hk : 4 * halfRapidityRadius thetaONA < (19412 : ℝ) / 10000 := by
    linarith [ona_half_radius_lt_4853_10000]
  have hden : 0 < 1 + Real.sqrt (1 - aperture ^ 2) := by
    have : aperture ^ 2 < 1 :=
      (sq_lt_one_iff₀ aperture_positive.le).mpr aperture_inside_speed_ball.2
    positivity
  have hπ : (3.1415 : ℝ) < Real.pi := by
    have := Real.pi_gt_d4
    exact this
  have hma2 : aperture ^ 2 < (1 : ℝ) / (8 * (3.1415 : ℝ)) := by
    rw [aperture_square]
    have : (1 : ℝ) / (8 * Real.pi) < 1 / (8 * (3.1415 : ℝ)) := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]; nlinarith [hπ]
    exact this
  have hrest : (24132 : ℝ) / 25132 < 1 - aperture ^ 2 := by
    have : (1 : ℝ) - 1 / (8 * (3.1415 : ℝ)) = (24132 : ℝ) / 25132 := by norm_num
    linarith [hma2, this]
  have hsqrt0 : (9799 : ℝ) / 10000 < Real.sqrt ((24132 : ℝ) / 25132) := by
    have hnn : 0 ≤ (9799 : ℝ) / 10000 := by norm_num
    rw [← Real.sqrt_sq hnn]
    exact Real.sqrt_lt_sqrt (by positivity) (by norm_num)
  have hsqrt : (9799 : ℝ) / 10000 < Real.sqrt (1 - aperture ^ 2) :=
    lt_trans hsqrt0 (Real.sqrt_lt_sqrt (by positivity) hrest)
  have hden_lb : (19799 : ℝ) / 10000 < 1 + Real.sqrt (1 - aperture ^ 2) := by linarith
  have hquot : (19412 : ℝ) / 10000 / ((19799 : ℝ) / 10000) < (251 : ℝ) / 256 := by
    field_simp; norm_num
  have hcore : 4 * halfRapidityRadius thetaONA / (1 + Real.sqrt (1 - aperture ^ 2)) <
      (251 : ℝ) / 256 := by
    have h1 : 4 * halfRapidityRadius thetaONA / (1 + Real.sqrt (1 - aperture ^ 2)) <
        (19412 : ℝ) / 10000 / ((19799 : ℝ) / 10000) := by
      rw [div_lt_div_iff₀ hden (by positivity)]
      nlinarith [hk, hden_lb]
    exact lt_trans h1 hquot
  set z := halfRapidityRadius thetaONA * halfRapidityRadius aperture
  have hz0 : 0 < z :=
    mul_pos (half_radius_positive _ ona_inside_speed_ball.1)
      (half_radius_positive _ aperture_positive)
  have htan : dualPoleAngle < 4 * z := by
    unfold dualPoleAngle; linarith [arctan_lt_self hz0]
  have hz_bound : 4 * z < (251 : ℝ) / 256 * aperture := by
    have hz_eq : 4 * z =
        (4 * halfRapidityRadius thetaONA / (1 + Real.sqrt (1 - aperture ^ 2))) *
          aperture := by
      unfold z halfRapidityRadius; field_simp
    rw [hz_eq]
    nlinarith [hcore, aperture_positive]
  linarith

/- The complementary rational enclosure proves that 5/256 is the unique
   nearest 8-bit dyadic: the gap lies strictly between the half-tick bounds. -/
theorem dyadic_aperture_above_gap : apertureGap < (11 : ℝ) / 512 := by
  have htheta : (785398 : ℝ) / 1000000 < thetaONA := by
    unfold thetaONA
    have hp := Real.pi_gt_d6
    norm_num at hp ⊢
    linarith
  have hrootTheta : Real.sqrt (1 - thetaONA ^ 2) < (619 : ℝ) / 1000 := by
    rw [Real.sqrt_lt' (by norm_num : 0 < (619 : ℝ) / 1000)]
    have hsq : ((785398 : ℝ) / 1000000) ^ 2 < thetaONA ^ 2 :=
      (sq_lt_sq₀ (by positivity) (by linarith [htheta])).mpr htheta
    nlinarith [hsq]
  have hkTheta : (4851 : ℝ) / 10000 < halfRapidityRadius thetaONA := by
    unfold halfRapidityRadius
    have hden : 1 + Real.sqrt (1 - thetaONA ^ 2) < (1619 : ℝ) / 1000 := by
      linarith
    rw [lt_div_iff₀ (by positivity)]
    nlinarith [htheta, hden]
  have hmaSq : aperture ^ 2 < (1 : ℝ) / 25 := by
    rw [aperture_square]
    have hp := Real.pi_gt_d2
    have hpi : (314 : ℝ) / 100 < Real.pi := by norm_num at hp ⊢; exact hp
    have hdiv : (1 : ℝ) / (8 * Real.pi) < 1 / 25 := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      nlinarith [hpi]
    exact hdiv
  have hrootAperture : (97 : ℝ) / 100 < Real.sqrt (1 - aperture ^ 2) := by
    have hsq : (Real.sqrt (1 - aperture ^ 2)) ^ 2 = 1 - aperture ^ 2 :=
      Real.sq_sqrt (by nlinarith [hmaSq])
    have hs : 0 ≤ Real.sqrt (1 - aperture ^ 2) := Real.sqrt_nonneg _
    nlinarith [hsq, hmaSq, hs]
  have hkAperture : halfRapidityRadius aperture < (102 : ℝ) / 1000 := by
    unfold halfRapidityRadius
    have ha : aperture < (1 : ℝ) / 5 := by
      have hap : 0 < aperture := aperture_positive
      nlinarith [sq_nonneg (aperture - (1 : ℝ) / 5), hmaSq]
    have hden : (197 : ℝ) / 100 < 1 + Real.sqrt (1 - aperture ^ 2) := by
      linarith
    rw [div_lt_iff₀ (by positivity)]
    nlinarith [ha, hden]
  have hz : 0 < halfRapidityRadius thetaONA * halfRapidityRadius aperture :=
    mul_pos (half_radius_positive _ ona_inside_speed_ball.1)
      (half_radius_positive _ aperture_positive)
  have hzUpper : halfRapidityRadius thetaONA * halfRapidityRadius aperture <
      (5 : ℝ) / 100 := by
    have hkThetaUpper := ona_half_radius_lt_4853_10000
    nlinarith [hkAperture]
  have hatan : 1 / Real.sqrt (1 +
      (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2) <
      Real.arctan (halfRapidityRadius thetaONA * halfRapidityRadius aperture) /
        (halfRapidityRadius thetaONA * halfRapidityRadius aperture) := by
    calc
      1 / Real.sqrt (1 + (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2) =
          (halfRapidityRadius thetaONA * halfRapidityRadius aperture /
            Real.sqrt (1 + (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2)) /
            (halfRapidityRadius thetaONA * halfRapidityRadius aperture) := by
          field_simp [ne_of_gt (half_radius_positive _ aperture_positive)]
      _ < Real.arctan (halfRapidityRadius thetaONA * halfRapidityRadius aperture) /
          (halfRapidityRadius thetaONA * halfRapidityRadius aperture) :=
          div_lt_div_of_pos_right (by simpa [mul_comm] using arctan_gt_sqrt_ratio hz) hz
  have hfactor : (98 : ℝ) / 100 <
      4 * halfRapidityRadius thetaONA /
        (1 + Real.sqrt (1 - aperture ^ 2)) := by
    have hrootUpper : Real.sqrt (1 - aperture ^ 2) < (98 : ℝ) / 100 := by
      rw [Real.sqrt_lt' (by norm_num : 0 < (98 : ℝ) / 100)]
      have hp := Real.pi_lt_d4
      rw [aperture_square]
      have hpi : Real.pi < (31416 : ℝ) / 10000 := by norm_num at hp ⊢; exact hp
      have hA : (1 : ℝ) / (8 * (31416 : ℝ) / 10000) <
          1 / (8 * Real.pi) := by
        rw [div_lt_div_iff₀ (by positivity) (by positivity)]
        nlinarith [hpi]
      nlinarith [hA]
    have hden : 1 + Real.sqrt (1 - aperture ^ 2) < (198 : ℝ) / 100 := by
      linarith
    rw [lt_div_iff₀ (by positivity)]
    have hprod : (98 : ℝ) / 100 *
        (1 + Real.sqrt (1 - aperture ^ 2)) <
        4 * halfRapidityRadius thetaONA := by
      nlinarith [hkTheta, hden]
    exact hprod
  have hratio : (501 : ℝ) / 512 < dualPoleAngle / aperture := by
    have hratioEq : dualPoleAngle / aperture =
        (4 * halfRapidityRadius thetaONA /
          (1 + Real.sqrt (1 - aperture ^ 2))) *
        (Real.arctan (halfRapidityRadius thetaONA * halfRapidityRadius aperture) /
          (halfRapidityRadius thetaONA * halfRapidityRadius aperture)) := by
      unfold dualPoleAngle halfRapidityRadius
      field_simp
    rw [hratioEq]
    have hzFactor : (9987 : ℝ) / 10000 < (1 : ℝ) / Real.sqrt (1 +
        (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2) := by
      have hsquare : (Real.sqrt (1 +
          (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2)) ^ 2 =
            1 + (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2 :=
        Real.sq_sqrt (by positivity)
      have hsqrt : Real.sqrt (1 +
          (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2) <
            (10013 : ℝ) / 10000 := by
        rw [Real.sqrt_lt' (by norm_num : 0 < (10013 : ℝ) / 10000)]
        nlinarith [hzUpper]
      calc
        (9987 : ℝ) / 10000 < 1 / ((10013 : ℝ) / 10000) := by norm_num
        _ < 1 / Real.sqrt (1 +
            (halfRapidityRadius thetaONA * halfRapidityRadius aperture) ^ 2) :=
          one_div_lt_one_div_of_lt (by positivity) hsqrt
    have hprod : (98 : ℝ) / 100 * ((9987 : ℝ) / 10000) >
        (501 : ℝ) / 512 := by norm_num
    have htanFactor : (0 : ℝ) <
        Real.arctan (halfRapidityRadius thetaONA * halfRapidityRadius aperture) /
          (halfRapidityRadius thetaONA * halfRapidityRadius aperture) := by
      exact div_pos (Real.arctan_pos.mpr hz) hz
    have hfactPos : 0 < 4 * halfRapidityRadius thetaONA /
        (1 + Real.sqrt (1 - aperture ^ 2)) := by positivity
    nlinarith [hatan, hfactor, hzFactor, hprod, htanFactor]
  unfold apertureGap closureRatio
  have hdiv : (501 : ℝ) / 512 < dualPoleAngle / aperture := hratio
  linarith

theorem dyadic_aperture_unique_nearest :
    (9 : ℝ) / 512 < apertureGap ∧ apertureGap < (11 : ℝ) / 512 := by
  constructor
  · linarith [dyadic_aperture_below_gap]
  · exact dyadic_aperture_above_gap

/- The source's `48 * Δ ≈ 1` statement is given a certified rational
   enclosure. This first enclosure is intentionally coarse: it proves the
   qualitative near-unity claim without promoting the reported decimal to an
   exact value. -/
theorem scaled_aperture_gap_interval :
    (15 : ℝ) / 16 < 48 * apertureGap ∧ 48 * apertureGap < (33 : ℝ) / 32 := by
  constructor <;> nlinarith [dyadic_aperture_below_gap, dyadic_aperture_above_gap]

theorem aperture_tick_absolute_error_lt_half_tick :
    |apertureGap - (5 : ℝ) / 256| < (1 : ℝ) / 512 := by
  have hgap := dyadic_aperture_unique_nearest
  rw [abs_of_pos (by linarith [dyadic_aperture_below_gap])]
  linarith [hgap.2]

theorem aperture_tick_relative_error_lt_tenth :
    |apertureGap - (5 : ℝ) / 256| / apertureGap < (1 : ℝ) / 10 := by
  have hgap := dyadic_aperture_unique_nearest
  have herr := aperture_tick_absolute_error_lt_half_tick
  rw [abs_of_pos (by linarith [dyadic_aperture_below_gap])] at herr ⊢
  apply (div_lt_iff₀ (by linarith [dyadic_aperture_below_gap])).2
  nlinarith [dyadic_aperture_below_gap, herr]

/- The rounded 8-bit tick is characterized by the nearest-integer property,
   rather than by a floating-point `round` operation. -/
theorem aperture_tick_five_is_unique_nearest (n : ℤ)
    (hnear : |(256 : ℝ) * apertureGap - (n : ℝ)| ≤
      |(256 : ℝ) * apertureGap - (5 : ℝ)|) : n = 5 := by
  have hxlo : (5 : ℝ) < 256 * apertureGap := by
    nlinarith [dyadic_aperture_below_gap]
  have hxhi : 256 * apertureGap < (11 : ℝ) / 2 := by
    nlinarith [dyadic_aperture_above_gap]
  by_contra hne
  have hcases : n ≤ 4 ∨ 6 ≤ n := by omega
  rcases hcases with hlow | hhigh
  · have hlowR : (n : ℝ) ≤ 4 := by exact_mod_cast hlow
    have hleft : |256 * apertureGap - (n : ℝ)| = 256 * apertureGap - (n : ℝ) :=
      abs_of_nonneg (by linarith [hxlo, hlowR])
    have hright : |256 * apertureGap - (5 : ℝ)| =
        256 * apertureGap - 5 := abs_of_nonneg (by linarith [hxlo])
    rw [hleft, hright] at hnear
    have hlowInt : n ≤ 4 := hlow
    have hlowR' : (n : ℝ) ≤ 4 := by exact_mod_cast hlowInt
    linarith
  · have hhighR : (6 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hhigh
    have hxltN : 256 * apertureGap < (n : ℝ) := by
      calc
        256 * apertureGap < (11 : ℝ) / 2 := hxhi
        _ < 6 := by norm_num
        _ ≤ (n : ℝ) := hhighR
    have hleft : |256 * apertureGap - (n : ℝ)| =
        (n : ℝ) - 256 * apertureGap := by
      calc
        |256 * apertureGap - (n : ℝ)| =
            -(256 * apertureGap - (n : ℝ)) :=
          abs_of_nonpos (sub_nonpos.mpr hxltN.le)
        _ = (n : ℝ) - 256 * apertureGap := by ring
    have hright : |256 * apertureGap - (5 : ℝ)| =
        256 * apertureGap - 5 := abs_of_nonneg (by linarith [hxlo])
    rw [hleft, hright] at hnear
    have hgap : 11 ≤ 2 * (256 * apertureGap) := by
      nlinarith [hnear, hhighR]
    nlinarith [hxhi, hgap]

/- The integer is extracted from the frozen production constants module. -/
theorem frozen_hqvm_aperture_tick_is_five : HQVM.apertureGapQ256 = 5 := by
  norm_num [HQVM.apertureGapQ256]

theorem frozen_hqvm_aperture_tick_is_unique_nearest (n : ℤ)
    (hnear : |(256 : ℝ) * apertureGap - (n : ℝ)| ≤
      |(256 : ℝ) * apertureGap - (HQVM.apertureGapQ256 : ℝ)|) :
      n = HQVM.apertureGapQ256 := by
  have hprod : HQVM.apertureGapQ256 = 5 := frozen_hqvm_aperture_tick_is_five
  have hnearFive : |(256 : ℝ) * apertureGap - (n : ℝ)| ≤
      |(256 : ℝ) * apertureGap - (5 : ℝ)| := by
    simpa [hprod] using hnear
  have hn : n = 5 := aperture_tick_five_is_unique_nearest n hnearFive
  omega

/- Explicit orthogonal-axis SU(2) rotor matrices. -/
def rotorX (c s : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(c : ℂ), -Complex.I * s; -Complex.I * s, (c : ℂ)]
def rotorY (c s : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(c : ℂ), -(s : ℂ); (s : ℂ), (c : ℂ)]
noncomputable def rotorCommutator (c s : ℝ) :=
  rotorX c s * rotorY c s * (rotorX c s).conjTranspose * (rotorY c s).conjTranspose

theorem rotor_x_unitary (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    rotorX c s * (rotorX c s).conjTranspose = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [rotorX, Matrix.mul_apply, Matrix.conjTranspose_apply, Fin.sum_univ_two,
      Complex.mul_re, Complex.mul_im] <;> nlinarith

theorem rotor_y_unitary (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    rotorY c s * (rotorY c s).conjTranspose = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [rotorY, Matrix.mul_apply, Matrix.conjTranspose_apply, Fin.sum_univ_two,
      Complex.mul_re, Complex.mul_im] <;> nlinarith

theorem rotor_x_determinant (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    Matrix.det (rotorX c s) = 1 := by
  rw [Matrix.det_fin_two]
  apply Complex.ext
  all_goals simp [rotorX, Complex.mul_re, Complex.mul_im]
  all_goals nlinarith

theorem rotor_y_determinant (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    Matrix.det (rotorY c s) = 1 := by
  rw [Matrix.det_fin_two]
  apply Complex.ext
  all_goals simp [rotorY, Complex.mul_re, Complex.mul_im]
  all_goals nlinarith

theorem rotor_commutator_trace (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    Matrix.trace (rotorCommutator c s) = (2 - 4 * s ^ 4 : ℝ) := by
  have hsquare : (c ^ 2 + s ^ 2) ^ 2 = 1 := by rw [h]; norm_num
  apply Complex.ext <;> simp only [Complex.ofReal_re, Complex.ofReal_im] <;>
    simp [rotorCommutator, rotorX, rotorY, Matrix.trace, Matrix.diag,
      Matrix.mul_apply, Matrix.vecMul, dotProduct, Matrix.conjTranspose_apply, Fin.sum_univ_two,
      Complex.mul_re, Complex.mul_im] <;> nlinarith [hsquare]

theorem half_angle_sine_square :
    Real.sin (Real.pi / 8) ^ 2 = (1 - Real.sqrt 2 / 2) / 2 := by
  rw [Real.sin_sq_eq_half_sub]
  rw [show 2 * (Real.pi / 8) = Real.pi / 4 by ring, Real.cos_pi_div_four]
  ring

theorem threshold_su2_half_trace :
    (Matrix.trace (rotorCommutator (Real.cos (Real.pi / 8))
      (Real.sin (Real.pi / 8)))).re / 2 = (1 + 2 * Real.sqrt 2) / 4 := by
  rw [rotor_commutator_trace _ _ (by nlinarith [Real.sin_sq_add_cos_sq (Real.pi / 8)])]
  simp only [Complex.ofReal_re]
  have hfour : Real.sin (Real.pi / 8) ^ 4 = ((1 - Real.sqrt 2 / 2) / 2) ^ 2 := by
    rw [show Real.sin (Real.pi / 8) ^ 4 = (Real.sin (Real.pi / 8) ^ 2) ^ 2 by ring,
      half_angle_sine_square]
  rw [hfour]
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]

noncomputable def thresholdSU2Angle : ℝ :=
  2 * Real.arccos ((Matrix.trace (rotorCommutator (Real.cos (Real.pi / 8))
    (Real.sin (Real.pi / 8)))).re / 2)

theorem threshold_su2_closed_form : thresholdSU2Angle =
    2 * Real.arccos ((1 + 2 * Real.sqrt 2) / 4) := by
  unfold thresholdSU2Angle
  rw [threshold_su2_half_trace]

end CGM.Holonomy

/- Explicit alternating Taylor bounds for the positive arctangent domain.
   These supply rationally checkable errors for the existing dual-angle
   formula without treating a decimal evaluation as a premise. -/
namespace CGM.Holonomy

theorem arctan_taylor_lower {x : ℝ} (hx : 0 ≤ x) :
    x - x ^ 3 / 3 ≤ Real.arctan x := by
  let f : ℝ → ℝ := fun y => Real.arctan y - y + y ^ 3 / 3
  have hderivAt : ∀ y, HasDerivAt f (y ^ 4 / (1 + y ^ 2)) y := by
    intro y
    dsimp [f]
    convert ((Real.hasDerivAt_arctan y).sub (hasDerivAt_id y)).add
      ((hasDerivAt_pow 3 y).div_const (3 : ℝ)) using 1
    field_simp
    ring
  have hdiff : Differentiable ℝ f := fun y => (hderivAt y).differentiableAt
  have hderiv : ∀ y, 0 ≤ deriv f y := by
    intro y
    rw [(hderivAt y).deriv]
    positivity
  have hmono := monotone_of_deriv_nonneg hdiff hderiv
  have h := hmono hx
  have hz : f 0 = 0 := by simp [f]
  rw [hz] at h
  dsimp [f] at h
  linarith

theorem arctan_taylor_upper {x : ℝ} (hx : 0 ≤ x) :
    Real.arctan x ≤ x - x ^ 3 / 3 + x ^ 5 / 5 := by
  let f : ℝ → ℝ := fun y => y - y ^ 3 / 3 + y ^ 5 / 5 - Real.arctan y
  have hderivAt : ∀ y, HasDerivAt f (y ^ 6 / (1 + y ^ 2)) y := by
    intro y
    dsimp [f]
    convert (((hasDerivAt_id y).sub ((hasDerivAt_pow 3 y).div_const (3 : ℝ))).add
      ((hasDerivAt_pow 5 y).div_const (5 : ℝ))).sub (Real.hasDerivAt_arctan y) using 1
    field_simp
    ring
  have hdiff : Differentiable ℝ f := fun y => (hderivAt y).differentiableAt
  have hderiv : ∀ y, 0 ≤ deriv f y := by
    intro y
    rw [(hderivAt y).deriv]
    positivity
  have hmono := monotone_of_deriv_nonneg hdiff hderiv
  have h := hmono hx
  have hz : f 0 = 0 := by simp [f]
  rw [hz] at h
  dsimp [f] at h
  linarith

theorem arctan_taylor_lower_seventh {x : ℝ} (hx : 0 ≤ x) :
    x - x ^ 3 / 3 + x ^ 5 / 5 - x ^ 7 / 7 ≤ Real.arctan x := by
  let f : ℝ → ℝ := fun y => Real.arctan y - y + y ^ 3 / 3 - y ^ 5 / 5 + y ^ 7 / 7
  have hderivAt : ∀ y, HasDerivAt f (y ^ 8 / (1 + y ^ 2)) y := by
    intro y
    dsimp [f]
    convert ((((Real.hasDerivAt_arctan y).sub (hasDerivAt_id y)).add
      ((hasDerivAt_pow 3 y).div_const (3 : ℝ))).sub
      ((hasDerivAt_pow 5 y).div_const (5 : ℝ))).add
      ((hasDerivAt_pow 7 y).div_const (7 : ℝ)) using 1
    field_simp
    ring
  have hdiff : Differentiable ℝ f := fun y => (hderivAt y).differentiableAt
  have hderiv : ∀ y, 0 ≤ deriv f y := by
    intro y
    rw [(hderivAt y).deriv]
    positivity
  have hmono := monotone_of_deriv_nonneg hdiff hderiv
  have h := hmono hx
  have hz : f 0 = 0 := by simp [f]
  rw [hz] at h
  dsimp [f] at h
  linarith

end CGM.Holonomy

namespace CGM

/- Exact quantities and staged correction algebra from the constants analysis.
   The curvature ratio remains an explicit input until its Python derivation is
   itself translated; these identities do not promote its decimal report to an
   exact premise. -/
noncomputable def geometricMeanAction : ℝ :=
  aperture * Real.pi * Real.sqrt 3 / 2

noncomputable def geometricZeta : ℝ := horizonFlux / geometricMeanAction

/- The source reports the measured canonical geometric factor F-bar to six
   decimal places. Preserve it as a versioned central input, then derive the
   curvature ratio from its stated formula rather than using the separately
   rounded twelve-decimal R in the correction equations. -/
noncomputable def canonicalFbarInput : ℝ := (622543 : ℝ) / 1000000

noncomputable def canonicalCurvatureRatio : ℝ :=
  (canonicalFbarInput / Real.pi) / aperture

noncomputable def commutatorResidual : ℝ :=
  CGM.Holonomy.thresholdSU2Angle - 3 * dualPoleAngle

noncomputable def alphaBase : ℝ := dualPoleAngle ^ 4 / aperture

noncomputable def alphaAfterCurvature (curvatureRatio : ℝ) : ℝ :=
  alphaBase * (1 - (3 : ℝ) / 4 * curvatureRatio * apertureGap ^ 2)

noncomputable def alphaAfterTransport (curvatureRatio : ℝ) : ℝ :=
  alphaAfterCurvature curvatureRatio *
    (1 - (5 : ℝ) / 6 *
      (CGM.Holonomy.thresholdSU2Angle / (3 * dualPoleAngle) - 1) *
      apertureGap ^ 2 / (horizonFlux * Real.sqrt 3))

noncomputable def alphaAfterAlignment (curvatureRatio : ℝ) : ℝ :=
  alphaAfterTransport curvatureRatio *
    (1 + (1 / closureRatio) * commutatorResidual * apertureGap ^ 4)

noncomputable def alphaAfterAlignmentMeasured : ℝ :=
  alphaAfterAlignment canonicalCurvatureRatio

theorem geometricMeanAction_exact :
    geometricMeanAction = aperture * Real.pi * Real.sqrt 3 / 2 := rfl

theorem geometricZeta_aperture_form :
    geometricZeta = 8 / (aperture * Real.sqrt 3) := by
  unfold geometricZeta geometricMeanAction horizonFlux
  have hp : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  field_simp [hp]
  ring

theorem sqrt_ratio_identity :
    Real.sqrt (2 * Real.pi) / Real.sqrt 3 = Real.sqrt (2 * Real.pi / 3) := by
  have hp : 0 < 2 * Real.pi := by positivity
  have h3 : 0 < (3 : ℝ) := by norm_num
  have hleft : 0 ≤ Real.sqrt (2 * Real.pi) / Real.sqrt 3 := by positivity
  have hright : 0 ≤ Real.sqrt (2 * Real.pi / 3) := by positivity
  have hleft_sq : (Real.sqrt (2 * Real.pi) / Real.sqrt 3) ^ 2 =
      (2 * Real.pi) / 3 := by
    rw [div_pow, Real.sq_sqrt hp.le, Real.sq_sqrt h3.le]
  have hright_sq : (Real.sqrt (2 * Real.pi / 3)) ^ 2 =
      (2 * Real.pi) / 3 := by
    rw [Real.sq_sqrt (by positivity)]
  nlinarith

theorem geometricZeta_closed_form :
    geometricZeta = 16 * Real.sqrt (2 * Real.pi / 3) := by
  rw [geometricZeta_aperture_form]
  unfold aperture
  have hsqrt3 : Real.sqrt (3 : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by norm_num))
  have hsqrt2pi : Real.sqrt (2 * Real.pi) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 (by positivity))
  field_simp [hsqrt3, hsqrt2pi]
  have hsqrt_mul : Real.sqrt (2 * Real.pi) =
      Real.sqrt 3 * Real.sqrt (2 * Real.pi / 3) := by
    calc
      Real.sqrt (2 * Real.pi) =
          (Real.sqrt (2 * Real.pi) / Real.sqrt 3) * Real.sqrt 3 := by
            field_simp [hsqrt3]
      _ = Real.sqrt (2 * Real.pi / 3) * Real.sqrt 3 := by rw [sqrt_ratio_identity]
      _ = Real.sqrt 3 * Real.sqrt (2 * Real.pi / 3) := by ring
  rw [hsqrt_mul]
  ring

theorem sqrt_two_pi_certified_bounds :
    (2506628274631 : ℝ) / 1000000000000 < Real.sqrt (2 * Real.pi) ∧
    Real.sqrt (2 * Real.pi) < (25066282746311 : ℝ) / 10000000000000 := by
  constructor
  · apply (Real.lt_sqrt (by norm_num :
      0 ≤ (2506628274631 : ℝ) / 1000000000000)).2
    nlinarith [Real.pi_gt_d20]
  · apply (Real.sqrt_lt' (by norm_num :
      0 < (25066282746311 : ℝ) / 10000000000000)).2
    nlinarith [Real.pi_lt_d20]

theorem aperture_certified_interval :
    (1994711402007 : ℝ) / 10000000000000 < aperture ∧
    aperture < (1994711402008 : ℝ) / 10000000000000 := by
  unfold aperture
  rcases sqrt_two_pi_certified_bounds with ⟨hsLo, hsHi⟩
  constructor
  · rw [lt_div_iff₀ (by positivity)]
    nlinarith
  · rw [div_lt_iff₀ (by positivity)]
    nlinarith

private theorem thetaONA_certified_interval :
    (7853981633974483 : ℝ) / 10000000000000000 < CGM.thetaONA ∧
    CGM.thetaONA < (7853981633974484 : ℝ) / 10000000000000000 := by
  unfold CGM.thetaONA
  have hLo := Real.pi_gt_d20
  have hHi := Real.pi_lt_d20
  constructor <;> norm_num at hLo hHi ⊢ <;> linarith

private theorem thetaONA_radical_certified_interval :
    (61899089 : ℝ) / 100000000 < Real.sqrt (1 - CGM.thetaONA ^ 2) ∧
    Real.sqrt (1 - CGM.thetaONA ^ 2) < (61899090 : ℝ) / 100000000 := by
  rcases thetaONA_certified_interval with ⟨htLo, htHi⟩
  constructor
  · apply (Real.lt_sqrt (by norm_num)).2
    nlinarith
  · apply (Real.sqrt_lt' (by norm_num)).2
    nlinarith

private theorem thetaONA_half_radius_certified_interval :
    (4851158 : ℝ) / 10000000 <
      CGM.halfRapidityRadius CGM.thetaONA ∧
    CGM.halfRapidityRadius CGM.thetaONA <
      (4851160 : ℝ) / 10000000 := by
  rcases thetaONA_certified_interval with ⟨htLo, htHi⟩
  rcases thetaONA_radical_certified_interval with ⟨hsLo, hsHi⟩
  unfold CGM.halfRapidityRadius
  constructor
  · rw [lt_div_iff₀ (by positivity)]
    nlinarith
  · rw [div_lt_iff₀ (by positivity)]
    nlinarith

private theorem aperture_radical_certified_interval :
    (9799037 : ℝ) / 10000000 < Real.sqrt (1 - aperture ^ 2) ∧
    Real.sqrt (1 - aperture ^ 2) < (9799038 : ℝ) / 10000000 := by
  rcases aperture_certified_interval with ⟨haLo, haHi⟩
  constructor
  · apply (Real.lt_sqrt (by norm_num)).2
    nlinarith
  · apply (Real.sqrt_lt' (by norm_num)).2
    nlinarith

private theorem aperture_half_radius_certified_interval :
    (1007478 : ℝ) / 10000000 <
      CGM.halfRapidityRadius aperture ∧
    CGM.halfRapidityRadius aperture <
      (1007480 : ℝ) / 10000000 := by
  rcases aperture_certified_interval with ⟨haLo, haHi⟩
  rcases aperture_radical_certified_interval with ⟨hsLo, hsHi⟩
  unfold CGM.halfRapidityRadius
  constructor
  · rw [lt_div_iff₀ (by positivity)]
    nlinarith
  · rw [div_lt_iff₀ (by positivity)]
    nlinarith

set_option maxHeartbeats 500000 in
theorem scaled_aperture_gap_decimal_interval :
    (9934 : ℝ) / 10000 < 48 * apertureGap ∧
    48 * apertureGap < (9937 : ℝ) / 10000 := by
  let kt := halfRapidityRadius thetaONA
  let ka := halfRapidityRadius aperture
  let z := kt * ka
  let factor := 4 * kt / (1 + Real.sqrt (1 - aperture ^ 2))
  let atanFactor := Real.arctan z / z
  rcases thetaONA_half_radius_certified_interval with ⟨hktLo, hktHi⟩
  rcases aperture_half_radius_certified_interval with ⟨hkaLo, hkaHi⟩
  rcases aperture_radical_certified_interval with ⟨hsLo, hsHi⟩
  have hzPos : 0 < z := by
    dsimp [z, kt, ka]
    exact mul_pos (CGM.Holonomy.half_radius_positive _ CGM.Holonomy.ona_inside_speed_ball.1)
      (CGM.Holonomy.half_radius_positive _ aperture_positive)
  have hzLo : (488743 : ℝ) / 10000000 < z := by
    dsimp [z]
    have h1 := mul_lt_mul_of_pos_right hktLo (by norm_num : (0 : ℝ) < (1007478 : ℝ) / 10000000)
    have h2 := mul_lt_mul_of_pos_left hkaLo (by positivity : 0 < halfRapidityRadius thetaONA)
    norm_num at h1 h2 ⊢
    linarith
  have hzHi : z < (488745 : ℝ) / 10000000 := by
    dsimp [z]
    have h1 := mul_lt_mul_of_pos_right hktHi (by positivity : 0 < halfRapidityRadius aperture)
    have h2 := mul_lt_mul_of_pos_left hkaHi
      (by norm_num : (0 : ℝ) < (4851160 : ℝ) / 10000000)
    norm_num at h1 h2 ⊢
    linarith
  have hzSqLo : (2388 : ℝ) / 1000000 < z ^ 2 := by
    have hs := (sq_lt_sq₀ (by norm_num : (0 : ℝ) ≤ (488743 : ℝ) / 10000000) hzPos.le).mpr hzLo
    norm_num at hs ⊢
    linarith
  have hzSqHi : z ^ 2 < (239 : ℝ) / 100000 := by
    have hs := (sq_lt_sq₀ hzPos.le (by norm_num : (0 : ℝ) ≤ (488745 : ℝ) / 10000000)).mpr hzHi
    norm_num at hs ⊢
    linarith
  have hzFourthLo : (57 : ℝ) / 10000000 < z ^ 4 := by
    have hs := (sq_lt_sq₀ (by norm_num : (0 : ℝ) ≤ (2388 : ℝ) / 1000000)
      (by positivity : 0 ≤ z ^ 2)).mpr hzSqLo
    norm_num at hs ⊢
    linarith
  have hzFourthHi : z ^ 4 < (572 : ℝ) / 100000000 := by
    have hs := (sq_lt_sq₀ (by positivity : (0 : ℝ) ≤ z ^ 2)
      (by norm_num : (0 : ℝ) ≤ (239 : ℝ) / 100000)).mpr hzSqHi
    norm_num at hs ⊢
    linarith
  have hzSixHi : z ^ 6 < (14 : ℝ) / 1000000000 := by
    have h1 := mul_lt_mul_of_pos_right hzFourthHi (by positivity : 0 < z ^ 2)
    have h2 := mul_lt_mul_of_pos_left hzSqHi
      (by norm_num : (0 : ℝ) < (572 : ℝ) / 100000000)
    calc
      z ^ 6 = z ^ 4 * z ^ 2 := by ring
      _ < (572 : ℝ) / 100000000 * ((239 : ℝ) / 100000) := lt_trans h1 h2
      _ < (14 : ℝ) / 1000000000 := by norm_num
  have hfactorLo : (980079 : ℝ) / 1000000 < factor := by
    dsimp [factor, kt]
    rw [lt_div_iff₀ (by positivity)]
    nlinarith [hktLo, hsHi]
  have hfactorHi : factor < (980081 : ℝ) / 1000000 := by
    dsimp [factor, kt]
    rw [div_lt_iff₀ (by positivity)]
    nlinarith [hktHi, hsLo]
  have hTaylorLo := CGM.Holonomy.arctan_taylor_lower (le_of_lt hzPos)
  have hTaylorLo7 := CGM.Holonomy.arctan_taylor_lower_seventh (le_of_lt hzPos)
  have hTaylorHi := CGM.Holonomy.arctan_taylor_upper (le_of_lt hzPos)
  have hAtanLo : 1 - z ^ 2 / 3 ≤ atanFactor := by
    dsimp [atanFactor]
    apply (le_div_iff₀ hzPos).2
    nlinarith [hTaylorLo]
  have hAtanHi : atanFactor ≤ 1 - z ^ 2 / 3 + z ^ 4 / 5 := by
    dsimp [atanFactor]
    apply (div_le_iff₀ hzPos).2
    nlinarith [hTaylorHi]
  have hAtanSeventhLo :
      1 - z ^ 2 / 3 + z ^ 4 / 5 - z ^ 6 / 7 ≤ atanFactor := by
    dsimp [atanFactor]
    apply (le_div_iff₀ hzPos).2
    nlinarith [hTaylorLo7]
  have hAtanFactorLo : (999204 : ℝ) / 1000000 < atanFactor := by
    nlinarith [hAtanSeventhLo, hzSqHi, hzFourthLo, hzSixHi]
  have hAtanFactorHi : atanFactor < (999206 : ℝ) / 1000000 := by
    nlinarith [hAtanHi, hzSqLo, hzFourthHi]
  have hRatio : closureRatio = factor * atanFactor := by
    dsimp [closureRatio, dualPoleAngle, factor, atanFactor, z, kt, ka]
    unfold halfRapidityRadius
    have htheta : thetaONA ≠ 0 := by
      unfold thetaONA
      exact ne_of_gt (div_pos Real.pi_pos (by norm_num))
    have ha : aperture ≠ 0 := ne_of_gt aperture_positive
    field_simp [htheta, ha]
  have hFactorPos : 0 < factor := by linarith [hfactorLo]
  have hAtanPos : 0 < atanFactor := by linarith [hAtanFactorLo]
  have hRatioLo : (979298 : ℝ) / 1000000 < closureRatio := by
    rw [hRatio]
    calc
      (979298 : ℝ) / 1000000 <
          (980079 : ℝ) / 1000000 * ((999204 : ℝ) / 1000000) := by norm_num
      _ < factor * ((999204 : ℝ) / 1000000) :=
        mul_lt_mul_of_pos_right hfactorLo (by norm_num)
      _ < factor * atanFactor := mul_lt_mul_of_pos_left hAtanFactorLo hFactorPos
  have hRatioHi : closureRatio < (979303 : ℝ) / 1000000 := by
    rw [hRatio]
    calc
      factor * atanFactor < factor * ((999206 : ℝ) / 1000000) :=
        mul_lt_mul_of_pos_left hAtanFactorHi hFactorPos
      _ < (980081 : ℝ) / 1000000 * ((999206 : ℝ) / 1000000) :=
        mul_lt_mul_of_pos_right hfactorHi (by norm_num)
      _ < (979303 : ℝ) / 1000000 := by norm_num
  unfold apertureGap
  constructor
  · nlinarith [hRatioHi]
  · nlinarith [hRatioLo]

theorem canonicalCurvatureRatio_eq_formula :
    canonicalCurvatureRatio =
      2 * canonicalFbarInput * Real.sqrt (2 * Real.pi) / Real.pi := by
  unfold canonicalCurvatureRatio aperture
  have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  have hsqrt : Real.sqrt (2 * Real.pi) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 (by positivity))
  field_simp [hpi, hsqrt]

theorem canonicalCurvatureRatio_certified_interval :
    (9934348962717 : ℝ) / 10000000000000 < canonicalCurvatureRatio ∧
    canonicalCurvatureRatio < (9934348962719 : ℝ) / 10000000000000 := by
  rw [canonicalCurvatureRatio_eq_formula]
  have hpLo : (314159265358979323846 : ℝ) / 100000000000000000000 < Real.pi := by
    have heq : (314159265358979323846 : ℝ) / 100000000000000000000 =
        (3.14159265358979323846 : ℝ) := by norm_num
    rw [heq]
    exact Real.pi_gt_d20
  have hpHi : Real.pi < (314159265358979323847 : ℝ) / 100000000000000000000 := by
    have heq : (314159265358979323847 : ℝ) / 100000000000000000000 =
        (3.14159265358979323847 : ℝ) := by norm_num
    rw [heq]
    exact Real.pi_lt_d20
  have hs := sqrt_two_pi_certified_bounds
  have hF : canonicalFbarInput = (622543 : ℝ) / 1000000 := rfl
  have hFlo : 0 < canonicalFbarInput := by rw [hF]; norm_num
  have hpiPos : 0 < Real.pi := Real.pi_pos
  constructor
  · apply (lt_div_iff₀ hpiPos).2
    rw [hF]
    nlinarith [hs.1, hpHi]
  · apply (div_lt_iff₀ hpiPos).2
    rw [hF]
    nlinarith [hs.2, hpLo]

theorem canonicalCurvatureRatio_source_decimal_error :
    |canonicalCurvatureRatio - (993434896272 : ℝ) / 1000000000000| <
      (1 : ℝ) / 1000000000000 := by
  rcases canonicalCurvatureRatio_certified_interval with ⟨hlo, hhi⟩
  rw [abs_lt]
  constructor <;> norm_num at * <;> linarith

theorem measured_alpha_uses_canonical_curvature_ratio :
    alphaAfterAlignmentMeasured = alphaAfterAlignment canonicalCurvatureRatio := rfl

theorem alphaBase_rho_form : alphaBase = closureRatio ^ 4 * aperture ^ 3 := by
  unfold alphaBase closureRatio
  have ha := ne_of_gt aperture_positive
  field_simp [ha]

theorem alpha_base_zeta_invariant :
    alphaBase * geometricZeta = closureRatio ^ 4 / (Real.pi * Real.sqrt 3) := by
  rw [alphaBase_rho_form, geometricZeta_aperture_form]
  have hp : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  have hs3 : Real.sqrt (3 : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by norm_num))
  have ha : aperture ≠ 0 := ne_of_gt aperture_positive
  calc
    closureRatio ^ 4 * aperture ^ 3 * (8 / (aperture * Real.sqrt 3)) =
        closureRatio ^ 4 * aperture ^ 2 * 8 / Real.sqrt 3 := by
          field_simp [ha, hs3]
    _ = closureRatio ^ 4 * (1 / (8 * Real.pi)) * 8 / Real.sqrt 3 := by
          rw [aperture_square]
    _ = closureRatio ^ 4 / (Real.pi * Real.sqrt 3) := by
          field_simp [hp, hs3]

theorem commutator_residual_relation :
    dualPoleAngle = CGM.Holonomy.thresholdSU2Angle / 3 - commutatorResidual / 3 := by
  unfold commutatorResidual
  ring

theorem alpha_correction_chain_expands (curvatureRatio : ℝ) :
    alphaAfterAlignment curvatureRatio =
      alphaBase *
        (1 - (3 : ℝ) / 4 * curvatureRatio * apertureGap ^ 2) *
        (1 - (5 : ℝ) / 6 *
          (CGM.Holonomy.thresholdSU2Angle / (3 * dualPoleAngle) - 1) *
          apertureGap ^ 2 / (horizonFlux * Real.sqrt 3)) *
        (1 + (1 / closureRatio) * commutatorResidual * apertureGap ^ 4) := by
  rw [alphaAfterAlignment, alphaAfterTransport, alphaAfterCurvature]

theorem corrected_alpha_aperture_form (curvatureRatio : ℝ) :
    alphaAfterAlignment curvatureRatio =
      (closureRatio ^ 4 * aperture ^ 3) *
        (1 - (3 : ℝ) / 4 * curvatureRatio * apertureGap ^ 2) *
        (1 - (5 : ℝ) / 6 *
          (CGM.Holonomy.thresholdSU2Angle / (3 * dualPoleAngle) - 1) *
          apertureGap ^ 2 / (horizonFlux * Real.sqrt 3)) *
        (1 + (1 / closureRatio) * commutatorResidual * apertureGap ^ 4) := by
  rw [alpha_correction_chain_expands, alphaBase_rho_form]

end CGM
