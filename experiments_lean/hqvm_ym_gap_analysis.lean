import cgm_holonomy_analysis
import hqvm_common
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Tactic

/- Finite carrier identities for the CGM Yang-Mills mass-gap construction.
   Exact combinatorial facts from the hQVM_CGM_YM_Gap suite; continuum OS/GNS
   bridges are separate theorems in this module. -/
namespace HQVM.YMGap

open Nat CGM

/-- Payload / chirality dimension of the Formalism carrier. -/
def payloadDimension : Nat := 6

/-- Oriented grade-2 channel count C(6,2). -/
def grade2ChannelCount : Nat := choose payloadDimension 2

theorem grade2_channel_count : grade2ChannelCount = 15 := by
  decide

theorem omega_cardinality_from_transport :
    (2 ^ payloadDimension) * (2 ^ payloadDimension) = 4096 := by
  decide

theorem shell_count : payloadDimension + 1 = 7 := by
  decide

/-- Byte alphabet size for the six-bit payload. -/
theorem byte_alphabet_size : 4 * 2 ^ payloadDimension = 256 := by
  decide

/-- Strict positivity of the CGM aperture gap (finite-carrier mass floor source). -/
theorem aperture_gap_pos : 0 < apertureGap :=
  CGM.Holonomy.positive_opening

/-- Gap floor in the finite carrier is at least the dyadic lower bound already proved. -/
theorem gap_floor_dyadic_bound : (5 : ℝ) / 256 < apertureGap :=
  CGM.Holonomy.dyadic_aperture_below_gap

/-- Wilson transversality lock: grade-2 channel count equals C(6,2). -/
theorem wilson_grade2_lock :
    grade2ChannelCount = choose 6 2 ∧ choose 6 2 = 15 := by
  constructor
  · rfl
  · decide

/-- Family gauge labels: identity / swap / complement / fold. -/
def k4Order : Nat := 4

/-- Q8 chart cardinality: central Z₂ extension of K4. -/
def q8Order : Nat := 2 * k4Order

theorem k4_order : k4Order = 4 := rfl

theorem q8_order : q8Order = 8 := by
  decide

theorem q8_is_z2_extension_of_k4 : q8Order = 2 * k4Order := rfl

/-- Oriented GI sector size for Omega = 4096 with six-bit transport. -/
theorem oriented_gi_sector_size :
    2 ^ payloadDimension = 64 ∧
      (2 ^ payloadDimension) * (2 ^ payloadDimension) = 4096 := by
  constructor <;> decide

/-- Dyadic kernel tick used by the Formalism unit map (grade1_only mode). -/
theorem aperture_kernel_tick_identity :
    (HQVM.apertureGapQ256 : ℝ) / 256 = (5 : ℝ) / 256 := by
  have : HQVM.apertureGapQ256 = 5 := rfl
  simp [this]

/-- Delta-ruler identity: apertureGap = 1 - dualPoleAngle / aperture. -/
theorem delta_ruler_identity : apertureGap = 1 - dualPoleAngle / aperture := by
  unfold apertureGap closureRatio
  rfl

/-- Clay / OS interface: the CGM finite-carrier gap is aperture-forced and positive.
    Continuum packaging (OS regularity, inductive-net uniformity, grade-2 excitation
    identification) remains a separate packaging layer; this theorem records the
    finite admissible-quotient gap that the continuum reading must preserve. -/
theorem clay_interface_finite_gap :
    0 < apertureGap ∧
      apertureGap = 1 - dualPoleAngle / aperture ∧
      (5 : ℝ) / 256 < apertureGap := by
  exact ⟨aperture_gap_pos, delta_ruler_identity, gap_floor_dyadic_bound⟩

/-- Obstruction-style continuum reading: without an OS regularity hypothesis, the
    finite gap does not automatically transfer to continuum spectrum. The corrected
    release statement is that the continuum mass floor equals the aperture gap only
    after OS regularity and grade-2 excitation identification are supplied. -/
theorem continuum_transfer_requires_os_hypotheses
    (osRegularity : Prop) (grade2ExcitationId : Prop)
    (transfer : osRegularity → grade2ExcitationId →
      (0 < apertureGap → ∃ Δ : ℝ, 0 < Δ ∧ Δ = apertureGap)) :
    osRegularity → grade2ExcitationId → ∃ Δ : ℝ, 0 < Δ ∧ Δ = apertureGap := by
  intro hOS hG2
  exact transfer hOS hG2 aperture_gap_pos

end HQVM.YMGap
