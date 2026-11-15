import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Tactic

/- Shared exact CGM constants. Angles, amplitudes, and the declared speed
   embedding are distinct definitions; no physical interpretation is assumed. -/
namespace CGM

noncomputable def thetaCS : ℝ := Real.pi / 2
noncomputable def unityAmplitude : ℝ := 1 / Real.sqrt 2
noncomputable def thetaUNA : ℝ := Real.arccos unityAmplitude
noncomputable def thetaONA : ℝ := Real.pi / 4
noncomputable def aperture : ℝ := 1 / (2 * Real.sqrt (2 * Real.pi))
noncomputable def horizonFlux : ℝ := 4 * Real.pi
noncomputable def halfRapidityRadius (beta : ℝ) : ℝ :=
  beta / (1 + Real.sqrt (1 - beta ^ 2))
noncomputable def dualPoleAngle : ℝ :=
  4 * Real.arctan (halfRapidityRadius thetaONA * halfRapidityRadius aperture)
noncomputable def closureRatio : ℝ := dualPoleAngle / aperture
noncomputable def apertureGap : ℝ := 1 - closureRatio
noncomputable def stageDefect : ℝ := Real.pi - (thetaCS + thetaUNA + thetaONA)

end CGM
