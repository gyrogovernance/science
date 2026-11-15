import cgm_common
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

namespace CGM.Geometry

def rotationalDimension (n : Nat) : Nat := n * (n - 1) / 2
def motionDimension (n : Nat) : Nat := rotationalDimension n + n

/- This implication preserves the generator-count hypothesis. It does not
   claim that modal conditions alone establish that hypothesis. -/
theorem six_dof_selects_three_dimensions (n : Nat) (h : motionDimension n = 6) : n = 3 := by
  have hn : n ≤ 6 := by unfold motionDimension at h; omega
  interval_cases n <;> norm_num [motionDimension, rotationalDimension] at *

theorem three_dimensions_have_six_dof : motionDimension 3 = 6 := by decide

/- Exact second-order coefficients of four formal exponentials. -/
def depth4SecondCoefficient {A : Type*} [Ring A] [Algebra ℚ A] (X Y : A) : A :=
  (2 : ℚ) • (X * X) + (2 : ℚ) • (Y * Y) + (3 : ℚ) • (X * Y) + Y * X

theorem depth4_second_difference {A : Type*} [Ring A] [Algebra ℚ A] (X Y : A) :
    depth4SecondCoefficient X Y - depth4SecondCoefficient Y X =
    (2 : ℚ) • (X * Y - Y * X) := by
  unfold depth4SecondCoefficient
  module

theorem global_second_balance_forces_commutation {A : Type*} [Ring A] [Algebra ℚ A]
    (X Y : A) (h : depth4SecondCoefficient X Y = depth4SecondCoefficient Y X) :
    X * Y = Y * X := by
  have hz : (2 : ℚ) • (X * Y - Y * X) = 0 := by
    rw [← depth4_second_difference, h, sub_self]
  have hz' := congrArg (fun z : A => (1 / 2 : ℚ) • z) hz
  simpa [smul_smul, sub_eq_zero] using hz'

theorem noncommutation_obstructs_global_second_balance {A : Type*}
    [Ring A] [Algebra ℚ A] (X Y : A) (h : X * Y ≠ Y * X) :
    depth4SecondCoefficient X Y ≠ depth4SecondCoefficient Y X :=
  fun hb => h (global_second_balance_forces_commutation X Y hb)

theorem projected_second_balance {A : Type*} [Ring A] [Algebra ℚ A]
    (P : A →ₗ[ℚ] A) (X Y : A)
    (h : P (depth4SecondCoefficient X Y) = P (depth4SecondCoefficient Y X)) :
    P (X * Y - Y * X) = 0 := by
  have hz : (2 : ℚ) • P (X * Y - Y * X) = 0 := by
    rw [← map_smul, ← depth4_second_difference, map_sub, h, sub_self]
  have hz' := congrArg (fun z : A => (1 / 2 : ℚ) • z) hz
  simpa [smul_smul] using hz'

/- BCH to O(t³): nested cubic terms cancel in the ordered difference. -/
def bchThirdCoefficient {A : Type*} [Ring A] [Algebra ℚ A] (X Y : A) : A :=
  X + Y + (1 / 2 : ℚ) • (X * Y - Y * X) +
    (1 / 12 : ℚ) • (X * (X * Y - Y * X) - (X * Y - Y * X) * X +
      Y * (Y * X - X * Y) - (Y * X - X * Y) * Y)

theorem bch_third_difference_is_commutator {A : Type*} [Ring A] [Algebra ℚ A]
    (X Y : A) :
    bchThirdCoefficient X Y - bchThirdCoefficient Y X = X * Y - Y * X := by
  unfold bchThirdCoefficient
  module

theorem depth4_bch_third_difference {A : Type*} [Ring A] [Algebra ℚ A]
    (X Y : A) :
    (2 : ℚ) • bchThirdCoefficient X Y - (2 : ℚ) • bchThirdCoefficient Y X =
      (2 : ℚ) • (X * Y - Y * X) := by
  have h := congrArg (fun z : A => (2 : ℚ) • z) (bch_third_difference_is_commutator X Y)
  simpa [smul_sub] using h

theorem global_bch_third_balance_forces_commutation {A : Type*}
    [Ring A] [Algebra ℚ A] (X Y : A)
    (h : bchThirdCoefficient X Y = bchThirdCoefficient Y X) :
    X * Y = Y * X := by
  have hz : X * Y - Y * X = 0 := by
    rw [← bch_third_difference_is_commutator, h, sub_self]
  exact sub_eq_zero.mp hz

theorem projected_bch_third_balance {A : Type*} [Ring A] [Algebra ℚ A]
    (P : A →ₗ[ℚ] A) (X Y : A)
    (h : P (bchThirdCoefficient X Y) = P (bchThirdCoefficient Y X)) :
    P (X * Y - Y * X) = 0 := by
  rw [← bch_third_difference_is_commutator, map_sub, h, sub_self]

/- Spin cover kernel: -I is a nontrivial central involution in SU(2). -/
def su2NegOne : Matrix (Fin 2) (Fin 2) ℂ := !![(-1 : ℂ), 0; 0, -1]

theorem su2_neg_one_sq : su2NegOne * su2NegOne = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [su2NegOne, Matrix.mul_apply, Fin.sum_univ_two]

theorem su2_neg_one_ne_one : su2NegOne ≠ 1 := by
  intro h
  have := congrArg (fun M => M 0 0) h
  simp [su2NegOne] at this
  norm_num at this

theorem su2_neg_one_det : Matrix.det su2NegOne = 1 := by
  rw [Matrix.det_fin_two]
  simp [su2NegOne]

theorem su2_neg_one_unitary : su2NegOne * su2NegOne.conjTranspose = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [su2NegOne, Matrix.mul_apply, Matrix.conjTranspose_apply, Fin.sum_univ_two]

theorem su2_neg_one_central (A : Matrix (Fin 2) (Fin 2) ℂ) :
    su2NegOne * A = A * su2NegOne := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [su2NegOne, Matrix.mul_apply, Fin.sum_univ_two]

theorem six_dof_compatible_with_spin_kernel :
    motionDimension 3 = 6 ∧ su2NegOne ≠ (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧
      su2NegOne * su2NegOne = 1 ∧ Matrix.det su2NegOne = 1 :=
  ⟨three_dimensions_have_six_dof, su2_neg_one_ne_one, su2_neg_one_sq, su2_neg_one_det⟩

/- Operational release: three spatial axes yield six rigid degrees of freedom, and
   the SU(2) cover kernel {I, -I} is recorded by the nontrivial central involution
   -I with determinant 1. -/
theorem operational_3d_6dof_release :
    motionDimension 3 = 6 ∧
      su2NegOne ≠ (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧
      su2NegOne * su2NegOne = 1 ∧
      su2NegOne * su2NegOne.conjTranspose = 1 ∧
      Matrix.det su2NegOne = 1 ∧
      ∀ A : Matrix (Fin 2) (Fin 2) ℂ, su2NegOne * A = A * su2NegOne :=
  ⟨three_dimensions_have_six_dof, su2_neg_one_ne_one, su2_neg_one_sq,
    su2_neg_one_unitary, su2_neg_one_det, su2_neg_one_central⟩

end CGM.Geometry
