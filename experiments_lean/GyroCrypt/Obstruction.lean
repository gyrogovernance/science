/-
GyroCrypt finite obstructions.

Two statements about the hQVM carrier that constrain the holonomy compiler:

1. Every byte word acts through a `Signature` (swap parity + two translations).
   Such an action has order at most four on any state.
2. Multiplication by 7 modulo 15 is not affine on the 4-bit representation,
   so no affine gate set can implement it.

This file reuses `hqvm_common.lean` and is checked with
`lake env lean GyroCrypt/Obstruction.lean` from `experiments_lean`.
-/
import hqvm_common

namespace HQVM

theorem translateBoth_involutive (t : Word) (s : State) :
    translateBoth t (translateBoth t s) = s := by
  cases s
  simp [translateBoth, BitVec.xor_assoc]

/-- Applying a signature twice is either the identity (even words) or a
translation of both faces by `tauA ^^^ tauB` (odd words). -/
theorem applySignature_applySignature (g : Signature) (s : State) :
    applySignature g (applySignature g s) =
      if g.parity then translateBoth (g.tauA ^^^ g.tauB) s else s := by
  cases g with
  | mk parity tauA tauB =>
    cases parity <;>
      simp [applySignature, translateBoth, BitVec.xor_comm, xor_left_comm]

/-- Every signature action has order at most four. -/
theorem applySignature_four (g : Signature) (s : State) :
    applySignature g (applySignature g (applySignature g (applySignature g s))) = s := by
  rw [applySignature_applySignature, applySignature_applySignature]
  cases g.parity <;> simp [translateBoth_involutive]

/-- Multiplication by 7 modulo 15, read on 4-bit representatives. -/
def mul7 (x : Nat) : Nat := (7 * x) % 15

/-- `mul7` is not an affine map of the 4-bit representation: the XOR of the
images of 1 and 2 differs from the image of their XOR. -/
theorem mul7_not_affine :
    ¬ (∀ x y : Nat, x < 16 → y < 16 →
        mul7 (x ^^^ y) = mul7 x ^^^ mul7 y ^^^ mul7 0) := by
  intro h
  have h12 := h 1 2 (by decide) (by decide)
  revert h12
  decide

end HQVM
