import Mathlib.Data.BitVec
import Mathlib.Tactic

namespace HQVM

abbrev Word := BitVec 6
instance : Fintype Word := Fintype.ofEquiv (Fin (2 ^ 6)) BitVec.equivFin.toEquiv.symm

theorem xor_left_comm (a b c : Word) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← BitVec.xor_assoc, BitVec.xor_comm a b, BitVec.xor_assoc]

@[simp] theorem xor_cancel_left (a b : Word) : a ^^^ (a ^^^ b) = b := by
  rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

structure State where
  a : Word
  b : Word
  deriving DecidableEq, Repr, Inhabited
structure ByteData where
  tauA : Word
  tauB : Word
  q : Word
  family : Nat
  microRef : Nat
  fold : Nat
  deriving Inhabited, Repr

def chirality (s : State) : Word := s.a ^^^ s.b
def step (d : ByteData) (s : State) : State := ⟨s.b ^^^ d.tauA, s.a ^^^ d.tauB⟩
def inverseStep (d : ByteData) (s : State) : State := ⟨s.b ^^^ d.tauB, s.a ^^^ d.tauA⟩
def swap (s : State) : State := ⟨s.b, s.a⟩
def complement (s : State) : State := ⟨s.a ^^^ 63, s.b ^^^ 63⟩
def complementSwap (s : State) : State := complement (swap s)
def rest : State := ⟨0, 63⟩
def translateBoth (t : Word) (s : State) : State := ⟨s.a ^^^ t, s.b ^^^ t⟩

def stateEquiv : State ≃ Word × Word where
  toFun s := (s.a, s.b)
  invFun p := ⟨p.1, p.2⟩
  left_inv s := by cases s; rfl
  right_inv p := by cases p; rfl
instance : Fintype State := Fintype.ofEquiv (Word × Word) stateEquiv.symm

structure Signature where
  parity : Bool
  tauA : Word
  tauB : Word
  deriving DecidableEq, Repr, Inhabited

def applySignature (g : Signature) (s : State) : State :=
  if g.parity then ⟨s.b ^^^ g.tauA, s.a ^^^ g.tauB⟩
  else ⟨s.a ^^^ g.tauA, s.b ^^^ g.tauB⟩
def composeSignature (left right : Signature) : Signature :=
  if left.parity then
    ⟨left.parity ^^ right.parity, right.tauB ^^^ left.tauA, right.tauA ^^^ left.tauB⟩
  else ⟨left.parity ^^ right.parity, right.tauA ^^^ left.tauA, right.tauB ^^^ left.tauB⟩
def byteSignature (d : ByteData) : Signature := ⟨true, d.tauA, d.tauB⟩

def runWord : List ByteData → State → State
  | [], s => s
  | d :: ds, s => runWord ds (step d s)
def wordSignature : List ByteData → Signature
  | [] => ⟨false, 0, 0⟩
  | d :: ds => composeSignature (wordSignature ds) (byteSignature d)

def allStates : List State := (List.finRange 64).flatMap fun a =>
  (List.finRange 64).map fun b => ⟨BitVec.ofNat 6 a.val, BitVec.ofNat 6 b.val⟩
def weight (q : Word) : Nat := (List.finRange 6).countP fun i => q.getLsbD i.val
def shell (s : State) : Nat := weight (chirality s)
def compactDistance (s t : State) : Nat := weight (s.a ^^^ t.a) + weight (s.b ^^^ t.b)
def shellCount (k : Nat) : Nat := ((List.finRange 64).map fun a =>
  (List.finRange 64).countP fun b =>
    shell ⟨BitVec.ofNat 6 a.val, BitVec.ofNat 6 b.val⟩ == k).sum

end HQVM
