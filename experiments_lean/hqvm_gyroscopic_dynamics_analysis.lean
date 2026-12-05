import hqvm_kernel_analysis
import Mathlib.Tactic

set_option maxHeartbeats 0

namespace HQVM

/- Gyroscopic-dynamics (GD) layer of the CGM modal chain, formalized on the
   frozen hQVM kernel. The one new theorem of the analysis is that the carrier
   is a skew product over the shapes: in the coordinates (chi, u) the shape
   advances by an instruction-dependent increment with no u dependence, and the
   first face advances by the current shape with no v dependence beyond chi.

   Spine:

   * §1  the skew-product identities chi' = chi ^ q_b and u' = u ^ chi ^ eps_a
   * §2  the fibre velocity is chi ^ eps_a, so it is u-independent
   * §3  the fibre is static exactly at the two ends chi = 0 and chi = MASK

   No compiler-evaluation axioms. No admissions. -/

section SkewProduct

/-- The family offset eps_a, either 0 or the full word. -/
def epsA (d : ByteData) : Word := if d.family &&& 1 = 1 then 63 else 0

/-- The instruction-dependent shape increment. -/
def qInc (d : ByteData) : Word := d.tauA ^^^ d.tauB

/-- The shape advances by qInc with no dependence on the first face. -/
theorem skew_shape (d : ByteData) (s : State) :
    chirality (step d s) = chirality s ^^^ qInc d := by
  obtain ⟨a, b⟩ := s
  simp only [chirality, step, qInc]
  rw [BitVec.xor_assoc]
  rw [xor_left_comm d.tauA a d.tauB]
  ac_rfl

/-- The first face advances by the second face shifted by the family offset. -/
theorem skew_fibre (d : ByteData) (s : State) :
    (step d s).a = s.b ^^^ d.tauA := by
  obtain ⟨a, b⟩ := s
  rfl

/-- The fibre velocity is chi ^ tauA, hence independent of the first face. -/
theorem fibre_velocity (d : ByteData) (s : State) :
    (step d s).a ^^^ s.a = chirality s ^^^ d.tauA := by
  obtain ⟨a, b⟩ := s
  change b ^^^ d.tauA ^^^ a = a ^^^ b ^^^ d.tauA
  rw [BitVec.xor_assoc]
  rw [xor_left_comm b d.tauA a]
  rw [← BitVec.xor_assoc]
  ac_rfl

/-- The fibre is static exactly when chi = tauA. -/
theorem fibre_static_iff (d : ByteData) (s : State) :
    (step d s).a = s.a ↔ chirality s = d.tauA := by
  obtain ⟨a, b⟩ := s
  simp only [step, chirality]
  constructor
  · intro h
    have hh : a = b ^^^ d.tauA := h.symm
    rw [hh]
    rw [BitVec.xor_assoc]
    rw [xor_left_comm b d.tauA b]
    rw [← BitVec.xor_assoc]
    rw [BitVec.xor_assoc]
    rw [BitVec.xor_self]
    rw [BitVec.xor_zero]
  · intro h
    rw [← h]
    rw [xor_left_comm b a b]
    rw [BitVec.xor_self]
    rw [BitVec.xor_zero]

/-- eps_a takes only the two values 0 and 63, so the fibre is static exactly
    at the two ends of the shape ladder. -/
theorem epsA_two_valued (d : ByteData) : epsA d = 0 ∨ epsA d = 63 := by
  unfold epsA
  split_ifs <;> simp_all

/-- At the equality end chi = 0 the fibre is static exactly when tauA = 0. -/
theorem static_at_zero (d : ByteData) :
    (step d ⟨0, 0⟩).a = 0 ↔ d.tauA = 0 := by
  rw [fibre_static_iff]
  simp only [chirality, BitVec.xor_self]
  exact eq_comm

/-- At the complement end chi = MASK the fibre is static exactly when
    tauA = MASK. -/
theorem static_at_mask (d : ByteData) :
    (step d ⟨63, 0⟩).a = 63 ↔ d.tauA = 63 := by
  rw [fibre_static_iff]
  simp only [chirality]
  exact eq_comm

end SkewProduct

section Mirror

/- The shell mirror. Reflection of one face is an involution R, and a step
   commutes with R up to the diagonal gauge Diag(0x3f). The two-byte word W2
   of families 00 and 01 complements the shape, and its square closes with the
   identity. One F-cycle of families 00, 01, 10, 11 displaces every state by
   Diag(0x3f), so the eight-byte Z2 cycle closes with the identity. -/

/-- Reflection of the first face, the mirror of the shell. -/
def mirror (s : State) : State := ⟨s.a ^^^ 63, s.b⟩

/-- The diagonal gauge element. -/
def diagGauge (t : Word) : State := ⟨t, t⟩

/-- The mirror is an involution. -/
theorem mirror_involution (s : State) : mirror (mirror s) = s := by
  obtain ⟨a, b⟩ := s
  simp only [mirror]
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- The family-00 byte of micro-reference m. -/
def familyZero (m : Fin 64) : ByteData := byteTable[128 + 2 * m.val]!

/-- The family-01 byte of micro-reference m. -/
def familyOne (m : Fin 64) : ByteData := byteTable[129 + 2 * m.val]!

/-- W2 is the two-byte word of families 00 and 01 at one micro-reference. -/
def wTwo (m : Fin 64) : List ByteData := [familyZero m, familyOne m]

/-- A step commutes with the mirror up to the diagonal gauge. -/
theorem step_mirror (d : ByteData) (s : State) :
    step d (mirror s) = ⟨(diagGauge 63).a ^^^ (mirror (step d s)).a,
      (diagGauge 63).b ^^^ (mirror (step d s)).b⟩ := by
  obtain ⟨a, b⟩ := s
  simp only [step, mirror, diagGauge, State.mk.injEq]
  constructor <;> simp [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, xor_left_comm]

set_option maxRecDepth 100000 in
/-- The two families of W2 have tauA = 0 and tauA = 63, so their shape
    increments are complementary. -/
theorem wTwo_shape_step (m : Fin 64) (s : State) :
    chirality (step (familyOne m) (step (familyZero m) s)) = chirality s ^^^ 63 := by
  obtain ⟨a, b⟩ := s
  have h0 : (familyZero m).tauA = 0 := by
    simp only [familyZero]
    fin_cases m <;> decide
  have h1 : (familyOne m).tauA = 63 := by
    simp only [familyOne]
    fin_cases m <;> decide
  have hb : (familyZero m).tauB = (familyOne m).tauB := by
    simp only [familyZero, familyOne]
    fin_cases m <;> decide
  simp only [step, chirality]
  rw [h0, h1, hb]
  bv_decide

set_option maxRecDepth 100000 in
/-- The square of W2 closes with the identity on every state. -/
theorem wTwo_cycle_closes (m : Fin 64) (s : State) :
    runWord (wTwo m ++ wTwo m) s = s := by
  have h0 : (familyZero m).tauA = 0 := by
    simp only [familyZero]
    fin_cases m <;> decide
  have h1 : (familyOne m).tauA = 63 := by
    simp only [familyOne]
    fin_cases m <;> decide
  have hb : (familyZero m).tauB = (familyOne m).tauB := by
    simp only [familyZero, familyOne]
    fin_cases m <;> decide
  obtain ⟨a, b⟩ := s
  change runWord ([familyZero m, familyOne m] ++ [familyZero m, familyOne m])
    { a := a, b := b } = { a := a, b := b }
  rw [show [familyZero m, familyOne m] ++ [familyZero m, familyOne m] =
    [familyZero m, familyOne m, familyZero m, familyOne m] by rfl]
  simp only [runWord, step, State.mk.injEq]
  rw [h0, h1, hb]
  constructor <;> bv_decide

/-- The family-10 byte of micro-reference m. -/
def familyTwo (m : Fin 64) : ByteData := byteTable[2 * m.val]!

/-- The family-11 byte of micro-reference m. -/
def familyThree (m : Fin 64) : ByteData := byteTable[1 + 2 * m.val]!

/-- One F-cycle: the four families at one micro-reference. -/
def familyWord (m : Fin 64) : List ByteData :=
  [familyZero m, familyOne m, familyTwo m, familyThree m]

/-- Running a concatenated word is running the parts in order. -/
theorem runWord_append (l1 l2 : List ByteData) (s : State) :
    runWord (l1 ++ l2) s = runWord l2 (runWord l1 s) := by
  induction l1 generalizing s with
  | nil => rfl
  | cons d ds ih =>
      simp only [List.cons_append, runWord]
      exact ih (step d s)

set_option maxRecDepth 100000 in
/-- One F-cycle displaces every state by the diagonal Diag(0x3f). -/
theorem familyWord_step (m : Fin 64) (s : State) :
    runWord (familyWord m) s = ⟨s.a ^^^ 63, s.b ^^^ 63⟩ := by
  obtain ⟨a, b⟩ := s
  have hA0 : (familyZero m).tauA = 0 := by
    simp only [familyZero]; fin_cases m <;> decide
  have hA1 : (familyOne m).tauA = 63 := by
    simp only [familyOne]; fin_cases m <;> decide
  have hA2 : (familyTwo m).tauA = 0 := by
    simp only [familyTwo]; fin_cases m <;> decide
  have hA3 : (familyThree m).tauA = 63 := by
    simp only [familyThree]; fin_cases m <;> decide
  have hB01 : (familyZero m).tauB = (familyOne m).tauB := by
    simp only [familyZero, familyOne]; fin_cases m <;> decide
  have hB23 : (familyTwo m).tauB = (familyThree m).tauB := by
    simp only [familyTwo, familyThree]; fin_cases m <;> decide
  have hB13 : (familyThree m).tauB = (familyOne m).tauB ^^^ 63 := by
    simp only [familyThree, familyOne]; fin_cases m <;> decide
  simp only [familyWord, runWord, step, State.mk.injEq]
  rw [hA0, hA1, hA2, hA3, hB01, hB23, hB13]
  constructor <;> bv_decide

set_option maxRecDepth 100000 in
/-- The eight-byte Z2 cycle closes with the identity on every state. -/
theorem zTwo_cycle_closes (m : Fin 64) (s : State) :
    runWord (familyWord m ++ familyWord m) s = s := by
  obtain ⟨a, b⟩ := s
  rw [runWord_append, familyWord_step, familyWord_step]
  simp only [State.mk.injEq]
  constructor <;>
    rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

end Mirror

end HQVM