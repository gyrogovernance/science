import cgm_common
import hqvm_common
import hqvm_kernel_analysis

set_option synthInstance.maxSize 2048
set_option maxRecDepth 100000

namespace CGM.Modal

variable {W : Type*} {n : Nat}

structure Frame (W : Type*) where
  left : W → W → Prop
  right : W → W → Prop
  source : W → Prop

def boxLeft (f : Frame W) (p : W → Prop) (w : W) : Prop :=
  ∀ v, f.left w v → p v
def boxRight (f : Frame W) (p : W → Prop) (w : W) : Prop :=
  ∀ v, f.right w v → p v
def jointBox (f : Frame W) (p : W → Prop) (w : W) : Prop :=
  boxLeft f p w ∧ boxRight f p w
def unityAt (f : Frame W) (w : W) : Prop :=
  boxLeft f f.source w ↔ boxRight f f.source w
def equalityAt (f : Frame W) (w : W) : Prop :=
  boxLeft f (boxRight f f.source) w ↔ boxRight f (boxLeft f f.source) w
def oppositionAt (f : Frame W) (w : W) : Prop :=
  boxLeft f (boxRight f f.source) w ↔ ¬ boxRight f (boxLeft f f.source) w
def balanceAt (f : Frame W) (w : W) : Prop :=
  boxLeft f (boxRight f (boxLeft f (boxRight f f.source))) w ↔
  boxRight f (boxLeft f (boxRight f (boxLeft f f.source))) w
def chiralityAt (f : Frame W) (w : W) : Prop :=
  (boxRight f f.source w ↔ f.source w) ∧ ¬ (boxLeft f f.source w ↔ f.source w)
def unaAt (f : Frame W) (w : W) : Prop := ¬ jointBox f (equalityAt f) w
def onaAt (f : Frame W) (w : W) : Prop := ¬ jointBox f (fun v => ¬ equalityAt f v) w
def egressAt (f : Frame W) (w : W) : Prop := jointBox f (balanceAt f) w
def A1 (f : Frame W) : Prop := ∀ w, f.source w → chiralityAt f w
def A2 (f : Frame W) : Prop := ∀ w, f.source w → unaAt f w
def A3 (f : Frame W) : Prop := ∀ w, f.source w → onaAt f w
def A4 (f : Frame W) : Prop := ∀ w, f.source w → egressAt f w
def A5 (f : Frame W) : Prop :=
  ∀ w, f.source w → egressAt f w → chiralityAt f w ∧ unaAt f w ∧ onaAt f w

/- Formula syntax and its standard Kripke satisfaction relation. This is the
   reusable semantic layer; the definitions above are retained and connected
   to it by the equivalence theorems below. -/
inductive Formula where
  | sourceAtom
  | falsity
  | neg (p : Formula)
  | conj (p q : Formula)
  | iff (p q : Formula)
  | imp (p q : Formula)
  | boxL (p : Formula)
  | boxR (p : Formula)
  deriving DecidableEq, Repr

def satisfies (f : Frame W) : Formula → W → Prop
  | .sourceAtom, w => f.source w
  | .falsity, _ => False
  | .neg p, w => ¬ satisfies f p w
  | .conj p q, w => satisfies f p w ∧ satisfies f q w
  | .iff p q, w => satisfies f p w ↔ satisfies f q w
  | .imp p q, w => satisfies f p w → satisfies f q w
  | .boxL p, w => ∀ v, f.left w v → satisfies f p v
  | .boxR p, w => ∀ v, f.right w v → satisfies f p v

def equalityFormula : Formula :=
  .iff (.boxL (.boxR .sourceAtom)) (.boxR (.boxL .sourceAtom))

def oppositionFormula : Formula :=
  .iff (.boxL (.boxR .sourceAtom)) (.neg (.boxR (.boxL .sourceAtom)))

def balanceFormula : Formula :=
  .iff (.boxL (.boxR (.boxL (.boxR .sourceAtom))))
    (.boxR (.boxL (.boxR (.boxL .sourceAtom))))

def chiralityFormula : Formula :=
  .conj (.iff (.boxR .sourceAtom) .sourceAtom)
    (.neg (.iff (.boxL .sourceAtom) .sourceAtom))

def formulaA1 : Formula := .imp .sourceAtom chiralityFormula
def formulaA2 : Formula := .imp .sourceAtom
  (.neg (.conj (.boxL equalityFormula) (.boxR equalityFormula)))
def formulaA3 : Formula := .imp .sourceAtom
  (.neg (.conj (.boxL (.neg equalityFormula)) (.boxR (.neg equalityFormula))))
def formulaA4 : Formula := .imp .sourceAtom
  (.conj (.boxL balanceFormula) (.boxR balanceFormula))
def formulaA5 : Formula := .imp .sourceAtom
  (.imp (.conj (.boxL balanceFormula) (.boxR balanceFormula))
    (.conj chiralityFormula
      (.conj (.neg (.conj (.boxL equalityFormula) (.boxR equalityFormula)))
        (.neg (.conj (.boxL (.neg equalityFormula)) (.boxR (.neg equalityFormula)))))))

theorem equalityAt_satisfies_formula (f : Frame W) (w : W) :
    equalityAt f w ↔ satisfies f equalityFormula w := by
  rfl

theorem oppositionAt_satisfies_formula (f : Frame W) (w : W) :
    oppositionAt f w ↔ satisfies f oppositionFormula w := by
  rfl

theorem balanceAt_satisfies_formula (f : Frame W) (w : W) :
    balanceAt f w ↔ satisfies f balanceFormula w := by
  rfl

theorem A1_satisfies_formula (f : Frame W) :
    A1 f ↔ ∀ w, satisfies f formulaA1 w := by
  rfl

theorem A2_satisfies_formula (f : Frame W) :
    A2 f ↔ ∀ w, satisfies f formulaA2 w := by
  rfl

theorem A3_satisfies_formula (f : Frame W) :
    A3 f ↔ ∀ w, satisfies f formulaA3 w := by
  rfl

theorem A4_satisfies_formula (f : Frame W) :
    A4 f ↔ ∀ w, satisfies f formulaA4 w := by
  rfl

theorem A5_satisfies_formula (f : Frame W) :
    A5 f ↔ ∀ w, satisfies f formulaA5 w := by
  rfl

theorem dual_balance_reconstructs (f : Frame W) (h4 : A4 f) (h5 : A5 f) :
    A1 f ∧ A2 f ∧ A3 f := by
  exact ⟨fun w hw => (h5 w hw (h4 w hw)).1,
    fun w hw => (h5 w hw (h4 w hw)).2.1,
    fun w hw => (h5 w hw (h4 w hw)).2.2⟩

theorem prior_conditions_imply_ingress (f : Frame W)
    (h1 : A1 f) (h2 : A2 f) (h3 : A3 f) : A5 f := by
  exact fun w hw _ => ⟨h1 w hw, h2 w hw, h3 w hw⟩

theorem nonnecessity_has_witness (f : Frame W) (p : W → Prop) (w : W) :
    ¬ jointBox f p w ↔
    (∃ v, f.left w v ∧ ¬ p v) ∨ (∃ v, f.right w v ∧ ¬ p v) := by
  classical
  rw [jointBox, not_and_or]
  simp only [boxLeft, boxRight, not_forall, exists_prop]

theorem una_has_unequal_successor (f : Frame W) (w : W) (h : unaAt f w) :
    (∃ v, f.left w v ∧ ¬ equalityAt f v) ∨
    (∃ v, f.right w v ∧ ¬ equalityAt f v) :=
  (nonnecessity_has_witness f _ w).mp h

theorem ona_has_equal_successor (f : Frame W) (w : W) (h : onaAt f w) :
    (∃ v, f.left w v ∧ equalityAt f v) ∨
    (∃ v, f.right w v ∧ equalityAt f v) := by
  classical
  simpa using (nonnecessity_has_witness f (fun v => ¬ equalityAt f v) w).mp h

inductive Atomic | A1 | A2 | A3 | A4 | A5 deriving DecidableEq
def Atomic.holds (a : Atomic) (f : Frame W) : Prop :=
  match a with
  | .A1 => CGM.Modal.A1 f | .A2 => CGM.Modal.A2 f | .A3 => CGM.Modal.A3 f
  | .A4 => CGM.Modal.A4 f | .A5 => CGM.Modal.A5 f

/- Concrete Boolean arrays retain computable decidability for kernel reduction.
   No SAT/UNSAT result is admitted as a Lean axiom. -/
structure FiniteFrame (n : Nat) where
  left : Array Bool
  right : Array Bool
  source : Array Bool

/- A fixed-size Boolean frame has a finite type of possible relation/source
   assignments, so universal results for a declared world count can be checked
   exhaustively by Lean's kernel. -/
structure BitFrame (n : Nat) where
  left : Fin n → Fin n → Bool
  right : Fin n → Fin n → Bool
  source : Fin n → Bool

def BitFrame.toFrame (f : BitFrame n) : Frame (Fin n) where
  left w v := f.left w v = true
  right w v := f.right w v = true
  source w := f.source w = true

def holdsBitFrame (f : BitFrame n) (a : Atomic) : Prop := a.holds f.toFrame
def serialBitFrame (f : BitFrame n) : Prop :=
  ∀ w : Fin n, (∃ v, f.left w v = true) ∧ (∃ v, f.right w v = true)
def nonemptyBitFrame (f : BitFrame n) : Prop := ∃ w : Fin n, f.source w = true

def threeWorldFrameOfBits (bits : BitVec 21) : BitFrame 3 where
  left w v := bits.getLsbD (w.val * 3 + v.val)
  right w v := bits.getLsbD (9 + w.val * 3 + v.val)
  source w := bits.getLsbD (18 + w.val)

def FiniteFrame.toFrame (f : FiniteFrame n) : Frame (Fin n) where
  left w v := f.left[w.val * n + v.val]! = true
  right w v := f.right[w.val * n + v.val]! = true
  source w := f.source[w.val]! = true

def holdsFinite (f : FiniteFrame n) (a : Atomic) : Prop := a.holds f.toFrame
def serialFinite (f : FiniteFrame n) : Prop :=
  ∀ w : Fin n, (∃ v, f.toFrame.left w v) ∧ (∃ v, f.toFrame.right w v)
def nonemptyFinite (f : FiniteFrame n) : Prop := ∃ w : Fin n, f.toFrame.source w

instance (f : FiniteFrame n) (a : Atomic) : Decidable (holdsFinite f a) := by
  unfold holdsFinite Atomic.holds
  cases a <;> dsimp [A1, A2, A3, A4, A5, chiralityAt, unaAt, onaAt,
    egressAt, balanceAt, equalityAt, jointBox, boxLeft, boxRight, FiniteFrame.toFrame] <;>
    infer_instance
instance (f : FiniteFrame n) : Decidable (serialFinite f) := by
  dsimp [serialFinite, FiniteFrame.toFrame]
  infer_instance
instance (f : FiniteFrame n) : Decidable (nonemptyFinite f) := by
  dsimp [nonemptyFinite, FiniteFrame.toFrame]
  infer_instance

instance (f : BitFrame n) (a : Atomic) : Decidable (holdsBitFrame f a) := by
  unfold holdsBitFrame Atomic.holds
  cases a <;> dsimp [A1, A2, A3, A4, A5, chiralityAt, unaAt, onaAt,
    egressAt, balanceAt, equalityAt, jointBox, boxLeft, boxRight, BitFrame.toFrame] <;>
    infer_instance
instance (f : BitFrame n) : Decidable (serialBitFrame f) := by
  dsimp [serialBitFrame]
  infer_instance
instance (f : BitFrame n) : Decidable (nonemptyBitFrame f) := by
  dsimp [nonemptyBitFrame]
  infer_instance

end CGM.Modal

/- Concrete modal interpretations of the finite Omega chart.
   Theorems record exact satisfaction status for each interpretation. -/
namespace CGM.Modal

open HQVM

variable {W : Type*} {n : Nat}

/- Swap/complement gate frame: left = swap, right = complement, source = rest. -/
def omegaFrame : Frame State where
  left w v := v = swap w
  right w v := v = complement w
  source w := w = rest

theorem omega_swap_rest : swap rest = ⟨(63 : Word), 0⟩ := rfl

theorem omega_complement_rest : complement rest = ⟨(63 : Word), 0⟩ := by
  simp [complement, rest]

theorem omega_swap_eq_complement_at_rest : swap rest = complement rest := by
  simp [omega_swap_rest, omega_complement_rest]

theorem omega_complement_rest_ne_rest : complement rest ≠ rest := by
  simp [complement, rest]

/- A1 fails: at rest, boxRight source is false while source is true. -/
theorem omega_frame_not_A1 : ¬ A1 omegaFrame := by
  intro h
  have hc := h rest rfl
  unfold chiralityAt boxRight omegaFrame at hc
  have hbr : boxRight omegaFrame omegaFrame.source rest ↔ omegaFrame.source rest := hc.1
  have hs : omegaFrame.source rest := rfl
  have hbox : boxRight omegaFrame omegaFrame.source rest := hbr.mpr hs
  have hsucc := hbox (complement rest) rfl
  exact omega_complement_rest_ne_rest hsucc

theorem omega_frame_source_unique {w : State} (hw : omegaFrame.source w) : w = rest := hw

theorem omega_frame_status :
    (¬ A1 omegaFrame) ∧ swap rest = complement rest ∧ complement rest ≠ rest :=
  ⟨omega_frame_not_A1, omega_swap_eq_complement_at_rest, omega_complement_rest_ne_rest⟩

/- Byte-step frame: left/right are single-byte transitions from the frozen table. -/
def byteFrame (leftByte rightByte : Fin 256) : Frame State where
  left w v := v = step (byteData leftByte) w
  right w v := v = step (byteData rightByte) w
  source w := w = rest

theorem byte_frame_source (bL bR : Fin 256) : (byteFrame bL bR).source rest := rfl

theorem byte_frame_successors (bL bR : Fin 256) :
    (byteFrame bL bR).left rest (step (byteData bL) rest) ∧
    (byteFrame bL bR).right rest (step (byteData bR) rest) :=
  ⟨rfl, rfl⟩

private theorem xor_cancel_eq (a b c : Word) (h : a ^^^ b = a ^^^ c) : b = c := by
  have := congrArg (fun z => a ^^^ z) h
  simpa [BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] using this

/- Distinct transport classes separate the left and right successors of rest. -/
theorem byte_frame_distinct_successors
    (bL bR : Fin 256) (hneq : (byteData bL).q ≠ (byteData bR).q) :
    step (byteData bL) rest ≠ step (byteData bR) rest := by
  intro h
  have hL := chirality_transport bL rest
  have hR := chirality_transport bR rest
  have hχ : chirality (step (byteData bL) rest) =
      chirality (step (byteData bR) rest) := by rw [h]
  rw [hL, hR] at hχ
  exact hneq (xor_cancel_eq _ _ _ hχ)

/- If a right-byte moves rest off the source seed, CS's first conjunct fails. -/
theorem byte_frame_right_leaves_source
    (bL bR : Fin 256) (hleave : step (byteData bR) rest ≠ rest) :
    ¬ (boxRight (byteFrame bL bR) (byteFrame bL bR).source rest ↔
        (byteFrame bL bR).source rest) := by
  intro hiff
  have hs : (byteFrame bL bR).source rest := rfl
  have hbox : boxRight (byteFrame bL bR) (byteFrame bL bR).source rest := hiff.mpr hs
  exact hleave (hbox (step (byteData bR) rest) rfl)

/- Concrete witness: translation bytes with unequal q separate left/right. -/
theorem translation_bytes_unequal_q :
    (byteData (translationByte (1 : Word))).q ≠
      (byteData (translationByte (2 : Word))).q := by
  have h1 := translation_byte_certificate (1 : Word)
  have h2 := translation_byte_certificate (2 : Word)
  have t1 := byte_transport_certificate (translationByte (1 : Word))
  have t2 := byte_transport_certificate (translationByte (2 : Word))
  have hq1 : (byteData (translationByte (1 : Word))).q = (1 : Word) := by
    rw [← t1, h1.1, h1.2]; simp
  have hq2 : (byteData (translationByte (2 : Word))).q = (2 : Word) := by
    rw [← t2, h2.1, h2.2]; simp
  rw [hq1, hq2]; decide

theorem byte_frame_translation_distinct :
    step (byteData (translationByte (1 : Word))) rest ≠
      step (byteData (translationByte (2 : Word))) rest :=
  byte_frame_distinct_successors _ _ translation_bytes_unequal_q

/- Satisfaction-preserving map: Atomic.holds on a BitFrame equals holdsBitFrame. -/
theorem holdsBitFrame_iff_Atomic_holds (f : BitFrame n) (a : Atomic) :
    holdsBitFrame f a ↔ a.holds f.toFrame :=
  Iff.rfl

/- Bounded n=3 entailment predicate on the BitVec encoding. -/
def a1A2ImpliesA5At3 (bits : BitVec 21) : Prop :=
  let f := threeWorldFrameOfBits bits
  serialBitFrame f → nonemptyBitFrame f →
    holdsBitFrame f .A1 → holdsBitFrame f .A2 → holdsBitFrame f .A5

instance (bits : BitVec 21) : Decidable (a1A2ImpliesA5At3 bits) := by
  dsimp [a1A2ImpliesA5At3]
  infer_instance

/- On a source world, chirality says the right successors stay inside the
   source set and the left successors do not. -/
theorem chirality_right_of_source (f : Frame W) {w : W} (hw : f.source w)
    (hc : chiralityAt f w) : boxRight f f.source w :=
  hc.1.mpr hw

theorem chirality_not_left_of_source (f : Frame W) {w : W} (hw : f.source w)
    (hc : chiralityAt f w) : ¬ boxLeft f f.source w := by
  intro hL
  exact hc.2 ⟨fun _ => hw, fun _ => hL⟩

theorem a1_right_successor_source (f : Frame W) (hA1 : A1 f) {w v : W}
    (hw : f.source w) (hr : f.right w v) : f.source v :=
  chirality_right_of_source f hw (hA1 w hw) v hr

theorem a1_not_rls_of_source (f : Frame W) (hserR : ∀ w, ∃ v, f.right w v) (hA1 : A1 f)
    {w : W} (hw : f.source w) : ¬ boxRight f (boxLeft f f.source) w := by
  intro h
  obtain ⟨v, hv⟩ := hserR w
  have hsv : f.source v := a1_right_successor_source f hA1 hw hv
  exact chirality_not_left_of_source f hsv (hA1 v hsv) (h v hv)

theorem a1_equality_iff_not_lrs (f : Frame W) (hserR : ∀ w, ∃ v, f.right w v) (hA1 : A1 f)
    {w : W} (hw : f.source w) :
    equalityAt f w ↔ ¬ boxLeft f (boxRight f f.source) w := by
  have hR : ¬ boxRight f (boxLeft f f.source) w := a1_not_rls_of_source f hserR hA1 hw
  constructor
  · intro heq hL
    exact hR (heq.mp hL)
  · intro hL
    exact ⟨fun hLR => (hL hLR).elim, fun hRL => (hR hRL).elim⟩

theorem a1_lrs_of_not_equality (f : Frame W) (hserR : ∀ w, ∃ v, f.right w v) (hA1 : A1 f)
    {w : W} (hw : f.source w) (hnot : ¬ equalityAt f w) :
    boxLeft f (boxRight f f.source) w := by
  have hiff := a1_equality_iff_not_lrs f hserR hA1 hw
  exact Classical.not_not.mp (fun hL => hnot (hiff.mpr hL))

theorem a1_left_exits_source (f : Frame W) (hA1 : A1 f) {w : W} (hw : f.source w) :
    ∃ v, f.left w v ∧ ¬ f.source v := by
  by_contra h
  have hL : boxLeft f f.source w := by
    intro v hv
    by_contra hvn
    exact h ⟨v, hv, hvn⟩
  exact chirality_not_left_of_source f hw (hA1 w hw) hL

theorem a1_forbids_universal_source (f : Frame W) (hA1 : A1 f) {w : W}
    (hw : f.source w) (hall : ∀ v, f.source v) : False :=
  chirality_not_left_of_source f hw (hA1 w hw) (fun _ _ => hall _)

/- The world of `Fin 3` distinct from two given distinct worlds. -/
theorem fin3_third (a b : Fin 3) (hab : a ≠ b) :
    ∃ n : Fin 3, n ≠ a ∧ n ≠ b ∧ ∀ v, v ≠ a → v ≠ b → v = n := by
  fin_cases a <;> fin_cases b
  · exact (hab rfl).elim
  · exact ⟨2, by decide, by decide, fun v h1 h2 => by fin_cases v <;> simp_all⟩
  · exact ⟨1, by decide, by decide, fun v h1 h2 => by fin_cases v <;> simp_all⟩
  · exact ⟨2, by decide, by decide, fun v h1 h2 => by fin_cases v <;> simp_all⟩
  · exact (hab rfl).elim
  · exact ⟨0, by decide, by decide, fun v h1 h2 => by fin_cases v <;> simp_all⟩
  · exact ⟨1, by decide, by decide, fun v h1 h2 => by fin_cases v <;> simp_all⟩
  · exact ⟨0, by decide, by decide, fun v h1 h2 => by fin_cases v <;> simp_all⟩
  · exact (hab rfl).elim

/- With one source world, egress at that world requires balance there, and a
   fully unequal successor set makes the two depth-4 balance sides disagree. -/
theorem false_of_egress_not_ona_unique_source (f : Frame (Fin 3))
    (hser : ∀ w, (∃ v, f.left w v) ∧ (∃ v, f.right w v)) (hA1 : A1 f) {s w : Fin 3}
    (huniq : ∀ x, f.source x ↔ x = s) (hw : f.source w) (he : egressAt f w)
    (hnot : jointBox f (fun v ↦ ¬ equalityAt f v) w) : False := by
  have hws : w = s := (huniq w).mp hw
  have hs : f.source s := by simpa [hws] using hw
  have he' : egressAt f s := by simpa [hws] using he
  have hnot' : jointBox f (fun v ↦ ¬ equalityAt f v) s := by simpa [hws] using hnot
  have hserR : ∀ x, ∃ v, f.right x v := fun x => (hser x).2
  have hserL : ∀ x, ∃ v, f.left x v := fun x => (hser x).1
  have hright_only : ∀ v, f.right s v → v = s := by
    intro v hv
    exact (huniq v).mp (a1_right_successor_source f hA1 hs hv)
  have hright_self : f.right s s := by
    obtain ⟨v, hv⟩ := hserR s
    simpa [hright_only v hv] using hv
  let LRs : Fin 3 → Prop := boxLeft f (boxRight f f.source)
  let RLs : Fin 3 → Prop := boxRight f (boxLeft f f.source)
  let P4 : Fin 3 → Prop := boxLeft f (boxRight f LRs)
  let Q4 : Fin 3 → Prop := boxRight f (boxLeft f RLs)
  have hLRs : LRs s := by
    simpa [LRs] using a1_lrs_of_not_equality f hserR hA1 hs (hnot'.2 s hright_self)
  have hP4 : P4 s := by
    intro v hv x hx
    have hx' : x = s := (huniq x).mp ((hLRs v hv) x hx)
    rw [hx']
    exact hLRs
  have hnotQ4 : ¬ Q4 s := by
    intro hQ4
    have hQ3 : boxLeft f RLs s := by simpa [Q4, RLs] using hQ4 s hright_self
    obtain ⟨y, hy⟩ := hserL s
    have hRLs : RLs y := by simpa [RLs] using hQ3 y hy
    obtain ⟨z, hz⟩ := hserR y
    have hz' : z = s := (huniq z).mp ((hLRs y hy) z hz)
    have hLs : boxLeft f f.source s := by
      simpa [RLs, hz'] using hRLs s (by simpa [hz'] using hz)
    exact chirality_not_left_of_source f hs (hA1 s hs) hLs
  have hbal : balanceAt f s := he'.2 s hright_self
  have hiff : balanceAt f s ↔ (P4 s ↔ Q4 s) := by
    unfold balanceAt P4 Q4 LRs RLs
    rfl
  exact hnotQ4 ((hiff.mp hbal).mp hP4)

/- Two source worlds, hence one non-source. The same balance disagreement
   appears at every source successor of the world under consideration. -/
theorem false_of_egress_not_ona_two_sources (f : Frame (Fin 3))
    (hser : ∀ w, (∃ v, f.left w v) ∧ (∃ v, f.right w v)) (hA1 : A1 f) {a b w : Fin 3}
    (hab : a ≠ b) (hpair : ∀ x, f.source x ↔ x = a ∨ x = b) (hw : f.source w)
    (he : egressAt f w) (hnot : jointBox f (fun v ↦ ¬ equalityAt f v) w) : False := by
  have hserR : ∀ x, ∃ v, f.right x v := fun x => (hser x).2
  obtain ⟨n, hna, hnb, hthird⟩ := fin3_third a b hab
  have hnot_n : ¬ f.source n := by
    intro hn
    rcases (hpair n).mp hn with hn | hn
    · exact hna hn
    · exact hnb hn
  have honly : ∀ x, ¬ f.source x → x = n := by
    intro x hx
    exact hthird x (fun h => hx ((hpair x).mpr (Or.inl h)))
      (fun h => hx ((hpair x).mpr (Or.inr h)))
  have hleft_n : ∀ x, f.source x → f.left x n := by
    intro x hx
    obtain ⟨u, hu, hun⟩ := a1_left_exits_source f hA1 hx
    simpa [honly u hun] using hu
  obtain ⟨v, hv⟩ := hserR w
  have hvS : f.source v := a1_right_successor_source f hA1 hw hv
  have hnot_eq_v : ¬ equalityAt f v := hnot.2 v hv
  have hLRs_v : boxLeft f (boxRight f f.source) v :=
    a1_lrs_of_not_equality f hserR hA1 hvS hnot_eq_v
  have hRs_n : boxRight f f.source n := hLRs_v n (hleft_n v hvS)
  have hRs_all : ∀ x, boxRight f f.source x := by
    intro x
    by_cases hx : f.source x
    · exact chirality_right_of_source f hx (hA1 x hx)
    · simpa [honly x hx] using hRs_n
  let LRs : Fin 3 → Prop := boxLeft f (boxRight f f.source)
  let RLs : Fin 3 → Prop := boxRight f (boxLeft f f.source)
  let P4 : Fin 3 → Prop := boxLeft f (boxRight f LRs)
  let Q4 : Fin 3 → Prop := boxRight f (boxLeft f RLs)
  have hLRs_all : ∀ x, LRs x := by
    intro x y _
    simpa [LRs] using hRs_all y
  have hnot_RLs_n : ¬ RLs n := by
    intro hR
    obtain ⟨z, hz⟩ := hserR n
    have hzS : f.source z := hRs_n z hz
    exact chirality_not_left_of_source f hzS (hA1 z hzS) (by simpa [RLs] using hR z hz)
  have hnot_Q3 : ∀ x, f.source x → ¬ boxLeft f RLs x := by
    intro x hx hQ
    exact hnot_RLs_n (by simpa [RLs] using hQ n (hleft_n x hx))
  have hP4 : P4 v := by
    intro _ _ x _
    exact hLRs_all x
  have hnotQ4 : ¬ Q4 v := by
    intro hQ4
    obtain ⟨t, ht⟩ := hserR v
    have htS : f.source t := a1_right_successor_source f hA1 hvS ht
    exact hnot_Q3 t htS (by simpa [Q4, RLs] using hQ4 t ht)
  have hbal : balanceAt f v := he.2 v hv
  have hiff : balanceAt f v ↔ (P4 v ↔ Q4 v) := by
    unfold balanceAt P4 Q4 LRs RLs
    rfl
  exact hnotQ4 ((hiff.mp hbal).mp hP4)

/- Serial three-world frames obeying A1 send egress to ONA at every source. -/
theorem egress_implies_ona_on_three (f : Frame (Fin 3))
    (hser : ∀ w, (∃ v, f.left w v) ∧ (∃ v, f.right w v)) (hA1 : A1 f) {w : Fin 3}
    (hw : f.source w) (he : egressAt f w) : onaAt f w := by
  classical
  by_contra hona
  unfold onaAt at hona
  have hnot : jointBox f (fun v ↦ ¬ equalityAt f v) w := Classical.not_not.mp hona
  let S : Finset (Fin 3) := Finset.univ.filter (fun x => f.source x)
  have hmem : ∀ x, x ∈ S ↔ f.source x := by
    intro x
    simp [S]
  have hpos : 0 < Finset.card S := Finset.card_pos.mpr ⟨w, (hmem w).mpr hw⟩
  have hcardU : Finset.card (Finset.univ : Finset (Fin 3)) = 3 := by
    simp [Finset.card_univ, Fintype.card_fin]
  have hle : Finset.card S ≤ 3 := by
    have hle' := Finset.card_le_card (Finset.subset_univ S)
    omega
  have hne3 : Finset.card S ≠ 3 := by
    intro h3
    have hU : S = Finset.univ :=
      Finset.eq_of_subset_of_card_le (Finset.subset_univ S) (by omega)
    have hall : ∀ x, f.source x := by
      intro x
      have hx : x ∈ S := by simp [hU]
      exact (hmem x).mp hx
    exact a1_forbids_universal_source f hA1 hw hall
  have hcard : Finset.card S = 1 ∨ Finset.card S = 2 := by omega
  rcases hcard with h1 | h2
  · obtain ⟨s, hs⟩ := Finset.card_eq_one.mp h1
    have huniq : ∀ x, f.source x ↔ x = s := by
      intro x
      rw [← hmem x, hs]
      simp
    exact false_of_egress_not_ona_unique_source f hser hA1 huniq hw he hnot
  · obtain ⟨a, b, hab, hs⟩ := Finset.card_eq_two.mp h2
    have hpair : ∀ x, f.source x ↔ x = a ∨ x = b := by
      intro x
      rw [← hmem x, hs]
      simp
    exact false_of_egress_not_ona_two_sources f hser hA1 hab hpair hw he hnot

/- A1 gives chirality, A2 gives UNA, and the three-world argument gives ONA
   whenever egress holds, which is A5. -/
theorem a1_a2_implies_a5_on_three (f : Frame (Fin 3))
    (hser : ∀ w, (∃ v, f.left w v) ∧ (∃ v, f.right w v)) (hA1 : A1 f) (hA2 : A2 f) :
    A5 f := by
  intro w hw he
  exact ⟨hA1 w hw, hA2 w hw, egress_implies_ona_on_three f hser hA1 hw he⟩

/- Every serial nonempty three-world encoding with A1 and A2 satisfies A5. -/
theorem a1_a2_implies_a5_at_3 :
    ∀ bits : BitVec 21, a1A2ImpliesA5At3 bits := by
  intro bits
  dsimp [a1A2ImpliesA5At3]
  intro hser _hne hA1 hA2
  dsimp [holdsBitFrame, Atomic.holds] at hA1 hA2 ⊢
  exact a1_a2_implies_a5_on_three (threeWorldFrameOfBits bits).toFrame hser hA1 hA2

end CGM.Modal
