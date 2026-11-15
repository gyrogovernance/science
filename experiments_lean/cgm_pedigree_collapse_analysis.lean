import hqvm_kernel_analysis
import Mathlib.Tactic

set_option maxHeartbeats 0

namespace HQVM

/- Pedigree-collapse (PC) layer of the CGM modal chain, formalized on the frozen
   hQVM kernel. Spine:

   * §1  affine signature algebra and chirality recovery
   * §2  CS (assumption): oriented origin, horizon gates, gate F
   * §3  UNA (lemma): route-order contingency; inverse-route affine form
   * §4  ONA (lemma): comparable lineages; closing routes and palindromes
   * §5  BU-Egress (proposition): finite carrier closure
   * §6  BU-Ingress reserved for later reconstruction lemmas

   Closing census uses tau-class algebra on the frozen table (`decide +kernel`
   for 256-scale fibers only). No compiler-evaluation axioms. No admissions. -/

section AffineAlgebra

/-- XOR a common word into both state components (a simultaneous translation). -/
def State.xor (s : State) (t : Word) : State := ⟨s.a ^^^ t, s.b ^^^ t⟩

theorem state_xor_zero (s : State) : s.xor 0 = s := by
  cases s; simp [State.xor]

theorem state_xor_assoc (s : State) (t u : Word) :
    (s.xor t).xor u = s.xor (t ^^^ u) := by
  cases s; simp [State.xor, BitVec.xor_assoc]

theorem chirality_xor (s : State) (t : Word) :
    chirality (s.xor t) = chirality s := by
  obtain ⟨a, b⟩ := s
  simp only [chirality, State.xor]
  calc
    (a ^^^ t) ^^^ (b ^^^ t)
        = a ^^^ (t ^^^ (b ^^^ t)) := by rw [BitVec.xor_assoc]
      _ = a ^^^ (b ^^^ (t ^^^ t)) := by rw [xor_left_comm t b t]
      _ = a ^^^ b := by simp

/-- Every byte signature is odd. -/
theorem byteSignature_odd (d : ByteData) : (byteSignature d).parity = true := rfl

/-- Every byte signature is odd, so word parity equals length mod 2. -/
theorem wordSignature_parity_eq_decide (ds : List ByteData) :
    (wordSignature ds).parity = decide (ds.length % 2 = 1) := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    unfold wordSignature composeSignature byteSignature
    rw [ih]
    cases h : decide (ds.length % 2 = 1)
    · have hmod : ds.length % 2 = 0 := by
        have : ¬ ds.length % 2 = 1 := by
          simpa [decide_eq_false_iff_not] using h
        exact Nat.mod_two_ne_one.mp this
      change true = decide ((ds.length + 1) % 2 = 1)
      have : (ds.length + 1) % 2 = 1 := by omega
      simp [this]
    · have hmod : ds.length % 2 = 1 := by
        simpa [decide_eq_true_eq] using h
      change false = decide ((ds.length + 1) % 2 = 1)
      have : (ds.length + 1) % 2 = 0 := by omega
      simp [this]

/-- Cancel on the left: `x ^^^ y = x` implies `y = 0`. -/
theorem xor_eq_self_iff_right_zero (x y : Word) : x ^^^ y = x ↔ y = 0 := by
  constructor
  · intro h
    have := congrArg (fun z => x ^^^ z) h
    simpa [BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] using this
  · intro h; simp [h]

/-- An even signature fixes a state iff both tau components vanish. -/
theorem even_signature_fixed_iff (τa τb : Word) (s : State) :
    applySignature ⟨false, τa, τb⟩ s = s ↔ τa = 0 ∧ τb = 0 := by
  obtain ⟨a, b⟩ := s
  change (⟨a ^^^ τa, b ^^^ τb⟩ : State) = ⟨a, b⟩ ↔ _
  rw [State.mk.injEq, xor_eq_self_iff_right_zero, xor_eq_self_iff_right_zero]

/-- An odd signature fixes a state iff both tau components equal its chirality. -/
theorem odd_signature_fixed_iff (τa τb : Word) (s : State) :
    applySignature ⟨true, τa, τb⟩ s = s ↔ τa = chirality s ∧ τb = chirality s := by
  obtain ⟨a, b⟩ := s
  change (⟨b ^^^ τa, a ^^^ τb⟩ : State) = ⟨a, b⟩ ↔ _
  rw [State.mk.injEq]
  constructor
  · rintro ⟨h1, h2⟩
    constructor
    · have : τa = b ^^^ a :=
        calc
          τa = b ^^^ (b ^^^ τa) := by
            rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
          _ = b ^^^ a := by rw [h1]
      simp [this, chirality, BitVec.xor_comm]
    · have : τb = a ^^^ b :=
        calc
          τb = a ^^^ (a ^^^ τb) := by
            rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
          _ = a ^^^ b := by rw [h2]
      simp [this, chirality]
  · rintro ⟨hτa, hτb⟩
    constructor
    · simp [chirality] at hτa
      rw [hτa, BitVec.xor_comm a b, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
    · simp [chirality] at hτb
      rw [hτb, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

theorem chirality_recover_b (s : State) : s.a ^^^ chirality s = s.b := by
  obtain ⟨a, b⟩ := s
  exact xor_cancel_left a b

theorem chirality_recover_a (s : State) : s.b ^^^ chirality s = s.a := by
  obtain ⟨a, b⟩ := s
  simp only [chirality]
  rw [BitVec.xor_comm a b, xor_cancel_left]

theorem chirality_recover_chi (s : State) : s.a ^^^ s.b = chirality s := rfl

/-- Chirality shift for a frozen alphabet byte (uses the transport certificate). -/
theorem chirality_step (b : Fin 256) (s : State) :
    chirality (step (byteData b) s) = chirality s ^^^ (byteData b).q :=
  chirality_transport b s

theorem foldl_xor_q (l : List (Fin 256)) (acc : Word) :
    l.foldl (fun acc b => acc ^^^ (byteData b).q) acc =
      (acc ^^^ l.foldl (fun acc b => acc ^^^ (byteData b).q) 0) := by
  induction l generalizing acc with
  | nil => simp
  | cons b l ih =>
    simp only [List.foldl_cons]
    rw [ih (acc ^^^ (byteData b).q), ih ((0 : Word) ^^^ (byteData b).q)]
    simp [BitVec.xor_assoc]

/-- Word-level chirality transport on frozen alphabet words. -/
theorem runWord_chirality (bs : List (Fin 256)) (s : State) :
    chirality (runWord (bs.map byteData) s) =
      chirality s ^^^ bs.foldl (fun acc b => acc ^^^ (byteData b).q) 0 := by
  induction bs generalizing s with
  | nil => simp [runWord]
  | cons b bs ih =>
    simp only [List.map_cons, runWord, List.foldl_cons]
    rw [ih, chirality_step]
    -- foldl from (0 ^^^ q) = (0 ^^^ q) ^^^ foldl from 0
    rw [foldl_xor_q bs ((0 : Word) ^^^ (byteData b).q)]
    simp [BitVec.xor_assoc]

end AffineAlgebra

section CommonSource

theorem rest_chirality : chirality rest = 63 := rfl

private theorem byte_170_tau : (byteData 170).tauA = 0 ∧ (byteData 170).tauB = 0 := by
  decide +kernel

private theorem byte_84_tau : (byteData 84).tauA = 0 ∧ (byteData 84).tauB = 0 := by
  decide +kernel

private theorem byte_213_tau : (byteData 213).tauA = 63 ∧ (byteData 213).tauB = 63 := by
  decide +kernel

private theorem byte_43_tau : (byteData 43).tauA = 63 ∧ (byteData 43).tauB = 63 := by
  decide +kernel

/-- CS, gate S: inverse route on bytes `0xAA`, `0x54` is the identity. -/
theorem swap_gate_identity (s : State) :
    inverseStep (byteData 84) (inverseStep (byteData 170) s) = s := by
  obtain ⟨a, b⟩ := s
  have h170 := byte_170_tau
  have h84 := byte_84_tau
  simp [inverseStep, h170, h84]

/-- CS, gate C: inverse route on bytes `0xD5`, `0x2B` is the identity. -/
theorem complement_gate_identity (s : State) :
    inverseStep (byteData 43) (inverseStep (byteData 213) s) = s := by
  obtain ⟨a, b⟩ := s
  have h213 := byte_213_tau
  have h43 := byte_43_tau
  simp [inverseStep, h213, h43, BitVec.xor_assoc, BitVec.xor_self]

/-- The four-byte S-then-C alphabet word is the identity signature, not gate F.
    Measured: `wordSignature [170,84,213,43] = ⟨false, 0, 0⟩`. -/
theorem swap_then_complement_word_is_identity :
    wordSignature [byteData 170, byteData 84, byteData 213, byteData 43] =
      ⟨false, 0, 0⟩ := by
  decide +kernel

/-- Gate F is not byte-realizable: every byte signature is odd. -/
theorem gate_F_not_byte_realizable (d : ByteData) :
    byteSignature d ≠ ⟨false, 63, 63⟩ := by
  intro h
  have := congrArg Signature.parity h
  simp [byteSignature] at this

/-- Gate F is not realizable by any odd-length word. -/
theorem gate_F_odd_word_impossible (ds : List ByteData) (hodd : ds.length % 2 = 1) :
    wordSignature ds ≠ ⟨false, 63, 63⟩ := by
  intro h
  have hp := congrArg Signature.parity h
  rw [wordSignature_parity_eq_decide, hodd] at hp
  simp at hp

/-- CS, gate F is even-word realizable by a q=63 palindrome.
    Witness byte 42: `wordSignature [byteData 42, byteData 42] = ⟨false, 63, 63⟩`. -/
theorem gate_F_palindrome_realizable :
    ∃ b : Fin 256, (byteData b).q = 63 ∧
      wordSignature [byteData b, byteData b] = ⟨false, 63, 63⟩ := by
  refine ⟨42, ?_, ?_⟩
  · decide +kernel
  · decide +kernel

/-- Gate F has no fixed point on the carrier. -/
theorem gate_F_no_fixed_point (s : State) :
    applySignature ⟨false, 63, 63⟩ s ≠ s := by
  intro h
  have := (even_signature_fixed_iff 63 63 s).mp h
  exact absurd this.1 (by decide +kernel : (63 : Word) ≠ 0)

/-- Gate F is the complement action. -/
theorem gate_F_complement (s : State) :
    applySignature ⟨false, 63, 63⟩ s = complement s := by
  cases s; rfl

def orientedTriangles : Nat → Nat
  | 0 | 1 | 2 => 0
  | n + 3 => (n + 3) * (n + 2) * (n + 1) / 3

theorem orientedTriangles_two : orientedTriangles 2 = 0 := rfl
theorem orientedTriangles_three : orientedTriangles 3 = 2 := rfl
theorem orientedTriangles_four : orientedTriangles 4 = 8 := rfl
theorem orientedTriangles_profile :
    orientedTriangles 2 = 0 ∧ orientedTriangles 3 = 2 ∧
    orientedTriangles 4 = 8 := ⟨rfl, rfl, rfl⟩

end CommonSource

section UnitaryNonAbsoluteness

theorem inverse_two_step (b1 b2 : Fin 256) (s : State) :
    inverseStep (byteData b2) (inverseStep (byteData b1) s) =
      ⟨(s.a ^^^ (byteData b1).tauA) ^^^ (byteData b2).tauB,
       (s.b ^^^ (byteData b1).tauB) ^^^ (byteData b2).tauA⟩ := by
  cases s; rfl

theorem inverse_two_step_iff (b1 b2 : Fin 256) :
    (∀ s : State, inverseStep (byteData b2) (inverseStep (byteData b1) s) = s) ↔
      (byteData b2).tauA = (byteData b1).tauB ∧
      (byteData b2).tauB = (byteData b1).tauA := by
  constructor
  · intro h
    have hrest := h rest
    rw [inverse_two_step] at hrest
    have ha := congrArg State.a hrest
    have hb := congrArg State.b hrest
    simp only [rest] at ha hb
    have ha' : (byteData b1).tauA ^^^ (byteData b2).tauB = (0 : Word) := by
      simpa using ha
    have hb' : (byteData b1).tauB ^^^ (byteData b2).tauA = (0 : Word) :=
      (xor_eq_self_iff_right_zero (63 : Word)
        ((byteData b1).tauB ^^^ (byteData b2).tauA)).mp (by
          simpa [BitVec.xor_assoc] using hb)
    constructor
    · calc
        (byteData b2).tauA
            = (byteData b1).tauB ^^^ ((byteData b1).tauB ^^^ (byteData b2).tauA) := by
              simp [xor_cancel_left]
          _ = (byteData b1).tauB ^^^ 0 := by rw [hb']
          _ = (byteData b1).tauB := by simp
    · calc
        (byteData b2).tauB
            = (byteData b1).tauA ^^^ ((byteData b1).tauA ^^^ (byteData b2).tauB) := by
              simp [xor_cancel_left]
          _ = (byteData b1).tauA ^^^ 0 := by rw [ha']
          _ = (byteData b1).tauA := by simp
  · rintro ⟨h1, h2⟩ s
    rw [inverse_two_step, h1, h2]
    obtain ⟨a, b⟩ := s
    simp [BitVec.xor_assoc]

/-- An inverse partner exists iff some alphabet byte realizes the swapped tau pair.
    Diagonal is sufficient but not necessary (byte 42 has taus `(0,63)` and
    partners with byte 85 which has `(63,0)`). -/
theorem inverse_partner_iff_swapped_realized (b1 : Fin 256) :
    (∃ b2 : Fin 256, ∀ s : State,
      inverseStep (byteData b2) (inverseStep (byteData b1) s) = s) ↔
    ∃ b2 : Fin 256,
      (byteData b2).tauA = (byteData b1).tauB ∧
      (byteData b2).tauB = (byteData b1).tauA := by
  constructor
  · rintro ⟨b2, h⟩
    exact ⟨b2, (inverse_two_step_iff b1 b2).mp h⟩
  · rintro ⟨b2, hτ⟩
    exact ⟨b2, (inverse_two_step_iff b1 b2).mpr hτ⟩

/-- Diagonal bytes are self-inverse under the two-step inverse route. -/
theorem diagonal_byte_self_inverse (b : Fin 256)
    (h : (byteData b).tauA = (byteData b).tauB) (s : State) :
    inverseStep (byteData b) (inverseStep (byteData b) s) = s :=
  (inverse_two_step_iff b b).mpr ⟨h, h.symm⟩ s

theorem inverse_two_step_offset_ne (b1 b2 : Fin 256)
    (h : (byteData b1).tauA ^^^ (byteData b2).tauB ≠
      (byteData b2).tauA ^^^ (byteData b1).tauB) :
    inverseStep (byteData b2) ∘ inverseStep (byteData b1) ≠
      inverseStep (byteData b1) ∘ inverseStep (byteData b2) := by
  intro heq
  have hrest := congrFun heq rest
  simp only [Function.comp_apply] at hrest
  rw [inverse_two_step, inverse_two_step] at hrest
  have ha := congrArg State.a hrest
  simp only [rest] at ha
  exact h (by simpa using ha)

theorem translation_preserves_chirality (s : State) (t : Word) :
    chirality (s.xor t) = chirality s := chirality_xor s t

theorem translation_reaches_max_shell (s : State) (hs : chirality s = 63) :
    ∃ t : Word, rest.xor t = s := by
  obtain ⟨a, b⟩ := s
  refine ⟨a, ?_⟩
  change (⟨(0 : Word) ^^^ a, 63 ^^^ a⟩ : State) = ⟨a, b⟩
  simp only [State.mk.injEq]
  constructor
  · simp
  · have hchi : a ^^^ b = (63 : Word) := hs
    calc
      (63 : Word) ^^^ a
          = (a ^^^ b) ^^^ a := by rw [hchi]
        _ = (b ^^^ a) ^^^ a := by rw [BitVec.xor_comm a b]
        _ = b ^^^ (a ^^^ a) := by rw [BitVec.xor_assoc]
        _ = b := by simp

end UnitaryNonAbsoluteness

section OrientedNonAbsoluteness

def route (b1 b2 : Fin 256) (s : State) : State :=
  ⟨(s.a ^^^ (byteData b1).tauB) ^^^ (byteData b2).tauA,
   (s.b ^^^ (byteData b1).tauA) ^^^ (byteData b2).tauB⟩

theorem route_eq_step (b1 b2 : Fin 256) (s : State) :
    step (byteData b2) (step (byteData b1) s) = route b1 b2 s := by
  cases s; rfl

theorem route_closes_iff (b1 b2 : Fin 256) (s : State) :
    route b1 b2 s = s ↔
      (byteData b2).tauA = (byteData b1).tauB ∧
      (byteData b2).tauB = (byteData b1).tauA := by
  constructor
  · intro h
    have ha := congrArg State.a h
    have hb := congrArg State.b h
    have ha' : (byteData b1).tauB ^^^ (byteData b2).tauA = (0 : Word) :=
      (xor_eq_self_iff_right_zero s.a
        ((byteData b1).tauB ^^^ (byteData b2).tauA)).mp (by
          simp only [route] at ha; simpa [BitVec.xor_assoc] using ha)
    have hb' : (byteData b1).tauA ^^^ (byteData b2).tauB = (0 : Word) :=
      (xor_eq_self_iff_right_zero s.b
        ((byteData b1).tauA ^^^ (byteData b2).tauB)).mp (by
          simp only [route] at hb; simpa [BitVec.xor_assoc] using hb)
    constructor
    · calc
        (byteData b2).tauA
            = (byteData b1).tauB ^^^ ((byteData b1).tauB ^^^ (byteData b2).tauA) := by
              simp [xor_cancel_left]
          _ = (byteData b1).tauB ^^^ 0 := by rw [ha']
          _ = (byteData b1).tauB := by simp
    · calc
        (byteData b2).tauB
            = (byteData b1).tauA ^^^ ((byteData b1).tauA ^^^ (byteData b2).tauB) := by
              simp [xor_cancel_left]
          _ = (byteData b1).tauA ^^^ 0 := by rw [hb']
          _ = (byteData b1).tauA := by simp
  · rintro ⟨h1, h2⟩
    obtain ⟨a, b⟩ := s
    simp [route, h1, h2, BitVec.xor_assoc]

theorem route_closes_q (b1 b2 : Fin 256) (s : State) (h : route b1 b2 s = s) :
    (byteData b1).q = (byteData b2).q := by
  have hcl := (route_closes_iff b1 b2 s).mp h
  rw [← byte_transport_certificate b1, ← byte_transport_certificate b2, hcl.1, hcl.2]
  exact BitVec.xor_comm _ _

theorem palindrome_signature (b : Fin 256) :
    wordSignature [byteData b, byteData b] =
      ⟨false, (byteData b).q, (byteData b).q⟩ := by
  simp [wordSignature, composeSignature, byteSignature, byte_transport_certificate,
    BitVec.xor_comm]

theorem palindrome_chirality_neutral (b : Fin 256) (s : State) :
    chirality (applySignature (wordSignature [byteData b, byteData b]) s) =
      chirality s := by
  rw [palindrome_signature]
  obtain ⟨a, b'⟩ := s
  simp [applySignature, chirality, BitVec.xor_assoc, xor_left_comm]

theorem palindrome_is_translation (b : Fin 256) :
    (wordSignature [byteData b, byteData b]).tauA =
      (wordSignature [byteData b, byteData b]).tauB := by
  rw [palindrome_signature]

theorem tauA_horizon (b : Fin 256) :
    (byteData b).tauA = 0 \/ (byteData b).tauA = 63 := by
  decide +kernel +revert

theorem tauFiber_00 :
    ((Finset.univ : Finset (Fin 256)).filter fun b =>
      (byteData b).tauA = 0 /\ (byteData b).tauB = 0).card = 2 := by
  decide +kernel

theorem tauFiber_63 :
    ((Finset.univ : Finset (Fin 256)).filter fun b =>
      (byteData b).tauA = 63 /\ (byteData b).tauB = 63).card = 2 := by
  decide +kernel

theorem tauFiber_0_63 :
    ((Finset.univ : Finset (Fin 256)).filter fun b =>
      (byteData b).tauA = 0 /\ (byteData b).tauB = 63).card = 2 := by
  decide +kernel

theorem tauFiber_63_0 :
    ((Finset.univ : Finset (Fin 256)).filter fun b =>
      (byteData b).tauA = 63 /\ (byteData b).tauB = 0).card = 2 := by
  decide +kernel

def isClosingTau (b : Fin 256) : Prop :=
  ((byteData b).tauA = 0 /\ (byteData b).tauB = 0) \/
  ((byteData b).tauA = 63 /\ (byteData b).tauB = 63) \/
  ((byteData b).tauA = 0 /\ (byteData b).tauB = 63) \/
  ((byteData b).tauA = 63 /\ (byteData b).tauB = 0)

instance (b : Fin 256) : Decidable (isClosingTau b) := by
  unfold isClosingTau; infer_instance

def partnerPred (b1 b2 : Fin 256) : Prop :=
  (byteData b2).tauA = (byteData b1).tauB /\
  (byteData b2).tauB = (byteData b1).tauA

instance (b1 b2 : Fin 256) : Decidable (partnerPred b1 b2) := by
  unfold partnerPred; infer_instance

instance : DecidableRel partnerPred := fun _ _ => inferInstance

def partnerCountF (b1 : Fin 256) : Nat :=
  ((Finset.univ : Finset (Fin 256)).filter (partnerPred b1)).card

theorem partnerCountF_of_00 (b1 : Fin 256)
    (h : (byteData b1).tauA = 0 /\ (byteData b1).tauB = 0) :
    partnerCountF b1 = 2 := by
  obtain ⟨hA, hB⟩ := h
  have heq : partnerPred b1 = fun b =>
      (byteData b).tauA = 0 /\ (byteData b).tauB = 0 := by
    funext b
    apply propext
    constructor
    · intro hb
      exact ⟨hb.1.trans hB, hb.2.trans hA⟩
    · intro hb
      exact ⟨hb.1.trans hB.symm, hb.2.trans hA.symm⟩
  change (Finset.univ.filter (partnerPred b1)).card = 2
  simp only [heq]
  exact tauFiber_00

theorem partnerCountF_of_63 (b1 : Fin 256)
    (h : (byteData b1).tauA = 63 /\ (byteData b1).tauB = 63) :
    partnerCountF b1 = 2 := by
  obtain ⟨hA, hB⟩ := h
  have heq : partnerPred b1 = fun b =>
      (byteData b).tauA = 63 /\ (byteData b).tauB = 63 := by
    funext b
    apply propext
    constructor
    · intro hb
      exact ⟨hb.1.trans hB, hb.2.trans hA⟩
    · intro hb
      exact ⟨hb.1.trans hB.symm, hb.2.trans hA.symm⟩
  change (Finset.univ.filter (partnerPred b1)).card = 2
  simp only [heq]
  exact tauFiber_63

theorem partnerCountF_of_0_63 (b1 : Fin 256)
    (h : (byteData b1).tauA = 0 /\ (byteData b1).tauB = 63) :
    partnerCountF b1 = 2 := by
  obtain ⟨hA, hB⟩ := h
  have heq : partnerPred b1 = fun b =>
      (byteData b).tauA = 63 /\ (byteData b).tauB = 0 := by
    funext b
    apply propext
    constructor
    · intro hb
      exact ⟨hb.1.trans hB, hb.2.trans hA⟩
    · intro hb
      exact ⟨hb.1.trans hB.symm, hb.2.trans hA.symm⟩
  change (Finset.univ.filter (partnerPred b1)).card = 2
  simp only [heq]
  exact tauFiber_63_0

theorem partnerCountF_of_63_0 (b1 : Fin 256)
    (h : (byteData b1).tauA = 63 /\ (byteData b1).tauB = 0) :
    partnerCountF b1 = 2 := by
  obtain ⟨hA, hB⟩ := h
  have heq : partnerPred b1 = fun b =>
      (byteData b).tauA = 0 /\ (byteData b).tauB = 63 := by
    funext b
    apply propext
    constructor
    · intro hb
      exact ⟨hb.1.trans hB, hb.2.trans hA⟩
    · intro hb
      exact ⟨hb.1.trans hB.symm, hb.2.trans hA.symm⟩
  change (Finset.univ.filter (partnerPred b1)).card = 2
  simp only [heq]
  exact tauFiber_0_63

theorem partnerCountF_of_closing (b1 : Fin 256) (h : isClosingTau b1) :
    partnerCountF b1 = 2 := by
  unfold isClosingTau at h
  rcases h with h | h | h | h
  · exact partnerCountF_of_00 b1 h
  · exact partnerCountF_of_63 b1 h
  · exact partnerCountF_of_0_63 b1 h
  · exact partnerCountF_of_63_0 b1 h

theorem partnerCountF_of_nonclosing (b1 : Fin 256) (h : ¬isClosingTau b1) :
    partnerCountF b1 = 0 := by
  unfold partnerCountF
  rw [Finset.card_eq_zero]
  ext b2
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
  intro hb
  have hA1 := tauA_horizon b1
  have hA2 := tauA_horizon b2
  change partnerPred b1 b2 at hb
  unfold partnerPred at hb
  have htb : (byteData b1).tauB = 0 \/ (byteData b1).tauB = 63 := by
    rw [← hb.1]; exact hA2
  have hn :
      ¬((byteData b1).tauA = 0 /\ (byteData b1).tauB = 0) /\
        ¬((byteData b1).tauA = 63 /\ (byteData b1).tauB = 63) /\
          ¬((byteData b1).tauA = 0 /\ (byteData b1).tauB = 63) /\
            ¬((byteData b1).tauA = 63 /\ (byteData b1).tauB = 0) := by
    simpa [isClosingTau, not_or, and_assoc] using h
  rcases hA1 with ha0 | ha63
  · rcases htb with hb0 | hb63
    · exact hn.1 <| And.intro ha0 hb0
    · exact hn.2.2.1 <| And.intro ha0 hb63
  · rcases htb with hb0 | hb63
    · exact hn.2.2.2 <| And.intro ha63 hb0
    · exact hn.2.1 <| And.intro ha63 hb63

theorem closing_class_card :
    ((Finset.univ : Finset (Fin 256)).filter isClosingTau).card = 8 := by
  decide +kernel

private theorem card_filter_prod_sum (p : Fin 256 → Fin 256 → Prop)
    [DecidableRel p] :
    ((Finset.univ : Finset (Fin 256 × Fin 256)).filter (fun w => p w.1 w.2)).card =
      ∑ b1 : Fin 256, ((Finset.univ : Finset (Fin 256)).filter (p b1)).card := by
  classical
  calc
      ((Finset.univ : Finset (Fin 256 × Fin 256)).filter (fun w => p w.1 w.2)).card
        = Fintype.card { w : Fin 256 × Fin 256 // p w.1 w.2 } :=
          (Fintype.card_subtype _).symm
      _ = Fintype.card (Σ b1 : Fin 256, { b2 : Fin 256 // p b1 b2 }) :=
          Fintype.card_congr <| Equiv.mk
            (fun ⟨⟨b1, b2⟩, hw⟩ => ⟨b1, ⟨b2, hw⟩⟩)
            (fun ⟨b1, ⟨b2, hw⟩⟩ => ⟨⟨b1, b2⟩, hw⟩)
            (fun _ => rfl) (fun _ => rfl)
      _ = ∑ b1 : Fin 256, Fintype.card { b2 : Fin 256 // p b1 b2 } := by
          rw [Fintype.card_sigma]
      _ = ∑ b1 : Fin 256, ((Finset.univ : Finset (Fin 256)).filter (p b1)).card := by
          refine Fintype.sum_congr _ _ fun b1 => ?_
          exact Fintype.card_subtype _

theorem sum_partnerCountF :
    (∑ b1 : Fin 256, partnerCountF b1) = 16 := by
  classical
  refine (Finset.sum_filter_add_sum_filter_not
      (s := (Finset.univ : Finset (Fin 256)))
      (p := isClosingTau) (f := partnerCountF)).symm.trans ?_
  have hclose :
      (∑ b1 ∈ Finset.univ.filter isClosingTau, partnerCountF b1) =
        ∑ b1 ∈ Finset.univ.filter isClosingTau, (2 : Nat) := by
    apply Finset.sum_congr rfl
    intro b1 hb
    exact partnerCountF_of_closing b1 (Finset.mem_filter.mp hb).2
  have hopen :
      (∑ b1 ∈ Finset.univ.filter (fun b => ¬isClosingTau b), partnerCountF b1) =
        ∑ b1 ∈ Finset.univ.filter (fun b => ¬isClosingTau b), (0 : Nat) := by
    apply Finset.sum_congr rfl
    intro b1 hb
    exact partnerCountF_of_nonclosing b1 (Finset.mem_filter.mp hb).2
  rw [hclose, hopen, Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul,
    mul_zero, add_zero, closing_class_card]
  norm_num

/-- Fiber-count bridge: Finset card of closing tau-pairs equals sixteen. -/
theorem closing_finset_card :
    ((Finset.univ : Finset (Fin 256 × Fin 256)).filter (fun w : Fin 256 × Fin 256 =>
      partnerPred w.1 w.2)).card = 16 := by
  rw [card_filter_prod_sum partnerPred]
  exact sum_partnerCountF

/-- Closing-route count via the frozen alphabet list census (16 pairs). -/
theorem closing_pair_count_list :
    ((List.finRange 256).map fun b1 =>
      ((List.finRange 256).filter fun b2 =>
        (byteData b2).tauA = (byteData b1).tauB ∧
        (byteData b2).tauB = (byteData b1).tauA).length).sum = 16 := by
  decide +kernel

/-- The eight first-bytes that participate in any closing route. -/
theorem closing_first_bytes :
    (List.finRange 256).filter (fun b1 =>
      ((List.finRange 256).filter fun b2 =>
        (byteData b2).tauA = (byteData b1).tauB ∧
        (byteData b2).tauB = (byteData b1).tauA).length ≠ 0) =
      [42, 43, 84, 85, 170, 171, 212, 213] := by
  decide +kernel

/-- Each participating first-byte has exactly two closing partners. -/
theorem closing_partner_count_two (b1 : Fin 256)
    (h : b1 ∈ ([42, 43, 84, 85, 170, 171, 212, 213] : List (Fin 256))) :
    ((List.finRange 256).filter fun b2 =>
      (byteData b2).tauA = (byteData b1).tauB ∧
      (byteData b2).tauB = (byteData b1).tauA).length = 2 := by
  fin_cases h <;> decide +kernel

/-- ONA: for every start state, exactly sixteen ordered two-byte words close. -/
theorem closing_word_count (s : State) :
    ((Finset.univ : Finset (Fin 256 × Fin 256)).filter (fun w =>
      route w.1 w.2 s = s)).card = 16 := by
  have hset :
      (Finset.univ : Finset (Fin 256 × Fin 256)).filter (fun w => route w.1 w.2 s = s) =
        Finset.univ.filter (fun w : Fin 256 × Fin 256 => partnerPred w.1 w.2) := by
    apply Finset.filter_congr
    intro w _
    exact route_closes_iff w.1 w.2 s
  rw [hset, closing_finset_card]

end OrientedNonAbsoluteness

section BUEgress

theorem omega_cardinality_pc : Fintype.card State = 4096 := omega_cardinality

/-- Simultaneous translation is the same map as `State.xor`. -/
theorem xor_eq_translateBoth (t : Word) (s : State) :
    s.xor t = translateBoth t s := rfl

/-- §9.2.1 kernel identity (proved): parental route commutator equals q-discrepancy
    translation. Gyrogroup naming of this defect as `gyr` is not asserted here. -/
theorem parental_route_commutator_eq_translateBoth (a b : Fin 256) (s : State) :
    inverseStep (byteData b) (inverseStep (byteData a)
      (step (byteData b) (step (byteData a) s))) =
    translateBoth ((byteData a).q ^^^ (byteData b).q) s :=
  byte_commutator_defect a b s

theorem coalescence_loop_preserves_chirality (a b : Fin 256) (s : State) :
    chirality (inverseStep (byteData b) (inverseStep (byteData a)
      (step (byteData b) (step (byteData a) s)))) = chirality s :=
  commutator_projection_closes a b s

/-- Shared-byte histories: a common word cannot identify distinct states. -/
theorem shared_byte_preserves_distinct (ds : List ByteData) (s t : State)
    (h : s ≠ t) : runWord ds s ≠ runWord ds t := by
  intro heq
  have hs : wordEquiv ds s = runWord ds s := wordEquiv_apply ds s
  have ht : wordEquiv ds t = runWord ds t := wordEquiv_apply ds t
  exact h ((wordEquiv ds).injective (by rw [hs, ht]; exact heq))

/-- Affine first-meeting mean for a distinct uniform pair on carrier size `n`. -/
def meanMeetingDistinct (n m j : ℕ) : ℚ :=
  (n : ℚ) + ((n : ℚ) - (m : ℚ)) * (m : ℚ) / (((n : ℚ) - 1) * (j : ℚ))

/-- Full-rank meeting mean on Ω: N=4096, M=|H|=128, J=|H∩S(H)|=4 (v2 table). -/
theorem full_rank_mean_meeting :
    meanMeetingDistinct 4096 128 4 = (16900096 : ℚ) / 4095 := by
  unfold meanMeetingDistinct
  norm_num

/-- Uniform-parent binary collision recurrence fixed point is 2/(N+1). -/
theorem binary_collision_stationary (n : ℕ) (hn : (0 : ℚ) < n) :
    (1 : ℚ) / n + (1 - 1 / n) * ((2 : ℚ) / (n + 1)) / 2 = (2 : ℚ) / (n + 1) := by
  have hn0 : n ≠ 0 := by
    intro h; simp [h] at hn
  field_simp [hn0]
  ring

/-- Shell collision mass ∑ n_k² = 4096 * 924, hence ∑ (n_k/N)² = 924/4096. -/
theorem shell_collision_mass :
    ((List.map shellCount [0, 1, 2, 3, 4, 5, 6]).foldl (fun acc x => acc + x ^ 2) 0 : ℕ) =
      4096 * 924 := by
  rw [shell_distribution]
  decide

/-- Thermal partition Z(w) = 64 (1+w)^6 for the d=6 shell census. -/
theorem thermal_partition_Z (w : ℚ) :
    (∑ k ∈ Finset.range 7, (64 : ℚ) * Nat.choose 6 k * w ^ k) =
      64 * (1 + w) ^ 6 := by
  have c0 : Nat.choose 6 0 = 1 := rfl
  have c1 : Nat.choose 6 1 = 6 := rfl
  have c2 : Nat.choose 6 2 = 15 := by decide
  have c3 : Nat.choose 6 3 = 20 := by decide
  have c4 : Nat.choose 6 4 = 15 := by decide
  have c5 : Nat.choose 6 5 = 6 := by decide
  have c6 : Nat.choose 6 6 = 1 := by decide
  simp [Finset.sum_range_succ, c0, c1, c2, c3, c4, pow_succ, pow_zero]
  ring

/-- Thermal collision identity C(w) = Z(w²)/Z(w)² in closed form. -/
theorem thermal_collision_C (w : ℚ) (hw : 1 + w ≠ 0) :
    (64 * (1 + w ^ 2) ^ 6) / (64 * (1 + w) ^ 6) ^ 2 =
      (1 + w ^ 2) ^ 6 / (64 * (1 + w) ^ 12) := by
  field_simp [hw]

/-- Finite shadow of depth-two saturation: every state is a two-byte image of rest. -/
theorem byte_depth_two_reaches_all (s : State) :
    ∃ a b : Fin 256, step (byteData b) (step (byteData a) rest) = s :=
  depth_two_reachability s

/-- Route-multiplicity exponent for binary pedigrees on k founders over g generations. -/
def routeMultiplicityExponent (g k : ℕ) : ℕ := g * k * (k - 1)

theorem route_multiplicity_exponent_pos (g k : ℕ) (hg : 0 < g) (hk : 1 < k) :
    0 < routeMultiplicityExponent g k := by
  unfold routeMultiplicityExponent
  have hk0 : 0 < k := lt_trans Nat.zero_lt_one hk
  have hkm : 0 < k - 1 := Nat.sub_pos_of_lt hk
  exact Nat.mul_pos (Nat.mul_pos hg hk0) hkm

end BUEgress

end HQVM
