import hqvm_data
import Mathlib.Analysis.InnerProductSpace.PiL2

/- Finite hQVM kernel algebra, census, and Hilbert action.
   Merged from the former numbered modules under the one-file size rule. -/

set_option maxRecDepth 100000

namespace HQVM

theorem inverse_step (d : ByteData) (s : State) : inverseStep d (step d s) = s := by
  cases s
  simp [inverseStep, step, BitVec.xor_assoc]

theorem step_inverse (d : ByteData) (s : State) : step d (inverseStep d s) = s := by
  cases s
  simp [inverseStep, step, BitVec.xor_assoc]

theorem step_is_injective (d : ByteData) : Function.Injective (step d) := by
  intro s t h
  have := congrArg (inverseStep d) h
  simpa only [inverse_step] using this

theorem byte_transport_certificate :
    ∀ b : Fin 256, (byteData b).tauA ^^^ (byteData b).tauB = (byteData b).q := by
  decide +kernel

theorem chirality_transport (b : Fin 256) (s : State) :
    chirality (step (byteData b) s) = chirality s ^^^ (byteData b).q := by
  rw [← byte_transport_certificate b]
  simp only [chirality, step]
  simp [BitVec.xor_assoc, BitVec.xor_comm, xor_left_comm]

theorem swap_involution (s : State) : swap (swap s) = s := by rfl
theorem complement_involution (s : State) : complement (complement s) = s := by
  cases s
  simp [complement, BitVec.xor_assoc]
theorem gates_commute (s : State) : swap (complement s) = complement (swap s) := by rfl
theorem complement_swap_involution (s : State) :
    complementSwap (complementSwap s) = s := by
  simp [complementSwap, ← gates_commute, complement_involution, swap_involution]

theorem signature_composition (left right : Signature) (s : State) :
    applySignature (composeSignature left right) s =
    applySignature left (applySignature right s) := by
  cases left with | mk lp la lb =>
  cases right with | mk rp ra rb =>
  cases s with | mk a b =>
  cases lp <;> cases rp <;>
    simp [composeSignature, applySignature, BitVec.xor_assoc]

theorem byte_signature_correct (d : ByteData) (s : State) :
    applySignature (byteSignature d) s = step d s := by rfl

theorem word_signature_correct (ds : List ByteData) (s : State) :
    applySignature (wordSignature ds) s = runWord ds s := by
  induction ds generalizing s with
  | nil => cases s; simp [wordSignature, runWord, applySignature]
  | cons d ds ih =>
    simp only [wordSignature, signature_composition, byte_signature_correct, runWord, ih]

theorem omega_cardinality : Fintype.card State = 4096 := by
  rw [Fintype.card_congr stateEquiv]
  rw [Fintype.card_prod, Fintype.card_congr BitVec.equivFin.toEquiv]
  norm_num

theorem translation_byte_certificate : ∀ t : Word,
    (byteData (translationByte t)).tauA = 0 ∧ (byteData (translationByte t)).tauB = t := by decide +kernel

theorem depth_two_reachability (s : State) :
    ∃ a b : Fin 256, step (byteData b) (step (byteData a) rest) = s := by
  refine ⟨translationByte s.a, translationByte (63 ^^^ s.b), ?_⟩
  have ha := translation_byte_certificate s.a
  have hb := translation_byte_certificate (63 ^^^ s.b)
  simp only [step, rest, ha.1, ha.2, hb.1, hb.2]
  cases s
  simp only [State.mk.injEq]
  constructor <;> simp

theorem frozen_swap_gate (s : State) : applySignature gateSignatures[1]! s = swap s := by
  simp [applySignature, gateSignatures, swap]

theorem frozen_complement_gate (s : State) : applySignature gateSignatures[3]! s = complement s := by
  rfl

theorem frozen_complement_swap_gate (s : State) :
    applySignature gateSignatures[2]! s = complementSwap s := by rfl

/- The loop retains a full-state defect while its chirality projection closes. -/
theorem byte_commutator_defect (a b : Fin 256) (s : State) :
    inverseStep (byteData b) (inverseStep (byteData a)
      (step (byteData b) (step (byteData a) s))) =
    translateBoth ((byteData a).q ^^^ (byteData b).q) s := by
  rw [← byte_transport_certificate a, ← byte_transport_certificate b]
  cases s
  simp only [step, inverseStep, translateBoth, State.mk.injEq]
  constructor <;> simp [BitVec.xor_assoc, BitVec.xor_comm, xor_left_comm]

theorem commutator_projection_closes (a b : Fin 256) (s : State) :
    chirality (inverseStep (byteData b) (inverseStep (byteData a)
      (step (byteData b) (step (byteData a) s)))) = chirality s := by
  rw [byte_commutator_defect]
  simp only [chirality, translateBoth]
  simp [BitVec.xor_assoc, xor_left_comm]

theorem simultaneous_translation_distance (q : Word) (s : State) :
    compactDistance s (translateBoth q s) = 2 * weight q := by
  have ha : s.a ^^^ (s.a ^^^ q) = q := xor_cancel_left _ _
  have hb : s.b ^^^ (s.b ^^^ q) = q := xor_cancel_left _ _
  simp only [compactDistance, translateBoth, ha, hb]
  omega

theorem commutator_hamming_displacement (a b : Fin 256) (s : State) :
    compactDistance s (inverseStep (byteData b) (inverseStep (byteData a)
      (step (byteData b) (step (byteData a) s)))) =
    2 * weight ((byteData a).q ^^^ (byteData b).q) := by
  rw [byte_commutator_defect, simultaneous_translation_distance]

theorem byte_commutation_iff_transport_equal (a b : Fin 256) (s : State) :
    step (byteData b) (step (byteData a) s) = step (byteData a) (step (byteData b) s) ↔
    (byteData a).q = (byteData b).q := by
  rw [← byte_transport_certificate a, ← byte_transport_certificate b]
  simp only [step, State.mk.injEq]
  constructor
  · intro h
    have hx := congrArg (fun z => z ^^^ ((s.a ^^^ (byteData a).tauB) ^^^ (byteData b).tauA)) h.1
    apply BitVec.xor_eq_zero_iff.mp
    simpa [BitVec.xor_assoc, BitVec.xor_comm, xor_left_comm] using hx.symm
  · intro h
    have hx := BitVec.xor_eq_zero_iff.mpr h
    constructor <;> apply BitVec.xor_eq_zero_iff.mp <;>
      simpa [BitVec.xor_assoc, BitVec.xor_comm, xor_left_comm] using hx

theorem even_word_signature_involution (a b : Word) (s : State) :
    applySignature ⟨false, a, b⟩ (applySignature ⟨false, a, b⟩ s) = s := by
  cases s
  simp [applySignature, BitVec.xor_assoc]

theorem two_step_involution (d e : ByteData) (s : State) :
    step e (step d (step e (step d s))) = s := by
  cases s
  simp only [step, State.mk.injEq]
  constructor <;> simp [BitVec.xor_comm, xor_left_comm]

theorem four_step_involution (a b c d : ByteData) (s : State) :
    step d (step c (step b (step a (step d (step c (step b (step a s))))))) = s := by
  cases s
  simp only [step, State.mk.injEq]
  constructor <;> simp [BitVec.xor_comm, xor_left_comm]

end HQVM

set_option maxRecDepth 100000

namespace HQVM

def qFiberCount (q : Word) : Nat := (List.finRange 256).countP (fun b => (byteData b).q == q)
def signatureFiberCount (d : ByteData) : Nat :=
  (List.finRange 256).countP (fun b => (byteData b).tauA == d.tauA && (byteData b).tauB == d.tauB)
def foldCount (k : Nat) : Nat := (List.finRange 256).countP (fun b => (byteData b).fold == k)

set_option maxHeartbeats 0 in
theorem shell_distribution : List.map shellCount [0, 1, 2, 3, 4, 5, 6] =
    [64, 384, 960, 1280, 960, 384, 64] := by decide +kernel

set_option maxRecDepth 100000 in
set_option maxHeartbeats 0 in
theorem uniform_q_cover : ∀ q : Fin 64, qFiberCount (BitVec.ofNat 6 q.val) = 4 := by decide +kernel

set_option maxRecDepth 100000 in
set_option maxHeartbeats 0 in
theorem uniform_signature_shadow : ∀ b : Fin 256, signatureFiberCount (byteData b) = 2 := by decide +kernel

theorem fold_distribution : List.map foldCount [0, 1, 2, 3, 4] = [16, 64, 96, 64, 16] := by decide +kernel

/- Census checksum: shells partition the 4096-state chart. Proved by kernel
   reduction on the same counting definition used for shell_distribution. -/
theorem shell_partition : List.sum (List.map shellCount [0, 1, 2, 3, 4, 5, 6]) = 4096 := by decide +kernel

end HQVM

/- Finite Hilbert-space action of the production-derived reversible kernel.
   The state permutation comes from the exact step/inverse pair already proved
   against the frozen hQVM transition data earlier in this module. -/
namespace HQVM

noncomputable section

def stepEquiv (d : ByteData) : State ≃ State where
  toFun := step d
  invFun := inverseStep d
  left_inv := inverse_step d
  right_inv := step_inverse d

def wordEquiv : List ByteData → State ≃ State
  | [] => Equiv.refl State
  | d :: ds => (stepEquiv d).trans (wordEquiv ds)

theorem wordEquiv_apply (ds : List ByteData) (s : State) :
    wordEquiv ds s = runWord ds s := by
  induction ds generalizing s with
  | nil => rfl
  | cons d ds ih => simp [wordEquiv, stepEquiv, runWord, ih]

abbrev StateHilbert := EuclideanSpace ℂ State

theorem stateHilbert_finrank : Module.finrank ℂ StateHilbert = 4096 := by
  rw [LinearEquiv.finrank_eq (EuclideanSpace.equiv State ℂ).toLinearEquiv,
    Module.finrank_pi]
  exact omega_cardinality

/-- Push-forward of a state amplitude by the reversible hQVM byte action.
    On coordinates this is precomposition by the inverse transition. -/
def stepHilbert (d : ByteData) : StateHilbert ≃ₗᵢ[ℂ] StateHilbert :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (stepEquiv d)

def wordHilbert (ds : List ByteData) : StateHilbert ≃ₗᵢ[ℂ] StateHilbert :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (wordEquiv ds)

def inverseSignature (g : Signature) : Signature :=
  if g.parity then ⟨true, g.tauB, g.tauA⟩ else g

theorem inverseSignature_left (g : Signature) (s : State) :
    applySignature (inverseSignature g) (applySignature g s) = s := by
  cases g with
  | mk parity tauA tauB =>
    cases parity <;> cases s <;>
      simp [inverseSignature, applySignature, BitVec.xor_assoc]

theorem inverseSignature_right (g : Signature) (s : State) :
    applySignature g (applySignature (inverseSignature g) s) = s := by
  cases g with
  | mk parity tauA tauB =>
    cases parity <;> cases s <;>
      simp [inverseSignature, applySignature, BitVec.xor_assoc]

def signatureEquiv (g : Signature) : State ≃ State where
  toFun := applySignature g
  invFun := applySignature (inverseSignature g)
  left_inv := inverseSignature_left g
  right_inv := inverseSignature_right g

def signatureHilbert (g : Signature) : StateHilbert ≃ₗᵢ[ℂ] StateHilbert :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (signatureEquiv g)

def frozenGateHilbert (gate : Fin 4) : StateHilbert ≃ₗᵢ[ℂ] StateHilbert :=
  signatureHilbert gateSignatures[gate.val]!

theorem frozenGateHilbert_single (gate : Fin 4) (s : State) (z : ℂ) :
    frozenGateHilbert gate (EuclideanSpace.single s z) =
      EuclideanSpace.single (applySignature gateSignatures[gate.val]! s) z := by
  simpa [frozenGateHilbert, signatureHilbert] using
    EuclideanSpace.piLpCongrLeft_single
      (signatureEquiv gateSignatures[gate.val]!) s z

theorem frozenGateHilbert_preserves_inner (gate : Fin 4) (f g : StateHilbert) :
    inner ℂ (frozenGateHilbert gate f) (frozenGateHilbert gate g) = inner ℂ f g := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  simp only [frozenGateHilbert, signatureHilbert,
    LinearIsometryEquiv.piLpCongrLeft_apply, Equiv.piCongrLeft'_apply]
  exact Fintype.sum_equiv (signatureEquiv gateSignatures[gate.val]!).symm _ _ (fun s => rfl)

def byteHilbert (b : Fin 256) : StateHilbert ≃ₗᵢ[ℂ] StateHilbert :=
  stepHilbert (byteData b)

@[simp] theorem stepHilbert_apply (d : ByteData) (f : StateHilbert) (s : State) :
    stepHilbert d f s = f (inverseStep d s) := rfl

/-- A basis amplitude is transported to the image state, not merely preserved
    in norm. This fixes the orientation convention for the permutation action. -/
theorem stepHilbert_single (d : ByteData) (s : State) (z : ℂ) :
    stepHilbert d (EuclideanSpace.single s z) =
      EuclideanSpace.single (step d s) z := by
  simpa [stepHilbert] using
    EuclideanSpace.piLpCongrLeft_single (stepEquiv d) s z

theorem stepHilbert_norm (d : ByteData) (f : StateHilbert) :
    ‖stepHilbert d f‖ = ‖f‖ :=
  (stepHilbert d).norm_map f

theorem stepHilbert_inner (d : ByteData) (f g : StateHilbert) :
    inner ℂ (stepHilbert d f) (stepHilbert d g) = inner ℂ f g := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  simp only [stepHilbert_apply]
  exact Fintype.sum_equiv (stepEquiv d).symm _ _ (fun s => rfl)

theorem frozenByteHilbert_single (b : Fin 256) (s : State) (z : ℂ) :
    byteHilbert b (EuclideanSpace.single s z) =
      EuclideanSpace.single (step (byteData b) s) z :=
  stepHilbert_single (byteData b) s z

theorem frozenByteHilbert_preserves_inner (b : Fin 256) (f g : StateHilbert) :
    inner ℂ (byteHilbert b f) (byteHilbert b g) = inner ℂ f g :=
  stepHilbert_inner (byteData b) f g

theorem wordHilbert_single (ds : List ByteData) (s : State) (z : ℂ) :
    wordHilbert ds (EuclideanSpace.single s z) =
      EuclideanSpace.single (runWord ds s) z := by
  simpa [wordHilbert, wordEquiv_apply] using
    EuclideanSpace.piLpCongrLeft_single (wordEquiv ds) s z

theorem wordHilbert_inner (ds : List ByteData) (f g : StateHilbert) :
    inner ℂ (wordHilbert ds f) (wordHilbert ds g) = inner ℂ f g := by
  rw [PiLp.inner_apply, PiLp.inner_apply]
  simp only [wordHilbert, LinearIsometryEquiv.piLpCongrLeft_apply,
    Equiv.piCongrLeft'_apply]
  exact Fintype.sum_equiv (wordEquiv ds).symm _ _ (fun s => rfl)

end
end HQVM
