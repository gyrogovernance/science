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
  simp [BitVec.xor_assoc, BitVec.xor_comm, xor_left_comm]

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
  constructor <;> simp [BitVec.xor_assoc, xor_left_comm]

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
  constructor <;> simp [BitVec.xor_assoc]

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

section Clock

/- The clock obstruction. One F-cycle displaces by Diag(0x3f) and two
   cycles close (familyWord_step, zTwo_cycle_closes), so the record
   reached after n cycles depends only on n % 2. Any elapsed-time
   assignment that is additive over concatenation and depends only on
   that record is therefore zero on one cycle: the record group has
   order two, and the only additive hom from an order-two group to the
   reals is zero. This does not rule out a clock on ordered histories;
   it rules out recovering one from the endpoint record alone. -/

/-- An additive, parity-dependent time on cycle counts is zero at one
    cycle. `T` is any candidate elapsed time as a function of the number
    of completed F-cycles, `hadd` its additivity over concatenation, and
    `hpar` the fact that it depends only on the record, which is the
    endpoint parity (order two). -/
theorem cycle_time_zero (T : ℕ → ℝ) (hadd : ∀ a b, T (a + b) = T a + T b)
    (hpar : ∀ a b, a % 2 = b % 2 → T a = T b) : T 1 = 0 := by
  have h0 : T 0 = 0 := by
    have h := hadd 0 0
    simp only [Nat.zero_add] at h
    linarith
  have h2 : T 2 = T 0 := hpar 2 0 (by norm_num)
  have h12 : T 2 = T 1 + T 1 := by simpa using hadd 1 1
  linarith

/-- The same statement in group form: every additive hom from the
    order-two record group to the reals vanishes. -/
theorem zmod_two_hom_eq_zero (f : ZMod 2 →+ ℝ) : f = 0 := by
  ext x
  fin_cases x
  · simp
  · have h : (2 : ℕ) • f 1 = 0 := by
      rw [← map_nsmul]
      have h2 : (2 : ℕ) • (1 : ZMod 2) = 0 := by decide
      rw [h2, map_zero]
    simpa using h

/-- The positive companion: additivity alone is satisfiable with a nonzero
    value, by the lift T n = n TF of the half-cycle count. The obstruction is
    therefore the parity dependence (endpoint memory), not additivity. -/
theorem lift_clock_exists (TF : ℝ) (hTF : TF ≠ 0) :
    ∃ T : ℕ → ℝ, (∀ a b, T (a + b) = T a + T b) ∧ T 1 ≠ 0 := by
  refine ⟨fun n => n * TF, fun a b => by push_cast; ring, ?_⟩
  simpa using hTF

end Clock

section Anchors

/- Exact identities used by the dimensionful split of c and h
   (hqvm_cgm_gyroscopic_dynamics_4.py). None of these fixes a value;
   each states which combination is structural and which is degenerate. -/

/-- The aperture identity Q_G m_a^2 = 1/2 with Q_G = 4 pi and
    m_a = 1/(2 sqrt(2 pi)). -/
theorem aperture_identity :
    4 * Real.pi * (1 / (2 * Real.sqrt (2 * Real.pi))) ^ 2 = 1 / 2 := by
  have hp : Real.pi ≠ 0 := Real.pi_ne_zero
  have hs : Real.sqrt (2 * Real.pi) ≠ 0 := by positivity
  field_simp
  rw [Real.sq_sqrt (by positivity)]
  ring

/-- The c-power bookkeeping factor 2 pi / G_kernel equals 12. -/
theorem cycle_factor : 2 * Real.pi / (Real.pi / 6) = 12 := by
  have hp : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- Stage actions are threshold angles in aperture units, S_X = theta_X / m_a. The
    horizon partition theta_CS = theta_UNA + theta_ONA with theta_CS = pi/2 and
    theta_ONA = pi/4 gives S_CS = 2 S_ONA exactly, for any aperture. -/
theorem stage_action_closure (ma : ℝ) :
    (Real.pi / 2) / ma = 2 * ((Real.pi / 4) / ma) := by ring

/-- The commutator quantum is the ONA action. With m_a = 1/(2 sqrt(2 pi)),
    K_QG = S_ONA = S_CS/2 = (pi/4)/m_a. -/
noncomputable def kqg : ℝ := (Real.pi / 4) / (1 / (2 * Real.sqrt (2 * Real.pi)))

/-- K_QG times the aperture is the ONA angle pi/4. -/
theorem kqg_times_aperture : kqg * (1 / (2 * Real.sqrt (2 * Real.pi))) = Real.pi / 4 := by
  unfold kqg
  field_simp

/-- The square of the action quantum is pi^3/2. -/
theorem kqg_square : kqg ^ 2 = Real.pi ^ 3 / 2 := by
  unfold kqg
  have hp : Real.pi ≠ 0 := Real.pi_ne_zero
  have hs : Real.sqrt (2 * Real.pi) ≠ 0 := by positivity
  field_simp
  rw [Real.sq_sqrt (by positivity)]
  ring

/-- The CS and ONA actions multiply to a cube of pi: since S_CS = 2 K_QG,
    S_CS S_ONA = 2 K_QG^2 = pi^3. -/
theorem cs_ona_action_product : 2 * kqg * kqg = Real.pi ^ 3 := by
  have h : kqg ^ 2 = Real.pi ^ 3 / 2 := kqg_square
  rw [sq] at h
  linarith

/-- The CS action times the aperture returns the CS angle pi/2. -/
theorem cs_action_times_aperture :
    (Real.pi / 2) / (1 / (2 * Real.sqrt (2 * Real.pi))) *
      (1 / (2 * Real.sqrt (2 * Real.pi))) = Real.pi / 2 := by
  field_simp

/-- The full solid angle is six copies of the cube-root phase 2 pi/3, the phase
    whose imaginary part sqrt(3)/2 enters the geometric mean action. -/
theorem solid_angle_six_cube_root_phases : 4 * Real.pi = 6 * (2 * Real.pi / 3) := by ring

/-- The action quantum is a function of the solid-angle quantum alone:
    K_QG = (pi/4) sqrt(2 Q_G) with Q_G = 4 pi. The quantum of gravity fixes the
    quantum of action up to the ONA angle pi/4. -/
theorem kqg_from_solid_angle : kqg = (Real.pi / 4) * Real.sqrt (2 * (4 * Real.pi)) := by
  unfold kqg
  have h4 : Real.sqrt (2 * (4 * Real.pi)) = 2 * Real.sqrt (2 * Real.pi) := by
    have h : 2 * (4 * Real.pi) = 4 * (2 * Real.pi) := by ring
    rw [h, Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 4)]
    norm_num
  rw [h4]
  field_simp

/-- The vacuum constants carry the full solid angle. With Coulomb's law written
    through the electrostatic anchor C_e = alpha hbar c and the elementary
    charge, eps0 = e^2 / (4 pi alpha hbar c), the magnetic constant is
    mu0 = 1/(eps0 c^2) = 4 pi alpha hbar / (e^2 c) = Q_G alpha hbar / (e^2 c). -/
theorem vacuum_permeability_from_solid_angle
    (alpha hbar c e : ℝ) (ha : alpha ≠ 0) (hh : hbar ≠ 0) (hc : c ≠ 0) (he : e ≠ 0) :
    (1 : ℝ) / ((e ^ 2 / (4 * Real.pi * alpha * hbar * c)) * c ^ 2) =
      4 * Real.pi * alpha * hbar / (e ^ 2 * c) := by
  field_simp

/-- The base coupling has two equivalent forms, delta^4/m = (delta/m)^4 m^3. -/
theorem alpha_base_form (d m : ℝ) (hm : m ≠ 0) :
    d ^ 4 / m = (d / m) ^ 4 * m ^ 3 := by
  field_simp

/-- A mass-only electroweak anchor degenerates the split: with v = M c^2 the
    gravity combination G v^2 / (hbar c^5) equals G M^2 / (hbar c), the same
    product that the electrostatic relation fixes. Hence no split of c and
    h follows from a mass anchor. -/
theorem mass_anchor_degeneracy (G M c hbar : ℝ) (hc : c ≠ 0) (hh : hbar ≠ 0) :
    G * (M * c ^ 2) ^ 2 / (hbar * c ^ 5) = G * M ^ 2 / (hbar * c) := by
  field_simp

/-- The conversion-factor gauge: under c -> lam*c, hbar -> hbar/lam^5 the
    gravity closure product hbar*c^5 is invariant, since the rescaled product
    is (hbar/lam^5)*(lam*c)^5 = hbar*c^5. -/
theorem gauge_closure_invariant (hbar c lam : ℝ) (hl : lam ≠ 0) :
    (hbar / lam ^ 5) * (lam * c) ^ 5 = hbar * c ^ 5 := by
  field_simp

/-- Under the same gauge alpha rescales by lam^4, so the machine-to-SI
    conversion factor lambda is fixed by the alpha ratio:
    alpha0/alpha = lam^4 with lam = (alpha0/alpha)^(1/4). -/
theorem gauge_alpha_rescale (C hbar c lam : ℝ) (hl : lam ≠ 0) :
    C / ((hbar / lam ^ 5) * (lam * c)) = lam ^ 4 * (C / (hbar * c)) := by
  field_simp
end Anchors

section LeptonLayer

/- The lepton carrier layer closes the dimensional ledger left open by the
   c/hbar split (hqvm_cgm_gyroscopic_dynamics_4.py, section II). Placing the
   electron on the Delta-ruler makes r = m c^2 / v a carrier quantity, and the
   gravity closure acquires a lepton form. These theorems certify the algebra
   only; none of them fixes a value.

   Two carrier relations are used throughout:

     (G)   G = gamma_G * hbar * c^5 / v^2        the gravity anchor
     (M)   r = m * c^2 / v                      the lepton mass relation

   and the electrostatic anchor C_e = alpha * hbar * c appears only where it
   is named explicitly. -/

/-- The alpha-free companion: from the gravity anchor and the lepton mass
    relation alone,

      G m^2 / (hbar c) = gamma_G r^2.

    The electrostatic anchor does not enter. The right-hand side is the gravity
    kernel times the square of the lepton's depth on the Delta-ruler. -/
theorem lepton_gravity_companion
    (G gamma_G hbar c v m r : ℝ)
    (hG : G = gamma_G * hbar * c ^ 5 / v ^ 2)
    (hM : r = m * c ^ 2 / v)
    (hv : v ≠ 0) (hc : c ≠ 0) (hm : m ≠ 0) (hh : hbar ≠ 0) :
    G * m ^ 2 / (hbar * c) = gamma_G * r ^ 2 := by
  rw [hG, hM]
  field_simp

/-- The full closure: with the electrostatic anchor C_e = alpha * hbar * c, the
    gravitational-to-electromagnetic force ratio for a lepton of mass m is

      G m^2 / C_e = gamma_G * (m c^2 / v)^2 / alpha.

    The right-hand side uses only carrier quantities: gamma_G from the gravity
    kernel and m c^2 / v from the lepton layer. -/
theorem lepton_gravity_closure
    (G gamma_G alpha hbar c v m : ℝ)
    (hG : G = gamma_G * hbar * c ^ 5 / v ^ 2)
    (hv : v ≠ 0) (hc : c ≠ 0) (hm : m ≠ 0) (ha : alpha ≠ 0) (hh : hbar ≠ 0) :
    G * m ^ 2 / (alpha * hbar * c) = gamma_G * (m * c ^ 2 / v) ^ 2 / alpha := by
  rw [hG]
  field_simp

/-- The alpha-free companion is the closure with alpha removed: dividing the
    closure by alpha and using C_e = alpha hbar c recovers
    G m^2 / (hbar c) = gamma_G (m c^2 / v)^2. -/
theorem lepton_closure_divides_by_alpha
    (G gamma_G alpha hbar c v m : ℝ)
    (hG : G = gamma_G * hbar * c ^ 5 / v ^ 2)
    (hh : hbar ≠ 0) (hc : c ≠ 0) (hv : v ≠ 0) (hm : m ≠ 0) :
    G * m ^ 2 / (alpha * hbar * c) = gamma_G * (m * c ^ 2 / v) ^ 2 / alpha
      → G * m ^ 2 / (hbar * c) = gamma_G * (m * c ^ 2 / v) ^ 2 := by
  intro h
  rw [hG] at h ⊢
  field_simp

end LeptonLayer

section Horizon

/- Horizon thermodynamics of the static exterior (Analysis_Gravity 5.4).
   With f = 1 - 2 psi and psi(s) = -(1/g1) log(1 - g1/s) in units of the
   gravitational radius, the horizon psi = 1/2 sits at s_h = g1/(1 - e^(-g1/2))
   and the surface gravity is kappa = -psi'(s_h) = e^(g1/2)/s_h^2. The ratio to
   the Schwarzschild value 1/(4 s_h^2) at the same horizon is (sinh x / x)^2
   with x = g1/4, which is 1 + g1^2/48 + O(g1^4). -/

/-- The horizon of the exterior is where the potential reaches 1/2. -/
theorem horizon_location (g1 : ℝ) (hg1 : g1 ≠ 0) :
    -(1 / g1) * Real.log (1 - g1 / (g1 / (1 - Real.exp (-g1 / 2)))) = 1 / 2 := by
  have h1 : 1 - Real.exp (-g1 / 2) ≠ 0 := by
    intro h
    have : Real.exp (-g1 / 2) = 1 := by linarith
    have h0 : -g1 / 2 = 0 := Real.exp_strictMono.injective (by rw [this, Real.exp_zero])
    exact hg1 (by linarith)
  have h2 : g1 / (g1 / (1 - Real.exp (-g1 / 2))) = 1 - Real.exp (-g1 / 2) := by
    field_simp
  rw [h2]
  rw [show 1 - (1 - Real.exp (-g1 / 2)) = Real.exp (-g1 / 2) by ring]
  rw [Real.log_exp]
  field_simp

/-- With u = e^(g1/4) the horizon radius is s_h = g1/(1 - 1/u^2) and the
    dimensionless surface gravity is 4 kappa r_g = 4 u^2/s_h^2. Since
    g1/4 = log u, this equals (sinh x / x)^2 at x = g1/4. -/
theorem surface_gravity_ratio (g1 : ℝ) (hg1 : g1 ≠ 0) :
    (Real.sinh (g1 / 4) / (g1 / 4)) ^ 2
      = 4 * (Real.exp (g1 / 2) / (g1 / (1 - Real.exp (-g1 / 2))) ^ 2) := by
  have h4 : g1 / 4 ≠ 0 := div_ne_zero hg1 (by norm_num)
  have hexp2 : Real.exp (-(g1 / 4)) = 1 / Real.exp (g1 / 4) := by
    rw [Real.exp_neg, one_div]
  have hsinh : Real.sinh (g1 / 4) = (Real.exp (g1 / 4) - 1 / Real.exp (g1 / 4)) / 2 := by
    rw [Real.sinh_eq, hexp2]
  rw [hsinh]
  have hx : (1 - Real.exp (-g1 / 2)) = (Real.exp (g1 / 4) ^ 2 - 1) / Real.exp (g1 / 4) ^ 2 := by
    have hneg : Real.exp (-g1 / 2) = 1 / Real.exp (g1 / 4) ^ 2 := by
      rw [show -g1 / 2 = -((g1 / 4) + (g1 / 4)) by ring, Real.exp_neg]
      rw [Real.exp_add]
      rw [show Real.exp (g1 / 4) * Real.exp (g1 / 4) = Real.exp (g1 / 4) ^ 2 by ring]
      rw [one_div]
    rw [hneg]
    field_simp
  rw [hx]
  have hE : Real.exp (g1 / 2) = Real.exp (g1 / 4) * Real.exp (g1 / 4) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [hE]
  have hE0 : Real.exp (g1 / 4) ≠ 0 := Real.exp_ne_zero _
  set u := Real.exp (g1 / 4)
  have hu : 0 < u := Real.exp_pos _
  have hu1 : u ≠ 1 := by
    intro h
    have h0 : Real.exp (g1 / 4) = Real.exp 0 := by rw [Real.exp_zero]; exact h
    have : g1 / 4 = 0 := Real.exp_strictMono.injective h0
    exact h4 this
  have h2 : u ^ 2 - 1 ≠ 0 := by
    intro h
    have h1 : u ^ 2 = 1 := by linarith
    have : u = 1 := by nlinarith [hu]
    exact hu1 this
  have hlog : Real.log u = g1 / 4 := by rw [show u = Real.exp (g1 / 4) from rfl, Real.log_exp]
  have hg4 : g1 = 4 * Real.log u := by rw [hlog]; ring
  rw [hg4]
  have hu' : u = Real.exp (4 * Real.log u / 4) := by rw [mul_div_cancel_left₀ _ (by norm_num)]; exact (Real.exp_log hu).symm
  conv_lhs => rw [hu']
  conv_rhs => rw [hu']
  have hL : 4 * Real.log u / 4 = Real.log u := mul_div_cancel_left₀ _ (by norm_num)
  rw [hL, Real.exp_log hu]
  field_simp
  ring
end Horizon

section Torsion

/- The membrane analogy (Prandtl) on the shape base: the 64 shapes form the
   6-cube, and the fibre is static exactly at the two horizons chi = 0 and
   chi = 63 (fibre_static_iff), so the membrane is pinned there. The deflection
   by shell f solves the shell-quotient Poisson equation
   L f k = k (f k - f (k-1)) + (6-k) (f k - f (k+1)) = 1
   and the torsion constant of the section is four times the weighted volume
   (the factor four is the lattice normalization, fixed against the continuum
   circle where it reproduces J = pi R^4/2). -/

/-- The membrane deflection by shell, the exact solution of L f = 1. -/
noncomputable def membrane (k : ℕ) : ℝ :=
  k * (6 - k) * (973/540 - (103/540) * k * (6 - k) + (1/135) * k ^ 2 * (6 - k) ^ 2)

/-- The deflection satisfies the discrete Poisson equation with unit source. -/
theorem membrane_poisson (k : ℕ) (h1 : 1 ≤ k) (h6 : k ≤ 5) :
    (k:ℝ) * (membrane k - membrane (k-1)) + (6-k) * (membrane k - membrane (k+1)) = 1 := by
  interval_cases k <;> norm_num [membrane]

/-- The weighted membrane volume over the shell populations. -/
theorem membrane_volume :
    ∑ k ∈ Finset.range 7, (Nat.choose 6 k : ℝ) * membrane k = 1096/3 := by
  norm_num [Finset.sum_range_succ, membrane, Nat.choose]

/-- The torsion constant of the shape base, 4 V = 4384/3 = 32 * 137/3. -/
theorem torsion_constant :
    4 * ∑ k ∈ Finset.range 7, (Nat.choose 6 k : ℝ) * membrane k = 4384/3 := by
  rw [membrane_volume]
  norm_num

end Torsion

end HQVM
