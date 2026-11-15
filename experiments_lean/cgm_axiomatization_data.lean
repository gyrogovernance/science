-- Generated using the original Python Z3 encoder; proofs use Lean decide.
import cgm_axiomatization_analysis

namespace CGM.Modal

def full_system : FiniteFrame 3 :=
  ⟨#[false, true, false, true, false, true, false, true, false], #[true, true, false, false, true, false, true, false, true], #[false, true, false]⟩

theorem full_system_certificate : serialFinite full_system ∧ nonemptyFinite full_system ∧ holdsFinite full_system .A1 ∧ holdsFinite full_system .A2 ∧ holdsFinite full_system .A3 ∧ holdsFinite full_system .A4 ∧ holdsFinite full_system .A5 := by decide

def a1_a2_without_a5 : FiniteFrame 4 :=
  ⟨#[false, true, false, false, false, true, true, true, true, false, true, true, true, false, false, false], #[true, true, false, false, false, false, false, true, false, false, false, true, false, true, false, false], #[false, true, false, true]⟩

theorem a1_a2_without_a5_certificate : serialFinite a1_a2_without_a5 ∧ nonemptyFinite a1_a2_without_a5 ∧ holdsFinite a1_a2_without_a5 .A1 ∧ holdsFinite a1_a2_without_a5 .A2 ∧ ¬ holdsFinite a1_a2_without_a5 .A5 := by decide

def pre_bu_without_egress : FiniteFrame 4 :=
  ⟨#[false, true, false, false, false, false, true, true, true, false, false, false, true, false, false, false], #[true, false, false, false, false, false, true, false, false, false, true, false, false, false, true, true], #[false, false, true, true]⟩

theorem pre_bu_without_egress_certificate : serialFinite pre_bu_without_egress ∧ nonemptyFinite pre_bu_without_egress ∧ holdsFinite pre_bu_without_egress .A1 ∧ holdsFinite pre_bu_without_egress .A2 ∧ holdsFinite pre_bu_without_egress .A3 ∧ ¬ holdsFinite pre_bu_without_egress .A4 := by decide

def egress_without_ingress : FiniteFrame 4 :=
  ⟨#[false, true, true, true, true, false, true, true, false, true, false, false, true, false, false, false], #[true, false, false, true, true, false, true, true, true, true, false, false, true, false, false, false], #[true, false, true, true]⟩

theorem egress_without_ingress_certificate : serialFinite egress_without_ingress ∧ nonemptyFinite egress_without_ingress ∧ holdsFinite egress_without_ingress .A4 ∧ ¬ holdsFinite egress_without_ingress .A5 := by decide

def cs_without_una : FiniteFrame 4 :=
  ⟨#[true, false, false, false, true, false, false, true, true, false, false, false, true, false, false, false], #[true, true, true, true, false, false, false, true, false, true, true, false, false, false, true, false], #[false, true, true, true]⟩

theorem cs_without_una_certificate : serialFinite cs_without_una ∧ nonemptyFinite cs_without_una ∧ holdsFinite cs_without_una .A1 ∧ ¬ holdsFinite cs_without_una .A2 := by decide

def una_without_ona : FiniteFrame 4 :=
  ⟨#[true, true, true, false, false, true, true, true, false, true, false, false, true, false, true, true], #[false, false, true, true, true, true, true, false, false, true, true, false, true, true, false, false], #[true, true, true, false]⟩

theorem una_without_ona_certificate : serialFinite una_without_ona ∧ nonemptyFinite una_without_ona ∧ holdsFinite una_without_ona .A2 ∧ ¬ holdsFinite una_without_ona .A3 := by decide

def cs_egress_without_ona : FiniteFrame 4 :=
  ⟨#[true, false, false, true, true, true, false, false, true, true, true, false, true, false, true, false], #[false, true, false, true, false, true, false, false, true, true, true, true, false, false, false, true], #[false, true, false, true]⟩

theorem cs_egress_without_ona_certificate : serialFinite cs_egress_without_ona ∧ nonemptyFinite cs_egress_without_ona ∧ holdsFinite cs_egress_without_ona .A1 ∧ holdsFinite cs_egress_without_ona .A4 ∧ ¬ holdsFinite cs_egress_without_ona .A3 := by decide

theorem entailment_table_certificates :
    (serialFinite full_system ∧ nonemptyFinite full_system ∧
      holdsFinite full_system .A1 ∧ holdsFinite full_system .A2 ∧
      holdsFinite full_system .A3 ∧ holdsFinite full_system .A4 ∧
      holdsFinite full_system .A5) ∧
    (serialFinite a1_a2_without_a5 ∧ nonemptyFinite a1_a2_without_a5 ∧
      holdsFinite a1_a2_without_a5 .A1 ∧ holdsFinite a1_a2_without_a5 .A2 ∧
      ¬ holdsFinite a1_a2_without_a5 .A5) :=
  ⟨full_system_certificate, a1_a2_without_a5_certificate⟩

end CGM.Modal
