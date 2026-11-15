"""Build the source anchor inventory and preserve reviewed proof claims."""
from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path
from datetime import datetime, timezone

from cgm_common import HERE, ROOT, SOURCE_CORPUS

MANIFEST = HERE / "cgm_lean_analysis_manifest.json"

# Precisely reviewed source locations. These records classify an anchor and
# point it at the claim that owns it; proof status remains independent.
REVIEWED_SOURCE_MAP = {
    ("experiments/cgm_Hilbert_Space_analysis.py", 762, "python_definition", "UL_t"):
        (["HILBERT-FIRST-ORDER-UNITARITY"], "The first-order phase approximation is compared with an exact Lean norm-square identity; it is not classified as an exact unitary."),
    ("experiments/cgm_axiomatization_analysis.py", 75, "python_definition", "ConstraintEncoder"):
        (["MODAL-A1-A2-NOT-A5-AT-4"], "Original modal frame encoder used to generate the finite witness."),
    ("experiments/cgm_axiomatization_analysis.py", 164, "python_definition", "encode_A1"):
        (["MODAL-FORMULA-SATISFACTION"], "A1 source formula translated to recursive Kripke satisfaction."),
    ("experiments/cgm_axiomatization_analysis.py", 171, "python_definition", "encode_A2"):
        (["MODAL-FORMULA-SATISFACTION"], "A2 source formula translated to recursive Kripke satisfaction."),
    ("experiments/cgm_axiomatization_analysis.py", 176, "python_definition", "encode_A3"):
        (["MODAL-FORMULA-SATISFACTION"], "A3 source formula translated to recursive Kripke satisfaction."),
    ("experiments/cgm_axiomatization_analysis.py", 182, "python_definition", "encode_A4"):
        (["MODAL-FORMULA-SATISFACTION"], "A4 source formula translated to recursive Kripke satisfaction."),
    ("experiments/cgm_axiomatization_analysis.py", 187, "python_definition", "encode_A5"):
        (["MODAL-FORMULA-SATISFACTION"], "A5 source formula translated to recursive Kripke satisfaction."),
    ("experiments/cgm_axiomatization_analysis.py", 258, "python_definition", "extract_frame"):
        (["MODAL-A1-A2-NOT-A5-AT-4"], "Finite countermodel extracted from the original encoder and checked in Lean."),
    ("experiments/cgm_axiomatization_analysis.py", 597, "python_definition", "test_entailment_atomics"):
        (["MODAL-A1-A2-TO-A5-AT-3", "MODAL-A1-A2-NOT-A5-AT-4"], "Bounded entailment query and cardinality-sensitivity route."),
    ("experiments/cgm_axiomatization_analysis.py", 608, "python_definition", "find_minimal_entailing_subsets"):
        (["MODAL-A1-A2-TO-A5-AT-3"], "Source route for the bounded minimal-entailment table; full classification remains outstanding."),
    ("docs/Findings/Analysis_Axiomatization.md", 105, "document_paragraph", "The original subset table was computed over three-world frames (`n=3`). Its output is a bounded result; it does not establish stability for larger frames or unrestricted Kripke entailment. A direct `n=4` countermodel has since been extracted with the same Python Z3 encoder and verified in Lean. It satisfies A1 and A2 while falsifying A5. Therefore the `n=3` result for A1+A2 ⊨ A5 is cardinality-sensitive and must not be stated as a general derivation."):
        (["MODAL-A1-A2-TO-A5-AT-3", "MODAL-A1-A2-NOT-A5-AT-4"], "Reviewed correction: bounded three-world statement and four-world refutation are separate claims."),
    ("docs/Findings/Analysis_Axiomatization.md", 119, "document_paragraph", "- **A5 (BU-Ingress) is not generally derivable from A1 + A2:** the `n=3` bounded result does not generalize. The Lean-checked `n=4` frame is a counterexample under the existing definitions. A5 remains an independent condition for the general frame class represented here."):
        (["MODAL-A1-A2-NOT-A5-AT-4"], "Reviewed correction to the unrestricted entailment claim."),
    ("experiments/cgm_holonomy_analysis_common.py", 160, "python_definition", "CGMThresholds"):
        (["HOL-APERTURE-BOUNDS", "HOL-APERTURE-NEAREST-INTEGER"], "Exact threshold and aperture inputs used by the existing holonomy derivation."),
    ("experiments/cgm_holonomy_analysis_common.py", 371, "python_definition", "tw_angle_unequal"):
        (["HOL-APERTURE-BOUNDS"], "Origin-Wigner angle route used for the aperture value."),
    ("experiments/cgm_holonomy_analysis_2.py", 41, "python_definition", "run_holonomy_2"):
        (["HOL-APERTURE-BOUNDS", "HOL-APERTURE-NEAREST-INTEGER"], "Existing report runner for the aperture and quantization calculations."),
    ("experiments/cgm_holonomy_analysis_results.txt", 422, "document_paragraph", "15. BYTE-HORIZON APERTURE QUANTIZATION ===== Delta = 1 - delta_BU/m_a         0.0206995455026703 256 * Delta                      5.2990836486835962 round(256 * Delta)               5 Q_256(Delta) = 5/256     0.0195312500000000 absolute quantization error     0.0011682955026703 relative quantization error     0.056439..."):
        (["HOL-APERTURE-BOUNDS", "HOL-APERTURE-NEAREST-INTEGER"], "Recorded high-precision result used as provenance, not as a Lean axiom."),
}
# Whole-file default: every anchor in the file maps to the listed claim(s).
# Use for experiment packages that are registered without a Finding yet.
FILE_SOURCE_MAP = {
    "experiments/cgm_pedigree_collapse_analysis_common.py":
        (["PC-MODAL-KERNEL"],
         "Shared hQVM kernel helpers for the pedigree-collapse analysis."),
    "experiments/cgm_pedigree_collapse_analysis_1.py":
        (["PC-MODAL-KERNEL"],
         "Pedigree analysis part 1; exact affine/collision/thermal identities owned by PC-MODAL-KERNEL; Monte Carlo blocks are certificate provenance only."),
    "experiments/cgm_pedigree_collapse_analysis_2.py":
        (["PC-MODAL-KERNEL"],
         "Pedigree analysis part 2; modal-spine certificates P1–P6 and bridge B1–B4 on the frozen kernel."),
    "experiments/cgm_pedigree_collapse_analysis_run.py":
        (["PC-MODAL-KERNEL"],
         "Pedigree analysis runner; writes the locked analysis_results certificate."),
    "experiments/cgm_pedigree_collapse_analysis_results.txt":
        (["PC-MODAL-KERNEL"],
         "Locked pedigree-collapse analysis certificate (parts 1–2)."),
}

REVIEWED_SOURCE_PREFIX_MAP = {
    ("experiments/cgm_holonomy_analysis_results.txt", 422, "document_paragraph"):
        ("15. BYTE-HORIZON APERTURE QUANTIZATION", ["HOL-APERTURE-BOUNDS", "HOL-APERTURE-NEAREST-INTEGER"],
         "Recorded high-precision result used as provenance, not as a Lean axiom."),
    ("docs/Findings/Analysis_CGM_Constants.md", 64, "document_paragraph"):
        ("**S_geo =", ["CGM-CONSTANTS-ALGEBRA"],
         "Exact declared geometric mean action formula, linked to its Lean definition."),
    ("docs/Findings/Analysis_CGM_Constants.md", 171, "document_paragraph"):
        ("**α = δ_BU⁴ / m_a.", ["CGM-CONSTANTS-ALGEBRA"],
         "Base alpha formula is the Lean definition alphaBase."),
    ("docs/Findings/Analysis_CGM_Constants.md", 179, "document_paragraph"):
        ("**α = (δ_BU/m_a)⁴", ["CGM-CONSTANTS-ALGEBRA"],
         "Exact aperture-normalized form proved by alphaBase_rho_form."),
    ("docs/Findings/Analysis_CGM_Constants.md", 195, "document_paragraph"):
        ("**α = (δ_BU⁴/m_a)", ["CGM-CONSTANTS-ALGEBRA"],
         "Exact sequential correction factors match the reviewed Python chain; curvature ratio remains an explicit input."),
    ("docs/Findings/Analysis_CGM_Constants.md", 227, "document_paragraph"):
        ("**ζ = Q_G / S_geo.**", ["CGM-CONSTANTS-ALGEBRA"],
         "Zeta is defined as horizonFlux divided by the exact geometricMeanAction."),
    ("docs/Findings/Analysis_CGM_Constants.md", 231, "document_paragraph"):
        ("**ζ = 4π / (m_a π √3/2)", ["CGM-CONSTANTS-ALGEBRA"],
         "Exact aperture form proved by geometricZeta_aperture_form."),
    ("docs/Findings/Analysis_CGM_Constants.md", 235, "document_paragraph"):
        ("**ζ = 8 × 2√(2π) / √3", ["CGM-CONSTANTS-ALGEBRA"],
         "Exact radical form proved by geometricZeta_closed_form."),
    ("docs/Findings/Analysis_CGM_Constants.md", 209, "document_paragraph"):
        ("The recorded Python evaluation gives Δ", ["HOL-APERTURE-APPROX-CLAIMS"],
         "Corrected claim: Lean proves an explicit rational interval and quantization-error bounds; the displayed digits and derivation from N_e remain unresolved."),
    ("docs/Findings/Analysis_CGM_Constants.md", 264, "document_paragraph"):
        ("6. The source proposes **48² quantization**", ["HOL-APERTURE-APPROX-CLAIMS"],
         "Summary retains the numerical observation, states the proved coarse enclosure, and identifies the unproved geometric derivation."),
}


def _source_key(path: str) -> str:
    return sha256(path.encode("utf-8")).hexdigest()[:8]


def _anchor(path: str, line: int, kind: str, statement: str) -> dict:
    suffix = (statement if kind == "python_definition" else
              "assert" if kind == "python_assertion" else kind.removeprefix("document_"))
    return {
        "id": f"SRC-{_source_key(path)}-{line:04d}-{suffix}",
        "kind": kind,
        "source": path,
        "line": line,
        "statement": statement[:2000],
        "status": "triage_pending",
        "role": "source_anchor",
    }


def source_items(path: str) -> list[dict]:
    source_path = ROOT / path
    text = source_path.read_text(encoding="utf-8")
    rows: list[dict] = []
    if source_path.suffix == ".py":
        tree = ast.parse(text, filename=path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                rows.append(_anchor(path, node.lineno, "python_definition", node.name))
            elif isinstance(node, ast.Assert):
                rows.append(_anchor(path, node.lineno, "python_assertion", ast.unparse(node.test)))
        return rows

    in_fence = False
    paragraph_start: int | None = None
    paragraph: list[str] = []

    def flush() -> None:
        nonlocal paragraph_start, paragraph
        if paragraph_start is not None and paragraph:
            rows.append(_anchor(path, paragraph_start, "document_paragraph",
                                " ".join(part.strip() for part in paragraph)))
        paragraph_start, paragraph = None, []

    for line_no, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.lstrip().startswith("#"):
            flush()
            rows.append(_anchor(path, line_no, "document_heading", line.lstrip("# ").strip()))
        elif line.strip():
            if paragraph_start is None:
                paragraph_start = line_no
            paragraph.append(line)
        else:
            flush()
    flush()
    return rows


def _file_hash(path: str) -> str:
    return sha256((ROOT / path).read_bytes()).hexdigest()


def _proof_hashes(paths: list[str]) -> dict[str, str]:
    result = {}
    for name in paths:
        path = ROOT / name if name.startswith("gyroscopic/") else HERE / name
        result[name] = sha256(path.read_bytes()).hexdigest()
    return result


def _claims(old: dict) -> list[dict]:
    previous = {item["id"]: item for item in old.get("claims", [])}
    specifications = {
        "HOL-APERTURE-BOUNDS": {
            "topic": "holonomy aperture quantization",
            "source_files": ["experiments/cgm_holonomy_analysis_2.py",
                             "experiments/cgm_holonomy_analysis_results.txt"],
            "source": "experiments/cgm_holonomy_analysis_2.py:160-179; experiments/cgm_holonomy_analysis_results.txt:420-433",
            "statement": "For the declared CGM aperture definitions, 5/256 < apertureGap < 11/512; therefore 256*apertureGap lies in (5, 11/2).",
            "python_route": ["experiments/cgm_holonomy_analysis_2.py:160-179",
                            "experiments/cgm_holonomy_analysis_results.txt:420-433",
                            "status_notes"],
            "lean_declarations": ["CGM.Holonomy.dyadic_aperture_below_gap",
                                  "CGM.Holonomy.dyadic_aperture_above_gap",
                                  "CGM.Holonomy.arctan_taylor_lower",
                                  "CGM.Holonomy.arctan_taylor_upper",
                                  "CGM.Holonomy.arctan_taylor_lower_seventh"],
            "proof_files": ["cgm_holonomy_analysis.lean"],
        },
        "HOL-APERTURE-NEAREST-INTEGER": {
            "topic": "holonomy aperture quantization",
            "source_files": ["experiments/cgm_holonomy_analysis_2.py",
                             "experiments/cgm_holonomy_analysis_results.txt"],
            "source": "experiments/cgm_holonomy_analysis_2.py:160-179; experiments/cgm_holonomy_analysis_results.txt:424-433",
            "statement": "5 is the unique integer nearest to 256*apertureGap under absolute distance.",
            "python_route": ["experiments/cgm_holonomy_analysis_2.py:170-179",
                            "experiments/cgm_holonomy_analysis_results.txt:425-433"],
            "lean_declarations": ["CGM.Holonomy.aperture_tick_five_is_unique_nearest"],
            "proof_files": ["cgm_holonomy_analysis.lean"],
        },
        "HOL-APERTURE-APPROX-CLAIMS": {
            "topic": "certified aperture gap and byte error bounds",
            "source_files": ["experiments/cgm_alpha_analysis.py",
                             "experiments/cgm_holonomy_analysis_2.py",
                             "experiments/cgm_holonomy_analysis_results.txt",
                             "docs/Findings/Analysis_CGM_Constants.md"],
            "source": "experiments/cgm_alpha_analysis.py::compute_delta_BU; experiments/cgm_holonomy_analysis_2.py:160-179; experiments/cgm_holonomy_analysis_results.txt:420-433; docs/Findings/Analysis_CGM_Constants.md:203-209",
            "statement": "For the declared aperture gap, Lean proves 9934/10000 < 48*apertureGap < 9937/10000, absolute nearest-tick error below 1/512, and relative error below 1/10. The rational interval contains the recorded Python value but does not certify all its displayed digits or prove the proposed derivation from N_e=48^2.",
            "python_route": ["experiments/cgm_alpha_analysis.py::compute_m_a",
                            "experiments/cgm_alpha_analysis.py::compute_delta_BU",
                            "experiments/cgm_holonomy_analysis_2.py::run_holonomy_2",
                            "experiments/cgm_holonomy_analysis_results.txt:420-433"],
            "lean_declarations": ["CGM.scaled_aperture_gap_decimal_interval",
                                  "CGM.Holonomy.scaled_aperture_gap_interval",
                                  "CGM.Holonomy.aperture_tick_absolute_error_lt_half_tick",
                                  "CGM.Holonomy.aperture_tick_relative_error_lt_tenth"],
            "proof_files": ["cgm_holonomy_analysis.lean"],
        },
        "HQVM-APERTURE-TICK-CORRESPONDENCE": {
            "topic": "frozen hQVM production correspondence",
            "source_files": ["experiments/cgm_holonomy_analysis_2.py",
                             "gyroscopic/hQVM/constants.py"],
            "source": "gyroscopic/hQVM/constants.py:143; experiments/cgm_holonomy_analysis_2.py:160-179",
            "statement": "The integer nearest to 256*apertureGap equals frozen production constant APERTURE_GAP_Q256, extracted from gyroscopic.hQVM.constants.",
            "python_route": ["gyroscopic/hQVM/constants.py::APERTURE_GAP_Q256",
                            "experiments_lean/hqvm_kernel_analysis.py::export_data"],
            "lean_definitions": ["HQVM.apertureGapQ256"],
            "lean_declarations": ["CGM.Holonomy.frozen_hqvm_aperture_tick_is_five",
                                  "CGM.Holonomy.frozen_hqvm_aperture_tick_is_unique_nearest"],
            "proof_files": ["cgm_holonomy_analysis.lean", "hqvm_data.lean",
                            "hqvm_kernel_analysis.py", "gyroscopic/hQVM/constants.py"],
        },
        "MODAL-A1-A2-NOT-A5-AT-4": {
            "topic": "modal entailment cardinality correction",
            "source_files": ["experiments/cgm_axiomatization_analysis.py",
                             "docs/CGM_Logic.md",
                             "docs/Findings/Analysis_Axiomatization.md"],
            "source": "experiments/cgm_axiomatization_analysis.py:896-906; docs/Findings/Analysis_Axiomatization.md:105-120",
            "statement": "There is a four-world serial, nonempty Kripke frame satisfying A1 and A2 but falsifying A5; the n=3 finite entailment result is not unrestricted.",
            "python_route": ["experiments/cgm_axiomatization_analysis.py::ConstraintEncoder",
                            "experiments/cgm_axiomatization_analysis.py::test_entailment_atomics"],
            "lean_declarations": ["CGM.Modal.a1_a2_without_a5_certificate"],
            "proof_files": ["cgm_axiomatization_analysis.lean",
                            "cgm_axiomatization_data.lean", "cgm_axiomatization_analysis.py"],
        },
        "MODAL-A1-A2-TO-A5-AT-3": {
            "topic": "three-world bounded modal entailment",
            "source_files": ["experiments/cgm_axiomatization_analysis.py",
                             "docs/Findings/Analysis_Axiomatization.md"],
            "source": "experiments/cgm_axiomatization_analysis.py:895-912; docs/Findings/Analysis_Axiomatization.md:105-120",
            "statement": "For every three-world Boolean Kripke frame, seriality, a nonempty source set, A1, and A2 imply A5. The claim is explicitly bounded to three worlds and does not imply the unrestricted entailment refuted at four worlds.",
            "python_route": ["experiments/cgm_axiomatization_analysis.py::test_entailment_atomics",
                            "experiments/cgm_axiomatization_analysis.py:905-912"],
            "lean_declarations": ["CGM.Modal.a1_a2_implies_a5_at_3",
                                  "CGM.Modal.entailment_table_certificates",
                                  "CGM.Modal.holdsBitFrame_iff_Atomic_holds"],
            "proof_files": ["cgm_axiomatization_analysis.lean",
                            "cgm_axiomatization_data.lean",
                            "cgm_axiomatization_analysis.py"],
        },
        "MODAL-FORMULA-SATISFACTION": {
            "topic": "bimodal Kripke semantics",
            "source_files": ["experiments/cgm_axiomatization_analysis.py",
                             "docs/Findings/Analysis_Axiomatization.md"],
            "source": "experiments/cgm_axiomatization_analysis.py:164-200; docs/Findings/Analysis_Axiomatization.md:52-64",
            "statement": "The recursive Formula satisfaction semantics agrees exactly with the existing S-guarded A1-A5 definitions, preserving universal successor semantics for both boxes.",
            "python_route": ["experiments/cgm_axiomatization_analysis.py::ConstraintEncoder.encode_A1",
                            "experiments/cgm_axiomatization_analysis.py::ConstraintEncoder.encode_A2",
                            "experiments/cgm_axiomatization_analysis.py::ConstraintEncoder.encode_A3",
                            "experiments/cgm_axiomatization_analysis.py::ConstraintEncoder.encode_A4",
                            "experiments/cgm_axiomatization_analysis.py::ConstraintEncoder.encode_A5"],
            "lean_declarations": ["CGM.Modal.A1_satisfies_formula",
                                  "CGM.Modal.A2_satisfies_formula",
                                  "CGM.Modal.A3_satisfies_formula",
                                  "CGM.Modal.A4_satisfies_formula",
                                  "CGM.Modal.A5_satisfies_formula"],
            "proof_files": ["cgm_axiomatization_analysis.lean"],
        },
        "HQVM-FINITE-HILBERT-ACTION": {
            "topic": "finite hQVM permutation and Hilbert action",
            "source_files": ["gyroscopic/hQVM/__init__.py",
                             "gyroscopic/hQVM/api.py",
                             "gyroscopic/hQVM/constants.py",
                             "gyroscopic/hQVM/family.py",
                             "gyroscopic/hQVM/kernel.py",
                             "gyroscopic/hQVM/sdk.py"],
            "source": "experiments_lean/hqvm_kernel_analysis.py::run; experiments_lean/hqvm_common.py::byte_rows; gyroscopic/hQVM/constants.py::step_state_by_byte",
            "statement": "Each production-exported byte transition and each frozen gate is a bijection on the 4096-state chart, and its permutation action extends to a linear isometric equivalence on the finite complex Hilbert space. Basis states move to the exact production-derived successor; finite words act by the same order as runWord.",
            "python_route": ["experiments_lean/hqvm_kernel_analysis.py::run",
                            "experiments_lean/hqvm_common.py::byte_rows",
                            "gyroscopic/hQVM/constants.py::step_state_by_byte",
                            "gyroscopic/hQVM/api.py::step_omega12_by_byte"],
            "lean_declarations": ["HQVM.wordEquiv_apply",
                                  "HQVM.stateHilbert_finrank",
                                  "HQVM.stepHilbert_single",
                                  "HQVM.stepHilbert_inner",
                                  "HQVM.frozenByteHilbert_single",
                                  "HQVM.frozenByteHilbert_preserves_inner",
                                  "HQVM.wordHilbert_single",
                                  "HQVM.wordHilbert_inner",
                                  "HQVM.inverseSignature_left",
                                  "HQVM.inverseSignature_right",
                                  "HQVM.frozenGateHilbert_single",
                                  "HQVM.frozenGateHilbert_preserves_inner"],
            "proof_files": ["hqvm_kernel_analysis.lean",
                            "hqvm_kernel_analysis.lean",
                            "hqvm_data.lean", "hqvm_common.py",
                            "hqvm_kernel_analysis.py",
                            "gyroscopic/hQVM/api.py",
                            "gyroscopic/hQVM/constants.py"],
        },
        "CGM-CONSTANTS-ALGEBRA": {
            "topic": "constants and fine-structure correction algebra",
            "source_files": ["experiments/cgm_alpha_analysis.py",
                             "experiments/cgm_bsm_analysis.py",
                             "experiments/hqvm_gravity_common.py",
                             "experiments/hqvm_corrections_analysis_1.py",
                             "experiments/hqvm_corrections_analysis_2.py",
                             "docs/Findings/Analysis_CGM_Constants.md",
                             "docs/Findings/Analysis_Fine_Structure.md"],
            "source": "experiments/cgm_alpha_analysis.py:50-80; experiments/cgm_bsm_analysis.py:30-80; experiments/hqvm_gravity_common.py::alpha_lab_with_transport_corrections; docs/Findings/Analysis_CGM_Constants.md:64,171,179,195,227-235; docs/Findings/Analysis_Fine_Structure.md:58-61",
            "statement": "With the declared delta_BU, aperture, closure ratio, aperture gap and SU(2) angle, alpha0 = delta_BU^4/aperture = closureRatio^4*aperture^3; the three correction stages multiply to the source's displayed full product. S_geo and zeta obey the exact forms proved in Lean, including alpha0*zeta = rho^4/(pi*sqrt(3)). The reported curvature ratio is derived from measured central input Fbar=0.622543 by R=(Fbar/pi)/m_a; Lean proves a rational interval and that the repeated twelve-place decimal is within 1e-12. The measurement itself remains empirical input.",
            "python_route": ["experiments/cgm_alpha_analysis.py::compute_m_a",
                            "experiments/cgm_alpha_analysis.py::compute_delta_BU",
                            "experiments/cgm_alpha_analysis.py::compute_phi_SU2",
                            "experiments/cgm_alpha_analysis.py::alpha_correction_chain",
                            "experiments/hqvm_gravity_common.py::verify_alpha_zeta_product",
                            "docs/Findings/Analysis_Fine_Structure.md::R=(Fbar/pi)/m_a, Fbar=0.622543"],
            "lean_declarations": ["CGM.geometricMeanAction_exact",
                                  "CGM.geometricZeta_aperture_form",
                                  "CGM.sqrt_ratio_identity",
                                  "CGM.geometricZeta_closed_form",
                                  "CGM.sqrt_two_pi_certified_bounds",
                                  "CGM.aperture_certified_interval",
                                  "CGM.scaled_aperture_gap_decimal_interval",
                                  "CGM.canonicalCurvatureRatio_eq_formula",
                                  "CGM.canonicalCurvatureRatio_certified_interval",
                                  "CGM.canonicalCurvatureRatio_source_decimal_error",
                                  "CGM.alphaBase_rho_form",
                                  "CGM.commutator_residual_relation",
                                  "CGM.alpha_correction_chain_expands",
                                  "CGM.corrected_alpha_aperture_form",
                                  "CGM.alpha_base_zeta_invariant",
                                  "CGM.measured_alpha_uses_canonical_curvature_ratio"],
            "proof_files": ["cgm_holonomy_analysis.lean", "cgm_common.lean"],
        },
        "HILBERT-CONTINUUM-GNS": {
            "topic": "continuum GNS and sphere representation correction",
            "source_files": ["experiments/cgm_Hilbert_Space_analysis.py",
                             "docs/Findings/Analysis_Hilbert_Space_Representation.md"],
            "source": "experiments/cgm_Hilbert_Space_analysis.py:218-260,755-830,1140-1190; docs/Findings/Analysis_Hilbert_Space_Representation.md:75-155,272-381",
            "statement": "Corrected release: the continuum target is the cyclic orbit of a normalized seed under a declared isometry pair (joint expectation 1 forces a joint fixed point). The first-order phase factor 1+i t is proved non-unitary for every nonzero t, so a GNS claim built from that truncation cannot be exact. Full identification of the cyclic subspace with completed L2(S2) is out of scope for this release.",
            "python_route": ["experiments/cgm_Hilbert_Space_analysis.py::rotate_sphere_function",
                            "experiments/cgm_Hilbert_Space_analysis.py::UL_t",
                            "experiments/cgm_Hilbert_Space_analysis.py::UR_t",
                            "experiments/cgm_Hilbert_Space_analysis.py::proj_S"],
            "lean_declarations": ["CGM.Hilbert.continuum_gns_obstruction_first_order_phase",
                                  "CGM.Hilbert.cyclic_orbit_fixed_seed",
                                  "CGM.Hilbert.continuum_gns_corrected_release",
                                  "CGM.Hilbert.isometry_preserves_norm",
                                  "CGM.Hilbert.cs_readout_of_joint_isometry"],
            "proof_files": ["cgm_Hilbert_Space_analysis.lean"],
        },
        "GEOM-3D-6DOF": {
            "topic": "operational three-space and six rigid degrees of freedom",
            "source_files": ["experiments/cgm_3D_6DoF_analysis.py",
                             "experiments/cgm_3D_6DoF_helpers.py",
                             "docs/Findings/Analysis_3D_6DOF_Proof.md"],
            "source": "experiments/cgm_3D_6DoF_analysis.py; docs/Findings/Analysis_3D_6DOF_Proof.md",
            "statement": "motionDimension 3 equals 6, and the SU(2) cover kernel contains the nontrivial central involution -I with determinant 1 and unitary conjugation identity.",
            "python_route": ["experiments/cgm_3D_6DoF_analysis.py"],
            "lean_declarations": ["CGM.Geometry.three_dimensions_have_six_dof",
                                  "CGM.Geometry.operational_3d_6dof_release",
                                  "CGM.Geometry.six_dof_compatible_with_spin_kernel",
                                  "CGM.Geometry.bch_third_difference_is_commutator"],
            "proof_files": ["cgm_3D_6DoF_analysis.lean"],
        },
        "HOL-PATH-IDENTITIES": {
            "topic": "holonomy path transport identities",
            "source_files": ["experiments/cgm_holonomy_analysis_1.py",
                             "experiments/cgm_holonomy_analysis_common.py",
                             "docs/Findings/Analysis_Holonomy.md"],
            "source": "experiments/cgm_holonomy_analysis_1.py; docs/Findings/Analysis_Holonomy.md",
            "statement": "Path composites associate, inverses reverse order, conjugation preserves the identity holonomy, and dual-pole / Thomas-Wigner identities hold for the declared CGM angles.",
            "python_route": ["experiments/cgm_holonomy_analysis_1.py"],
            "lean_declarations": ["CGM.Holonomy.palindrome_conjugation",
                                  "CGM.Holonomy.path_composite_assoc",
                                  "CGM.Holonomy.path_inverse_composite",
                                  "CGM.Holonomy.path_retraced_identity",
                                  "CGM.Holonomy.dual_pole_eq_double_orthogonal_wigner"],
            "proof_files": ["cgm_holonomy_analysis.lean"],
        },
        "YM-CARRIER-GAP": {
            "topic": "finite Yang-Mills carrier spectral floor and Clay interface",
            "source_files": [
                "experiments/hQVM_CGM_YM_Gap/Yang_Mills_Mass_Gap_common.py",
                "experiments/hQVM_CGM_YM_Gap/Yang_Mills_Mass_Gap_1.py",
                "docs/Findings/Analysis_hQVM_CGM_YM_Mass_Gap.md",
            ],
            "source": "experiments/hQVM_CGM_YM_Gap; docs/Findings/Analysis_hQVM_CGM_YM_Mass_Gap.md",
            "statement": "On the Formalism carrier, Omega has cardinality 4096, grade-2 channel count is C(6,2)=15, the aperture gap is strictly positive and equals 1-dualPole/aperture, and the continuum transfer requires declared OS regularity and grade-2 excitation hypotheses.",
            "python_route": ["experiments/hQVM_CGM_YM_Gap/Yang_Mills_Mass_Gap_run.py"],
            "lean_declarations": ["HQVM.YMGap.omega_cardinality_from_transport",
                                  "HQVM.YMGap.grade2_channel_count",
                                  "HQVM.YMGap.wilson_grade2_lock",
                                  "HQVM.YMGap.aperture_gap_pos",
                                  "HQVM.YMGap.delta_ruler_identity",
                                  "HQVM.YMGap.clay_interface_finite_gap",
                                  "HQVM.YMGap.continuum_transfer_requires_os_hypotheses"],
            "proof_files": ["hqvm_ym_gap_analysis.lean", "cgm_holonomy_analysis.lean"],
        },
        "HILBERT-FIRST-ORDER-UNITARITY": {
            "topic": "norm defect of the first-order phase approximation",
            "source_files": ["experiments/cgm_Hilbert_Space_analysis.py",
                             "docs/Findings/Analysis_Hilbert_Space_Representation.md"],
            "source": "experiments/cgm_Hilbert_Space_analysis.py:762-777; docs/Findings/Analysis_Hilbert_Space_Representation.md:425-430",
            "statement": "The first-order scalar phase multiplier 1+i t has squared modulus 1+t². For every nonzero real t it is not exactly unitary. This proves that a nontrivial first-order phase truncation cannot be reported as an exact unitary flow; it does not dispute the untruncated exponential multiplier's unitarity.",
            "python_route": ["experiments/cgm_Hilbert_Space_analysis.py::UL_t"],
            "lean_declarations": ["CGM.Hilbert.firstOrderImaginaryPhase_normSq",
                                  "CGM.Hilbert.firstOrderImaginaryPhase_not_unit_norm"],
            "proof_files": ["cgm_Hilbert_Space_analysis.lean"],
        },
        "PC-MODAL-KERNEL": {
            "topic": "pedigree collapse on the frozen hQVM modal spine",
            "source_files": [
                "experiments/cgm_pedigree_collapse_analysis_common.py",
                "experiments/cgm_pedigree_collapse_analysis_1.py",
                "experiments/cgm_pedigree_collapse_analysis_2.py",
                "experiments/cgm_pedigree_collapse_analysis_run.py",
                "experiments/cgm_pedigree_collapse_analysis_results.txt",
            ],
            "source": "experiments/cgm_pedigree_collapse_analysis_{common,1,2,run}.py; locked analysis_results certificate",
            "statement": "On the frozen kernel: gate F is the complement signature (palindrome-realizable, no fixed point; S-then-C four-byte word is identity); each start state has exactly 16 closing two-byte routes; parental route commutator equals translateBoth of q-discrepancy; shared-byte histories preserve distinctness; full-rank mean meeting is 16900096/4095; uniform binary collision stationary mass is 2/(N+1); shell collision mass is 924/4096; thermal partition is 64(1+λ)^6.",
            "python_route": [
                "experiments/cgm_pedigree_collapse_analysis_1.py::AffineGeometry.mean_meeting_distinct",
                "experiments/cgm_pedigree_collapse_analysis_1.py::binary_collision_prediction",
                "experiments/cgm_pedigree_collapse_analysis_1.py::thermal_collision",
                "experiments/cgm_pedigree_collapse_analysis_2.py::p1_chirality",
                "experiments/cgm_pedigree_collapse_analysis_2.py::p3_nonabsoluteness",
            ],
            "lean_declarations": [
                "HQVM.gate_F_no_fixed_point",
                "HQVM.gate_F_palindrome_realizable",
                "HQVM.swap_then_complement_word_is_identity",
                "HQVM.closing_word_count",
                "HQVM.parental_route_commutator_eq_translateBoth",
                "HQVM.shared_byte_preserves_distinct",
                "HQVM.full_rank_mean_meeting",
                "HQVM.binary_collision_stationary",
                "HQVM.shell_collision_mass",
                "HQVM.thermal_partition_Z",
                "HQVM.omega_cardinality_pc",
            ],
            "proof_files": ["cgm_pedigree_collapse_analysis.lean"],
        },
    }
    result = []
    for ident, spec in specifications.items():
        prev = previous.get(ident, {})
        hashes = {path: _file_hash(path) for path in spec["source_files"]}
        proof_hashes = _proof_hashes(spec["proof_files"])
        still_current = (prev.get("source_hashes") == hashes and
                         prev.get("proof_hashes") == proof_hashes)
        status = prev.get("status", "pending") if still_current else "pending"
        row = {**spec, "id": ident, "source_hashes": hashes,
               "proof_hashes": proof_hashes, "status": status,
               "evidence": prev.get("evidence", []) if still_current else []}
        result.append(row)
    return result


def build() -> dict:
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    old_anchors = {item["id"]: item for item in old.get("source_items", [])}
    old_source_hashes = {row.get("path"): row.get("sha256")
                         for row in old.get("sources", [])}
    sources = []
    anchors = []
    for rel in SOURCE_CORPUS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        digest = _file_hash(rel)
        sources.append({"path": rel, "sha256": digest, "lines": len(text.splitlines())})
        source_unchanged = old_source_hashes.get(rel) == digest
        for item in source_items(rel):
            prior = old_anchors.get(item["id"], {})
            map_key = (item["source"], item["line"], item["kind"], item["statement"])
            reviewed = REVIEWED_SOURCE_MAP.get(map_key)
            if reviewed is None:
                prefix_row = REVIEWED_SOURCE_PREFIX_MAP.get(
                    (item["source"], item["line"], item["kind"]))
                if prefix_row and item["statement"].startswith(prefix_row[0]):
                    reviewed = (prefix_row[1], prefix_row[2])
            if reviewed is None and item["source"] in FILE_SOURCE_MAP:
                reviewed = FILE_SOURCE_MAP[item["source"]]
            if reviewed:
                item["status"] = "mapped"
                item["mapping"] = {"claim_ids": reviewed[0], "review": reviewed[1]}
            # A reviewed classification is valid only for the exact file
            # snapshot on which it was made. Anchor IDs intentionally remain
            # stable across edits for useful diffs, so they cannot certify that
            # the source meaning is unchanged.
            elif source_unchanged and prior.get("status") in {"mapped", "duplicate", "out_of_scope"}:
                item["status"] = prior["status"]
                item["mapping"] = prior.get("mapping")
            anchors.append(item)
    claims = _claims(old)
    verified = sum(row["status"] == "verified" for row in claims)
    payload = {
        "schema_version": 3,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Source-to-Lean mapping. Source anchors require classification; claims require proof or a proved correction.",
        "status": "in_progress",
        "sources": sources,
        "source_items": anchors,
        "claims": claims,
        "summary": {
            "source_item_count": len(anchors),
            "source_items_pending_triage": sum(row["status"] == "triage_pending" for row in anchors),
            "claim_count": len(claims),
            "verified_claims": verified,
            "unresolved_claims": len(claims) - verified,
        },
    }
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST)
    return payload


if __name__ == "__main__":
    result = build()
    print(json.dumps(result["summary"], sort_keys=True))
