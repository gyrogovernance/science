"""One entry point: reuse/export source data, compile proofs, audit proof axioms."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import re
import subprocess
import time
from datetime import datetime, timezone

from cgm_common import AnalysisReport, HERE, ROOT, SOURCE_CORPUS, run_lean, source_hashes
from hqvm_common import frozen_hashes

STAMP = HERE / "cgm_lean_analysis_data.json"
EXPORTS = ("hqvm_data.lean", "cgm_axiomatization_data.lean",
           "hqvm_kernel_analysis_results.json", "cgm_axiomatization_analysis_results.json")
PROJECT_MODULES = (
    "cgm_common", "cgm_constants_analysis", "cgm_axiomatization_analysis",
    "cgm_axiomatization_data", "cgm_3D_6DoF_analysis",
    "cgm_Hilbert_Space_analysis", "cgm_holonomy_analysis",
    "hqvm_common", "hqvm_data", "hqvm_kernel_analysis", "hqvm_ym_gap_analysis",
    "cgm_pedigree_collapse_analysis", "hqvm_gyroscopic_dynamics_analysis",
    "cgm_lean_analysis",
)


def export_inputs() -> dict[str, str]:
    inputs = frozen_hashes()
    inputs.update(source_hashes(("experiments/cgm_axiomatization_analysis.py",)))
    for name in ("cgm_common.py", "hqvm_common.py", "hqvm_kernel_analysis.py",
                 "cgm_axiomatization_analysis.py", "requirements.txt"):
        inputs[f"experiments_lean/{name}"] = sha256((HERE / name).read_bytes()).hexdigest()
    return inputs


def output_hashes() -> dict[str, str]:
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in EXPORTS}


def cached_report_valid(name: str) -> bool:
    path = HERE / f"{name}_results.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (report.get("schema_version") != 1 or report.get("analysis") != name or
            report.get("passed") is not True or not report.get("gates")):
        return False
    if not all(gate.get("passed") is True for gate in report["gates"]):
        return False
    if name == "hqvm_kernel_analysis":
        if report.get("details", {}).get("exhaustive_requested") is not True:
            return False
        evidence = {gate.get("name"): gate.get("evidence") for gate in report["gates"]}
        transitions = evidence.get("carrier/chart/signature/inverse agreement over Omega x bytes")
        gates = evidence.get("production gate and extracted signature correspondence")
        if not isinstance(transitions, dict) or transitions.get("checked") != 4096 * 256:
            return False
        if not isinstance(gates, dict) or gates.get("checked") != 4096 * 4:
            return False
        if report.get("details", {}).get("frozen_sources") != frozen_hashes():
            return False
    elif name == "cgm_axiomatization_analysis":
        required = {"full_system", "a1_a2_without_a5", "pre_bu_without_egress", "egress_without_ingress",
                    "cs_without_una", "una_without_ona", "cs_egress_without_ona"}
        if set(report.get("details", {})) != required:
            return False
        gates = {gate.get("name"): gate for gate in report["gates"]}
        if set(gates) != {f"explicit model: {key}" for key in required}:
            return False
        if any(gates[f"explicit model: {key}"].get("evidence") != "sat" for key in required):
            return False
    return True


def refresh_data(*, force: bool = False) -> None:
    from cgm_axiomatization_analysis import run as modal_run
    from hqvm_kernel_analysis import run as kernel_run
    current = export_inputs()
    stamp = json.loads(STAMP.read_text()) if STAMP.exists() else {}
    old_inputs, old_outputs = stamp.get("inputs", {}), stamp.get("outputs", {})
    modal_keys = ["experiments/cgm_axiomatization_analysis.py", "experiments_lean/cgm_common.py",
                  "experiments_lean/cgm_axiomatization_analysis.py"]
    kernel_keys = [*frozen_hashes(), "experiments_lean/cgm_common.py",
                  "experiments_lean/hqvm_common.py", "experiments_lean/hqvm_kernel_analysis.py"]
    for name, keys, outputs, run in (
        ("modal witnesses", modal_keys, (EXPORTS[1], EXPORTS[3]), modal_run),
        ("frozen API data", kernel_keys, (EXPORTS[0], EXPORTS[2]), kernel_run),
    ):
        cached = not force and all(old_inputs.get(k) == current[k] for k in keys)
        cached = cached and all((HERE / p).exists() and old_outputs.get(p) ==
                                sha256((HERE / p).read_bytes()).hexdigest() for p in outputs)
        cached = cached and cached_report_valid(
            "cgm_axiomatization_analysis" if name == "modal witnesses" else "hqvm_kernel_analysis")
        if cached:
            print(f"Reusing unchanged {name}.", flush=True)
        else:
            print(f"Extracting {name} for Lean.", flush=True)
            if not run().passed:
                raise RuntimeError(f"Conversion failed: {name}")
    stamp_payload = {"schema_version": 3, "inputs": export_inputs(),
                     "outputs": output_hashes(),
                     "python_version": platform.python_version(),
                     "python_dependencies": python_dependency_versions()}
    stamp_tmp = STAMP.with_suffix(".json.tmp")
    stamp_tmp.write_text(json.dumps(stamp_payload, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    stamp_tmp.replace(STAMP)


def data_current() -> bool:
    if not STAMP.exists() or any(not (HERE / p).exists() for p in EXPORTS):
        return False
    stamp = json.loads(STAMP.read_text(encoding="utf-8"))
    return (stamp.get("schema_version") == 3 and
            stamp.get("inputs") == export_inputs() and stamp.get("outputs") == output_hashes() and
            stamp.get("python_version") == platform.python_version() and
            stamp.get("python_dependencies") == python_dependency_versions() and
            cached_report_valid("hqvm_kernel_analysis") and
            cached_report_valid("cgm_axiomatization_analysis"))


def proof_names() -> list[str]:
    """Find project theorem/lemma declarations, including nested namespaces.

    Private declarations are not directly nameable from the audit module, but
    any admission they contribute to a public theorem is caught transitively.
    The independent source scan below also rejects local admission commands.
    """
    names: list[str] = []
    for path in sorted(HERE.glob("*.lean")):
        if path.name == "cgm_lean_analysis_axioms.lean":
            continue
        namespace_stack: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*namespace\s+([\w.]+)\s*(?:--.*)?$", line)
            if match:
                namespace_stack.extend(match.group(1).split("."))
                continue
            match = re.match(r"^\s*end(?:\s+([\w.]+))?\s*(?:--.*)?$", line)
            if match:
                if match.group(1):
                    end_parts = match.group(1).split(".")
                    if namespace_stack[-len(end_parts):] == end_parts:
                        del namespace_stack[-len(end_parts):]
                elif namespace_stack:
                    namespace_stack.pop()
                continue
            if re.match(r"^\s*(?:(?:@\[[^\]]+\])\s*)*(?:(?:private|protected|noncomputable|unsafe)\s+)*(?:theorem|lemma)\s+", line):
                decl = re.search(r"\b(?:theorem|lemma)\s+([A-Za-z_][\w']*)", line)
                if decl and "private" not in line.split(decl.group(0))[0]:
                    names.append(".".join([*namespace_stack, decl.group(1)]))
    if not names or len(names) != len(set(names)):
        raise RuntimeError(f"Declaration inventory is empty or has duplicate names: {len(names)}")
    return names


def local_admission_scan() -> list[str]:
    """Return Lean source locations containing local admission/axiom commands."""
    findings: list[str] = []
    token = re.compile(r"\b(?:sorry|admit|axiom)\b")
    for path in sorted(HERE.glob("*.lean")):
        if path.name == "cgm_lean_analysis_axioms.lean":
            continue
        # Remove nested block comments and line comments before looking for code.
        source = path.read_text(encoding="utf-8")
        clean: list[str] = []
        depth = 0
        i = 0
        in_string = False
        escaped = False
        while i < len(source):
            if in_string:
                char = source[i]
                clean.append("\n" if char == "\n" else " ")
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                i += 1
                continue
            if source.startswith("/-", i):
                depth += 1; i += 2; continue
            if depth and source.startswith("-/", i):
                depth -= 1; i += 2; continue
            if not depth and source.startswith("--", i):
                while i < len(source) and source[i] != "\n":
                    i += 1
                continue
            char = source[i]
            if not depth and char == '"':
                in_string = True
                clean.append(" ")
                i += 1
                continue
            clean.append("\n" if char == "\n" else (" " if depth else char))
            i += 1
        text = "".join(clean)
        findings.extend(f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}:{m.group(0)}"
                        for m in token.finditer(text))
    return findings


TIER_SCAFFOLD = {
    "HQVM.xor_left_comm", "HQVM.xor_cancel_left", "HQVM.swap_involution", "HQVM.complement_involution",
    "HQVM.gates_commute", "HQVM.complement_swap_involution",
    "HQVM.even_word_signature_involution", "HQVM.two_step_involution",
    "HQVM.four_step_involution", "HQVM.inverse_step", "HQVM.step_inverse",
    "HQVM.step_is_injective", "HQVM.byte_signature_correct",
    "HQVM.word_signature_correct", "HQVM.signature_composition",
    "CGM.Hilbert.exact_zero_residual", "CGM.Hilbert.isometry_preserves_norm",
    "CGM.Hilbert.isometry_preserves_norm_sq", "CGM.Hilbert.sectoral_balance_exact",
    "CGM.Hilbert.unitary_expectation_bound", "CGM.Hilbert.left_right_norm",
    "CGM.Holonomy.palindrome_conjugation",
    "CGM.Holonomy.conjugation_preserves_nonidentity",
    "CGM.Holonomy.conjugation_preserves_trace",
    "CGM.Holonomy.arctan_lt_self", "CGM.Holonomy.half_radius_strictMonoOn",
    "CGM.Holonomy.half_radius_at_pi_d4_lt", "CGM.Holonomy.ona_half_radius_lt_49_100",
    "CGM.Holonomy.ona_half_radius_lt_4853_10000", "CGM.Holonomy.four_k_ona_lt_one_add_sqrt_ma",
    "CGM.Holonomy.dyadic_gap_iff",
    "CGM.Geometry.depth4_second_difference",
    "CGM.Modal.nonnecessity_has_witness", "CGM.Modal.una_has_unequal_successor",
    "CGM.Modal.ona_has_equal_successor", "CGM.Modal.prior_conditions_imply_ingress",
    "CGM.Modal.omega_swap_rest", "CGM.Modal.omega_complement_rest",
    "CGM.Modal.omega_swap_eq_complement_at_rest", "CGM.Modal.omega_complement_rest_ne_rest",
    "CGM.Modal.omega_frame_source_unique", "CGM.Modal.byte_frame_source",
    "CGM.Modal.byte_frame_successors",
}

TIER_CERTIFICATE_PREFIXES = ("HQVM.byte_transport", "HQVM.chirality_transport",
    "HQVM.translation_byte", "HQVM.depth_two", "HQVM.omega_cardinality",
    "HQVM.frozen_", "HQVM.shell_", "HQVM.uniform_", "HQVM.fold_",
    "HQVM.frozenGateHilbert_",
    "HQVM.byte_commutator", "HQVM.commutator_", "HQVM.simultaneous_",
    "HQVM.byte_commutation", "CGM.Modal.full_system",
    "CGM.Modal.a1_a2_without_a5",
    "CGM.Modal.a1_a2_implies_a5_on_three_world",
    "CGM.Holonomy.frozen_hqvm_",
    "CGM.Modal.pre_bu", "CGM.Modal.egress_without", "CGM.Modal.cs_",
    "CGM.Modal.una_without")


def tier_of(name: str) -> str:
    if name in TIER_SCAFFOLD:
        return "scaffold"
    if name.startswith(TIER_CERTIFICATE_PREFIXES):
        return "certificate"
    return "analytic"


def tier_counts(names: list[str]) -> dict[str, int]:
    counts = {"scaffold": 0, "certificate": 0, "analytic": 0}
    for n in names:
        counts[tier_of(n)] += 1
    return counts


def proof_source_hashes() -> dict[str, str]:
    paths = [p for p in HERE.glob("*.lean") if p.name != "cgm_lean_analysis_axioms.lean"]
    paths += [HERE / name for name in ("lakefile.toml", "lean-toolchain", "lake-manifest.json",
                                         "cgm_lean_analysis_run.py", "cgm_common.py",
                                         "hqvm_common.py", "cgm_lean_analysis_manifest.py",
                                         "cgm_lean_analysis_manifest.json", "cgm_lean_analysis_checks.py",
                                         "requirements.txt")]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def release_snapshot_hashes() -> dict[str, str]:
    """Hash every agreed source, frozen runtime input, and release artifact."""
    snapshot = {f"source/{name}": digest for name, digest in source_hashes().items()}
    snapshot.update({f"frozen/{name}": digest for name, digest in frozen_hashes().items()})
    snapshot.update({f"proof/{name}": digest for name, digest in proof_source_hashes().items()})
    snapshot.update({f"export/{name}": digest for name, digest in output_hashes().items()})
    manifest_path = HERE / "cgm_lean_analysis_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        inputs = {path for claim in manifest.get("claims", [])
                  for path in claim.get("source_files", [])}
        known = set(source_hashes()) | set(frozen_hashes())
        for name in sorted(inputs - known):
            path = ROOT / name
            if path.exists():
                snapshot[f"claim-source/{name}"] = sha256(path.read_bytes()).hexdigest()
    if STAMP.exists():
        snapshot["export/cgm_lean_analysis_data.json"] = sha256(STAMP.read_bytes()).hexdigest()
    return snapshot


def python_dependency_versions() -> dict[str, str]:
    versions = {}
    for distribution in ("numpy", "sympy", "z3-solver"):
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "missing"
    return versions


def safe_run_lean(*args: str) -> subprocess.CompletedProcess:
    """Turn launcher/runtime exceptions into ordinary, reportable failures."""
    try:
        return run_lean(*args)
    except Exception as exc:
        return subprocess.CompletedProcess(
            args, 127, f"Lean subprocess could not run: {type(exc).__name__}: {exc}")


def audit_query_names(output: str) -> list[str]:
    """Read exactly the declarations for which Lean returned an axiom result."""
    return re.findall(
        r"^'([^']+)' (?:does not depend on any axioms|depends on axioms:)",
        output, re.MULTILINE)


def audit_inventory_result(expected: list[str], output: str) -> dict:
    returned = audit_query_names(output)
    expected_sorted = sorted(expected)
    returned_sorted = sorted(returned)
    return {"expected": len(expected), "returned": len(returned),
            "missing": sorted(set(expected_sorted) - set(returned_sorted)),
            "unexpected": sorted(set(returned_sorted) - set(expected_sorted)),
            "passed": bool(expected) and returned_sorted == expected_sorted}


def compiled_environment_result(expected_theorems: list[str], output: str) -> dict:
    """Validate the compiled-module inventory, including private/generated names."""
    modules: dict[str, int] = {}
    declarations: list[dict[str, str]] = []
    axiom_rows: list[dict[str, object]] = []
    began = output.count("CGM_ENV_BEGIN") == 1
    ended = output.count("CGM_ENV_END") == 1
    for line in output.splitlines():
        fields = line.split("\t")
        if len(fields) == 3 and fields[0] == "CGM_ENV_MODULE":
            if fields[1] in modules:
                modules[fields[1]] = -1
            else:
                try:
                    modules[fields[1]] = int(fields[2])
                except ValueError:
                    modules[fields[1]] = -1
        elif len(fields) == 4 and fields[0] == "CGM_ENV_DECL":
            declarations.append({"module": fields[1], "kind": fields[2], "name": fields[3]})
        elif len(fields) == 4 and fields[0] == "CGM_ENV_AXIOMS":
            axiom_rows.append({"module": fields[1], "name": fields[2],
                               "axioms": [x for x in fields[3].split(",") if x]})
    module_counts = {name: sum(row["module"] == name for row in declarations)
                     for name in modules}
    missing_modules = sorted(set(PROJECT_MODULES) - set(modules))
    unexpected_modules = sorted(set(modules) - set(PROJECT_MODULES))
    count_mismatches = {name: {"reported": modules[name], "observed": module_counts[name]}
                        for name in modules if modules[name] != module_counts[name]}
    names_by_kind = {kind: {row["name"] for row in declarations if row["kind"] == kind}
                     for kind in {row["kind"] for row in declarations}}
    missing_source_theorems = sorted(set(expected_theorems) - names_by_kind.get("theorem", set()))
    eligible = {(row["module"], row["name"]) for row in declarations
                if row["kind"] in {"theorem", "opaque", "axiom"}}
    audited = [(row["module"], row["name"]) for row in axiom_rows]
    duplicate_declarations = len(declarations) != len({(x["module"], x["name"]) for x in declarations})
    duplicate_axiom_queries = len(audited) != len(set(audited))
    missing_axiom_queries = sorted(eligible - set(audited))
    unexpected_axiom_queries = sorted(set(audited) - eligible)
    return {
        "passed": (began and ended and not missing_modules and not unexpected_modules and
                   not count_mismatches and bool(declarations) and not duplicate_declarations and
                   not missing_source_theorems and not duplicate_axiom_queries and
                   not missing_axiom_queries and not unexpected_axiom_queries),
        "module_count": len(modules), "expected_module_count": len(PROJECT_MODULES),
        "missing_modules": missing_modules, "unexpected_modules": unexpected_modules,
        "module_declaration_count_mismatches": count_mismatches,
        "declaration_count": len(declarations),
        "compiler_auxiliary_count": sum(x["kind"] == "compiler_auxiliary" for x in declarations),
        "private_declaration_count": sum(x["name"].startswith("_private.") for x in declarations),
        "audited_axiom_dependency_count": len(axiom_rows),
        "missing_source_theorems": missing_source_theorems,
        "duplicate_declarations": duplicate_declarations,
        "duplicate_axiom_queries": duplicate_axiom_queries,
        "missing_axiom_queries": [list(x) for x in sorted(missing_axiom_queries)],
        "unexpected_axiom_queries": [list(x) for x in sorted(unexpected_axiom_queries)],
        "declarations": declarations, "axiom_dependencies": axiom_rows,
    }


def compiled_environment_axioms(inventory: dict) -> set[str]:
    return {axiom for row in inventory.get("axiom_dependencies", [])
            for axiom in row.get("axioms", [])}


def manifest_state(declarations: set[str] | None = None) -> tuple[bool, dict]:
    path = HERE / "cgm_lean_analysis_manifest.json"
    if not path.exists():
        return False, {"error": "Missing source-to-Lean claim manifest."}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    claims = manifest.get("claims", [])
    source_items = manifest.get("source_items", [])
    source_rows = {row["path"]: row["sha256"] for row in manifest.get("sources", [])}
    current = source_hashes()
    source_snapshot_matches = source_rows == current
    expected_ids = expected_source_item_ids()
    actual_ids = [item.get("id") for item in source_items]
    anchor_inventory_matches = (len(actual_ids) == len(set(actual_ids)) and
                                set(actual_ids) == expected_ids)
    claim_ids = {item.get("id") for item in claims}
    source_item_ids = set(actual_ids)
    invalid_source_rows = []
    accepted_source_statuses = {"mapped", "duplicate", "out_of_scope"}
    for item in source_items:
        status = item.get("status")
        if status == "triage_pending":
            continue
        mapping = item.get("mapping") or {}
        valid = status in accepted_source_statuses
        if status == "mapped":
            refs = mapping.get("claim_ids", [])
            valid = valid and isinstance(refs, list) and bool(refs) and set(refs) <= claim_ids
        elif status == "duplicate":
            valid = valid and mapping.get("duplicate_of") in source_item_ids
        elif status == "out_of_scope":
            valid = valid and bool(mapping.get("reason"))
        if not valid:
            invalid_source_rows.append(item.get("id"))
    verified = sum(item.get("status") == "verified" for item in claims)
    declaration_set = declarations or set()
    missing_verified_declarations = sorted({
        name for item in claims if item.get("status") == "verified"
        for name in item.get("lean_declarations", []) if name not in declaration_set
    })
    unresolved_claims = len(claims) - verified
    pending_source_items = sum(item.get("status") == "triage_pending" for item in source_items)
    all_current_hashes = {**current, **frozen_hashes()}
    for claim in claims:
        for source_path in claim.get("source_files", []):
            path = ROOT / source_path
            if path.exists():
                all_current_hashes[source_path] = sha256(path.read_bytes()).hexdigest()
    stale_claims = []
    for item in claims:
        source_match = item.get("source_hashes", {}) == {
            path: all_current_hashes.get(path) for path in item.get("source_files", [])}
        proof_match = item.get("proof_hashes", {}) == {
            name: sha256(((ROOT / name) if name.startswith("gyroscopic/") else (HERE / name)).read_bytes()).hexdigest()
            for name in item.get("proof_files", [])}
        if not source_match or not proof_match:
            stale_claims.append(item.get("id"))
    summary = {"source_item_count": len(source_items),
               "source_items_pending_triage": pending_source_items,
               "claim_count": len(claims), "verified_claims": verified,
               "unresolved_claims": unresolved_claims,
               "missing_verified_declarations": missing_verified_declarations,
               "invalid_source_items": invalid_source_rows,
               "stale_claims": stale_claims,
               "anchor_inventory_matches": anchor_inventory_matches,
               "source_snapshot_matches": source_snapshot_matches}
    complete = (bool(claims) and source_snapshot_matches and
                anchor_inventory_matches and unresolved_claims == 0 and
                pending_source_items == 0 and not invalid_source_rows and not stale_claims and
                not missing_verified_declarations)
    return complete, summary


def expected_source_item_ids() -> set[str]:
    """Recompute source anchors so omissions or duplicate IDs fail the gate."""
    ids: set[str] = set()
    for rel in SOURCE_CORPUS:
        path = ROOT / rel
        source_key = sha256(rel.encode()).hexdigest()[:8]
        if path.suffix == ".py":
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    ids.add(f"SRC-{source_key}-{node.lineno:04d}-{node.name}")
                elif isinstance(node, ast.Assert):
                    ids.add(f"SRC-{source_key}-{node.lineno:04d}-assert")
            continue
        in_fence = False
        paragraph_start: int | None = None
        paragraph_has_content = False

        def flush_paragraph() -> None:
            nonlocal paragraph_start, paragraph_has_content
            if paragraph_start is not None and paragraph_has_content:
                ids.add(f"SRC-{source_key}-{paragraph_start:04d}-paragraph")
            paragraph_start = None
            paragraph_has_content = False

        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith("```"):
                flush_paragraph()
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if line.lstrip().startswith("#"):
                flush_paragraph()
                ids.add(f"SRC-{source_key}-{line_no:04d}-heading")
            elif line.strip():
                if paragraph_start is None:
                    paragraph_start = line_no
                paragraph_has_content = True
            else:
                flush_paragraph()
        flush_paragraph()
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true",
                        help="Regenerate conversion data even if its source hashes match.")
    parser.add_argument("--export-only", action="store_true",
                        help="Prepare conversion data without invoking Lean.")
    args = parser.parse_args()
    report = AnalysisReport("cgm_lean_analysis")
    started_clock = time.perf_counter()
    run_started_at = datetime.now(timezone.utc).isoformat()
    report.details.update({"run_status": "started", "started_at_utc": run_started_at,
                           "python_version": platform.python_version(),
                           "commands": ["Python adapters: modal_run() and kernel_run(exhaustive=True)",
                                        "lake build",
                                        "lake env lean cgm_lean_analysis_axioms.lean (source theorem audit plus compiled environment inventory)"]})
    report.check("run completed", False, "Run has started; no result is current until all gates finish.")
    report.write()
    try:
        if args.refresh_data or not data_current():
            refresh_data(force=args.refresh_data)
        else:
            print("Reusing unchanged conversion data and recorded runtime correspondence.", flush=True)
    except Exception as exc:
        report.details.update({"run_status": "failed", "failure": f"{type(exc).__name__}: {exc}",
                               "elapsed_seconds": time.perf_counter() - started_clock})
        report.gates[0]["evidence"] = report.details["failure"]
        report.write()
        print(report.details["failure"])
        return 1
    if args.export_only:
        report.details["run_status"] = "export_only_complete"
        report.details["elapsed_seconds"] = time.perf_counter() - started_clock
        report.gates[0].update({"passed": True, "evidence": "Data export completed; Lean proof delivery was not audited."})
        report.details["delivery_complete"] = False
        report.write()
        return 0
    run_snapshot = release_snapshot_hashes()
    print("Compiling Lean proof modules.", flush=True)
    build = safe_run_lean("build")
    report.check("Lean library compilation", build.returncode == 0, build.returncode)
    report.details["build_output"] = build.stdout
    if build.returncode:
        report.details["run_status"] = "failed"
        report.gates[0]["evidence"] = f"Lean build failed with exit code {build.returncode}."
        report.write()
        print(build.stdout)
        return 1
    unchanged_after_build = run_snapshot == release_snapshot_hashes()
    report.check("all sources, frozen inputs, exports and proof files unchanged during compilation",
                 unchanged_after_build)
    if not unchanged_after_build:
        report.details["run_status"] = "failed"
        report.gates[0]["evidence"] = "Proof sources changed during compilation."
        report.write()
        print("Proof sources changed during compilation. Run again to compile the current source.")
        return 1
    names = proof_names()
    audit_path = HERE / "cgm_lean_analysis_axioms.lean"
    environment_script = (HERE / "cgm_lean_analysis_environment.lean").read_text(encoding="utf-8")
    environment_body = "\n".join(
        line for line in environment_script.splitlines()
        if not line.startswith("import "))
    audit_path.write_text(
        "import cgm_lean_analysis\nimport Batteries.Tactic.OpenPrivate\n\n" +
        "\n".join(f"#print axioms {n}" for n in names) + "\n\n" +
        environment_body + "\n", encoding="utf-8")
    print(f"Auditing the axiom dependencies of {len(names)} theorems.", flush=True)
    audit = safe_run_lean("env", "lean", audit_path.name)
    report.check("Lean axiom audit compilation", audit.returncode == 0, audit.returncode)
    admissions = local_admission_scan()
    report.check("no local admission or custom axiom commands", not admissions, admissions)
    report.check("no admitted proof or compiler evaluation axiom",
                 not re.search(r"sorryAx|Lean\.ofReduceBool|trustCompiler", audit.stdout))
    inventory_result = audit_inventory_result(names, audit.stdout)
    report.check("every declaration inventory query returned a result",
                 inventory_result["passed"], inventory_result)
    environment_result = compiled_environment_result(names, audit.stdout)
    report.check("compiled project environment fully inventoried and axiom dependencies audited",
                 environment_result["passed"],
                 {key: value for key, value in environment_result.items()
                  if key not in {"declarations", "axiom_dependencies"}})
    used_axioms = {name.strip() for group in
                   re.findall(r"depends on axioms:\s*\[([^\]]*)\]", audit.stdout)
                   for name in group.split(",") if name.strip()}
    used_axioms.update(compiled_environment_axioms(environment_result))
    report.check("only standard Lean logical axioms",
                 used_axioms <= {"propext", "Classical.choice", "Quot.sound"}, sorted(used_axioms))
    lake_version = safe_run_lean("--version")
    lean_version = safe_run_lean("env", "lean", "--version")
    report.check("Lake version query succeeded", lake_version.returncode == 0, lake_version.stdout.strip())
    report.check("Lean version query succeeded", lean_version.returncode == 0, lean_version.stdout.strip())
    runtime_correspondence_passed = (cached_report_valid("cgm_axiomatization_analysis") and
                                     cached_report_valid("hqvm_kernel_analysis"))
    report.check("current modal and exhaustive frozen hQVM correspondence reports are valid",
                 runtime_correspondence_passed,
                 {"modal": cached_report_valid("cgm_axiomatization_analysis"),
                  "frozen_hqvm": cached_report_valid("hqvm_kernel_analysis")})
    manifest_complete, manifest_summary = manifest_state(set(names))
    report.check("all source claims verified against the current source snapshot",
                 manifest_complete, manifest_summary)
    unchanged_after_audit = run_snapshot == release_snapshot_hashes()
    report.check("all sources, frozen inputs, exports and proof files unchanged during audit",
                 unchanged_after_audit)
    report.gates[0].update({"passed": True, "evidence": "Build and audit run completed."})
    axiom_audit_passed = all(gate["passed"] for gate in report.gates
                             if gate["name"] in {
                                 "Lean axiom audit compilation", "no local admission or custom axiom commands",
                                 "no admitted proof or compiler evaluation axiom",
                                 "every declaration inventory query returned a result",
                                 "compiled project environment fully inventoried and axiom dependencies audited",
                                 "only standard Lean logical axioms",
                                 "all sources, frozen inputs, exports and proof files unchanged during audit"})
    report.details.update({"theorem_count": len(names), "theorems": names,
                           "tier_counts": tier_counts(names),
                           "tier_ledger": "status_notes",
                           "axiom_output": audit.stdout, "frozen_sources": frozen_hashes(),
                           "compiled_environment": {
                               "modules": PROJECT_MODULES,
                               "declarations": environment_result.get("declarations", []),
                               "axiom_dependencies": environment_result.get("axiom_dependencies", []),
                               "inventory_summary": {key: value for key, value in environment_result.items()
                                                     if key not in {"declarations", "axiom_dependencies"}},
                           },
                           "release_snapshot": run_snapshot,
                           "python_dependency_versions": python_dependency_versions(),
                           "lean_toolchain": (HERE / "lean-toolchain").read_text().strip(),
                           "lake_version": lake_version.stdout.strip(),
                           "lean_version": lean_version.stdout.strip(),
                           "data_stamp": json.loads(STAMP.read_text()),
                           "lake_manifest_packages": [
                               {key: package.get(key) for key in ("name", "rev", "url")}
                               for package in json.loads((HERE / "lake-manifest.json").read_text()).get("packages", [])],
                           "started_at_utc": run_started_at,
                           "elapsed_seconds": time.perf_counter() - started_clock,
                           "scope": "See the source-to-Lean manifest and notes for exact current coverage.",
                           "claim_coverage": manifest_summary,
                           "proof_build_passed": build.returncode == 0,
                           "runtime_correspondence_passed": runtime_correspondence_passed,
                           "axiom_audit_passed": axiom_audit_passed,
                           "claim_coverage_passed": manifest_complete,
                           "delivery_complete": bool(report.passed and manifest_complete),
                           "run_status": "completed"})
    report.write()
    tiers = tier_counts(names)
    print(f"Runner completed. Proof build={build.returncode == 0}, runtime correspondence="
          f"{runtime_correspondence_passed}, axiom audit={axiom_audit_passed}, "
          f"claim coverage={manifest_complete}, delivery_complete="
          f"{report.details['delivery_complete']} ({len(names)} declarations: "
          f"analytic {tiers['analytic']}, certificate {tiers['certificate']}, scaffold {tiers['scaffold']}).")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
