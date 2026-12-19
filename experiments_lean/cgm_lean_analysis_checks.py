"""Failure-injection checks for the CGM Lean release runner (W01)."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import cgm_common
import cgm_lean_analysis_run as runner


LIVE_DIR = Path(__file__).resolve().parent
LIVE_RESULTS = LIVE_DIR / "cgm_lean_analysis_results.json"


@contextmanager
def isolated_report_paths(root: Path):
    """Keep injected run reports and stamps out of the user's live result files."""
    export_names = ("hqvm_data.lean", "cgm_axiomatization_data.lean",
                    "hqvm_kernel_analysis_results.json",
                    "cgm_axiomatization_analysis_results.json")
    live_backup = LIVE_RESULTS.read_text(encoding="utf-8") if LIVE_RESULTS.exists() else None
    env_src = LIVE_DIR / "cgm_lean_analysis_environment.lean"
    if env_src.exists():
        (root / "cgm_lean_analysis_environment.lean").write_text(
            env_src.read_text(encoding="utf-8"), encoding="utf-8")
    with ExitStack() as stack:
        stack.enter_context(patch.object(runner, "HERE", root))
        stack.enter_context(patch.object(cgm_common, "HERE", root))
        stack.enter_context(patch.object(runner, "STAMP", root / "stamp.json"))
        stack.enter_context(patch.object(runner, "EXPORTS", export_names))
        stack.enter_context(patch.object(sys, "argv", ["cgm_lean_analysis_run.py"]))
        if not (root / "stamp.json").exists():
            (root / "stamp.json").write_text("{}", encoding="utf-8")
        (root / "lean-toolchain").write_text("leanprover/lean4:v4.24.0", encoding="utf-8")
        (root / "lake-manifest.json").write_text('{"packages": []}', encoding="utf-8")
        try:
            yield
        finally:
            if live_backup is not None:
                LIVE_RESULTS.write_text(live_backup, encoding="utf-8")
            elif LIVE_RESULTS.exists():
                LIVE_RESULTS.unlink()


class ReleaseRunnerFailureChecks(unittest.TestCase):
    def read_run_report(self, root: Path) -> dict:
        return json.loads((root / "cgm_lean_analysis_results.json").read_text(encoding="utf-8"))

    def test_omitted_theorem_is_named_as_missing(self):
        expected = ["CGM.first", "CGM.second"]
        output = "'CGM.first' does not depend on any axioms\n"
        result = runner.audit_inventory_result(expected, output)
        self.assertFalse(result["passed"])
        self.assertEqual(result["missing"], ["CGM.second"])

    def test_lean_proof_edits_are_not_data_export_dependencies(self):
        export_names = set(runner.export_inputs())
        self.assertNotIn("experiments_lean/hqvm_kernel_analysis.lean", export_names)
        self.assertIn("experiments_lean/cgm_axiomatization_analysis.py", export_names)
        self.assertIn("experiments_lean/requirements.txt", export_names)

    def test_environment_module_inventory_matches_runner(self):
        env_source = (LIVE_DIR / "cgm_lean_analysis_environment.lean").read_text(encoding="utf-8")
        match = re.search(r"projectModules : Array Name := #\[(.*?)\]", env_source, re.S)
        self.assertIsNotNone(match)
        modules = tuple(re.findall(r"`([A-Za-z0-9_]+)", match.group(1)))
        self.assertEqual(modules, runner.PROJECT_MODULES)

    def test_private_admission_is_found(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "private_probe.lean").write_text(
                "namespace Probe\nprivate theorem hidden : True := by sorry\nend Probe\n",
                encoding="utf-8")
            with patch.object(runner, "HERE", root):
                self.assertEqual(runner.local_admission_scan(),
                                 ["private_probe.lean:2:sorry"])

    def test_admission_scanner_ignores_comments_and_string_literals(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "lexical_probe.lean").write_text(
                'def words : String := "sorry admit axiom"\n'
                '-- sorry\n'
                '/- admit /- axiom -/ sorry -/\n'
                'theorem visible : True := by sorry\n',
                encoding="utf-8")
            with patch.object(runner, "HERE", root):
                self.assertEqual(runner.local_admission_scan(),
                                 ["lexical_probe.lean:4:sorry"])

    def test_malformed_audit_output_fails_inventory(self):
        result = runner.audit_inventory_result(
            ["CGM.claim"], "Lean reported an error before any axiom results")
        self.assertFalse(result["passed"])
        self.assertEqual(result["returned"], 0)
        self.assertEqual(result["missing"], ["CGM.claim"])

    def compiled_environment_fixture(self):
        lines = ["CGM_ENV_BEGIN"]
        for module in runner.PROJECT_MODULES:
            count = 2 if module == runner.PROJECT_MODULES[0] else 0
            lines.append(f"CGM_ENV_MODULE\t{module}\t{count}")
            if module == runner.PROJECT_MODULES[0]:
                lines.extend([
                    f"CGM_ENV_DECL\t{module}\ttheorem\tCGM.expected",
                    f"CGM_ENV_DECL\t{module}\ttheorem\t_private.cgm_common.0.hidden",
                    f"CGM_ENV_AXIOMS\t{module}\tCGM.expected\tpropext",
                    f"CGM_ENV_AXIOMS\t{module}\t_private.cgm_common.0.hidden\t",
                ])
        lines.append("CGM_ENV_END")
        return "\n".join(lines)

    def test_compiled_environment_inventory_includes_private_theorems(self):
        result = runner.compiled_environment_result(
            ["CGM.expected"], self.compiled_environment_fixture())
        self.assertTrue(result["passed"])
        self.assertEqual(result["private_declaration_count"], 1)
        self.assertEqual(result["audited_axiom_dependency_count"], 2)
        self.assertEqual(runner.compiled_environment_axioms(result), {"propext"})

    def test_compiled_environment_rejects_missing_module_or_axiom_query(self):
        output = self.compiled_environment_fixture().replace(
            f"CGM_ENV_MODULE\t{runner.PROJECT_MODULES[-1]}\t0\n", "")
        output = output.replace("CGM_ENV_AXIOMS\tcgm_common\t_private.cgm_common.0.hidden\t\n", "")
        result = runner.compiled_environment_result(["CGM.expected"], output)
        self.assertFalse(result["passed"])
        self.assertIn(runner.PROJECT_MODULES[-1], result["missing_modules"])
        self.assertEqual(result["missing_axiom_queries"],
                         [["cgm_common", "_private.cgm_common.0.hidden"]])

    def run_isolated_audit(self, root: Path, names: list[str], audit_output: str,
                           *, admissions: list[str] | None = None) -> dict:
        success = runner.subprocess.CompletedProcess(["lake"], 0, "ok")
        steps = [success, runner.subprocess.CompletedProcess(["lake", "audit"], 0, audit_output),
                 success, success]
        with isolated_report_paths(root), \
                patch.object(runner, "data_current", return_value=True), \
                patch.object(runner, "release_snapshot_hashes", return_value={"same": "snapshot"}), \
                patch.object(runner, "proof_names", return_value=names), \
                patch.object(runner, "safe_run_lean", side_effect=steps), \
                patch.object(runner, "cached_report_valid", return_value=True), \
                patch.object(runner, "manifest_state", return_value=(False, {"injected": True})), \
                patch.object(runner, "local_admission_scan",
                             return_value=admissions if admissions is not None else []):
            self.assertEqual(runner.main(), 1)
        return self.read_run_report(root)

    def test_omitted_theorem_query_fails_current_run_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = self.run_isolated_audit(
                root, ["CGM.expected"], "'CGM.other' does not depend on any axioms\n")
            self.assertFalse(report["passed"])
            gate = next(g for g in report["gates"]
                        if g["name"] == "every declaration inventory query returned a result")
            self.assertEqual(gate["evidence"]["missing"], ["CGM.expected"])

    def test_private_admission_makes_current_run_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = self.run_isolated_audit(
                root, ["CGM.claim"], "'CGM.claim' does not depend on any axioms\n",
                admissions=["private_probe.lean:3:sorry"])
            self.assertFalse(report["passed"])
            gate = next(g for g in report["gates"]
                        if g["name"] == "no local admission or custom axiom commands")
            self.assertFalse(gate["passed"])

    def test_failed_extraction_publishes_current_failed_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "cgm_lean_analysis_results.json").write_text(
                '{"analysis":"cgm_lean_analysis","passed":true}', encoding="utf-8")
            with isolated_report_paths(root), \
                    patch.object(runner, "data_current", return_value=False), \
                    patch.object(runner, "refresh_data",
                                 side_effect=RuntimeError("injected exporter failure")):
                self.assertEqual(runner.main(), 1)
            report = self.read_run_report(root)
            self.assertFalse(report["passed"])
            self.assertEqual(report["details"]["run_status"], "failed")
            self.assertIn("injected exporter failure", report["details"]["failure"])

    def test_nonexhaustive_cached_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = {"schema_version": 1, "analysis": "hqvm_kernel_analysis",
                       "passed": True, "gates": [{"passed": True}],
                       "details": {"exhaustive_requested": False}}
            (root / "hqvm_kernel_analysis_results.json").write_text(
                json.dumps(payload), encoding="utf-8")
            with patch.object(runner, "HERE", root):
                self.assertFalse(runner.cached_report_valid("hqvm_kernel_analysis"))

    def test_corrupted_stamp_cannot_reuse_previous_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in runner.EXPORTS:
                (root / name).write_text("stub", encoding="utf-8")
            (root / "stamp.json").write_text("{ truncated", encoding="utf-8")
            with isolated_report_paths(root), \
                    patch.object(runner, "cached_report_valid", return_value=True):
                self.assertEqual(runner.main(), 1)
            report = self.read_run_report(root)
            self.assertFalse(report["passed"])
            self.assertEqual(report["details"]["run_status"], "failed")
            self.assertIn("JSONDecodeError", report["details"]["failure"])

    def test_changed_source_during_build_publishes_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshots = [{"snapshot": "before"}, {"snapshot": "after"}]
            completed = runner.subprocess.CompletedProcess(["lake", "build"], 0, "ok")
            with isolated_report_paths(root), \
                    patch.object(runner, "data_current", return_value=True), \
                    patch.object(runner, "release_snapshot_hashes", side_effect=snapshots), \
                    patch.object(runner, "safe_run_lean", return_value=completed):
                self.assertEqual(runner.main(), 1)
            report = self.read_run_report(root)
            self.assertFalse(report["passed"])
            self.assertEqual(report["details"]["run_status"], "failed")
            self.assertIn("changed during compilation", report["gates"][0]["evidence"])

    def test_changed_source_during_audit_fails_release_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = {"snapshot": "before"}
            after = {"snapshot": "after"}
            snapshots = [before, before, after]
            success = runner.subprocess.CompletedProcess(["lake"], 0, "ok")
            audit = runner.subprocess.CompletedProcess(
                ["lake", "audit"], 0, "'CGM.claim' does not depend on any axioms\n")
            with isolated_report_paths(root), \
                    patch.object(runner, "data_current", return_value=True), \
                    patch.object(runner, "release_snapshot_hashes", side_effect=snapshots), \
                    patch.object(runner, "proof_names", return_value=["CGM.claim"]), \
                    patch.object(runner, "safe_run_lean", side_effect=[success, audit, success, success]), \
                    patch.object(runner, "cached_report_valid", return_value=True), \
                    patch.object(runner, "manifest_state", return_value=(False, {"injected": True})):
                self.assertEqual(runner.main(), 1)
            report = self.read_run_report(root)
            self.assertFalse(report["passed"])
            gate = next(g for g in report["gates"]
                        if g["name"] == "all sources, frozen inputs, exports and proof files unchanged during audit")
            self.assertFalse(gate["passed"])

    def test_subprocess_exception_is_reported_as_build_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with isolated_report_paths(root), \
                    patch.object(runner, "data_current", return_value=True), \
                    patch.object(runner, "release_snapshot_hashes", return_value={"fixed": "snapshot"}), \
                    patch.object(runner, "run_lean", side_effect=OSError("injected lake failure")):
                self.assertEqual(runner.main(), 1)
            report = self.read_run_report(root)
            self.assertFalse(report["passed"])
            self.assertEqual(report["details"]["run_status"], "failed")
            self.assertIn("subprocess could not run", report["details"]["build_output"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
