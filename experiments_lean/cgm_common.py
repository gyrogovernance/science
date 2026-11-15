"""Shared paths, exact CGM definitions, provenance, and Lean report support.

Experiment modules must not duplicate these definitions or execute on import.
The frozen Python kernel supplies runtime values; symbolic expressions supply
the corresponding exact mathematical definitions, not rounded float literals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_CORPUS = (
    "experiments/cgm_3D_6DoF_analysis.py",
    "experiments/cgm_3D_6DoF_helpers.py",
    "experiments/cgm_axiomatization_analysis.py",
    "experiments/cgm_Hilbert_Space_analysis.py",
    "experiments/cgm_holonomy_analysis_1.py",
    "experiments/cgm_holonomy_analysis_2.py",
    "experiments/cgm_holonomy_analysis_common.py",
    "experiments/cgm_holonomy_analysis_results.txt",
    "experiments/cgm_holonomy_analysis_run.py",
    "experiments/cgm_pedigree_collapse_analysis_common.py",
    "experiments/cgm_pedigree_collapse_analysis_1.py",
    "experiments/cgm_pedigree_collapse_analysis_2.py",
    "experiments/cgm_pedigree_collapse_analysis_run.py",
    "experiments/cgm_pedigree_collapse_analysis_results.txt",
    "docs/CGM_Logic.md",
    "docs/Findings/Analysis_3D_6DOF_Proof.md",
    "docs/Findings/Analysis_Axiomatization.md",
    "docs/Findings/Analysis_Hilbert_Space_Representation.md",
    "docs/Findings/Analysis_Holonomy.md",
    "docs/Findings/Analysis_CGM_Constants.md",
)


@dataclass(frozen=True)
class CGMThresholds:
    theta_cs: sp.Expr = sp.pi / 2
    u_p: sp.Expr = 1 / sp.sqrt(2)
    theta_una: sp.Expr = sp.acos(1 / sp.sqrt(2))
    theta_ona: sp.Expr = sp.pi / 4
    m_a: sp.Expr = 1 / (2 * sp.sqrt(2 * sp.pi))
    q_g: sp.Expr = 4 * sp.pi

    @property
    def delta_bu(self) -> sp.Expr:
        def k(beta: sp.Expr) -> sp.Expr:
            return beta / (1 + sp.sqrt(1 - beta**2))
        return 4 * sp.atan(k(self.theta_ona) * k(self.m_a))


THRESHOLDS = CGMThresholds()


def source_hashes(paths=SOURCE_CORPUS) -> dict[str, str]:
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def original_axiomatization():
    """Import the original encoder by path without running its CLI."""
    name = "_cgm_original_axiomatization"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "experiments/cgm_axiomatization_analysis.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load original CGM axiomatization")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def lean_environment() -> tuple[str, dict[str, str]]:
    env = os.environ.copy()
    local_home = HERE / ".tools/elan"
    local_lake = local_home / "bin/lake.exe"
    if local_lake.exists():
        env["ELAN_HOME"] = str(local_home)
        env["PATH"] = str(local_home / "bin") + os.pathsep + env.get("PATH", "")
        return str(local_lake), env
    lake = shutil.which("lake")
    if not lake:
        raise RuntimeError("Lean is unavailable. Run cgm_lean_analysis_setup.ps1 first.")
    return lake, env


@dataclass
class AnalysisReport:
    name: str
    gates: list[dict] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def check(self, name: str, ok: bool, evidence=None) -> None:
        self.gates.append({"name": name, "passed": bool(ok), "evidence": evidence})

    @property
    def passed(self) -> bool:
        return all(g["passed"] for g in self.gates)

    def write(self) -> None:
        payload = {
            "schema_version": 1,
            "analysis": self.name,
            "passed": self.passed,
            "gates": self.gates,
            "details": self.details,
            "sources": source_hashes(),
        }
        json_path = HERE / f"{self.name}_results.json"
        json_tmp = json_path.with_suffix(".json.tmp")
        json_tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
        json_tmp.replace(json_path)


def run_lean(*args: str) -> subprocess.CompletedProcess:
    lake, env = lean_environment()
    return subprocess.run([lake, *args], cwd=HERE, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
