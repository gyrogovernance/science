"""Extract explicit witnesses with the original Z3 encoder for Lean checking."""
from __future__ import annotations

from z3 import And, Not, Solver, sat
from cgm_common import AnalysisReport, HERE, original_axiomatization

CASES = (
    ("full_system", ("A1", "A2", "A3", "A4", "A5"), None, 3),
    ("a1_a2_without_a5", ("A1", "A2"), "A5", 4),
    ("pre_bu_without_egress", ("A1", "A2", "A3"), "A4", 4),
    ("egress_without_ingress", ("A4",), "A5", 4),
    ("cs_without_una", ("A1",), "A2", 4),
    ("una_without_ona", ("A2",), "A3", 4),
    ("cs_egress_without_ona", ("A1", "A4"), "A3", 4),
)


def run() -> AnalysisReport:
    original = original_axiomatization()
    report = AnalysisReport("cgm_axiomatization_analysis")
    lines = ["-- Generated using the original Python Z3 encoder; proofs use Lean decide.",
             "import cgm_axiomatization_analysis", "", "namespace CGM.Modal", ""]
    for name, premises, negated, n in CASES:
        encoder = original.ConstraintEncoder(n)
        solver = Solver()
        solver.set(timeout=30000)
        encoder.encode_frame_conditions(solver)
        for p in premises:
            encoder.encode(p, solver)
        if negated:
            target = Solver()
            encoder.encode(negated, target)
            solver.add(Not(And(*target.assertions())))
        status = solver.check()
        report.check(f"explicit model: {name}", status == sat, str(status))
        if status != sat:
            raise RuntimeError(f"Witness extraction did not return SAT: {name}: {status}")
        frame = encoder.extract_frame(solver.model())
        report.details[name] = {"premises": premises, "negated": negated, "frame": frame}
        def bools(values):
            return "#[" + ", ".join("true" if x else "false" for x in values) + "]"
        left = [v in frame["R_L"][w] for w in range(n) for v in range(n)]
        right = [v in frame["R_R"][w] for w in range(n) for v in range(n)]
        horizon = [w in frame["S"] for w in range(n)]
        lines += [f"def {name} : FiniteFrame {n} :=",
                  f"  ⟨{bools(left)}, {bools(right)}, {bools(horizon)}⟩", ""]
        claim = " ∧ ".join([f"serialFinite {name}", f"nonemptyFinite {name}"] +
                             [f"holdsFinite {name} .{p}" for p in premises] +
                             ([f"¬ holdsFinite {name} .{negated}"] if negated else []))
        lines += [f"theorem {name}_certificate : {claim} := by decide", ""]
    lines += [
        "theorem entailment_table_certificates :",
        "    (serialFinite full_system ∧ nonemptyFinite full_system ∧",
        "      holdsFinite full_system .A1 ∧ holdsFinite full_system .A2 ∧",
        "      holdsFinite full_system .A3 ∧ holdsFinite full_system .A4 ∧",
        "      holdsFinite full_system .A5) ∧",
        "    (serialFinite a1_a2_without_a5 ∧ nonemptyFinite a1_a2_without_a5 ∧",
        "      holdsFinite a1_a2_without_a5 .A1 ∧ holdsFinite a1_a2_without_a5 .A2 ∧",
        "      ¬ holdsFinite a1_a2_without_a5 .A5) :=",
        "  ⟨full_system_certificate, a1_a2_without_a5_certificate⟩",
        "",
        "end CGM.Modal",
        "",
    ]
    (HERE / "cgm_axiomatization_data.lean").write_text("\n".join(lines), encoding="utf-8")
    report.write()
    return report


if __name__ == "__main__":
    raise SystemExit(0 if run().passed else 1)
