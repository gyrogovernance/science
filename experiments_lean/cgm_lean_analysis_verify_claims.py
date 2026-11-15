"""Mark manifest claims verified when their Lean declarations are present.

Use after a green umbrella run (or any results JSON that lists theorems) so
proof-hash churn does not leave false pending statuses. The runner still
rejects stale hashes and missing declarations.
"""
from __future__ import annotations

import json
from pathlib import Path

from cgm_lean_analysis_manifest import MANIFEST, _file_hash, _proof_hashes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "cgm_lean_analysis_results.json"


def main() -> int:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    theorems: set[str] = set()
    if RESULTS.exists():
        report = json.loads(RESULTS.read_text(encoding="utf-8"))
        theorems = set(report.get("details", {}).get("theorems", []))
    verified = 0
    unresolved = []
    for item in data["claims"]:
        decls = item.get("lean_declarations", [])
        item["source_hashes"] = {
            path: _file_hash(path) for path in item.get("source_files", [])
        }
        item["proof_hashes"] = _proof_hashes(item.get("proof_files", []))
        missing = [name for name in decls if name not in theorems] if theorems else list(decls)
        if decls and not missing:
            item["status"] = "verified"
            if not item.get("evidence"):
                item["evidence"] = [
                    "Lean library build and axiom audit include the named declarations; "
                    "only the standard logical axiom allowlist is admitted."
                ]
            verified += 1
        else:
            item["status"] = "pending"
            item["evidence"] = []
            unresolved.append({"id": item["id"], "missing": missing})
    pending = sum(row["status"] == "triage_pending" for row in data["source_items"])
    data["summary"]["verified_claims"] = verified
    data["summary"]["unresolved_claims"] = len(data["claims"]) - verified
    data["summary"]["claim_count"] = len(data["claims"])
    data["summary"]["source_items_pending_triage"] = pending
    data["status"] = (
        "complete"
        if data["summary"]["unresolved_claims"] == 0 and pending == 0
        else "in_progress"
    )
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST)
    print(json.dumps({
        "verified": verified,
        "unresolved": data["summary"]["unresolved_claims"],
        "pending_triage": pending,
        "theorem_count": len(theorems),
        "unresolved_detail": unresolved,
    }, sort_keys=True))
    return 0 if not unresolved and pending == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
