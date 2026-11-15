# CGM and hQVM Lean formalization

This folder is the formal assurance layer for selected exact claims of the Common Governance Model and the frozen Holonomic Quantum Virtual Machine. It is not a Finding and not a physics chapter. Scientific results live in `docs/Findings/`. Runnable certificates live under `experiments/`. Lean records that named exact statements compile as theorems under an audited axiom set, with Python correspondence against the frozen kernel API where declared.

A Finding may mark a statement as **proved** only when a named theorem in a registered claim matches the prose hypotheses. Other exact numerical statements remain **certificates** of the living experiment results. **Open** items in Findings are physical questions, not unfinished formalizations.

Toolchain: Lean and Mathlib v4.24.0. Local Elan under `.tools/` (setup script below). Build trees `.tools/` and `.lake/` are ignored dependencies. The umbrella report `cgm_lean_analysis_results.json` records `delivery_complete` when every registered claim is verified.

## Theme index

| Theme | Claim ids | Lean module | Related Finding |
| --- | --- | --- | --- |
| Modal entailments and Kripke semantics | `MODAL-A1-A2-NOT-A5-AT-4`, `MODAL-A1-A2-TO-A5-AT-3`, `MODAL-FORMULA-SATISFACTION` | `cgm_axiomatization_analysis.lean` | [Analysis_Axiomatization](../docs/Findings/Analysis_Axiomatization.md) |
| Holonomy paths and dual-pole identities | `HOL-PATH-IDENTITIES` | `cgm_holonomy_analysis.lean` | [Analysis_Holonomy](../docs/Findings/Analysis_Holonomy.md) |
| Aperture bounds, nearest tick, certified intervals | `HOL-APERTURE-BOUNDS`, `HOL-APERTURE-NEAREST-INTEGER`, `HOL-APERTURE-APPROX-CLAIMS`, `HQVM-APERTURE-TICK-CORRESPONDENCE` | `cgm_holonomy_analysis.lean` | [Analysis_Holonomy](../docs/Findings/Analysis_Holonomy.md), [Analysis_CGM_Constants](../docs/Findings/Analysis_CGM_Constants.md) |
| Constants algebra (`α₀`, closure stages) | `CGM-CONSTANTS-ALGEBRA` | `cgm_holonomy_analysis.lean`, `cgm_common.lean` | [Analysis_CGM_Constants](../docs/Findings/Analysis_CGM_Constants.md) |
| Operational 3D space and six rigid DOF | `GEOM-3D-6DOF` | `cgm_3D_6DoF_analysis.lean` | [Analysis_3D_6DOF_Proof](../docs/Findings/Analysis_3D_6DOF_Proof.md) |
| Hilbert cyclic orbit and first-order phase | `HILBERT-CONTINUUM-GNS`, `HILBERT-FIRST-ORDER-UNITARITY` | `cgm_Hilbert_Space_analysis.lean` | [Analysis_Hilbert_Space_Representation](../docs/Findings/Analysis_Hilbert_Space_Representation.md) |
| Finite kernel permutation and Hilbert action | `HQVM-FINITE-HILBERT-ACTION` | `hqvm_kernel_analysis.lean` | [Analysis_hQVM_CGM_Group_Theory](../docs/Findings/Analysis_hQVM_CGM_Group_Theory.md) |
| Yang–Mills finite carrier and Clay interface packaging | `YM-CARRIER-GAP` | `hqvm_ym_gap_analysis.lean` | [Analysis_hQVM_CGM_YM_Mass_Gap](../docs/Findings/Analysis_hQVM_CGM_YM_Mass_Gap.md) |
| Pedigree collapse on the finite carrier | `PC-MODAL-KERNEL` | `cgm_pedigree_collapse_analysis.lean` | [Analysis_Pedigree_Collapse](../docs/Findings/Analysis_Pedigree_Collapse.md) |

Program placement: `docs/CGM_Program.md` section 8.1.

## Claim checklist (15 verified)

| Id | Content (short) |
| --- | --- |
| `MODAL-A1-A2-NOT-A5-AT-4` | Four-world countermodel: A1+A2 do not entail A5 unrestricted. |
| `MODAL-A1-A2-TO-A5-AT-3` | On every three-world serial nonempty frame, A1+A2 imply A5. |
| `MODAL-FORMULA-SATISFACTION` | Recursive Formula satisfaction matches the S-guarded A1–A5 definitions. |
| `HOL-PATH-IDENTITIES` | Path association, inverses, conjugation, dual-pole / Thomas-Wigner identities for declared angles. |
| `HOL-APERTURE-BOUNDS` | `5/256 < apertureGap < 11/512`. |
| `HOL-APERTURE-NEAREST-INTEGER` | Nearest integer to `256·apertureGap` is uniquely 5. |
| `HOL-APERTURE-APPROX-CLAIMS` | Certified rational interval for `48·apertureGap` and tick-error bounds. |
| `HQVM-APERTURE-TICK-CORRESPONDENCE` | That nearest integer equals frozen `APERTURE_GAP_Q256`. |
| `CGM-CONSTANTS-ALGEBRA` | `α₀` and staged correction identities for declared constants. |
| `GEOM-3D-6DOF` | Operational 3D / six DOF release with SU(2) kernel involution `-I`. |
| `HILBERT-CONTINUUM-GNS` | Continuum target is the cyclic orbit under a declared isometry pair. |
| `HILBERT-FIRST-ORDER-UNITARITY` | First-order phase `1+it` is not unitary for `t ≠ 0`. |
| `HQVM-FINITE-HILBERT-ACTION` | Byte and gate actions are bijections on 4096 states and induce Hilbert isometries. |
| `YM-CARRIER-GAP` | `|Ω| = 4096`, grade-2 count 15, positive aperture gap, Clay interface with explicit continuum hypotheses. |
| `PC-MODAL-KERNEL` | Pedigree kernel identities: closing count 16, parental commutator, meeting and collision laws. |

Authoritative machine checklist: `cgm_lean_analysis_manifest.json`. Umbrella report: `cgm_lean_analysis_results.json`.

## Reproduce

From the repository root:

```powershell
.\experiments_lean\cgm_lean_analysis_setup.ps1
.\.venv\Scripts\python.exe -m pip install -r .\experiments_lean\requirements.txt
.\.venv\Scripts\python.exe .\experiments_lean\cgm_lean_analysis_run.py
.\.venv\Scripts\python.exe .\experiments_lean\cgm_lean_analysis_verify_claims.py
.\.venv\Scripts\python.exe .\experiments_lean\cgm_lean_analysis_run.py
.\.venv\Scripts\python.exe .\experiments_lean\cgm_lean_analysis_checks.py
```

After proof edits, the verify step refreshes claim hashes; the second run confirms `delivery_complete`.

## Layout

| Kind | Pattern |
| --- | --- |
| Shared code | `cgm_common.*`, `hqvm_common.*` |
| Topic proofs | `cgm_<topic>_analysis.lean`, `hqvm_<topic>_analysis.lean` |
| Topic exporters | `cgm_<topic>_analysis.py`, `hqvm_<topic>_analysis.py` |
| Results | `<same_stem>_results.json` |
| Generated Lean data | `*_data.lean` (do not hand-edit) |
| Claim checklist | `cgm_lean_analysis_manifest.json` |

Keep one topic module until about 1,500 lines. Lean-only topics report through the umbrella JSON. Exporters `cgm_axiomatization_analysis` and `hqvm_kernel_analysis` write their own JSON reports for witness and correspondence gates.

## Trust boundary

Lean proves consequences of the exported mathematical model. Python checks that model against the frozen hQVM API on the domain declared for each correspondence gate. Neither proves the Python interpreter. Successful compilation establishes the statements written in Lean, not a stronger Finding claim unless the proof carries the same hypotheses. Continuum transfer steps that remain hypotheses are stated as hypotheses on the theorems that use them.
