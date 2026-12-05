# Mathematical Physics Science
> **Gyroscopic Alignment Research Lab**

![Science](/assets/gyro_cover_science.png)

### G Y R O G O V E R N A N C E

[![Home](/assets/menu/gg_icon_home.svg)](https://gyrogovernance.com)
[![Apps](/assets/menu/gg_icon_apps.svg)](https://github.com/gyrogovernance/apps)
[![Diagnostics](/assets/menu/gg_icon_diagnostics.svg)](https://github.com/gyrogovernance/diagnostics)
[![Tools](/assets/menu/gg_icon_tools.svg)](https://github.com/gyrogovernance/tools)
[![Science](/assets/menu/gg_icon_science.svg)](https://github.com/gyrogovernance/science)
[![Superintelligence](/assets/menu/gg_icon_asi.svg)](https://github.com/gyrogovernance/superintelligence)

---

<div align="center">

<h1>🌐 Common Governance Model</h1>
<h3>Fundamental Physics Axiomatization</h3>
<p><em>Information Science, Cosmology, and Beyond...</em></p>

<p>
  <a href="https://doi.org/10.5281/zenodo.17521384">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.17521384.svg" alt="DOI">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT">
  </a>
  <a href="https://www.python.org">
    <img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+">
  </a>
</p>

</div align="center">

The Common Governance Model (CGM) is an axiomatic framework for fundamental physics and information science. It starts from one requirement: every distinguishable state in a coherent system must trace to a common source. We formalize that requirement in modal logic and realize it in gyrogroup geometry, which leaves no free parameters to fit. We then compute physical quantities from the resulting geometry and compare them with measurement. The quantities span physical constants, the dimensionality of space, nuclear and particle structure, gravitational and gauge dynamics, organismal scaling, and the genetic code, each computed from one geometric construction evaluated on a Holonomic Quantum Virtual Machine (hQVM).

### Holonomic Quantum Virtual Machine (hQVM)

The hQVM is the executable form of the framework, a reversible GF(2) finite-state transducer that runs the CGM axioms as integer arithmetic. Computation proceeds through the geometric phases (holonomies) of closed SE(3) spinorial loops, the same holonomic structures the quantum computing literature treats as a universal computational model (Zanardi and Rasetti 1999; Pachos et al. 2000). The same machine is a research tool and an alignment kernel for AI systems. In this repository it is the reference implementation against which the physical predictions are checked: gravity, electroweak masses, nuclear structure, the Yang–Mills mass-gap readout, organismal allometry, wavefunction structure, generator-restricted percolation, pedigree collapse, and gyroscopic dynamics are computed directly on it (81 `hqvm_*.py` scripts in `experiments/`, plus `experiments/hQVM_CGM_YM_Gap/`). Selected exact claims are also carried as Lean theorems under [`experiments_lean/`](experiments_lean/).

Canonical repository: [superintelligence](https://github.com/gyrogovernance/superintelligence). Vendored implementation: [`gyroscopic/hQVM/`](gyroscopic/hQVM/).

## Headline results

We compute each quantity below from the hQVM kernel geometry, with the electroweak scale as the only measured input, and compare it with experiment. The comparison is the result.

### Measured constants

* **The fine-structure constant α**: we compute α ≈ 0.0072973528, which is 34 parts per billion from the CODATA 2018 value of 0.0072973526.
* **Newton's gravitational constant G**: we compute G from the electroweak scale alone, with a residual of 3 parts per million against the CODATA reference.
* **The thorium-229 isomer energy**: we compute 8.3563 eV against the measured 8.3557 eV, a relative error of about 7 in 100,000.
* **The deuteron binding energy**: we compute 2.2242 MeV against the measured 2.2240 MeV, a relative error of about 9 in 100,000.
* **The electroweak masses** (Higgs, Z, W, top) and the weak mixing angle: we compute them from the machine, and the W and Z masses reconstruct the spacing of the logarithmic mass ruler, the coordinate we use to place masses, to better than a part in a billion.

### What we derive

* **Three spatial dimensions with six degrees of freedom**: we prove this is the only dimensionality on which the modal conditions close, by a Baker-Campbell-Hausdorff argument that excludes two, four, and higher dimensions.
* **The quantum of gravity Q_G = 4π**: we derive the complete solid angle 4π as the quantum of gravity, and it fixes the 8πG of the field equations and the spin-2 character of gravitational waves.
* **Mass-energy equivalence (E = mc²)**: we show it follows because each cycle of the operational process returns with zero net displacement, so the rest frame is forced.
* **Pedigree collapse**: we show the five modal conditions force lineages to meet on the 4096-state carrier, with an exact mean first-meeting time of 16,900,096 / 4095 generations, each meeting depositing a central route difference uniform on 64 diagonal translations.

### Gravity and gauge theory

* **Gravity**: we solve the static point-mass exterior in closed form, with a finite self-energy of −Mc²/4.
* **The Yang–Mills mass gap**: we compute approximately 1.58 GeV, inside the expected range for light scalar glueballs.

### Nuclear and particle structure

* **Nuclear structure**: we predict beta-decay routing and the magic-number sequence (2, 8, 20, 28, 50, 82, 126) on the same logarithmic mass ruler, with no free parameters, and an algebraic mapping of nuclear quantum numbers preserves chirality shell and parity across all 314 alpha parents and all 801 beta-minus parents in the IAEA LiveChart catalog.
* **The six quark masses**: we place them on that ruler, where they fall into three generation pairs.

### Biology and scaling

* **Organismal metabolism**: we derive the 3/4 and 2/3 scaling bands, a quarter-power lifespan law, and a 3/16 development law, and audit them against mammalian trait catalogs.
* **The genetic code**: we show amino-acid identity is fixed by the middle base of each codon (independently confirmed by biochemical hydropathy), that only 512 codes satisfy the framework's constraints, and that every known natural variant code deviates along two permitted directions.

### Information-theoretic applications

* **Quantum-information certificates**: we lift the machine to a quantum representation that saturates the Bell inequality and verifies standard teleportation protocols.
* **Offline receipts**: we build digital receipts whose validity is verified by local deterministic replay rather than a global ledger.

## Scale of verification

| Measure | Count |
|---------|------:|
| Analyses (`docs/Findings/Analysis_*.md`) | 41 |
| Experiment scripts (`experiments/`, excluding tests) | 155 |
| hQVM scripts (`experiments/hqvm_*.py`) | 81 |
| hQVM verified features (Tiers A and B) | 412 |
| Lean claims verified (`experiments_lean/`) | 16 |
| Lines of Python (`experiments/`) | ~112,000 |
| Lines of Lean (`experiments_lean/`) | ~3,500 |
| Team size | 1 |
| Institutional support and funding | 0 |

---
<div align="center">
<a href="docs/CGM.pdf">
<img src="assets/CGM_Cover_Letter.jpg" alt="Common Governance Model Paper" width="420">
</a>
<br><br>
<a href="docs/CGM.pdf">
<img src="https://img.shields.io/badge/Read-CGM%20Paper-1f2937?style=for-the-badge&amp;logo=book&amp;logoColor=white" alt="Read the CGM Paper">
</a>
</div>

## Documentation and verification

### Start here

| Document | Description |
|----------|-------------|
| [CGM Logic](docs/CGM_Logic.md) | Construction logic of the framework and shared foundations across the formal layers |
| [CGM Paper](docs/CGM_Paper.md) | Axiomatic paper: modal logic, gyrogroup geometry, dimensional emergence, and physical structure |
| [CGM Program](docs/CGM_Program.md) | Research programme guide: foundations, derivation map, and links across the corpus |
| [CHANGELOG](CHANGELOG.md) | Release history and version notes |
| [CGM corpus](docs/datasets/) | Dataset of 1,000+ JSONL Q&A pairs for fine-tuning and RAG |

### Analyses and verification code

The analyses are ordered by the argument they carry: the premise, the constants it fixes, the extensions into other domains, and the applications.

**The premise: logic, dimensionality, and the machine**

| Topic | Analysis | Verification |
|-------|----------|--------------|
| Axiomatization | [Analysis_Axiomatization](docs/Findings/Analysis_Axiomatization.md) | Runner: [cgm_axiomatization_analysis.py](experiments/cgm_axiomatization_analysis.py) |
| 3D space and six degrees of freedom | [Analysis_3D_6DOF_Proof](docs/Findings/Analysis_3D_6DOF_Proof.md) | Runner: [cgm_3D_6DoF_analysis.py](experiments/cgm_3D_6DoF_analysis.py) |
| Hilbert space representation | [Analysis_Hilbert_Space_Representation](docs/Findings/Analysis_Hilbert_Space_Representation.md) | Runner: [cgm_Hilbert_Space_analysis.py](experiments/cgm_Hilbert_Space_analysis.py) |
| Operator group `G = (GF(2)⁶ × GF(2)⁶) ⋊ C₂` | [Analysis_hQVM_CGM_Group_Theory](docs/Findings/Analysis_hQVM_CGM_Group_Theory.md) | Runner: [hqvm_group_analysis_run.py](experiments/hqvm_group_analysis_run.py) · Results: [hqvm_group_analysis_results.txt](experiments/hqvm_group_analysis_results.txt) |
| Wavefunction: fiber bundle structure of the byte | [Analysis_hQVM_Wavefunction](docs/Findings/Analysis_hQVM_Wavefunction.md) | Runner: [hqvm_wavefunction_kernel.py](experiments/hqvm_wavefunction_kernel.py) |
| Holonomy: closed-path memory, dual-pole loop angle δ_BU | [Analysis_Holonomy](docs/Findings/Analysis_Holonomy.md) | Runner: [cgm_holonomy_analysis_run.py](experiments/cgm_holonomy_analysis_run.py) · Results: [cgm_holonomy_analysis_results.txt](experiments/cgm_holonomy_analysis_results.txt) |
| Precession: three connections, closed-walk spectrum | [Analysis_Precession](docs/Findings/Analysis_Precession.md) | Runner: [cgm_precession_analysis_run.py](experiments/cgm_precession_analysis_run.py) · Results: [cgm_precession_analysis_results.txt](experiments/cgm_precession_analysis_results.txt) |
| Gyroscopic multiplication | [Analysis_Gyroscopic_Multiplication](docs/Findings/Analysis_Gyroscopic_Multiplication.md) | — |
| Gyroscopic dynamics: shape as lapse, hidden coordinate as clock, coalescence charges and the gravitational depth | [Analysis_Gyroscopic_Dynamics](docs/Findings/Analysis_Gyroscopic_Dynamics.md) | Runner: [hqvm_cgm_gyroscopic_dynamics.py](experiments/hqvm_cgm_gyroscopic_dynamics.py) · Results: [hqvm_cgm_gyroscopic_dynamics_results.txt](experiments/hqvm_cgm_gyroscopic_dynamics_results.txt) |
| Pedigree collapse: ancestry preservation, coalescence and path memory on the machine | [Analysis_Pedigree_Collapse](docs/Findings/Analysis_Pedigree_Collapse.md) | Runner: [cgm_pedigree_collapse_analysis_run.py](experiments/cgm_pedigree_collapse_analysis_run.py) · Results: [cgm_pedigree_collapse_analysis_results.txt](experiments/cgm_pedigree_collapse_analysis_results.txt) · Lean: [cgm_pedigree_collapse_analysis.lean](experiments_lean/cgm_pedigree_collapse_analysis.lean) |
| Generator-restricted percolation; Square-Root Cluster Theorem | [Analysis_hQVM_Percolation](docs/Findings/Analysis_hQVM_Percolation.md) | Runner: [hqvm_percolation_analysis_run.py](experiments/hqvm_percolation_analysis_run.py) · Results: [hqvm_percolation_analysis_results.txt](experiments/hqvm_percolation_analysis_results.txt) · [hqvm_percolation_analysis_5_results.txt](experiments/hqvm_percolation_analysis_5_results.txt) |
| Cohomology layer | [Analysis_hQVM_Cohomology](docs/Findings/Analysis_hQVM_Cohomology.md) | Runner: [hqvm_Cohomology_analysis_run.py](experiments/hqvm_Cohomology_analysis_run.py) · Results: [hqvm_Cohomology_analysis_results.txt](experiments/hqvm_Cohomology_analysis_results.txt) |

**The constants: gravity, coupling, and mass**

| Topic | Analysis | Verification |
|-------|----------|--------------|
| Gravity, Virial condition and nonlinear continuum | [Analysis_Gravity](docs/Findings/Analysis_Gravity.md) | Runner: [hqvm_gravity_runner.py](experiments/hqvm_gravity_runner.py) |
| Quantum of gravity Q_G = 4π | [Analysis_Quantum_Gravity](docs/Findings/Analysis_Quantum_Gravity.md) | Runner: [cgm_quantum_gravity_analysis.py](experiments/cgm_quantum_gravity_analysis.py) |
| Fine-structure constant | [Analysis_Fine_Structure](docs/Findings/Analysis_Fine_Structure.md) | Runner: [cgm_alpha_analysis.py](experiments/cgm_alpha_analysis.py) |
| Energy scale unification | [Analysis_Energy_Scales](docs/Findings/Analysis_Energy_Scales.md) | Runner: [cgm_energy_analysis.py](experiments/cgm_energy_analysis.py) |
| Electroweak mass spectrum, Δ ruler | [Analysis_Compact_Geometry](docs/Findings/Analysis_Compact_Geometry.md) | Runner: [hqvm_compact_geom_run.py](experiments/hqvm_compact_geom_run.py) · Results: [hqvm_compact_geom_results.txt](experiments/hqvm_compact_geom_results.txt) |
| Yang–Mills mass gap from the CGM aperture | [Analysis_hQVM_CGM_YM_Mass_Gap](docs/Findings/Analysis_hQVM_CGM_YM_Mass_Gap.md) | Runner: [Yang_Mills_Mass_Gap_run.py](experiments/hQVM_CGM_YM_Gap/Yang_Mills_Mass_Gap_run.py) · Results: [Yang_Mills_Mass_Gap_results.txt](experiments/hQVM_CGM_YM_Gap/Yang_Mills_Mass_Gap_results.txt) |
| Proto-units | [Analysis_CGM_Units](docs/Findings/Analysis_CGM_Units.md) | Runner: [cgm_proto_units_analysis.py](experiments/cgm_proto_units_analysis.py) |

**Extensions: nuclear, cosmological, and biological structure**

| Topic | Analysis | Verification |
|-------|----------|--------------|
| Nuclear isomer, deuteron, fusion resonances, magic numbers | [Analysis_hQVM_CGM_Trestleboard](docs/Findings/Analysis_hQVM_CGM_Trestleboard.md) | Runner: [hqvm_cgm_trestleboard_run.py](experiments/hqvm_cgm_trestleboard_run.py) · Results: [hqvm_cgm_trestleboard_results.txt](experiments/hqvm_cgm_trestleboard_results.txt) |
| CMB patterns (cosmological readout) | [Analysis_CMB](docs/Findings/Analysis_CMB.md) | Runner: [cgm_cmb_data_analysis_300825.py](experiments/cgm_cmb_data_analysis_300825.py) |
| Kompaneyets | [Analysis_Kompaneyets](docs/Findings/Analysis_Kompaneyets.md) | Runner: [cgm_kompaneyets_analysis.py](experiments/cgm_kompaneyets_analysis.py) |
| Allometric scaling from the hQVM formalism | [Analysis_hQVM_CGM_Allometry](docs/Findings/Analysis_hQVM_CGM_Allometry.md) | Runner: [hqvm_cgm_allometry_run.py](experiments/hqvm_cgm_allometry_run.py) · Results: [hqvm_cgm_allometry_results.txt](experiments/hqvm_cgm_allometry_results.txt) |
| Genomics: genetic code as fold-obstructed quotient, ordered transport on Omega | [Analysis_hQVM_CGM_Genomics](docs/Findings/Analysis_hQVM_CGM_Genomics.md) | Runner: [hqvm_cgm_genomics_run.py](experiments/hqvm_cgm_genomics_run.py) · Results: [hqvm_cgm_genomics_results.txt](experiments/hqvm_cgm_genomics_results.txt) |

**Applications: quantum information and coordination**

| Topic | Analysis | Verification |
|-------|----------|--------------|
| Quantum-information certificates (CHSH, stabilizer lift) | [Analysis_hQVM_Wavefunction](docs/Findings/Analysis_hQVM_Wavefunction.md) | Runner: [hqvm_wavefunction_kernel.py](experiments/hqvm_wavefunction_kernel.py) |
| Replayable settlement and offline receipts | [Analysis_hQVM_Moments_Fiat](docs/Findings/Analysis_hQVM_Moments_Fiat.md) | Runner: [hqvm_moments_fiat_analysis_run.py](experiments/hqvm_moments_fiat_analysis_run.py) · Results: [hqvm_moments_fiat_analysis_results.txt](experiments/hqvm_moments_fiat_analysis_results.txt) |

### hQVM specifications and test reports

| Document | Description |
|----------|-------------|
| [hQVM_Specs_Formalism](docs/Gyroscopic_Computational_Theory/hQVM_Specs_Formalism.md) | Formalism |
| [hQVM_SDK_Quantum_Computing](docs/Gyroscopic_Computational_Theory/hQVM_SDK_Quantum_Computing.md) | SDK |
| [hQVM_QuBEC_Theory](docs/Gyroscopic_Computational_Theory/hQVM_QuBEC_Theory.md) | QuBEC theory |
| [hQVM_Features_Report](docs/Gyroscopic_Computational_Theory/hQVM_Features_Report.md) | 412 verified kernel features |
| [hQVM_Tests_Report_1](docs/Gyroscopic_Computational_Theory/hQVM_Tests_Report_1.md) | Test report 1 |
| [hQVM_Tests_Report_2](docs/Gyroscopic_Computational_Theory/hQVM_Tests_Report_2.md) | Test report 2 |
| [Physics_Tests_Report](docs/Gyroscopic_Computational_Theory/Physics_Tests_Report.md) | Physics tests |
| [Measurement_Tests_Report](docs/Gyroscopic_Computational_Theory/Measurement_Tests_Report.md) | Alignment measurement |
| [Moments_Tests_Report](docs/Gyroscopic_Computational_Theory/Moments_Tests_Report.md) | Moments Fiat tests |
| [AIR_Moments_Economy_Whitepaper](docs/Gyroscopic_Computational_Theory/AIR_Moments_Economy_Whitepaper.md) | Moments Fiat coordination economy |

---
## 👨‍🔬 Author

**Basil Korompilias**
*Independent Researcher*
*Common Governance Model Framework*

---
## 📚 Citation

```bibtex
@software{gyrogovernancesciencerepo,
title={Common Governance Model: Mathematical Physics Framework},
author={Korompilias, Basil},
year={2025},
doi={10.5281/zenodo.17521384},
url={https://github.com/gyrogovernance/science},
orcid={0009-0006-4967-1245}
}
```

**Paper (v1.2.4):** [10.5281/zenodo.17794470](https://doi.org/10.5281/zenodo.17794470)
**All versions:** [10.5281/zenodo.17521384](https://doi.org/10.5281/zenodo.17521384)

---
<div style="border: 1px solid #ccc; padding: 1em; font-size: 0.6em; background-color: #f9f9f9; border-radius: 6px; line-height: 1.5;">
<p><strong>🤖 AI Disclosure</strong></p>
<p>All software architecture, design, implementation, documentation, and evaluation frameworks in this project were authored and engineered by its Author.</p>
<p>Artificial intelligence was employed solely as a technical assistant, limited to code drafting, formatting, verification, and editorial services, always under direct human supervision.</p>
<p>All foundational ideas, design decisions, and conceptual frameworks originate from the Author.</p>
<p>Responsibility for the validity, coherence, and ethical direction of this project remains fully human.</p>
<p><strong>Acknowledgements:</strong><br>
This project benefited from AI language model services accessed through Cursor IDE, OpenAI (ChatGPT), Anthropic (Claude), Z.AI, XAI (Grok), Deepseek, Google (Gemini), Arena and Comparity.ai .</p>
</div>