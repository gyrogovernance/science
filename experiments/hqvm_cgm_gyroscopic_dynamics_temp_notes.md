# Gyroscopic Dynamics — working notes

Internal. One source of truth for this programme. The Finding is the public paper; this file is the working reading. Do not maintain a second “discovery log.” Tasks that need code or Lean live here until closed.

## Discipline

Do not re-derive owned certificates in Python or Lean. Cite pedigree, gravity, holonomy/precession, BH-universe, energy scales, and the kernel Lean theorems (`uniform_q_cover`, `chirality_step`, `byte_transport_certificate`, palindrome suite). New code only for questions this reading actually opens. New Lean only for identities that are new and exact.

## Anchors (owned elsewhere)

| Item | Owner |
| --- | --- |
| `Q_G = 4π`, `G_kernel = π/6`, `D = 24`, aperture `Δ`, `ρ`, `τ_G` | Gravity |
| Coalescence `K(a,b)`, Foguel–Ungar gyrogroup, `33/8192`, Wright implex | Pedigree + Lean |
| Shell binomial `1024 · C(6,k)` | Gravity / Group / Pedigree |
| Optical non-expansion, zero redshift-drift | BH Universe |
| Dual-pole / Thomas stack | Precession |
| `q` 4-to-1, `χ(step) = χ ⊕ q`, palindrome = chirality-neutral diagonal | Kernel / Pedigree Lean |

## What is actually new in this programme

1. **Skew product / lapse on the carrier.** In coordinates `(χ, u)` with `χ = u ⊕ v`, every instruction obeys `χ' = χ ⊕ q_b` and `u' = u ⊕ χ ⊕ ε_a`, checked on all 1,048,576 triples. Shape advances by the instruction alone; the hidden coordinate is driven by the current shape. That is the discrete mechanism that turns orientation into an internal clock.
2. **Physical reading of that mechanism.** Best matching becomes: same shape ⇒ only a hidden-coordinate difference remains, and that difference is removable exactly. Time is accumulated shape-driven motion of the hidden coordinate. Memory is the residue of that motion, made visible when lineages meet. Gravity reads the same charge population under aperture weights. Those readings are synthesis; the equations are the discovery.
3. **Two static ends of the step size.** Fibre momentarily static only at `χ ∈ {0, 0x3f}`; rest placement sits at the complement end. Same two ends reappear as boundaries of the gravitational / cosmological interval (cite aperture geometry; do not rebuild numerics).
4. **Cross-dimension checks.** Full fibre holonomy and byte-group transitivity hold for the family `d = 2…7`; the `σ`-coset character of the alphabet is the main `d`-dependent feature found so far. Treat genericity as constraint, not as a substitute for `d = 6` physics.

## False starts already corrected (do not revive)

- “Orientation gauge leaves chirality inert” as a new Machian result: identity of `Diag` and `σ` on `χ`. The old `frac used σ = 0` was a tie bug.
- “Fibre residual exact zero” as a sample miracle: forced by fibre-transitive holonomy once shapes match.
- χ conserved / many orbits under the byte group: false; one orbit, group order 8192.
- Fibre curvature / Chern reading of the extension: connection flat; extension splits.
- Promoting near-misses (`1/48` vs `Δ`, `Q_G/608`, `π/16` vs `δ_BU`) to evidence.

## The real gap (why the Finding still feels thin)

The carrier measurements are precise. The missing contribution is what those numbers **mean** in cosmology and physics, written as readings the way Pedigree notes do for meetings, route individuality, and gravity-as-ledger.

Examples that still need plain physical sentences, not more probes:

- `Δ` as residual opening of closure: what an observer reads as the tick of the energy ruler and the width of the space→time conversion zone.
- `τ_G` as refractive depth: why a count of shell-weighted charges becomes gravitational strength.
- `Q_G = 4π`: why solid-angle normalization is the step from discrete charge population to continuum flux.
- Diameter-2 word metric / saturation at depth 2 vs meetings at ~N: two timescales of mixing versus ancestry (Pedigree notes already have this; Gyroscopic Finding must inherit the reading, not re-census it).
- Earth as phase-centre, onion shells, non-expansion: already claimed in BH-universe / archive cosmology; this programme must **present** that chain as consequence of the lapse and the two static ends, not invent a second derivation in code.

Until those readings sit in the Finding with the same weight as the skew-product equations, the paper is still machinery-first.

## Code layout

One monolithic `hqvm_cgm_gyroscopic_dynamics.py` was premature. Corpus pattern is `*_common.py` plus numbered probes, with owned work cited. Next expansion should split only when a new physical question needs a probe; do not grow a second census of shells, `q`-covers, or palindrome facts.

## Lean

Skew-product / lapse / Diag-equivariance / flat fibre transport are exact finite statements and belong in `experiments_lean` once the Finding’s physical spine is stable. They were deferred earlier as “no new identity”; that was wrong for these four. Do not re-prove owned pedigree/kernel theorems.

## Standing comparison (Pedigree lesson)

`docs/Notes/25_Pedigree/1.md` vs `Analysis_Pedigree_Collapse.md`: the Finding holds the certificates; the notes hold what coalescence, route individuality, and gravity-as-ledger **mean**. Gyroscopic Dynamics needs the same split: Finding = defended physics spine; **this file** = working readings and open tasks. Public Finding must eventually absorb the readings, not leave them only here.

## Open tasks (working, not Finding cliffhangers)

1. Write the physical/cosmological meaning of `Δ`, `ρ`, `τ_G`, `Q_G`, static ends, and the two timescales into the Finding as affirmative readings (cite owned numerics).
2. Lean-certify the four new skew-product theorems.
3. Split or extend Python only when a new question appears; keep citations for owned censuses.
4. Wright-weighted sum vs `τ_G` stays a Pedigree research question (`§10.4` / pedigree notes). It is not a Gyroscopic Finding cliffhanger.

## Files

| Role | Path |
| --- | --- |
| Working notes (this file) | `experiments/hqvm_cgm_gyroscopic_dynamics_temp_notes.md` |
| Probe | `experiments/hqvm_cgm_gyroscopic_dynamics.py` |
| Results | `experiments/hqvm_cgm_gyroscopic_dynamics_results.txt` |
| Finding | `docs/Findings/Analysis_Gyroscopic_Dynamics.md` |
| Pedigree working notes | `experiments/cgm_pedigree_collapse_notes.md` |
| Pedigree meaning notes | `docs/Notes/25_Pedigree/1.md` |
| Your Shape Dynamics prompts / chat | `docs/Notes/26_Shape_Dynamics/1.md`, `2.md` |
| Landscape bibliography (supporting only) | `docs/Notes/26_Shape_Dynamics/bibliography.md` |
