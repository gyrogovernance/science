# Common Governance Model

## A Constitutional Analysis of Ancestry Conservation from Mathematical Physics to Information Theory and Artificial Intelligence

**Basil Korompilias** · 2026

---

## Table of Contents

- [Introduction](#introduction)
- [Epistemic Framework and Falsification](#epistemic-framework-and-falsification)
- [Materials and Methods](#materials-and-methods)
  - [A Finite Record and Its Pedigree](#a-finite-record-and-its-pedigree)
  - [Inherited Conservation](#inherited-conservation)
  - [The Logical Framework](#the-logical-framework)
  - [Interpretations of the Conditions](#interpretations-of-the-conditions)
- [Results](#results)
  - [Holonomy and the Aperture](#holonomy-and-the-aperture)
  - [The Fine-Structure Constant](#the-fine-structure-constant)
  - [Gravitational Structure: The Quantum Gravity Invariant](#gravitational-structure-the-quantum-gravity-invariant)
  - [Gravitational Coupling](#gravitational-coupling)
  - [The Transport and Action Constants](#the-transport-and-action-constants)
  - [Geometric Realization: Continuous Flows and the Minimal Algebra](#geometric-realization-continuous-flows-and-the-minimal-algebra)
- [Discussion](#discussion)
  - [Formal Assurance](#formal-assurance)
  - [Hilbert’s Sixth Problem](#hilberts-sixth-problem)
  - [Information Theory of the Kernel](#information-theory-of-the-kernel)
  - [Gyroscopic Instruments](#gyroscopic-instruments)
  - [Relationship to Alternative Frameworks](#relationship-to-alternative-frameworks)
  - [Extensions of the Structure](#extensions-of-the-structure)
  - [Limitations and Future Work](#limitations-and-future-work)
- [Conclusions](#conclusions)
- [Appendix A: Proof of Three-Dimensional Necessity](#appendix-a-proof-of-three-dimensional-necessity)
  - [Formal Lie Algebra Characterization](#formal-lie-algebra-characterization)
  - [Lemma A.0: BCH Depth-4 Closure](#lemma-a0-bch-depth-4-closure)
  - [Simplicity and Compactness Conditions](#simplicity-and-compactness-conditions)
  - [Lemma A.1: Rotational Degrees of Freedom (UNA)](#lemma-a1-rotational-degrees-of-freedom-una)
  - [Lemma A.2: Translational Degrees of Freedom (ONA)](#lemma-a2-translational-degrees-of-freedom-ona)
  - [Theorem A.1: Non-Existence for n ≠ 3](#theorem-a1-non-existence-for-n-neq-3)
  - [Corollary A.1: DOF Progression](#corollary-a1-dof-progression)
- [Appendix B: Holonomy Verification](#appendix-b-holonomy-verification)
  - [B.1 Calibration against the Thomas–Wigner standard](#b1-calibration-against-the-thomaswigner-standard)
  - [B.2 Independent reconstructions of δ_BU](#b2-independent-reconstructions-of-delta_bu)
  - [B.3 Palindromic conjugation](#b3-palindromic-conjugation)
  - [B.4 Defect identities](#b4-defect-identities)
- [Appendix C: Gravity Derivations](#appendix-c-gravity-derivations)
  - [C.1 The shell displacement invariant D = 24](#c1-the-shell-displacement-invariant-d--24)
  - [C.2 The refractive depth](#c2-the-refractive-depth)
  - [C.3 Exact vacuum solution and finite self-energy](#c3-exact-vacuum-solution-and-finite-self-energy)
- [Appendix D: The Yang–Mills Mass Gap on the Carrier](#appendix-d-the-yangmills-mass-gap-on-the-carrier)
  - [D.1 The carrier and the gauge-invariant sector](#d1-the-carrier-and-the-gauge-invariant-sector)
  - [D.2 The aperture floor and the negative witness](#d2-the-aperture-floor-and-the-negative-witness)
  - [D.3 The grade-two sector and the readout](#d3-the-grade-two-sector-and-the-readout)
  - [D.4 The continuum bridge](#d4-the-continuum-bridge)
- [Appendix E: A Concrete Realization of the Representation](#appendix-e-a-concrete-realization-of-the-representation)
  - [E.1 Algebra and state](#e1-algebra-and-state)
  - [E.2 The GNS triple](#e2-the-gns-triple)
  - [E.3 The L²(S²,dΩ) realization](#e3-the-l2s2domega-realization)
  - [E.4 Observables](#e4-observables)
- [Funding](#funding)
- [Competing Interests](#competing-interests)
- [Data Availability Statement](#data-availability-statement)
- [References](#references)

---

## Abstract

The Common Governance Model (CGM) is an axiomatic framework for fundamental physics and information science that derives spacetime, physical laws, and constants from the single requirement of ancestry conservation. Its core argument is that energy is inherited, requiring pedigree collapse and deductively defining a geometric, scale-agnostic sequence of eight states governing gyroscopic dynamics across domains ranging from nuclear, particle, and gravitational physics to organismal scaling, genetics, and computation.

On a medium with finitely many states the requirement becomes arithmetic, and the collisions of ancestral lines are counted exactly. Applied to continuous change, the requirement fixes how a system may move through its states. Two changes applied in one order and then in the other lead to the same final state by two different routes, and the record of the route survives in the final state. When the changes are changes of velocity, the two routes differ by a rotation, which is the Thomas rotation of special relativity. A system carried around a closed path comes back with a changed orientation, and the requirement that the record of the route survive preserves that orientation instead of erasing it. The requirement admits such a closed path only in three dimensions, which carry three rotations and three translations, so every other dimension of space is excluded.

Preserving path memory requires a balanced loop accumulating a nonzero net precession, while keeping prior states recoverable. The loop covers 97.93 percent of the maximum admissible rotation, leaving a 2.07 percent residual termed the aperture gap (Δ). This gap is the finest geometric granularity of physical measurement, setting the minimal interval required to distinguish a descendant state from its source. This same aperture gap (Δ) sets the scale of phenomena far from the electroweak regime. It places the energy of a nuclear isomer and the binding energy of the deuteron within the uncertainty of measurement, the lightest glueball of a pure gauge theory at 1.582GeV, the metabolic scaling of mammals within observed bounds, and the standard genetic code among 512 possible codes on the same finite medium.

On the finite carrier, causal propagation is bounded by a unit speed limit and a full cycle closes across both spinorial sheets, yielding the speed of light and the quantum of action under the transport and action identifications. Identifying that residual loop rotation as the electromagnetic U(1) phase yields the fine-structure constant α ≈ 0.0072997, within 319 parts per million of the measured value, while Newton’s constant G follows from the carrier and the measured electroweak scale to within 0.101 parts per million.

All its programs and analyses are computationally verified in Python and formally certified in Lean 4, running on the Holonomic Quantum Virtual Machine (hQVM), a reversible GF(2) finite-state architecture that serves as CGM’s native computational carrier. Computation proceeds through the geometric phases (holonomies) of closed SE(3) spinorial loops, the same holonomic structures that the quantum computing literature treats as a universal computational model [18](#ref-zanardi1999), [19](#ref-pachos2000). The same machine serves as both a research tool and an alignment kernel for AI systems.

**Keywords:** axiomatic physics; foundations of quantum mechanics; quantum gravity; holonomy; fine-structure constant; gravitational constant; gyrogroup theory; formal verification; holonomic quantum computation; information theory

---

<a id="introduction"></a>

## Introduction

Energy is conserved in every physical theory that has survived experiment, and no observation contradicts the principle at any scale yet tested. The Common Governance Model begins from this principle and determines what a system must satisfy for it to hold under change, because a quantity can remain constant only if the state that carries it remains connected to the states from which it came. A conserved quantity survives change only if the present state retains the past that produced it, and this retention is called *identity*, the recoverability in the state reached of the state departed from. It pairs identity with a second condition, *individuality*, the distinguishability of the outcomes of distinct operations, since a system in which every operation left the same record would hold nothing to recover. Their joint conservation under repeated operations is *ancestry conservation*, the single requirement of the model; the argument that energy is conserved through ancestry is its first result, and the sequence of eight states that the argument produces is shown in mechanical form in Figure [1a](#fig-gyroscope-pedigree). The conservation laws, the dimension of space and the values of the coupling constants all follow from this eight-state sequence instead of entering as independent inputs.

<a id="fig-gyroscope-pedigree"></a>

![Figure 1a](papers/CGM_2nd_Edition/assets/figure_1a_gyroscope_pedigree.jpeg)

**Figure 1a.** Gyroscope component associations and descendant pedigree topology. (A) The mechanical assignment of the four named conditions to the central axis, the rotor, the gimbal and the supporting frame, with the two poles held by the frame. (B) The descendant topology of one common ancestor and its root nodes, the pedigree on which ancestry is recorded.

A direction of descent must be distinguishable from its reverse before any ancestry can be recorded, since a relation that holds identically in both directions records no passage. Two reference points determine one separation and cannot make this distinction, whereas three points can be traversed in two cyclic orders that no choice of starting point converts into one another, and the choice between those orders is one binary degree of freedom. The least relation of descent that carries a direction therefore has three members, two contributors and one result, and the distinction between the positions of the two contributors is the origin of chirality. This relation is the assumption of the model, the *common source*, and it is the first of the eight states. Figure [1a](#fig-gyroscope-pedigree)B shows it as the common ancestor at the root of a pedigree whose branches descend to the root nodes, and Figure [1a](#fig-gyroscope-pedigree)A gives the four named conditions one mechanical description in the gyroscope, which the model permits because its terms make no reference to scale. The central axis carries the common source of directional distinction, since every other component turns about it and no motion of the axis itself is observed. The rotor carries non-absolute unity, since its spin supplies the three rotational degrees of freedom. The gimbal carries non-absolute opposition, since its translational freedom keeps the spin of the rotor comparable across orientations. The supporting frame carries balance, since it holds the two poles of the balanced configuration in one structure.

The common source is not observed directly, because an origin cannot appear within the distinctions it makes possible, so it is observed through what it excludes from the operations that descend from it. If the two orders in which two operations compose always agreed, every composite operation would collapse into one outcome and individuality would vanish with it, and the first lemma of the model therefore states that equality of the two orders is contingent. If the two orders always contradicted one another, no path would lead back to the origin and identity would vanish with it, and the second lemma therefore states that inequality of the two orders is contingent. The two lemmas are called *non-absolute unity* and *non-absolute opposition*. The first follows from the common source and the second from the first, and together they make individuality and identity jointly possible without making either necessary. The angles they contribute divide the horizon angle of the source in a right-isosceles partition,
<a id="eq-intro-angles"></a>

```
θ_CS = π/2, θ_UNA = θ_ONA = π/4,
```

where θ_CS is the horizon angle of the source and θ_UNA and θ_ONA are the angles of the two lemmas.

<a id="fig-angle-partition"></a>

![Figure 1b](papers/CGM_2nd_Edition/assets/figure_1b_angles_toroid_partitions.jpeg)

**Figure 1b.** Angle partition of the horizon. (A) The right-isosceles partition of the horizon angle into CS = π/2, UNA = π/4, and ONA = π/4. (B) The toroid of oriented triples on which the partition is drawn. (C) The three stage angles sum to π, occupying one hemisphere of the full solid angle 4π.

Once the two orders are contingent, composition remains open, and a sequence of operations must return to a settled state without erasing the record of the path that produced it. The first proposition of the model states that four alternating operations close the cycle in this way. Closure on its own would not be enough, because a settled state that has lost its history reconstructs nothing, so the second proposition states that the prior conditions are recoverable from the settled state. The first proposition follows from the first lemma and the second from the second, and their conjunction is *balance*, the fourth condition.

The eight states are complete once balance is read in both directions, with the balance condition appearing once as egress, the closure of an outcome, and once as ingress, the reconstruction of its history. The palindromic sequence

| outward | | | | returning | | | |
|---|---|---|---|---|---|---|---|
| source | unity | opposition | egress | ingress | opposition | unity | source |

places the two passes at its centre, and the difference between the outward and the returning reading of balance is the path memory.

When the transitions between states vary continuously, three operational consequences follow from the conditions, namely that the transitions are one-parameter unitary flows, that every state is reachable from the common source, and that the algebra the transitions generate is simple. Under these consequences the commutator of four alternating transitions has a Baker–Campbell–Hausdorff expansion whose vanishing determines a three-dimensional simple algebra with three rotational and three translational degrees of freedom, so the dimension of space is the solution of the balance condition and not an independent assumption. The resulting geometry is that of Einstein velocity addition, in which the failure of associativity is measured by a rotation called gyration, and a closed path returns to its starting point with a residual rotation, the *holonomy*, that records the path. Gravity is the continuous form of ancestry conservation under displacement, and a stationary bound configuration with kinetic energy T and potential energy V satisfies the virial condition
<a id="eq-intro-virial"></a>

```
2T + V = 0, T + V = -T,
```

so that its energy is finite and negative, and the rest-mass form of that result is E=mc².

The BU dual-pole loop leaves a residual, and the residual sets the scales of observation. The horizon is the complete solid angle, written Q_G, and the aperture is the smallest window that resolves it, written m_a, and the spinorial double cover, under which a rotation by 2π reverses the sign of a state and a rotation by 4π restores it, binds the two scales so that
<a id="eq-intro-scales"></a>

```
Q_G = 4π, m_a = 1/(2√(2π)), Q_G m_a² = 1/2.
```

The cycle closes to all but a fraction Δ of the aperture, and Δ is the resolution at which any prior is distinguished. The speed of light and the quantum of action follow from the same conditions under the transport and action identifications: the first is the maximal transport rate on the carrier, one record per step, and the second is the closure of the oriented cycle over both sheets, h = 2πħ. The residual abelian holonomy of the cycle is identified with the electromagnetic phase, which is an assumption of the model, and the coupling that follows from the identification is
<a id="eq-intro-alpha"></a>

```
α_0 = δ_BU⁴/(m_a),
```

where δ_BU is the dual-pole loop angle, the residual rotation left by the closed path from the boundary of the two lemmas through the two opposite balanced configurations, the poles, and back. Newton’s constant follows from the carrier and the measured electroweak scale, and its value lies within 0.101 parts per million of the CODATA value and inside the 22 ppm uncertainty of that value.

The eight states have an exact finite realization in the Holonomic Quantum Virtual Machine (hQVM), a reversible finite-state machine whose carrier holds every state as a pair of contributors and whose operation realizes the eight states in the palindromic order above, so that the step relation on the carrier realizes one descent and a run of the carrier realizes a pedigree. The carrier is the smallest two-sided medium on which identity and individuality occupy independent coordinates, and the finite consequences of the model are exact counts on it, of which the meeting of ancestral lines after a computable number of generations is one, with each meeting leaving a difference between the two routes that no later operation can alter. Beyond the assumption, the two lemmas and the two propositions, the model carries three further assumptions, in the electromagnetic identification, in the identification of the unit rate of transport with the speed of light and in the identification of the cycle closure with the quantum of action, and two measured anchors, the electroweak scale v and the Planck scale E_CS, and the extensions that apply the same eight states to nuclear, organismal and genetic data are developed in Section [5.6](#sec-extensions).

<a id="sec-epistemic"></a>

<a id="epistemic-framework-and-falsification"></a>

## Epistemic Framework and Falsification

A *Deductive* result follows from the foundational axiom together with the operational requirements and the identification assumptions stated with it, and its negation entails logical contradiction within the stated framework. A *Reading* pairs a derived dimensionless structure with a classification already established empirically; the classification is the input, so the exactness of the match is the evidential weight a Reading carries. An *Agreement* is a derived value with its measured counterpart and the fractional difference between them; the derivation carries its own Deductive status, and the label names the comparison. A *Programme* is a derivation whose steps are stated but whose independent validation is open.

The framework is falsifiable at four points. An alternative dimensionality that satisfies the operational requirements would refute the dimensional result. A non-abelian residual holonomy of the BU dual-pole loop would refute the electromagnetic identification. Experimental disagreement with the predicted α value or aperture ratio would refute the coupling. A lattice determination of the pure SU(2) glueball mass that excludes 1.582 GeV would refute the mass-gap readout.

> **Reproducibility Summary.** Every number in this paper is produced by code archived with the manuscript at [Zenodo](https://doi.org/10.5281/zenodo.17521384) [49](#ref-cgmsoftware2025) and in the public repository [github.com/gyrogovernance/science](https://github.com/gyrogovernance/science). The verification effort spans two languages. The Python layer holds 160 experiment scripts, 81 of them running directly on the finite machine, together covering 41 analyses and about 111,000 lines, and the machine itself carries 412 certified features across its test tiers. That layer establishes the foundational conditions by SMT search, constructs the Hilbert-space representation, enumerates the carrier exhaustively in exact integer arithmetic, and computes the gravitational, electroweak, nuclear, allometric, genomic, and gauge results together with their comparison against measured values. The Lean layer proves the exact claims that admit formal proof, 308 theorems and lemmas in about 3,350 lines across 14 modules against Mathlib, with the toolchain and library version pinned so the proofs are checkable independently of the Python computation. An axiom audit records the foundational assumptions each theorem depends on. Experiment outputs and proof dependencies accompany both layers.

<a id="materials-and-methods"></a>

## Materials and Methods

<a id="subsec-carrier"></a>

<a id="a-finite-record-and-its-pedigree"></a>

### A Finite Record and Its Pedigree

The assumption of the model is a relation of descent with two contributors and one result, and the finite medium realizes that relation directly. A state of the medium is a pair of configurations, and the two configurations are the two contributors of one descent. Neither is the past of the other, since both enter the same act, and exchanging them produces a different result, which is the chirality of the relation. A descent draws on both contributors and produces a new pair, and the repetition of that act is a pedigree, the ancestry of a physical state. The dimensional proof of Appendix A fixes the six coordinates of a rigid configuration as three rotational and three translational. The least finite realization encodes each configuration in six bits, so a pair of frames holds 4096 distinct configurations. This encoding is the minimal finite realization used for exact enumeration; the physical content is the six-coordinate relation, and the finite capacity of the realization is the condition that forces ancestry to compress.

Encoding that frame in bits is a representation choice. The elementary operation is a single eight-bit word, called a byte, and six of its bits carry the state, one bit for each oriented dipole pair. A state bit therefore flips one pair, and a twelve-bit face is six pairs of two oriented sides. Six of the twelve bits are free in a reachable face and the other six are tied by the phase that selects the double cover, so a face takes 64 reachable values. Two faces therefore give 64 × 64 = 4096 reachable states, and each state is one pair of contributors. The carrier is the set of pairs. The relation is the one that a pair of chromosomes realizes in a living cell, where two contributors make one individual and the individual carries both. The medium differs from the cell in one respect. A descent produces a new pair that holds the combination of the two contributors in full, whereas a gamete carries one half of the pair it came from.

A step consists of three acts in a fixed order. The active face is mutated by the six state bits the byte carries, the two faces are exchanged under the phase the byte selects, and the mutated content is written to the retained face. Written A for the active face, B for the retained one and inv for the phase-dependent inversion, the step is A ↦ A ⊕ μ, then A' = B ⊕ inv_a and B' = A ⊕ μ ⊕ inv_b, where μ is the displacement the byte encodes. Each face of the new pair is formed from both faces of the old pair, so the step realizes one descent, the byte is its encoding, and a run of the carrier realizes a pedigree. Mutation and exchange do not commute, and that irreversibility is the finite form of the arrow the step carries.

Ancestry conservation holds for an operation only if the operation preserves both properties at once. Neither can be dropped: with identity lost, no displacement could be attributed to anything, and with individuality lost the origin could not be observed, because nothing would remain against which to observe it.

**Definition 3.1** (Record and carrier). A *record* is an ordered pair (u,v) of coordinates drawn from a finite abelian group of exponent two. A *carrier* Γ is a set of records closed under the exchange
```
u' = v ⊕ ε_a, v' = u ⊕ μ ⊕ ε_b,
```

where μ is a reference displacement, ε_a and ε_b are offsets each either zero or all coordinates set, and ⊕ is addition in the group, which on the carrier is bitwise exclusive or.

**Remark 3.2** (Notation). The carrier is written Γ, and Ω denotes the cyclic GNS vector. A state is a pair of twelve-bit faces, so the register holds 24 bits and at most 2¹² states are reachable.

**Definition 3.3** (Ancestry conservation). A carrier *conserves ancestry* when two requirements hold for every operation it admits. *Identity*: the reference from which a state departed remains recoverable from the state reached. *Individuality*: distinct operations produce distinguishable outcomes.

**Definition 3.4** (Oriented triple). An *orientation* of a finite set of points is a cyclic order of three of them, taken up to the choice of starting point. Let T(n) be the number of oriented triples on n points.

**Lemma 3.5**. T(n) = 2C(n,3), so T(2) = 0 and T(3) = 2.

**Proof.** Each unordered triple admits exactly two cyclic orders, mirror images of each other, and there are C(n,3) triples. □

Three points are therefore the least references on which two inequivalent traversal directions exist, and choosing one is a single binary degree of freedom. A descent relation that carries such a direction has three members, two contributors and one result, and exchanging the contributors replaces one cyclic order by the other. This is the minimal oriented structure, and it is the unit from which the pedigree is built. Each individual has two distinguishable contributors, and the distinction between their positions is the genealogical form of chirality.

**Definition 3.6** (Pedigree). A *pedigree* is the repeated application of the three-member descent relation, with two contributors and one result at each generation. A pedigree of depth g has 2^g ancestral positions.

**Proposition 3.7** (Conjugate product). The reachable set of the carrier factorizes as
```
Γ = U × W, |U| = |W| = 64, |Γ| = |H|² = 4096,
```

where H is the 64-state horizon. Exhaustive enumeration of the byte transitions verifies the factorization.

The product is the mathematical form of the two requirements, with identity carried by one conjugate factor and individuality by the other, and a carrier in which both acted on the same coordinate could not satisfy both. The factor H is the 64-state horizon, the boundary set from which the reachable states are counted, and the identity |Γ| = |H|² is the discrete holographic relation of the construction, since the bulk count is the square of the boundary count. The same relation appears as the counting identity that every carrier state is reached from a horizon state by exactly four bytes, so 64 × 256 = 4 × 4096, and as the entropy identity ln|Γ| = 2 ln|H|, which is the two-pass form of the holonomy derived in Section [4.1](#subsec-holonomy-aperture).

The 24-bit record holds the geometry of the pair and not its spinorial phase. From any fixed state the 256 bytes produce 128 distinct next states, each twice, and the two bytes that share a next state are a shadow pair, a pair whose members differ only in the phase the instruction selects. The retained face together with the instruction that produced it resolves the pair, and that map is a bijection on the alphabet. A face count of 64 is therefore the geometric half of a spinorial 128, which is the double cover of the rotation group acting on the record.

**Definition 3.8** (Chirality, shell and shape). For a record (u,v) the *shape* is χ = u ⊕ v, the *shell* is wt(χ), the Hamming weight of the six-bit chirality word, and the *placement* is the first face u.

**Proposition 3.9** (Shell census). The carrier partitions into seven shells with |Shell_k| = 64 C(6,k) states, giving 64, 384, 960, 1280, 960, 384, 64, which sums to 4096 and is symmetric about shell 3.

**Proof.** For each of the C(6,k) chirality words of weight k there are 64 placements, one for each value of the first face. □

<a id="fig-finite-carrier"></a>

![Figure 2](papers/CGM_2nd_Edition/assets/figure_2_finite_carrier.jpeg)

**Figure 2.** Seven-shell census of the finite carrier. (A) The state count |Shell_k| = 64C(6,k) of each shell, symmetric about shell 3. (B) The two horizon shells with 64 states each and the bulk shells 1 through 5 with the remaining 3968 states.

Shell 0 is the equality horizon, where the faces agree in every coordinate and chirality is zero. Shell 6 is the complement horizon, where they differ in every coordinate and chirality is maximal, and it contains the rest state 0xAAA555. The two are the two horizon shells, each of 64 states, and shells 1 through 5 are the bulk, which holds the remaining 3968 states.

The poles are also the fixed structure of the gate algebra, the algebra of byte operations that preserve the two horizon shells. Exactly four bytes preserve the horizons, 0xAA and 0x54 acting as the pure swap S and 0xD5 and 0x2B acting as the complement-swap C, while the global inversion F requires two steps. They generate {id, S, C, F} ≅ (Z/2)², every nontrivial element is an involution, S fixes the equality horizon pointwise and C fixes the complement horizon pointwise, and no nontrivial element fixes a bulk state. The 32 orbits of size two on each horizon and the 992 orbits of size four in the bulk cover all 4096 states.

**Theorem 3.10** (Coalescence bound). On a carrier with N states, every pedigree of depth g > log_2 N has two ancestral positions occupied by the same state.

**Proof.** The pedigree has 2^g positions and 2^g > N, so an injective assignment of positions to states is impossible. □

At N = 4096 = 2¹² the latest repetition-free depth is 12, while repetition ordinarily appears near the birthday scale (1/2)log_2 N = 6. The finite statements of this section are also machine-certified in Lean under an audited axiom set.

**Theorem 3.11** (Expected first-meeting time). Two lineages start at distinct states and receive an independent uniformly distributed byte at each generation. Let H be the set of differences two independent bytes can add in one generation, let S be the linear map on differences induced by a common byte, and put M = |H|, J = |H ∩ S(H)| and N = M²/J. Then, with C = S(H)∖{0} and O = K∖ S(H) for K = H + S(H),
```
E[T | C] = N, E[T | O] = N + M/J,
```

and for uniform distinct starting states
```
E[T] = N + ((N-M)M)/((N-1)J).
```

For the full alphabet M = 128 and J = 4, giving E[T] = 16900096/4095 = 4127.007570.

**Proposition 3.12** (Skew product). In shape and placement coordinates the exchange is
```
χ' = χ ⊕ q_b, u' = u ⊕ χ ⊕ ε_a, q_b = μ ⊕ ε_a ⊕ ε_b.
```

The shape evolves autonomously, and the placement advances by the current shape. The shape is the lapse of the record, in the sense that it sets the rate at which the placement advances, and the accumulated placement difference is the clock.

**Proof.** χ' = u' ⊕ v' = (v ⊕ ε_a) ⊕ (u ⊕ μ ⊕ ε_b) = χ ⊕ q_b, and u' = v ⊕ ε_a = u ⊕ χ ⊕ ε_a. □

A common shift w of both faces sends (u,v) to (u ⊕ w, v ⊕ w) and leaves χ invariant, so the shape is what survives every change of placement, and the diagonal subgroup of common shifts is the finite counterpart of the gauge freedom removed by best matching.

Coalescence, the collision of two ancestral lines, makes the counting dynamical. Two lineages that occupy distinct states must receive different bytes to meet, because an invertible common map carries a nonzero difference to a nonzero difference and identical histories preserve every separation. When two lineages do meet, the two routes between the common ancestor and the common descendant form a closed path, and the closed path carries a group element that no later operation can alter.

<a id="prop-route-difference"></a>

**Proposition 3.13** (Route difference). Let T_a denote the carrier map of byte a and let q : {0,...,255} → GF(2)⁶ be the chirality-word assignment of the byte alphabet. For any two bytes a and b, the commutator of the two routes is the central diagonal translation
```
K(a,b) = T_a T_b T_a⁻¹ T_b⁻¹ = (d, d), d = q(a) ⊕ q(b),
```

which is independent of the state at which the routes begin, commutes with every element of the byte group G = (GF(2)⁶ × GF(2)⁶) ⋊ C_2, and is the identity exactly when q(a) = q(b). The map q has equal fibres of size four over the 64 chirality words, so d is uniformly distributed over the 64 diagonal translations when a and b are drawn independently; the number of ordered pairs with wt(d) = k is exactly 1024C(6,k), and Pr[d ≠ 0] = 63/64.

**Proof.** Direct computation on the carrier: composing the two orders and cancelling T_a⁻¹T_a leaves the translation that adds q(a) ⊕ q(b) to both faces, which commutes with every translation and is fixed by the face exchange, hence is central in G. The fibre statement follows from the byte-to-word assignment: each of the 64 words is the image of exactly four bytes, so each difference d occurs for exactly 256 × 4 = 1024 ordered pairs, and counting pairs by Hamming weight gives 1024C(6,k) of 65536 pairs. □

The exchange of the two contributors is the remaining local datum, and on the carrier it is the exchange of the two faces, since the faces are the two contributors of the descent. Face exchange σ(u,v) = (v,u) is an involution that permutes the contributor positions. It is not central, so its effect depends on the operations surrounding the event, whereas the route difference K(a,b) is central and observer-independent. A coalescence event is therefore described by an invariant magnitude and a relative orientation, the finite form of the division between holonomy angle and holonomy axis derived continuously in Section [4.1](#subsec-holonomy-aperture). The twisted-subgroup composition on the translations, with transversal B = {T(p)σ^(f(p))} and f(x,y) = 0 when x = y, makes this a gyrogroup law on the 4096 states. Gyrocommutativity holds exhaustively, and gyr[x,y] = σ exactly when q(a) ≠ q(b), which is exactly when the route difference is nontrivial. Exactly four bytes carry q = 0 (0x2B, 0x54, 0xAA, 0xD5) and are the orientation-free operations of the alphabet. The byte 0xAA is the reference word of the alphabet, and the intron of any other byte is its exclusive-or difference from that reference word, b ⊕ 0xAA, which separates the two boundary bits that select the phase from the six payload bits that carry the displacement.

<a id="inherited-conservation"></a>

### Inherited Conservation

Energy conservation is usually taken as a postulate. In the present account it is inherited from the single requirement of ancestry conservation, which holds when both properties are preserved, and the inheritance is visible on the finite carrier.

Restricting the byte alphabet is the test. If a subset A of the alphabet is admitted, the reachable set from the rest anchor is a product of two factors whose common cardinality is 2^(r(A)), where r(A) is the transport rank of A, the dimension of the subspace of the six-bit transport space spanned by the words the admitted bytes carry. The rest anchor is the configuration at which the machine rests, the complement horizon state from which reachability is counted. The cluster size is therefore
```
|Reach(A)| = (2^(r(A)))².
```

This is a percolation problem, the branch of probability that determines how much of a structured space remains connected when its links are removed at random, and here the answer is exact. The theorem holds for every fiber-complete restriction, verified for chirality dimensions one through eight, so partial access reduces the carrier by lowering the rank and not by breaking the product. Ancestry survives restriction in the exact sense that the reachable set remains the square of a surviving root, the root being the transport subspace that remains after the restriction, and full connectivity returns when the rank returns to six and odd-parity transport is available. Percolation measures how much ancestry a carrier can still conserve, and the answer is exact.

The same balance condition also sets the energy of a bound configuration. With I = ∫ ρ_m r² d³x the second moment of the mass distribution and p the isotropic pressure, the second derivative of the moment is
```
(1/2) d²I/dt² = 2T + V + 3∫ p d³x.
```

Operational closure sets the shell displacement over every cycle to the invariant D = 24 (Appendix C.1), computed across all 64 mass configurations, and bounded spread is the continuum form of that closure. For a stationary bound configuration the left side vanishes, and with the pressure contribution carried in the stress budget the virial condition follows,
```
2T + V = 0.
```

The total energy T + V = -T is finite and negative, because gravitational binding holds the momentum of the configuration at zero. A configuration that dispersed without bound would fail memory reconstruction, so the bound state and its energy follow from the balance condition.

The two forms are one statement. Percolation counts which routes remain available when the alphabet is cut, and the virial condition counts what holds a configuration together when the alphabet is full. Each is the preservation of ancestry read at the scale where it can be counted.

<a id="fig-reachability-scaling"></a>

![Figure 3](papers/CGM_2nd_Edition/assets/figure_3_reachability_scaling.jpeg)

**Figure 3.** Reachability scaling with transport rank. (A) The reachable count |Reach(A)| = (2^(r(A)))² against the transport rank r(A), a line of slope two on a logarithmic scale. (B) The exact reachable counts for every rank, from one state at rank zero to the full carrier at rank six. (C) The parity condition, since even-weight transport has rank five and full reachability requires rank-six transport with odd-parity access.

<a id="sec-modal-logic"></a>

<a id="the-logical-framework"></a>

### The Logical Framework

<a id="logical-language"></a>

#### Logical Language

The Common Governance Model is formalized as a propositional modal logic with two primitive modal operators representing recursive operational transitions.

**Primitive symbols:**

- A propositional constant: S (the horizon constant, a designated propositional constant in the modal language[^1])

- Logical connectives: ¬ (negation), → (material implication)

- Modal operators: [L], [R] (left transition, right transition)

**Defined symbols:**

- Conjunction: φ ∧ ψ := ¬(φ → ¬ψ)

- Disjunction: φ ∨ ψ := ¬φ → ψ

- Biconditional: φ ↔ ψ := (φ → ψ) ∧ (ψ → φ)

- Dual modalities: ⟨L⟩φ := ¬[L]¬φ and ⟨R⟩φ := ¬[R]¬φ

- Joint necessity: □φ := [L]φ ∧ [R]φ

- Joint possibility: ◇φ := ⟨L⟩φ ∨ ⟨R⟩φ

The expression [L]φ means “φ holds after a left transition.” The expression [R]φ means “φ holds after a right transition.” The expression □φ means “φ holds after both transitions.”

The symbol S denotes the designated propositional constant that anchors the horizon worlds. When this constant is realized in the Hilbert-space representation its expectation value equals the scalar horizon invariant Q_G = 4π (Section [4.3](#subsec-qg-invariant)), and the scalar quantity is written Q_G throughout.

**Modal depth:** The depth of a formula is its modal nesting length. For instance, [L][R]S has depth two, since it contains two nested modal operators, while [L][R][L][R]S has depth four. The depth is the level at which the conditions of the model are stated: depth-two operations are contingent, which is the content of non-absolute unity and non-absolute opposition, and depth-four operations are closed, which is the content of universal balance.

**Notation:** Approximations are quoted to the number of figures that identifies them, and derived values are quoted at the precision at which they are computed.

<a id="base-logical-axioms"></a>

#### Base Logical Axioms

The system is built on the modal logic K with standard propositional and modal axioms.

**Propositional axioms:**

- (A1) φ → (ψ → φ)

- (A2) (φ → (ψ → χ)) → ((φ → ψ) → (φ → χ))

- (A3) (¬ψ → ¬φ) → ((¬ψ → φ) → ψ)

These three axioms, together with modus ponens, constitute a complete axiomatization of classical propositional logic.

**Modal axioms (for each k ∈ {L, R}):**

- (K_k) [k](φ → ψ) → ([k]φ → [k]ψ)

**Conjunction axioms:**

- (C-Elim-1) (φ ∧ ψ) → φ

- (C-Elim-2) (φ ∧ ψ) → ψ

**Rules of inference:**

- Modus Ponens (MP): From φ and φ → ψ, infer ψ

- Necessitation (Nec_k): From φ, infer [k]φ (for k ∈ {L, R})

The necessitation rule applies only to theorems of the system, never to arbitrary assumptions, ensuring soundness [10](#ref-chellas1980).

<a id="core-definitions"></a>

#### Core Definitions

Four structural properties are required by the Common Governance Model, each stated relative to the horizon constant S.

**Definition 3.14** (Unity).
```
U := [L]S ↔ [R]S
```

Unity holds when left and right transitions yield equivalent results at the horizon constant.

**Definition 3.15** (Two-step Equality).
```
E := [L][R]S ↔ [R][L]S
```

Two-step equality holds when depth-two modal compositions commute at the horizon constant.

**Definition 3.16** (Opposition).
```
O := [L][R]S ↔ ¬[R][L]S
```

Opposition holds when depth-two modal compositions yield contradictory results at the horizon constant.

**Definition 3.17** (Balance).
```
B := [L][R][L][R]S ↔ [R][L][R][L]S
```

Balance holds when depth-four modal compositions commute at the horizon constant.

**Definition 3.18** (Absoluteness).
```
Abs(φ) := □φ
NonAbs(φ) := ¬□φ
```

where □φ is defined as [L]φ ∧ [R]φ.

The word “absolute” denotes invariance of a proposition under both transitions, so that □φ holds. The modal operators [L] and [R] remain distinct.

<a id="cgm-foundation"></a>

#### CGM Foundation

The framework rests on five foundational conditions, namely one assumption (CS), two lemmas (UNA, ONA), and two propositions (BU-Egress, BU-Ingress). The four named conditions of the sequential form are recovered by combining the two passes, BU-Egress and BU-Ingress, into the single condition BU. For independence analysis in the core modal system all five are treated as primitives, and in the operational regime the continuous flows, reachability from S, and simple Lie closure allow UNA and ONA to be obtained from CS. The conjunction of BU-Egress and BU-Ingress defines universal balance.

<a id="ass-cs"></a>

**Assumption 3.19** (CS: The Source is Common).
```
S → ([R]S ↔ S ∧ ¬([L]S ↔ S))
```

<a id="lem-una"></a>

**Lemma 3.20** (UNA: Unity is Non-Absolute). Depth-two equality is contingent:
```
S → ¬□ E where E := [L][R]S ↔ [R][L]S
```

<a id="lem-ona"></a>

**Lemma 3.21** (ONA: Opposition is Non-Absolute). Depth-two inequality is contingent:
```
S → ¬□¬ E
```

<a id="prop-buegress"></a>

**Proposition 3.22** (BU-Egress: Depth-Four Closure). Depth-four balance is invariant:
```
S → □ B where B := [L][R][L][R]S ↔ [R][L][R][L]S
```

<a id="prop-buingress"></a>

**Proposition 3.23** (BU-Ingress: Memory Reconstruction). Balance implies reconstruction of prior conditions:
```
S → (□ B → ([R]S ↔ S ∧ ¬([L]S ↔ S) ∧ ¬□ E ∧ ¬□¬ E))
```

<a id="def-bu"></a>

**Definition 3.24** (BU: Dual Balance). Universal balance is the conjunction of BU-Egress and BU-Ingress:
```
BU := (BU-Egress ∧ BU-Ingress)
```

where BU-Ingress (Proposition [3.23](#prop-buingress)) is also referred to as the Memory property: balance implies reconstruction of all prior conditions (CS, UNA, ONA).

The two passes carry distinct roles and they are ordered. BU-Egress is the pass that closes the observable configuration and settles its outcome. BU-Ingress is the pass that reconstructs the prior conditions from the record the closure leaves. Egress comes first, because a record must be closed before it can be recovered, and Ingress depends on the closure Egress establishes. Closure without reconstruction asserts an outcome that nothing can account for, and reconstruction without closure reconstructs a history that was never settled. The pair is the depth-four form of the same identity and individuality that stands at depth two.

**Remark 3.25** (Minimal Presentation). The system has two equivalent minimal presentations, with one postulating all five conditions {CS, UNA, ONA, BU-Egress, BU-Ingress} and the other postulating {CS, UNA, ONA, BU-Egress} and deriving BU-Ingress. The first presentation is used throughout. With the forced operational requirements of continuous flows and Lie-algebraic simplicity, CS entails UNA and ONA. Independence statements refer to the core modal system, and entailments that hold only under these operational requirements are marked as such. Consistency is established via Kripke semantics on a three-world frame.

**Remark 3.26** (CS as Foundational Axiom). While all five conditions are treated as primitives for modal verification, CS carries foundational status, since it establishes the chiral reference from which the others obtain necessity. The four additional conditions (UNA, ONA, BU-Egress, BU-Ingress) specify CS at increasing modal depths. In operational implementations with continuous flows they follow from CS, and their independence in the modal layer belongs to the verification formalism.

**Logical verification.** The five conditions are mutually consistent, with a three-world Kripke frame demonstrating simultaneous satisfiability. Independence is verified via Z3 SMT search: each constraint admits counterexample frames falsifying it while preserving the others. The Z3 verification script is archived in the repository [26](#ref-axioms2025). Completeness follows from Sahlqvist correspondence for BU-Egress [13](#ref-sahlqvist1975) combined with Jónsson–Tarski representation [15](#ref-jonsson1951). This establishes the conditions as a canonical axiomatization within standard modal logic. The modal layer treats all five as primitives, and in the operational regime of Section [3.3.5](#subsec-operational-req) with continuous flows, CS entails UNA and ONA while supporting depth-four balance.

<a id="subsec-operational-req"></a>

<a id="operational-requirements"></a>

#### Operational Requirements

When modal operators are implemented as one-parameter unitary flows, three operational requirements ensure coherence in the continuous setting:

**Unitarity (Lemma [3.27](#lem-unitarity)):** Continuous one-parameter groups guarantee uniform validity of □ B across parameter neighborhoods.

**Generatedness (Lemma [3.28](#lem-generatedness)):** All states must be reachable from S-worlds via L,R transitions.

**Simplicity (Lemma [3.29](#lem-simplicity)):** The generated Lie algebra remains simple, excluding decompositions such as su(2)⊕su(2).

These requirements follow from imposing the modal conditions on continuous flows; all subsequent dimensional results derive from them.

<a id="lem-unitarity"></a>

**Lemma 3.27** (Unitarity via Uniform Balance). If Proposition [3.22](#prop-buegress) (BU-Egress, □ B) holds uniformly in a parameter neighborhood, then operational coherence in the continuous regime is expressed by transitions that form continuous one-parameter groups.

**Proof.** For □ B to hold at S-worlds, the depth-4 commutator must vanish across all accessible worlds. In the operational regime, accessibility from S forms orbits {U_L(t)U_R(t')⋯|Ω⟩ : t,t' ∈ params}. Uniform validity requires the property to hold for all parameter values in a neighborhood. Discrete-only transitions cannot satisfy this uniformly (see fibered 2D counterexample, Appendix A, Lemma A.1.2: discrete support violates continuity). Operational coherence in this setting is achieved through continuous transitions, forming one-parameter groups U_k(t) = e^(itX_k) with X_k skew-adjoint (ensuring unitarity). □

<a id="lem-generatedness"></a>

**Lemma 3.28** (Generatedness from Common Source). Under Assumption [3.19](#ass-cs) (“The Source is Common”) all structure traces to the horizon constant S, which implies generatedness: every world is reachable from S-worlds via transitions L, R.

**Proof.** The statement is formally expressible in the modal μ-calculus as
```
μX. (S ∨ ⟨L⟩X ∨ ⟨R⟩X).
```

This is the standard modal μ-calculus formulation [14](#ref-bradfield2007). If a world w were unreachable from S-worlds, it would constitute independent structure not traceable to the common source, violating Assumption [3.19](#ass-cs). □

<a id="lem-simplicity"></a>

**Lemma 3.29** (Simplicity from Memory Reconstruction). Proposition [3.23](#prop-buingress) (BU-Ingress) states that the balanced state reconstructs all prior conditions (CS, UNA, ONA), and the Lie algebra generated by X and Y is therefore simple, with no nontrivial ideals.

**Proof.** If the algebra decomposed as g = g_1 ⊕ g_2, the GNS representation would split into invariant subspaces, preventing a single cyclic vector |Ω⟩ from reconstructing both independent factors. Memory reconstruction from the balanced state involves recoverability via the cyclic vector, yielding simplicity (detailed proof: Corollary A.3, Appendix A). □

Thus the continuous-flow, reachability, and simple-closure conditions serve as operational consequences of modal necessities in this interpretation, proved as Lemmas [3.27](#lem-unitarity), [3.28](#lem-generatedness), and [3.29](#lem-simplicity).

**Depth-four order.** The depth-four alternation is analyzed in Lemma A.0 (Appendix A): the S-sector condition forces the antisymmetric Lie polynomials to vanish, and the sl(2) relations follow under UNA.

**Operational semantics of □ in the unitary regime.** When [L],[R] are realized as one-parameter unitary flows U_L(t) = e^(itX), U_R(t) = e^(itY), we interpret □φ (at S) as a uniform neighborhood statement on the S-sector: there exists δ>0 such that for all |t|<δ the S-projected instance of φ holds. In Kripke semantics [11](#ref-kripke1963), □ B at S means B holds at all accessible worlds from S-worlds; in the unitary representation those accessible worlds form a continuous manifold parametrized by (t,t',...), so modal necessity translates to uniform validity in a parameter neighborhood. In particular,
```
□ B at S ⟺ ∃ δ>0: ∀ |t|<δ,
P_S(U_L(t)U_R(t)U_L(t)U_R(t) - U_R(t)U_L(t)U_R(t)U_L(t))|Ω⟩=0.
```

By the BCH expansion this is equivalent to the generator conditions used in Appendix A. This definition makes explicit how modal necessity lifts to uniform small-t equality in the operational regime. Depth four is the minimal modal level at which the BCH antisymmetry can cancel while preserving depth-two contingency (Appendix A, Lemma A.1).

**Order of derivation.** The derivation runs from the modal axioms through the operational requirements of Section [3.3.5](#subsec-operational-req), the BCH analysis of Lemma A.0, and the explicit Hilbert model. Alternatives (n=2,4,≥ 5) are excluded as they arise (Appendix A and Appendix E).

**Formal Lie-series semantics (BCH/Dynkin).** The working setting is the completed free Lie algebra L̂(X,Y) of formal Lie series in two non-commuting symbols, with no inner product and no skew-adjointness assumed. Formal exponentials are power series, so no convergence or finite dimension is required, and the BCH formula exists there as a formal series in nested commutators. The modal operators [L] and [R] are assigned the formal exponentials exp(X) and exp(Y), BU-Egress is imposed as a formal identity, and the two sides are compared by BCH/Dynkin expansion. The derivation therefore precedes the representation: it reaches sl(2) algebraically, and the representation stage then selects the compact real form su(2) on L²(S²) with Q_G = 4π.

<a id="interpretations-of-the-conditions"></a>

### Interpretations of the Conditions

<a id="the-common-source-cs"></a>

#### The Common Source (CS)

The axiom “The Source is Common” (Assumption [3.19](#ass-cs)) states that all phenomena are traceable to a single origin. That origin is reached only through its lemmas, since a source cannot appear within the distinctions it makes possible, and those lemmas are the conditions any structure descended from it satisfies.

The two lemmas then name the capacities the source cannot be observed to lack. Under non-absolute unity, operations produce distinguishable outcomes, which is individuality. Under non-absolute opposition, opposed displacements remain comparable and traceable to one origin, which is identity. Individuality is the rotational capacity, the differentiation of a configuration from every other, and identity is the translational capacity, the return of a configuration to a shared reference.

Common origination is operational, in the sense that the common source appears as the cyclical accumulation of action through shared interactions, which are dynamics, forces, relativity and fields. That accumulation produces curvature, the geometric phase, and curvature defines space and time within a self-referential condition that is matter. Measurement is the projection that distinguishes orthogonal states and turns reference into inference.

The object domain of inference is physical reality itself, expressed as semantic weighting through projection, and each perspective defines measurable roles set by the quantum gravity invariant Q_G = 4π (Section [4.3](#subsec-qg-invariant)). This geometric and topological necessity defines cause and effect as recursive unfolding, since the origin point of observation cannot observe itself, only its consequences.

<a id="unity-non-absolute-una"></a>

#### Unity Non-Absolute (UNA)

Non-absolute unity (Lemma [3.20](#lem-una)) is the first minimal necessity for indirect observation of a common source. Absolute unity would make individuality impossible, since perfect homogeneity would allow no distinction between origin and structure and no operation could produce a distinguishable outcome. Non-absolute unity therefore secures **individuality**, the freedom of a configuration to be distinguished from every other and to displace itself relative to them.

In gyrogroup terms (Section [4.6.1](#subsec-gyrogroup)) both left and right gyrations become active, producing distinguishable trajectories that still emanate from the horizon constant.

<a id="opposition-non-absolute-ona"></a>

#### Opposition Non-Absolute (ONA)

Non-absolute opposition (Lemma [3.21](#lem-ona)) is the first minimal necessity for direct observation of non-absolute unity and the second condition for indirect observation of a common source. Absolute opposition would also make identity impossible, since perfect contradiction would allow no path to be related back to the origin and nothing could persist as itself. Non-absolute opposition therefore secures **identity**, the freedom of a configuration to remain the same configuration under the operations that carry it.

The bi-gyrogroup structure captured in Table [1](#tab-gyro-states) mediates opposition while keeping it bounded by the horizon constant. Logical necessity and operational recurrence are therefore aligned.

<a id="balance-bu"></a>

#### Balance (BU)

Balance (Definition [3.24](#def-bu)) is the universal outcome of non-absoluteness in unity and opposition, and it produces the observer-observed duality. Perfect imbalance would make individuality and identity unsatisfiable together, since the memory of inferred information would have no reason to acquire substance and structure at all. Balance is therefore the condition under which individuality and identity remain simultaneously satisfiable, and its mass-energy form is the virial identity. Its two passes are the closure of an outcome and the reconstruction of the history that produced it.

Depth-four order and memory reconstruction (Propositions [3.22](#prop-buegress)–[3.23](#prop-buingress)) imply that recursive operations recover their origin while maintaining commutative balance. Integrity of intelligence is the traceable coherence of inference across time: the future state preserves the information required to reconstitute past distinctions without collapsing them.

<a id="temporal-structure-and-measurement"></a>

#### Temporal Structure and Measurement

The conditions form a dependency structure rather than a temporal sequence. CS establishes the reference frame from which all distinctions emerge, and it is observed only through UNA and ONA. UNA and ONA operate at depth two, introducing contingent variation while preventing both homogeneous collapse and absolute contradiction, so individuality and identity are jointly possible. BU operates at depth four, where Egress achieves closure through forward projection and Ingress reconstructs prior conditions through backward recovery, embodying the observer-observed duality.

Time emerges as the logical ordering of constraint satisfaction, since balanced closure requires non-absolute distinctions, and those distinctions require a traceable common source. Attempts to reverse these dependencies lead to contradiction, yielding the arrow of time as an intrinsic feature of operational coherence.

<a id="sec-results"></a>

<a id="results"></a>

## Results

<a id="subsec-holonomy-aperture"></a>

<a id="holonomy-and-the-aperture"></a>

### Holonomy and the Aperture

A closed path leaves a residual rotation, and that residual sets the scale at which any prior can be resolved. When a frame is transported around a closed path in a curved space, it returns to its starting point with its orientation changed, and the rotation that measures the change is the *holonomy* of the path. The conditions of the model leave room for such a residual. Because the two orders of composition are contingent at depth two, two routes to the same end state can differ in what they carry, non-absolute opposition keeps those routes inside one geometry in which they can be compared, and depth-four balance closes the state while leaving the transport operator unequal to the identity. The state is settled and the path that produced it is still recorded, and that record is the carrier of path memory. The *aperture gap* is the residual measured as a fraction of the aperture amplitude.

Each condition contributes one dimensionless threshold to the closed path, and the thresholds are fixed before any path is composed. The common source fixes the chirality threshold s_p = π/2, which is the residual angle left to the source because the source is not observed directly. Non-absolute unity carries individuality and contributes the amplitude u_p = 1/√2, whose angle θ_UNA = u_p is π/4. Non-absolute opposition carries identity and contributes the tilt θ_ONA = π/4. Balance contributes the aperture amplitude m_a, which is fixed by the requirement that the oscillation of the balance condition fit inside one observable horizon of π radians. The two spinorial phase ranges contribute 2π each and the chiral seed contributes s_p = π/2, so
<a id="eq-ma-fix"></a>

```
m_a² × (2π)_L × (2π)_R = s_p, m_a² = 1/(8π), m_a = 1/(2√(2π)).
```

The horizon angle and the spinorial ranges carry the normalization of the double cover, under which a rotation by 2π reverses the sign of a state and a rotation by 4π restores it, so the aperture amplitude follows from the thresholds with no further choice. The three stage angles then divide the horizon in the partition
```
θ_CS = θ_UNA + θ_ONA = π/2, 
θ_CS + θ_UNA + θ_ONA = π,
```

which is the right-isosceles partition of the horizon angle into the two angles of the lemmas.

The loop is evaluated in the velocity space of special relativity, where each threshold is an admissible speed. In the Einstein gyrovector model with c = 1 the stages occupy the coordinates
<a id="eq-stage-coords"></a>

```
UNA = (1/√2, 0, 0), ONA = (0, π/4, 0), 
BU⁺ = (0, 0, +m_a), BU⁻ = (0, 0, −m_a),
```

and the two coordinates on the z-axis are the two *poles*, the opposite balanced configurations through which every closed path at balance must pass. The half-rapidity radius k(β) = β/(1 + √(1 − β²)) sends each speed β to its Poincaré radius, and the dual-pole loop from ONA through the two poles and back is generated at its two corners. Its closed form is derived next, and it fixes the aperture gap.

<a id="subsec-bu-holonomy"></a>

<a id="bu-dual-pole-loop-angle"></a>

#### BU Dual-Pole Loop Angle

The *BU dual-pole loop* is the closed path through the boundary of the two lemmas and the two poles,
<a id="eq-bu-loop"></a>

```
ONA → BU⁺ → BU⁻ → ONA,
```

and it is the path on which the egress and ingress passes are separated. The operator H_BU generated by this loop is a single spatial rotation. Rotation group composition is associative, so a commutator of SU(2) elements determines the loop operator once the stage angles are fixed. The same stage angles also serve as Einstein velocities in the open unit ball, and the loop is evaluated there because the two corner turns are non-collinear boosts, which is the setting in which a gyration appears at all. The gyration gyr[u,v] produced by composing two such boosts is the Thomas–Wigner rotation [20](#ref-thomas1926), and its angle is the loop angle.

Each threshold enters as an Einstein speed β=‖v‖ in the open ball, and the half-rapidity radius
```
k(β) = β/(1 + √(1 − β²))
```

sends a speed to its Poincaré radius. The corner Thomas–Wigner angle for an orthogonal pair of magnitudes β_1 and β_2 is ω = 2 arctan(k(β_1) k(β_2)). The dual-pole loop contains two such corners, at ONA→BU⁺ and BU⁻→ONA, while the middle edge BU⁺→BU⁻ is collinear and contributes the identity gyration. The corner at ONA carries the shared lemma angle π/4 and the corner at the poles carries the aperture amplitude m_a fixed by m_a² = 1/(8π), so the loop angle is
<a id="eq-delta-bu"></a>

```
δ_BU = 4 arctan(k(π/4) k(m_a)) ≈ 0.195342178258 rad,
```

which is about 11.19° and lies within 0.51 percent of π/16. The closed form depends only on the lemma angle and on the aperture amplitude, so its value is independent of the representation. The closed form, the composition of gyrations at the origin, the gyrotriangle defect, the mass-shell geodesic holonomy and the rectangular path-ordered exponential are five constructions of the angle that agree at the working floor, and the Thomas–Wigner comparison script and the holonomy analysis scripts archived with the manuscript [49](#ref-cgmsoftware2025) reproduce the evaluation. Figure [4](#fig-dual-loop) shows the loop and the gap it leaves.

<a id="fig-dual-loop"></a>

![Figure 4](papers/CGM_2nd_Edition/assets/figure_4_dual_loop.jpeg)

**Figure 4.** The BU dual-pole loop and its aperture. (A) the closed loop through the depth-two boundary and the two poles, with the holonomy generated at the non-collinear corners and zero gyration along the collinear pole-to-pole segment. (B) The closure ratio ρ = δ_BU/m_a ≈ 0.9793 and the residual aperture Δ = 1-ρ ≈ 0.0207. The residual is positive, since a completely locked closure would leave no window through which a prior could be resolved.

The SU(2) commutator of the same stage angles is a separate quantity. For a UNA/ONA rotation of half-angle π/8 and a BU rotation of half-angle m_a/2 about an orthogonal axis, the commutator is exp(0.152453 J) in the Pauli basis J_k=i/2σ_k, an angle 0.152453 rad, so that δ_BU is 28% larger. The two constructions measure different quantities. The commutator composes two fixed-axis rotations inside the compact group, while the dual-pole loop composes the same stages as boosts, which is the setting in which the loop carries the path memory that BU requires. Only δ_BU enters the physical calculation, and the two values are not interchangeable.

The stages can also be traversed as the palindrome UNA → ONA → BU⁺ → BU⁻ → ONA → UNA, and that traversal conjugates the loop operator, H_pal = A⁻¹ H_BU A with A = gyr(UNA,ONA). A conjugation preserves the angle of the rotation it acts on and moves its axis, so the magnitude of path memory is the same for the palindrome as for the dual-pole loop while its orientation follows the surrounding stages.

A defect belongs to the route and to the transport along it, so every frame carried around the same closed route measures the same angle while the axis of the residual rotation depends on the frame in which the route is described. A gyroscope carried around a closed orbit reports this angle, the phase of a transported spin gives the same angle, and the curvature assigned to each plaquette of the finite carrier has the same value. Force is the continuous form of a route that cannot close. The momentum flux through a boundary measures the stress that holds a configuration together against dispersion, and the sum of the deficit angles over the bulk measures how strongly the coupling attenuates with depth. The defect precedes the force, and the force is the form taken by the failure of closure.

At the byte horizon the gap is quantized. The elementary operation is an eight-bit word, so the instruction scale has 2⁸ = 256 ticks and 256Δ = 5.299083648683975, whose nearest integer is 5. The byte-horizon aperture is therefore Q_256(Δ) = 5/256 = 0.01953125, which is 5.6 percent below Δ, and the certified bounds 5/256 < Δ < 11/512 together with the uniqueness of the nearest integer fix it. Four successive bytes contribute 48 chirality bits, and 48Δ = 0.9935781841281744 lies 0.64 percent below unity, so 1/48 is the depth-four companion of Δ. The turn-normalized holonomy δ_BU/(2π) ≈ 1/32 is the third scale, and (1/48)/(1/32) = 2/3 is the chirality-to-space factor.

The dual-pole loop angle measures how far the BU dual-pole loop falls short of complete closure, and the aperture amplitude m_a is the maximum admissible rotation. The loop accumulates the net precession δ_BU, and the closure ratio and the gap are
<a id="eq-rho-delta"></a>

```
ρ = δ_BU/(m_a) ≈ 0.979300454497, 
Δ = 1-ρ ≈ 0.020699545503,
```

so the cycle covers 97.93 percent of the maximum admissible rotation and leaves a 2.07 percent aperture. The opening is part of the structure: complete closure would leave no window through which a prior could be resolved and the state would be inaccessible. The leading electromagnetic coupling is the fourth power of the loop angle divided by the aperture amplitude, and in the finite setting the same fraction is the quantized aperture derived above. The gap is fixed by the balance between depth-two contingency, which keeps states distinct, and depth-four order, which keeps them coherent, so it is a further constant of observation beside c and h, the greatest rate of transport on the carrier and the oriented closure of the cycle (Section [4.5](#subsec-constants)). It is the finest geometric granularity at which any prior can be resolved. *Status: Deductive.*

<a id="subsec-alpha"></a>

<a id="the-fine-structure-constant"></a>

### The Fine-Structure Constant

The closed path at balance leaves one residual rotation, and that residual is the electromagnetic coupling. Depth-four balance annihilates the commutator in the horizon sector and leaves one axial holonomy,
```
U_BU^(±) = exp(± m_a J_z),
```

with J_z the generator of rotations about the z-axis. A rotation about a single axis generates the abelian subgroup U(1) of SU(2), so the residual is abelian and is the only nontrivial phase at balance.

<a id="ass-em-identification"></a>

**Assumption 4.1** (Electromagnetic identification). We identify the residual abelian holonomy at balance with the infrared electromagnetic phase. No other gauge degree of freedom survives at balance, and among the known interactions only electromagnetism is carried by a massless abelian field that supports a long-range holonomy.

The residual is a gauge phase in the sense of the Wilson loop. The holonomy defines a U(1) connection over the horizon sector with connection one-form A, and the observable attached to a closed path γ is the Wilson factor
<a id="eq-wilson"></a>

```
W[γ] = exp(i g ∮_γ A),
```

with g the abelian gauge coupling. The dual-pole path of Equation [(29)](#eq-bu-loop) is the only closed path whose nontrivial holonomy survives depth-four balance, since every non-abelian contribution cancels in the horizon sector, so the effective coupling is read from the Wilson loop of that path.

Two symmetries of the loop fix the form of the coupling. The path is symmetric under the interchange of the two poles, and the loop is symmetric under the interchange of the left and the right transitions, so the first invariant even under both is quartic in the loop angle.

<a id="lem-quartic"></a>

**Lemma 4.2** (Quartic leading order at balance). Let C(t) be the single-pole commutator loop with small parameter t,
```
C(t) = U_L(t) U_R(t) U_L(t)⁻¹ U_R(t)⁻¹.
```

The Baker–Campbell–Hausdorff expansion gives
```
log C(t) = t²[X,Y] + O(t³),
```

so the rotation angle is of second order, ω = O(t²). The dual-pole loop composes two pole-reflected alternations C_+(t) and C_−(t), and the odd terms cancel by pole flip and by the left-right symmetry. A basis-free invariant such as
```
1 − (1/2) Tr(C_+(t) C_−(t))
```

therefore scales as O(ω²), which is O(t⁴). Since δ_BU = 2ω + O(t³) by the closed form of Equation [(30)](#eq-delta-bu), the first nonzero analytic invariant of the dual-pole loop that is symmetric under both flips is proportional to δ_BU⁴.

<a id="prop-minimality"></a>

**Proposition 4.3** (Minimality and normalization). Among the functions of the two invariants δ_BU and m_a that are dimensionless, even under pole flip, even under left-right interchange, and of the lowest analytic order permitted by Lemma [4.2](#lem-quartic), the only choice is
```
k δ_BU⁴/(m_a).
```

The condition Q_G m_a² = 1/2 and Equation [(42)](#eq-tau-condition) fix k = 1, so no free coefficient enters the coupling.

The coupling at the BU focus follows from the identification, the quartic order and the normalization, and at leading order it is
<a id="eq-alpha_cgm"></a>

```
α_0 = δ_BU⁴/(m_a),
```

where α_0 is the *fine-structure constant* at the kernel order, δ_BU is the dual-pole loop angle of Equation [(30)](#eq-delta-bu) and m_a is the aperture amplitude of Equation [(26)](#eq-ma-fix). The residual abelian holonomy is the gauge form of the coupling, the dual-pole symmetry makes the leading term quartic in the loop angle, and the aperture amplitude is the only normalization the conditions permit, so Equation [(38)](#eq-alpha_cgm) contains no adjustable parameter.

Evaluating Equation [(38)](#eq-alpha_cgm) gives
<a id="eq-alpha-value"></a>

```
α_0 ≈ 0.007299683573,
```

which lies 319.43 parts per million above the CODATA 2018 value α_exp ≈ 0.007297352569 [36](#ref-codata2018), itself consistent with the electron g-2 determination [37](#ref-aoyama2012). *Status: Deductive, with Agreement at the kernel order.*

**Scope and limitations.** The derivation applies to the leading-order coupling α(0) at the BU focus, where depth-four balance isolates the residual abelian holonomy. Radiative corrections, the running of the coupling to α(μ), and the embedding of the connection in a dynamical gauge theory are open. The identification is falsified by disagreement with future precision measurements of α or by a non-abelian residual holonomy. The dual-pole and left-right symmetries place the next analytic contribution at order δ_BU⁶ with a negative sign, and a positive correction of that order at the Thomson limit would invalidate the identification.

**Cross-domain signature.** Independently of the electromagnetic identification, the closure ratio ρ=δ_BU/m_a ≈ 0.979300454497 gives the aperture gap Δ≈ 0.020699545503, the residual opening that depth-four closure leaves in every sector, and the same number is the expansion parameter of the mass spectrum. One geometric quantity therefore connects the couplings, the mass placements and the information thresholds of the finite carrier.

**Future work.** The open extensions are a dynamical gauge-field embedding in which the connection A enters a Maxwell-type action with coupling e² = 4πα, the renormalization flow α(μ), and an answer to whether the same geometry constrains mass hierarchies and energy scales.

<a id="subsec-qg-invariant"></a>

<a id="gravitational-structure-the-quantum-gravity-invariant"></a>

### Gravitational Structure: The Quantum Gravity Invariant

Gravity is the form ancestry conservation takes under displacement. Individuality is the rotational half of a configuration, its distinction from every other, and identity is the translational half, its return to a shared reference. Gravity is the condition under which the two halves hold together when a configuration is displaced, and mass is the memory accumulated along the displacement. Angular momentum is the conserved gyration that the directional distinction leaves under translation. The mass-energy form of that condition is the virial relation. With T the kinetic energy and V the binding potential, a stationary bound configuration satisfies 2T + V = 0, so its total energy T + V = -T is finite and negative, and the rest energy relation E = mc² states the same result as rest mass.

Each condition takes its gravitational form where it is imposed. The common source becomes the horizon, the boundary at which the relation to the origin saturates, with right transitions preserving that relation and left transitions departing from it. Non-absolute unity becomes the bulk, the orientational variance carried by the five bulk shells of the finite carrier, whose symmetric trace-free degrees of freedom are the ones that gravitate. Non-absolute opposition becomes comparability across the bulk, since distinct routes remain in one geometry and their deficits can be summed. Balance becomes the holonomy cycle, whose two passes of egress and ingress compose to the spin-2 structure of the gravitational field.

Force is the divergence of the stress that transports the record of the path. Local momentum balance reads ∂_t(ρ_m v_i) + ∂_j Π_ij = 0, with ρ_m the mass density, v_i the velocity and Π_ij the stress, so the force on a region is the flux of stress through its closed boundary,
```
F_i = -∮ Π_ij n_j dA,
```

with n_j the outward normal and dA the surface element. The measure of that surface is the complete solid angle Q_G = 4π. Confining directional momentum requires a symmetric stress Π^ij = p δ^ij + π^ij, where p is the isotropic pressure and π^ij its trace-free part. The pressure occupies the trace sector, which carries the binding potential and with it identity, while the five independent components of π^ij form the ℓ=2 representation of SO(3) and carry the kinetic term with individuality. Those five components are the five bulk shells that gravitate, since the two horizons carry no anisotropy. Because force is the divergence of a symmetric stress, the internal contributions cancel in pairs and only the flux through the boundary survives, which is closure at balance. Newton’s three laws are three forms of this divergence structure, since persistence is identity, the response to interaction is individuality, and the cancellation of internal force is balance. The classical 4/3 inertial factor follows from incomplete stress accounting, and the Laue theorem restores the missing part [4](#ref-laue1911).

The scalar form of the horizon constant of Section [3.3](#sec-modal-logic) and the amplitude of the residual oscillation of the balance condition are bound by the double cover,
<a id="eq-qg-ma"></a>

```
Q_G m_a² = 1/2, Q_G = 4π, m_a = 1/(2√(2π)),
```

where Q_G is the complete solid angle and m_a the aperture amplitude. Gravity is quantized because observation through a finite aperture quantizes the flux that can be registered. The complete solid angle is the flux quantum, and the discrete Gauss relation of the finite carrier fixes how that flux is distributed over one complete holonomy cycle.

The aperture amplitude fixes one further constant, the ratio of the horizon to the aperture, and that ratio sets the scale of the gravitational predictions. Let λ be the *horizon length* and τ the *aperture time*, the smallest window that resolves the horizon. Their product is fixed by the balance condition, and their ratio is the quantum gravity invariant Q_G.

**Derivation from operational conditions.** The product of the horizon length and the aperture time is λτ = 1/2, which is the same relation as Q_Gτ² = 1/2 once λ = Q_Gτ, and it holds for the aperture m_a² = 1/(8π) of Equation [(26)](#eq-ma-fix). Uniform depth-four balance, which is BU-Egress, imposes on the unitary flows U_L and U_R the condition
<a id="eq-tau-condition"></a>

```
‖ P_S(U_L(τ)U_R(τ)U_L(τ)U_R(τ) - U_R(τ)U_L(τ)U_R(τ)U_L(τ))|Ω⟩ ‖ = 0,
```

where P_S projects onto the horizon sector and |Ω⟩ is the cyclic vector of the representation. The BCH expansion of Equation [(42)](#eq-tau-condition) is a polynomial in τ whose only positive solution is τ = 1/(2√(2π)), and it is solved symbolically before any representation is chosen in the archived gravitational analysis [49](#ref-cgmsoftware2025). Consequently
```
λ = √(2π), τ = m_a = 1/(2√(2π)), Q_G := λ/(τ) = 4π.
```

Because τ is fixed by the conditions and λ = 1/(2τ), the ratio Q_G = λ/τ = 1/(2τ²) is independent of the representation, and any model that satisfies the conditions and the operational requirements gives the same value. The model on L²(S²) is one realization, in which Q_G = ∫_(S²) dΩ is the total solid angle of the unit sphere.

The commutator of the same stages has a fixed magnitude. The stage actions are the threshold angles in units of the aperture, S_X = θ_X/m_a. The closure identity θ_CS = θ_UNA + θ_ONA gives S_CS = 2S_ONA, and since the commutator of a rotation with a translation is a translation, [J_i,P_j] = ε_ijkP_k with J_i the rotation generators and P_j the translation generators, the commutator is directed along the translation generator associated with opposition and has no scale of its own. Its scale is the stage action S_ONA, which the central diagonal translation of the carrier measures in the same units. The commutator quantum is therefore
```
K_QG := S_ONA = S_CS/2 = (π/4)/(m_a) = π²/(√(2π)) ≈ 3.937402.
```

**Observational horizon.** The constant Q_G is the ratio of the total observable extent, the horizon length, to the smallest measurement window, the aperture time, and in three-dimensional space that ratio is a solid angle measured in steradians. The value 4π is the solid angle of the complete sphere, the full extent accessible to a perspective that traces every structure to one reference under Assumption [3.19](#ass-cs) while keeping states distinct under Lemmas [3.20](#lem-una) and [3.21](#lem-ona) and reconstructing them under Definition [3.24](#def-bu). A smaller value would violate depth-four balance and a larger value would contradict the simplicity of Lemma [3.29](#lem-simplicity).

**The gravitational role of the constant.** Three properties establish Q_G as a quantum gravity constant. The first is dimensional. Combined with reference scales of length ℓ_ref, time τ_ref and mass M_ref, the dimensionless ratio yields a gravitational coupling without Newton’s constant, and the force between two bodies of mass M at separation L = ℓ_ref is
```
F = Q_G × (M ℓ_ref)/(τ_ref²).
```

The factor 4π stands where general relativity places it. The Einstein equation [3](#ref-einstein1915)
```
R_μν − (1/2) g_μν R = 8π G T_μν
```

carries 8π = 2Q_G, and the factor of two follows from the cycle. A complete holonomy cycle is two depth-four passes, the first exchanging the two horizon shells and the second restoring the state while reversing the spinorial sheet, so the angular quantum appears twice and the coupling carries the spin-2 form of that return. The second property is comparative. In loop quantum gravity the area operators have the discrete spectrum
```
A_n = 8πγ ℓ_P² √(j(j+1)),
```

with γ the Immirzi parameter [30](#ref-rovelli2004), and black hole entropy S = A/(4ℓ_P²) [33](#ref-bekenstein1973) carries the factor 4 = Q_G/π, so both theories measure area in units in which the solid angle appears. The third property is physical. Classical physics treats observation as free of cost, quantum mechanics sets a least cost of phase-space resolution in ħ, and in quantum gravity the observation of spacetime itself has a least cost. The constant Q_G = 4π is that cost measured in solid angle. Appendix C derives the same constant from the discrete Gauss relation. *Status: Deductive.*

<a id="subsec-gravity"></a>

<a id="gravitational-coupling"></a>

### Gravitational Coupling

Newton’s constant follows from the kernel of the finite carrier and from the measured electroweak scale, and the depth-dependent coupling uses the Planck-scale anchor E_CS as well. A complete holonomy cycle displaces the shell coordinate by D = 24, the shell displacement invariant derived in Appendix C.1, so the discrete Gauss relation fixes the dimensionless kernel coupling at
<a id="eq-gkernel"></a>

```
G_kernel = Q_G/D = π/6,
```

and the coupling is then attenuated before it reaches the scale of observation. Coherent propagation across the five bulk shells, each of which carries anisotropy, attenuates the signal by the factor ρ⁵ per cycle, and the sum of the plaquette deficit angles over those shells gives the refractive depth
<a id="eq-taug"></a>

```
τ_G = |Γ| Δ ρ⁵(1 - 4ρΔ²) ≈ 76.24,
```

with |Γ| = 4096 the carrier count. The dimensional scale is fixed by the electroweak vacuum expectation value v [34](#ref-pdg2024), and the coupling at the scale of observation is
<a id="eq-gfinal"></a>

```
G = (G_kernel e^(-τ_G))/(v²).
```

The value lies 0.101 parts per million below the CODATA reference, inside its 22 ppm uncertainty; the loop-level ambiguity in the measured electroweak scale v contributes about 20 ppm to G. *Status: Deductive, with Agreement.* The weak-field coupling uses v; the depth dependence and the energy ladder use v and the Planck-scale anchor E_CS.

Energy scales lie on a logarithmic ruler whose tick spacing is the aperture gap. The coordinate of an energy E is n(E) = log_2(v/E)/Δ with the ruler anchored at the electroweak scale v, so one tick is the multiplicative factor 2^(Δ) in energy. The structure has two foci, the unobservable ultraviolet origin and the observable infrared focus, and for every stage i their conjugate energies satisfy
```
E_i^UV E_i^IR = (E_CS v)/(4π²),
```

where E_CS ≈ 1.22×10¹⁹ GeV is the Planck-scale anchor and 1/(4π²) is the geometric dilution of complete solid-angle coverage. The chirality threshold satisfies s_p/m_a² = 4π², which is the same dilution factor at the source, and the two foci then fix the whole energy ladder from dimensionless ratios.

The coupling depends on depth, and it weakens as the field strengthens. With ψ = |Φ|/Φ_Pl the gravitational depth, the ratio of the field to its Planck value, and E_ref(ψ) the reference energy that interpolates from v at ψ = 0 to E_CS at ψ = 1, the coupling is
<a id="eq-gpsi"></a>

```
G(ψ) = G_0 e^(g_1ψ), g_1 = τ_G + 2 ln(v/E_CS) = -0.6456,
```

with G_0 the coupling at ψ = 0. The sign of g_1 is the direction of attenuation, and in the ultraviolet the coupling tends to zero, which is asymptotic freedom for gravity.

The static exterior of a point mass follows in closed form from Equation [(52)](#eq-gpsi). The potential depth satisfies dψ/ds = -e^(g_1ψ)/s², whose exact solution is
<a id="eq-psi"></a>

```
ψ(s) = −(1/g_1) ln(1 − g_1/s),
```

which reduces to ψ = 1/s as g_1 → 0. Here s is the areal radius in units of the gravitational radius r_g = GM/c². The metric function is f = 1 - 2ψ, so the horizon lies at ψ = 1/2 and s_h = 1.695 r_g, a 15.3 percent inward shift from the Schwarzschild radius, and the photon sphere lies at s_ph = 2.586 r_g against 3.0 r_g in general relativity, so the predicted shadow has 80 percent of the general-relativistic area. *Status: Programme.* These strong-field values follow from the closed-form exterior, and no observation yet distinguishes them from general relativity at the stated precision.

The coupling also modifies the orbital decay of a binary through G(ψ). For the Hulse–Taylor binary PSR B1913+16 the orbital depth is ψ_orb = GM_total/(ac²) ≈ 2.1×10⁻⁶, so the coupling ratio is G(ψ)/G_0 = 0.9999986. The resulting orbital period derivative differs from the general-relativistic prediction by 0.0003%, below the 0.2% observational precision of the timing [42](#ref-weisberg2005). A neutron-star binary at 20 km orbital separation has ψ ≈ 0.10, G/G_0 ≈ 0.935, and a gravitational-wave luminosity reduced by 6.5%. *Status: Deductive, with Agreement.*

The self-energy of a point mass is finite. Self-consistent dressing gives
```
M_obs = M_bare + E_self/(c²) = M_bare - M_obs/4,
 hence M_obs = (4/5) M_bare,
```

with E_self = -M_obsc²/4 exactly, so observable mass is four fifths of bare mass and the remaining fifth is bound into gravitational self-energy.

The two couplings are bound at the shared aperture. The gravitational coupling is normalized by the geometric mean action S_geo = m_aπ√3/2, the action scale set by the aperture amplitude and by the √3/2 factor of the three-axis frame, and the gravitational aperture parameter is the ratio of the complete solid angle to that action,
```
ζ = Q_G/(S_geo) = 8/(m_a√3) ≈ 23.155240145865,
```

which is fixed by m_a alone. With that normalization the two couplings satisfy the constant-product identity
<a id="eq-product-identity"></a>

```
α_0 ζ = ρ⁴/(π√3),
```

in which m_a cancels. Independent determinations of α and G that disagree with this product would constrain the aperture construction itself.

**Remark 4.4** (Antimatter and the parameter count). Under the face-swap involution the mass observable is invariant across all 4096 states of Γ, so antimatter carries the same positive gravitational mass as matter, and only the gravitomagnetic spin coupling is odd and changes sign. The gravitational derivation uses the five conditions as primitives, the carrier census and plaquette curvature for the kernel, and the two anchors.

<a id="subsec-constants"></a>

<a id="the-transport-and-action-constants"></a>

### The Transport and Action Constants

The two constants that kinematics and quantum mechanics postulate are properties of the carrier, and each follows from one of its structures, the census of the steps for the one and the closure of the cycle for the other. One byte applied to any state reaches 128 distinct next states, each with multiplicity two, which is the count of the shadow pairs of Section [3.1](#subsec-carrier). Two bytes applied in succession reach all 4096 states, each with multiplicity sixteen. The diameter of the carrier is therefore two steps, and since every operation advances a record by one step, no transport on the carrier exceeds one step per step. The greatest rate at which a record can be transported is one carrier step per carrier step,
<a id="eq-c-carrier"></a>

```
c_carrier = 1,
```

in units in which one carrier step measures both length and time. The same count is the seven-bit entropy of the single-step future cone of the kernel. *Status: Deductive.*

<a id="ass-transport"></a>

**Assumption 4.5** (Transport identification). The unit rate of transport on the carrier is the speed of light in vacuum, c.

The action constant follows from the closure of the cycle. Each stage contributes an action, its threshold angle in units of the aperture amplitude, S_X = θ_X/m_a, so the stage actions are
<a id="eq-stage-actions"></a>

```
S_CS = (π/2)/(m_a) = 7.875, 
S_UNA = S_ONA = (π/4)/(m_a) = 3.937402,
```

and the commutator quantum K_QG = S_ONA of Section [4.3](#subsec-qg-invariant) is the scale of the central diagonal translation in the same units. A complete cycle is two depth-four passes whose second pass restores the state while reversing the spinorial sheet, and the oriented phase accumulated over the two sheets closes with the two-sheet solid-angle factor. The action of the closed cycle is therefore
<a id="eq-h-carrier"></a>

```
h = (Q_G/2) ħ = 2πħ,
```

the same factor Q_G/2 by which the Einstein coupling carries 8π = 2Q_G in Section [4.3](#subsec-qg-invariant).

<a id="ass-action"></a>

**Assumption 4.6** (Action identification). The action of the closed BU dual-pole loop, Q_G/2ħ, is the quantum of action h.

*Status: Deductive on the carrier, under Assumptions [4.5](#ass-transport) and [4.6](#ass-action).*

The closure also fixes a phase architecture. The mode count is the number of ways of choosing two of the six coordinates, the grade-two multiplicity
<a id="eq-mode-15"></a>

```
m = C(6,2) = 15,
```

which is the multiplicity of the grade-two sector of the Yang–Mills extension of Section [5.6](#sec-extensions). With Q_G expressed as the full oriented turn of 720 degrees, division by the three counts 15, 16 and 30 gives the oriented stage angles
<a id="eq-phase-angles"></a>

```
48° = Q_G/15, 
45° = Q_G/16, 
24° = Q_G/30,
```

and the three divisions close on one identity,
<a id="eq-phase-closure"></a>

```
15·48° = 16·45° = 30·24° = 720° = Q_G,
```

in which 15 is the grade-two mode count, 16 the four-stage turn count and 30 the half-stage count. The kernel execution retains the criticalities 2, 4, 15, 16, 256 and 4096 in its sequence census, and the word periods and the rest-return census of the archived gyroscopic-dynamics script [49](#ref-cgmsoftware2025) verify the closure. *Status: Deductive.*

The two constants are properties of one carrier. The census of the steps gives the transport constant, the closure of the cycle gives the action constant, and the aperture amplitude that normalizes the stage actions is the amplitude from which the couplings of Sections [4.2](#subsec-alpha) and [4.4](#subsec-gravity) follow.

<a id="sec-continuous"></a>

<a id="geometric-realization-continuous-flows-and-the-minimal-algebra"></a>

### Geometric Realization: Continuous Flows and the Minimal Algebra

<a id="subsec-gyrogroup"></a>

<a id="gyrogroup-theoretic-correspondence"></a>

#### Gyrogroup-Theoretic Correspondence

The conditions of the model are realized in gyrogroup theory, and the realization fixes the dimension of the space in which the closed path at balance is composed. A gyrogroup is a set with an operation that is associative up to a rotation, and the rotation is the Thomas rotation of the BU dual-pole loop. Theorem A.1 (Appendix A) proves that the five conditions together with the operational requirements leave three spatial dimensions with six degrees of freedom, the three rotational and three translational parameters of the group of rigid motions SE(3). Under the two lemmas the rotational and the translational degrees of freedom are fixed one after the other, and balance then requires coherent closure.

Every realization of the modal operators [L] and [R] must satisfy the five conditions, and the GNS construction of Appendix E gives one, in which the state ω of the construction encodes the system and the accessible states form continuous orbits, as in the topological semantics of McKinsey and Tarski [12](#ref-mckinsey1944). The dimensional analysis script [24](#ref-cgm3d2025) and the Hilbert space analysis script [25](#ref-hilbert2025) reproduce the numerical claims of this subsection.

<a id="gyrogroup-structures"></a>

#### Gyrogroup Structures

A gyrogroup (G, ⊕) [16](#ref-ungar2001), [17](#ref-ungar2008) is a set G with an operation ⊕ that satisfies three axioms. There exists a left identity, an element e with e ⊕ a = a for every a ∈ G. For each a ∈ G there exists a left inverse ⊖ a with ⊖ a ⊕ a = e. For all a, b ∈ G there exists an automorphism gyr[a,b], the gyration, with
```
a ⊕ (b ⊕ c) = (a ⊕ b) ⊕ gyr[a,b]c
```

for every c ∈ G, which is the left gyroassociative law. The operation is associative up to the gyration, the rotation that reconciles the order in which two elements are composed, and that rotation is what the conditions state at depth two and at depth four, since the two lemmas make it contingent and balance makes it close. The gyration is defined by
```
gyr[a,b]c = ⊖(a ⊕ b) ⊕ (a ⊕ (b ⊕ c)),
```

and it preserves the metric of the group, so it is an isometry. A bi-gyrogroup carries a left and a right gyroassociative law with distinct left and right gyration operators.

<a id="modal-gyrogroup-correspondence"></a>

#### Modal-Gyrogroup Correspondence

In the gyrogroup realization the modal operators are gyrations, with [L] the left gyration and [R] the right gyration acting on the state φ. Two-step equality is the statement that [L][R]S ↔ [R][L]S, the commutation of the gyrations at depth two, and balance is the statement that [L][R][L][R]S ↔ [R][L][R][L]S, their closure at depth four. The five conditions then fix how the two gyrations behave at each stage, and each stage follows from the one before it.

<a id="operational-state-correspondence"></a>

#### Operational State Correspondence

The common source fixes a chirality between the two gyrations, since the right gyration acts trivially on the horizon constant while the left gyration does not, and only the left gyroassociative law is nontrivial at that stage. That chirality is the one degree of freedom of the source and the parity asymmetry of the model. Non-absolute unity then activates both gyrations, and the gyrocommutative law
```
a ⊕ b = gyr[a,b](b ⊕ a)
```

gives two distinct compositions of every pair, which are the distinguishable outcomes that constitute individuality. Non-absolute opposition adds the right gyroassociative law to the left one, so the two laws hold with distinct gyration operators inside one bi-gyrogroup bounded by the horizon constant, and opposed displacements remain comparable without contradiction. Balance closes both gyrations at depth four, and there the coaddition
```
a ⊞ b = a ⊕ gyr[a,⊖ b]b
```

is commutative and associative on the stage vectors while the gyrations remain recorded in the structure.

<a id="tab-gyro-states"></a>

**Table 1.** Gyration behaviour at each stage of the conditions.

| **Stage** | **Condition** | **Right gyration** | **Left gyration** | **Law that holds** |
|:---|:---|:---|:---|:---|
| CS | Assumption [3.19](#ass-cs) | identity | not identity | Left gyroassociativity |
| UNA | Lemma [3.20](#lem-una) | not identity | not identity | Gyrocommutativity |
| ONA | Lemma [3.21](#lem-ona) | not identity | not identity | Bi-gyroassociativity |
| BU | Definition [3.24](#def-bu) | closure | closure | Coaddition |

Each stage also adds degrees of freedom. The source contributes one chiral phase, which is directional distinction and is not observed directly. Unity contributes three rotational degrees of freedom, which carry individuality, and opposition contributes three translational degrees of freedom, which carry identity, so the two lemmas together give the six parameters of a rigid configuration. Balance adds none and closes the six, which is the progression 1 → 3 → 6 → 6 recorded in Table [2](#tab-dof-construction).

<a id="tab-dof-construction"></a>

**Table 2.** Degrees of freedom at each stage.

| **Stage** | **Group** | **Degrees of freedom** | **What the stage carries** |
|:---|:---|:--:|:---|
| CS | One-parameter group | 1 | Chiral phase, directional distinction |
| UNA | SU(2) | 3 | Rotations, individuality |
| ONA | SU(2) ⋉ R³ | 6 | Rotations and translations, identity |
| BU | SU(2) ⋉ R³, closed | 6 | Closure with zero defect |

<a id="characterization-via-formal-lie-algebra"></a>

#### Characterization via Formal Lie Algebra

**Theorem 4.7** (Algebraic Closure from Operational Requirements). The five foundational conditions constitute the operational requirements for coherent measurement, which characterize a 3-dimensional simple Lie algebra when the modal axioms force the operators [L] and [R] to be formal exponentials in the completed free Lie algebra L̂(X,Y) together with the stated operational assumptions.

**Proof.** The derivation is algebraic and precedes any representation. It is carried out in the completed free Lie algebra L̂(X,Y) with X, Y as formal non-commutative symbols and a central idempotent s (s² = s) encoding the S-sector, so that “φ holds at S” is the equality s·φ· s. BU-Egress at S requires
```
s · exp(X)exp(Y)exp(X)exp(Y) · s =
 s · exp(Y)exp(X)exp(Y)exp(X) · s.
```

Since exp(Z)exp(Z) = exp(2Z) in the free Lie group, the two sides have logarithms 2Z_1 and 2Z_2 with Z_1 = BCH(X,Y) and Z_2 = BCH(Y,X), so the condition is that the antisymmetric difference vanishes in the horizon sector,
<a id="eq-DXY"></a>

```
s D(X,Y) s = 0, D(X,Y) = 2(BCH(X,Y)-BCH(Y,X)).
```

The leading term of D(X,Y) is 2[X,Y] and its degree-four term is 1/6[[X,[X,Y]],Y]. Non-absolute unity requires [X,Y] ≠ 0 in the algebra as a whole, so the two components vanish in the horizon sector while the generators stay non-commuting,
<a id="eq-ssector"></a>

```
s[X,Y]s = 0, s[[X,[X,Y]],Y]s = 0.
```

If the span of X, Y and [X,Y] is closed under commutation, the Jacobi identity gives
<a id="eq-sl2"></a>

```
[X,[X,Y]] = aY, [Y,[X,Y]] = -aX,
```

with a ≠ 0 once the algebra is simple, and the algebra is sl(2) up to real form. The three-generator count is fixed by the gyration-group argument, and compactness selects su(2). Appendix A contains the coefficient decomposition. □

**Remark 4.8** (Constitutive interpretation). Measurement and dimensional structure arise together once the five conditions and operational requirements are imposed. The algebraic argument fixes the Lie algebra up to real form (sl(2)); the representation stage then realizes the compact form su(2) on L²(S²) with horizon normalization Q_G=4π. The operational necessities that enforce depth-four balance therefore also determine the representation space, and the degrees of freedom follow the progression 1 → 3 → 6 → 6 of CS, UNA, ONA and BU. Lean certifies two claims:

- Three spatial dimensions carry exactly six rigid degrees of freedom.

- The involution -I of SU(2), which carries the spinorial sign, is nontrivial, central, unitary and of determinant one.

<a id="verification-framework"></a>

#### Verification Framework

The algebraic characterization is verified through three independent channels. The logical channel establishes the consistency and the independence of the conditions by Kripke semantics and by SMT search over counterexample frames. The analytic channel realizes the conditions as operators on a Hilbert space through the GNS construction. The numerical channel evaluates the BCH series of the free Lie algebra to twelve degrees and confirms that its antisymmetric component vanishes in the horizon sector to machine precision.

**Verification pipeline from the conditions to the numerical checks.**

- The five conditions (CS, UNA, ONA, BU-E, BU-I): specification of the model.

- Kripke semantics and SMT search: consistency and independence of the conditions.

- Operational requirements (Lemmas [3.27](#lem-unitarity)–[3.29](#lem-simplicity)): continuous unitary flows with reachability and simplicity.

- BCH series of the free Lie algebra: a three-dimensional sl(2) algebra without a geometric assumption.

- GNS construction: the representation on L²(S²) with Q_G = 4π.

- Numerical evaluation: the predictions to machine precision.

<a id="parity-violation-and-time"></a>

#### Parity Violation and Time

The chirality of the common source appears in the stage angles. The sequence (π/2, π/4, π/4) partitions the horizon with zero defect, and the reversed sequence (-π/2, -π/4, -π/4) accumulates the defect
```
δ_− = π − (−π/2 − π/4 − π/4) = 2π,
```

which is observation beyond the accessible horizon of π radians. Only the traversal that begins with the left gyration is free of defect, and a configuration in which the right gyration precedes the left violates Assumption [3.19](#ass-cs) and is not observable. The chirality of the conditions therefore selects one sense of traversal, and the parity asymmetry of the angle sequences follows from it.

Time is the order of the dependencies and not a further assumption. Lemma [3.20](#lem-una) depends on Assumption [3.19](#ass-cs), Lemma [3.21](#lem-ona) on Lemma [3.20](#lem-una), and Proposition [3.22](#prop-buegress) on depth-four order, with Proposition [3.23](#prop-buingress) then stating that the prior conditions are reconstructed from the balanced state. The gyration itself encodes the order of composition, since gyr[a,b] is defined through the two different ways of composing a and b, so the sequence of the stages is a property of the algebra. The progression CS → UNA → ONA → BU cannot be reversed without contradiction, and that irreversibility is the arrow of time.

<a id="sec-discussion"></a>

<a id="discussion"></a>

## Discussion

<a id="formal-assurance"></a>

### Formal Assurance

The finite consequences of the model are carried by two independent formal layers. The executable kernel, the Holonomic Quantum Virtual Machine (hQVM), realizes the carrier in exact integer arithmetic, with 412 verified features across its test tiers covering the group law, the shell census, the pedigree statistics and the gravitational plaquette census. The exact claims are certified separately in Lean 4 with Mathlib under an audited axiom set, in 308 theorems and lemmas across 14 modules. The axiom audit reports that every theorem depends only on the standard logical axioms of Lean, which are propositional extensionality, classical choice and quotient soundness, and that no local admission and no custom axiom is used.

The certified claims cover the themes the argument relies on.

- In logic, the Kripke entailment table for the five conditions, and the four-world countermodel showing that the first two do not entail memory, which is why that entailment carries a hypothesis on the frame size.

- In holonomy, the path identities, the conjugation result and the Thomas–Wigner closed form, with certified bounds on the aperture, 5/256 < Δ < 11/512, the uniqueness of the nearest 256-tick integer and a rational interval for 48Δ.

- In the constants, the aperture partition, the invariants Q_G m_a² = 1/2 and s_p/m_a² = 4π², and the base and staged forms of α_0.

- In geometry, the involution -I of SU(2) with its square, determinant, unitarity and centrality, and the release of three-dimensional structure with six degrees of freedom.

- In Hilbert space, the cyclic orbit of the continuum GNS target and the non-unitarity of the first-order phase.

- On the carrier, the finite Hilbert action of byte and gate words, the Yang–Mills finite gap with its continuum hypotheses stated as hypotheses, and the pedigree kernel identities.

Lean proves consequences of the exported mathematical model, and the correspondence of that model to the frozen kernel is checked in Python on the domain declared for each correspondence gate. Neither layer proves the correctness of the Python interpreter or of the Lean implementation, and the continuum transfer steps that remain open are stated as hypotheses on the theorems that use them. Every physical number in the paper is evaluated from the thresholds, the carrier census or the holonomy closed form. Two measured anchors enter: the electroweak scale v and the Planck-scale anchor E_CS.

<a id="hilberts-sixth-problem"></a>

### Hilbert’s Sixth Problem

Hilbert’s sixth problem [1](#ref-hilbert1900) asked for the axiomatization of physics on the model of geometry, where a small set of axioms entails every theorem of the subject. The problem has resisted a complete answer because physics states its principles as independent postulates, and an axiomatization that takes the conservation laws, the dimension of space, the quantum of action and the coupling constants as given has restated the subject rather than grounded it.

The Common Governance Model grounds them in one requirement, ancestry conservation, through a chain of exact steps. The requirement is that every distinguishable state remain traceable to a common source while remaining distinguishable from every other, and its least realization is a three-member relation of descent, two contributors and one result, that carries a direction. On a finite medium that relation is arithmetic. A pedigree of depth g has 2^g ancestral positions, so on a carrier of N states every pedigree collapses at depth log_2 N, the expected time to the first meeting of two lineages has a closed form, and the route difference between two lines that meet is a central translation that no later operation alters. Energy conservation is the first physical consequence, since the distinctness of routes under a restricted alphabet and the virial condition of a bound configuration are one condition read at two scales.

The holonomy of the BU dual-pole loop is the second step, and it is where the constants enter. A closed path through the two poles returns with a residual rotation whose angle has a closed form in the stage thresholds, the residual leaves a gap of about two percent between the cycle and complete closure, and that gap fixes the resolution of any prior. The complete solid angle, the aperture amplitude, Newton’s constant and the fine-structure constant then follow from the same closure at the two anchors. The dimension of space enters as the condition under which the cycle can be composed at all, since the algebra of the two transitions closes in three dimensions. Space, the constants and the conservation laws are therefore consequences of one requirement, and the requirement is stated before any of them is assumed. That reduction is the form of answer Hilbert asked for.

<a id="subsec-info-theory"></a>

<a id="information-theory-of-the-kernel"></a>

### Information Theory of the Kernel

<a id="the-kernel-as-a-shannon-channel"></a>

#### The Kernel as a Shannon Channel

The kernel of Section [3.1](#subsec-carrier), the Holonomic Quantum Virtual Machine (hQVM), is the native computational carrier of the model and a finite medium that stores and transports information, and Shannon’s theory applies to it exactly. Shannon’s theory of communication [6](#ref-shannon1948) is organized around a channel with an input alphabet and an output alphabet joined by a conditional law, and its fundamental quantities are the mutual information between input and output and the capacity, the largest mutual information over all input distributions. The kernel realizes that architecture twice, since the carrier itself is a pair of conjugate faces and the byte alphabet is an input whose transition induces an output on the six-bit chirality register. Each of Shannon’s quantities therefore has an exact finite counterpart on the kernel, and the counterparts need no asymptotic limit.

The first counterpart is the entropy of the future cone. From any state, the number of distinct states reachable after n byte steps has an entropy that is exact. It is zero at n = 0, seven bits at n = 1, since 128 distinct next states are reached and each twice, and twelve bits at every n ≥ 2, which is the full information width of the carrier. Shannon’s source entropy is a rate obtained in the limit of long blocks, and the kernel reaches its limit in two steps, so the typical set of the process is the whole manifold and not an asymptotic subset. The per-byte capacity is correspondingly exact, with a Shannon entropy and a min-entropy that are both seven bits and of zero variance over the 256-byte alphabet.

The second counterpart is the reachability of a restricted alphabet, which is the coding theorem of the kernel. Shannon’s coding theorems bound the rate a channel can carry for a fixed channel law, and on the kernel the bound is the percolation result of Section [3.1](#subsec-carrier), which is exact. If a set of admitted bytes A spans a transport subspace of rank r(A), the reachable set has 2^(r(A)) states in each conjugate factor and
<a id="eq-sqrt-law"></a>

```
|Reach(A)| = (2^(r(A)))², log_2|Reach(A)| = 2 r(A),
```

which is the relation of Figure [3](#fig-reachability-scaling). The full information width of twelve bits requires r(A) = 6 together with a byte of odd weight, since even-weight bytes preserve the parity of the shell and confine a restriction to 32² = 1024 states. When each byte is admitted independently with probability p, the rank of the admitted set is a random variable with a known distribution [5](#ref-kolmogorov1933), and the expected coverage, its susceptibility and its threshold follow as exact functionals of p. Two protocols give two thresholds, at p_c ≈ 0.0908 and p_c ≈ 0.1053, and five coverage criteria turn on at distinct generator fractions, so a measurement of where coverage turns on identifies which criterion a process uses.

The third counterpart is the thermodynamic form of the same structure. Shannon’s statistical reading of information uses ensembles whose partition functions are exponential and whose exactness waits on a thermodynamic limit, whereas the kernel has an occupation ensemble that is exact without one. A state weighted by λ per unit of shell has the partition function
```
Z_1(λ) = 64 (1+λ)⁶,
```

where the factor 64 is the degeneracy of the horizon and the sixth power counts the six transport modes. The mean shell is ⟨N⟩ = 6λ/(1 + λ) with variance 6λ/(1+λ)², so occupation condenses at one horizon as λ → 0, spreads evenly at λ = 1 and condenses at the other as λ → ∞, and at λ = 1 the mean shell is three, which is the holographic redundancy of the carrier at its own scale. The Shannon entropy of the occupation is 6 + 6h_2(ρ) bits, with ρ = λ/(1+λ) the occupation density and h_2 the binary entropy function, so the six bits of horizon degeneracy and the six-mode excitation entropy are separated exactly.

The fourth counterpart is the spectral form of the channel. Byte transport on the chirality register is the translation χ' = χ ⊕ q of Section [3.1](#subsec-carrier), and the sequential composition of bytes is a convolution on GF(2)⁶. The Walsh–Hadamard transform is the exact spectral dual of that group, and it replaces the Fourier integral of continuous channel theory with a 64-point transform in integer arithmetic. Condensation and spectral structure are then the same quantity read in two charts, since the effective support of an occupation distribution and its spectral energy are equal by the Plancherel identity on the register.

<a id="structural-computation"></a>

#### Structural Computation

The computational consequences of the channel are structural, which means that they are certified before any workload is run. The hidden subgroup of the q-map is resolved in one step, where a classical procedure needs a number of steps of the order of 64, the Deutsch–Jozsa discrimination is exact in one step against 33 classical queries, and the Bernstein–Vazirani secret is recovered in one step against 6. Each follows from the algebra of the kernel and not from a circuit that is executed, and each is verified by exhaustive enumeration. The kernel carries 412 verified features across its test tiers, and every one of them is a property of this kind, so the count measures how much of the machine’s behaviour is settled by its algebra alone.

The same algebra carries the structure that holonomic quantum computation treats as a universal computational model [18](#ref-zanardi1999), [19](#ref-pachos2000). There, quantum gates are realized as the geometric phases of closed loops in a control space, and the computation is independent of the path’s parametrization because it depends only on the loop’s geometry. The kernel is the loops of Section [4.1.1](#subsec-bu-holonomy) realized as an exact finite-state machine on GF(2), so their holonomies are computed in integer arithmetic. Lifted to a Hilbert space, the six modes factorize into independent Bell pairs, the CHSH inequality saturates the Tsirelson bound, teleportation is exact, and the loop angle of Equation [(30)](#eq-delta-bu) lies far from every Clifford angle, which supplies the non-Clifford resource that universal quantum computation requires. Where the literature realizes these gates by adiabatic or non-adiabatic control on quantum hardware, the kernel instantiates the same geometric structure on silicon.

<a id="gyroscopic-asi"></a>

#### Gyroscopic ASI

The kernel was developed as the technical core of Gyroscopic ASI and serves as an alignment kernel for AI systems. Gyroscopic ASI is an infrastructure for multi-domain network coordination that establishes the structural conditions for collective superintelligence governance and for seamless cooperation between humans and machines in the era of transformative artificial intelligence and artificial general intelligence [48](#ref-gyroscopic2026), [47](#ref-bostrom2014). It is not an autonomous agent and does not interpret content or set policy, so the question it answers is which properties a human–machine collective must have before any content is interpreted or any policy is set, and the eight states of the model are the answer. A collective that is to act as one must keep every contribution traceable to a common source and every contributor distinguishable from every other, which is identity and individuality, and it must settle an outcome and then reconstruct how it was settled. The kernel is the least machine that does all four, and it provides shared state, verifiable provenance and replayable measurement, while accountability stays with humans.

Its native computational object is the occupied shared state. The kernel turns an append-only byte log into a single reproducible state, so any two parties holding the same log compute the identical state without a trusted server, a timestamp or a learned model, and when many parties replay the same log they occupy the same state, which the architecture calls the QuBEC, the condensed computational object of the medium. Intelligence in this architecture is stored in the live occupation of that state, and the XOR crossover between the passive face that records the past and the mutated face that commits the future is the native act of inference. Because the medium is finite, exploration and mixing are exact algebraic operations, and the capacity of the architecture to coordinate is a property of the 412 certified features of the kernel.

The architecture bears on the mathematical theory of machine intelligence. Legg and Hutter [9](#ref-legg2007) define the intelligence of an agent π as its expected reward across all computable environments μ, each weighted by 2^(-K(μ)) where K(μ) is the Kolmogorov complexity of the environment,
```
Υ(π) = ∑_(μ ∈ E) 2^(-K(μ)) V_(μ)^(π),
```

so that an agent scores higher the more environments it handles and the less description those environments need. The kernel bears on both terms. The transition rule is a short program that generates the whole 4096-state manifold, so the environments the architecture admits have low Kolmogorov complexity and carry high weight in the sum, and the performance of the kernel on a task is settled by its algebra before any computation is run, so the reward term is a structural property of the carrier rather than the output of a search. Generality and performance are therefore both consequences of the same short rule, which is the sense in which the architecture is a candidate for the collective superintelligence it is built to govern.

<a id="subsec-instruments"></a>

<a id="gyroscopic-instruments"></a>

### Gyroscopic Instruments

The gyroscope of Figure [1a](#fig-gyroscope-pedigree)A is one mechanical description of the four named conditions, and its degrees of freedom are the coordinates of the carrier. The direction of the axis is a point on the sphere S², whose area is Q_G, and the rotation about the axis is a phase on S¹, so the rotor and its axis carry 2+1 rotational coordinates. Nested gimbals give the cumulative count
<a id="eq-gimbal-count"></a>

```
1+2+3 = 6 = dim SE(3),
```

which is the number of coordinates of a rigid configuration. The rotor returns to its spatial configuration after a turn of 360° and to its oriented state after the double turn 720° = Q_G, which is the spinorial double cover under which the aperture amplitude is fixed.

The instruments described in this subsection measure the same loop integral in different media: counter-propagating optical modes, quantized flux in a rotating superconductor, matter-wave interference, and the gravitomagnetic term of a terrestrial ring.

A ring-laser gyroscope compares two coherent modes propagated in opposite senses around one closed path, and its beat is the readout of the transport channel. For enclosed area A, perimeter P, angular velocity Ω and wavelength λ [38](#ref-allegrini2012), [39](#ref-tartaglia2014), the Sagnac phase and the beat frequency are
<a id="eq-sagnac"></a>

```
Δφ = (8π Ω·A)/(λ c)
= (2Q_G Ω·A)/(λ c),
 
Δν = (4 Ω·A)/(λ P),
```

and the prefactor 8π = 2Q_G is the two-sheet factor that closes the action of Equation [(59)](#eq-h-carrier) and enters the Einstein coupling. The wavelength of a cavity mode is the perimeter divided by the mode number, and for the grade-two mode of Equation [(60)](#eq-mode-15) it is λ = P/15 with mode frequency ν_15 = 15c/P, so the transport constant is recovered as c = Pν_15/15. A triangular cavity is the three-edge loop of the descent relation, and a four-mirror square cavity is the four-stage closure of the cycle.

A rotating superconductor produces the London field, and the quantization of its flux is the readout of the action channel. The field, the flux quantum and the quantization condition are
<a id="eq-london"></a>

```
B = −(2m_e/e) Ω,
 
Φ_0 = h/2e,
 
2eBA_L = nh,
```

with m_e the electron mass, e the elementary charge, B the field magnitude, A_L the loop area and n the flux number. Eliminating the field gives h = -4m_eA_LΩ/n, and under the action closure of Equation [(59)](#eq-h-carrier) the flux quantum and the loop area read
<a id="eq-london-closure"></a>

```
Φ_0 = Q_Għ/4e,
 
A_L = nQ_Għ/(8m_e|Ω|).
```

The optical ring reads the transport relation through the Sagnac phase, the superconducting loop reads the action relation through the quantized flux, and both read the same angular variable of the carrier cycle.

A matter-wave interferometer gives the third readout. Two arms of rest mass m enclosing an oriented area A accumulate the phase
<a id="eq-matter-sagnac"></a>

```
φ_matter = (2m Ω·A)/(ħ)
= Q_G (m Ω·A)/h,
```

which a Bose–Einstein condensate gyroscope realizes with Bragg momentum transfer between the arms [40](#ref-krzyzanowska2022). The optical loop carries two counter-propagating sheets, which is the factor 2Q_G of Equation [(75)](#eq-sagnac), while the matter-wave trajectory is one worldline, which is the factor Q_G, so the factor of two between the optical and the matter-wave phases is the two-sheet factor of the carrier. The finite form of the loop phase is the accumulated placement difference of Section [3.1](#subsec-carrier),
<a id="eq-path-memory"></a>

```
P_L = u_L ⊕ u_0 = ⨁_i (χ_i ⊕ ε_(a,i)),
```

whose continuous limit is the matter-wave Sagnac phase. The two faces of the record are the two arms of the interferometer, the accumulated placement is the enclosed phase, and the occupation ensemble of the medium, whose partition function is Z_1(λ) = 64(1+λ)⁶, is the finite counterpart of the macroscopic occupation a condensate measures. *Status: Deductive on the carrier, under the instrument identifications; the optical, flux and matter-wave relations are established equations of the instruments.*

The rotation readout extends to the gravitomagnetic correction. The beat of a terrestrial ring carries three terms, the kinematic Sagnac term of the Earth’s rotation, the gravitoelectric correction of the Newtonian potential and the gravitomagnetic term of the Earth’s angular momentum [38](#ref-allegrini2012), [39](#ref-tartaglia2014). The first is measured at Ω_E = 7.29×10⁻⁵ rad s⁻¹, and the gravitomagnetic term is of order 10⁻¹⁴ rad s⁻¹, a fraction 10⁻⁹ of the first. The carrier-side prediction is the equality of transport, since the photon record and the material clock accumulate depth by one law and the gravitational radiative channel propagates at the transport constant, v_gw = c. The multimessenger event GW170817 bounds any difference between the gravitational and the electromagnetic propagation speeds below 3×10⁻¹⁵ of c [41](#ref-abbott2017). *Status: Programme.* The gravitomagnetic terms are the prediction of the model read through established instrument equations, and the ring-laser and matter-wave instruments now in operation test them.

<a id="relationship-to-alternative-frameworks"></a>

### Relationship to Alternative Frameworks

The model differs from existing programs in what it takes as given and what it derives. String theory [29](#ref-polchinski1998) and loop quantum gravity [30](#ref-rovelli2004) begin from physical primitives, strings and spin networks, and derive dynamics from their properties. Causal set theory [27](#ref-sorkin2003) reconstructs spacetime from a partial order, algebraic quantum field theory [28](#ref-haag1996) postulates a net of operator algebras satisfying locality and covariance, and the axiomatic reconstructions of Hardy [53](#ref-hardy2001) and of D’Ariano, Chiribella and Perinotti [54](#ref-dariano2015) derive quantum theory from operational axioms. General relativity is the principle-based case, since it begins from the equivalence principle and the constancy of c and derives its geometry. The conservation laws stand in a different relation to all of these. Noether’s theorem [2](#ref-noether1918) derives each conserved quantity from a symmetry of the action, so energy conservation is a consequence of time-translation invariance within a theory that already has an action and a time. The Common Governance Model begins one step earlier, from a requirement that names no physical object, since the common source is a condition on the traceability of states and not a string, a network or an algebra, and it derives spacetime, the constants and the conservation laws as necessary consequences of closure. Energy conservation is therefore a result of the model and not an input to it, and the time-translation invariance that Noether’s theorem presupposes is among the consequences. String theory leaves the choice of compactification open and loop quantum gravity requires a cutoff, whereas the conditions of the model follow from its depth structure and leave no such choice.

<a id="sec-extensions"></a>

<a id="extensions-of-the-structure"></a>

### Extensions of the Structure

The eight states and the aperture are fixed without any reference to what is being observed, so the same structure applies wherever a system must keep ancestry intact under repeated operations. Five extensions carry the structure outside the electroweak sector, into nuclear structure, quantum field theory, biology, the genetic code and cosmology.

<a id="nuclear-structure"></a>

#### Nuclear Structure

Nuclear binding energies near a few MeV, isomeric excitations near a few eV and electroweak masses near a hundred GeV lie on one logarithmic ruler whose tick is the aperture gap Δ. A coordinate on that ruler is the number n(E) = log_2(v/E)/Δ of Section [4.4](#subsec-gravity), and the model places every nuclear energy level on it without a parameter of nuclear physics. The lowest known nuclear excitation is the first placement. The electroweak sector closes at the fifth grade of the aperture, and the sixth grade is the first excitation above that closure, so the energy of the isomeric state of thorium-229 is
```
E_min = v ρ² (Δ⁶/√5) 2^(C_3 Δ²) = 8.3563 eV,
```

with v the electroweak scale, ρ the closure ratio of Equation [(31)](#eq-rho-delta) and C_3 = C(6,3) = 20 the number of chirality words in the central shell, against the measured 8.3557335(8) eV [52](#ref-zhang2024th). The deuteron binding energy is the strong bare scale dressed by a tensor term,
```
E_d = v Δ³ + v Δ⁴ (2/√5) = 2.2242 MeV,
```

whose first term is the bare strong scale of 2.1838 MeV and whose second is a tensor correction of 0.0404 MeV, against the measured 2.224566(84) MeV derived from the PDG 2024 masses [34](#ref-pdg2024). The tensor term is 1.82 percent of the total, and its carrier move is a structural parallel to the pion, the Goldstone mode of chiral symmetry breaking. Both energies are fixed by the aperture grades and the constants of Section [4.4](#subsec-gravity), and no energy of nuclear physics enters either.

The same carrier also carries the quantum numbers of a nucleus. Charge, neutron number, spin and parity are encoded in the six-bit chirality register of Section [3.1](#subsec-carrier), and alpha decay preserves the register while beta decay advances it by one shell. Across the IAEA LiveChart catalog the encoding preserves chirality shell and parity for all 314 alpha parents and all 801 beta-minus parents [35](#ref-iaea). The seven magic numbers 2, 8, 20, 28, 50, 82 and 126 [50](#ref-mayer1955) then appear as the large gaps of a Nilsson spectrum [51](#ref-nilsson1955) whose spin-orbit and deformation couplings are fixed by the same constants that fix the electroweak ruler, and no nuclear parameter enters.

*Status: Deductive, with Agreement for the two energies, Reading for the register census and the pion parallel.*

<a id="the-yangmills-mass-gap"></a>

#### The Yang–Mills Mass Gap

Pure Yang–Mills theory in four dimensions is expected to have a mass gap, a strictly positive lower bound on the mass of every state above the vacuum. To prove that such a gap exists on continuous spacetime is one of the Millennium Prize problems of the Clay Mathematics Institute, and the difficulty of the problem is that the gap is an infrared property of a theory whose perturbative expansion knows nothing about it. The model solves the problem on the finite carrier, where the solution is complete and exact. Identity requires that the vacuum remain reconstructable and individuality requires that excitations above it be distinguishable. A vanishing aperture would make every sequence of operations reversible and leave no excitation that could be separated from the vacuum, and the aperture is strictly positive. The strictly positive aperture therefore forces a strictly positive spectral floor in the gauge-invariant sector of the carrier, and the floor is an identity of the carrier rather than a bound on an observable. The commuting fraction of the sector is 1/64, its defect spectrum is binomial in the six transport modes, and the multiplicity of grade two is 15, and each of these is certified.

The continuum mass is the readout of that floor at the electroweak scale. With C_2 = 15 the grade-two multiplicity, the lightest gauge-invariant excitation of the pure SU(2) sector has the mass
```
m_gap = C_2 v Δ² ≈ 1.582 GeV,
```

which lies inside the 1.5 to 1.7 GeV range of lattice determinations for the lightest scalar glueballs [43](#ref-morningstar1999), [44](#ref-lucini2001), [45](#ref-chen2006). *Status: Deductive.* The gap on the carrier is proved, the Lean layer certifies it under the audited axiom set, and the readout to a continuum mass carries the infinite-volume limit, the uniform spectral floor and the reconstruction theorem of Osterwalder and Schrader [32](#ref-osterwalder1973) as explicit hypotheses on the theorem that states it. The value is refuted by a lattice determination of the pure SU(2) glueball mass that excludes it.

<a id="the-genetic-code"></a>

#### The Genetic Code

The genetic code is a mapping from nucleotide triplets to amino acids, and it is the one natural system in which a finite alphabet stores ancestry. The carrier of the model reproduces its structure. A nucleotide is a two-bit symbol, a codon is a six-bit word and therefore a point of the 64-state horizon of Section [3.1](#subsec-carrier), and an ordered pair of adjacent codons is a point of the 4096-state carrier. An overlapping four-nucleotide window is an edge of the de Bruijn graph on that horizon [7](#ref-debruijn1946), and it carries exactly the eight bits of the byte of Section [3.1](#subsec-carrier). Translation is then a walk on the carrier in which the codon pair is the state and the ribosome advances one codon per step.

The genetic code is a quotient of codon space in which codons that specify the same amino acid form one fibre, and the structure of the fibres follows from balance. Variation in the third base of a codon is free within a fibre, and variation in the first base is also largely free, so together they span a four-dimensional plane on which the meaning of a codon is unchanged. The meaning is protected at the middle base, which carries a two-dimensional fold of the kind the balance condition imposes, and two codons generate that fold. The stop codons are the boundary of a reading frame, and serine is the one amino acid whose codons are split across the fold, so the two act as the generators that complete the plane. The amino-acid hydropathy, a measure independent of the model, changes least at the middle base and most at the third, which confirms the placement. Under these constraints the standard code is one of 512 labeled codes, and every known natural variant departs from the standard along one of the two generator directions. *Status: Reading.* A natural code that reassigns a codon in the interior of a complete codon box, or that opens the middle base widely while keeping the remaining constraints, refutes the classification.

<a id="organismal-allometry"></a>

#### Organismal Allometry

An organism conserves ancestry in the same sense as any other coherent system, since its structure must remain traceable to a single developmental origin while its parts remain distinguishable. A mammal is a bounded transport network that delivers resources from a surface to a bulk, and the exponent that relates the size of the bulk to the size of the surface follows from the dimension of the carrier. The carrier has six transport modes, the three rotational and three translational degrees of freedom of Section [4.6.1](#subsec-gyrogroup), and at thermal equilibrium the mean number of active modes is three. Three scales of organization give three exponents. The kernel product geometry gives 1/2, surface exchange in three dimensions gives 2/3, and network delivery with three effective dimensions gives 3/4, the exponent of the West–Brown–Enquist model [55](#ref-west1997). The two last exponents bound the measured metabolic exponents of mammals, with resting rate near the surface value and active rate near the network value.

The same channel basis separates biological time into two channels. Maintenance time, the time to circulate resources, scales with mass to the power 1/4, and construction time, the time to build the network, scales with mass to the power 3/16. Mammalian gestation and weaning periods follow the construction exponent, and lifespan follows a mixture of the two. The aperture also sets the energy scale of metabolism. At mammalian body temperature the gap gives a chemical activation energy of
```
E_a = (k_B T)/(2Δ) ≈ 0.645 eV,
```

with k_B the Boltzmann constant and T = 310 K, which lies inside the band of 0.6 to 0.7 eV measured for aerobic metabolism [55](#ref-west1997). The claims are graded by their derivation. The exponents follow from the channel basis alone. The physiological quantities that require one further assumption, such as aortic radius, are conditioned on the West–Brown–Enquist assumption of a size-independent pressure drop, and development, brain mass and the scaling of cities are structural hypotheses tested against external data. *Status: Deductive, with Agreement for the exponents and the activation energy, Programme for the structural hypotheses.* A regime-controlled mammalian metabolic exponent outside the closed interval from 2/3 to 3/4 refutes the channel basis.

<a id="the-cosmological-shell"></a>

#### The Cosmological Shell

The conversion of discrete carrier steps into continuous gravitational depth does not happen everywhere on the carrier at once. Under the shape projection that maps the 4096 carrier states onto the 64 chirality shapes, the projection is a submersion at the five interior shells and degenerates at the two horizons, where the fibre velocity vanishes for half of the steps. At the equality horizon and the complement horizon the spatial increment therefore vanishes, and the conserved record continues as temporal depth. The two horizons are at once the stationary turning points of the motion, the bounds of the gravitational interval, the empty and full classes of the shell census and the inner and outer faces of one shell, which is the cosmological shell.

The shell has an exact width in carrier steps. The transport measure of the kernel is the ratio of the depth of one eight-step holonomy cycle to the aperture, and it is the rational number
```
τ_cycle/Δ = 4 ∑_(k=1..5) C(6,k)³ / (64 ∑_(k=0..6) C(6,k)²) = 7591/7392,
```

in which the numerator sums the cubed multiplicities of the five interior shells and the denominator is the Vandermonde sum over all seven. Since one carrier step advances the depth by one eighth of the cycle depth, the accumulated depth reaches the aperture threshold after
```
d = 8Δ/(τ_cycle) = 8 · 7392/7591 = 59136/7591 ≈ 7.790 steps,
```

which is 0.974 of a complete cycle, and the inner conversion face lies at two steps, where the depth-four half-word completes its involution and cancels all six chirality components. The conversion zone between spatial extension and temporal depth is therefore 5.79 steps wide. An interrupted cycle retains the permanent diagonal memory while preserving the observable shape, so the shell is where a record of the path survives the conversion. *Status: Deductive.* The ratios are identities on the carrier and the cycle depth is the same quantity that fixes the gravitational coupling.

<a id="limitations-and-future-work"></a>

### Limitations and Future Work

Each extension of Section [5.6](#sec-extensions) is a result of the model with its own analysis, verification scripts and, in several cases, formal proofs, and the full derivations are archived with the manuscript [49](#ref-cgmsoftware2025) in a corpus of 41 analyses, about 111,000 lines of experiment code and 14 Lean modules carrying 308 theorems.

The carrier has 4096 states and is exhausted in integer arithmetic, so no finite claim depends on sampling. The continuum quantities are evaluated on finite grids, so their precision is the precision of the grid and of the floating-point arithmetic rather than of the state space, and the coupling is stated at the kernel order, with the corrections to higher order carried in the analyses that accompany it.

The gap of the Yang–Mills construction is proved and certified on the carrier, and its expression as a continuum mass is stated under the infinite-volume limit, a uniform spectral floor and the Osterwalder–Schrader reconstruction as hypotheses on the theorem that states the readout.

Four directions of future work follow. The continuum bridge of the Yang–Mills construction is to be completed, which discharges the hypotheses just named by establishing the uniformity of the local net in the infinite-volume limit, the regularity of the limiting Schwinger functions and the identification of the grade-two excitation as the physical state. The gravitational exterior of Section [4.4](#subsec-gravity) is static and spherical, and its extension to dynamical scalar-tensor evolution would carry the model from the configuration it solves in closed form to the configurations that radiate. The refractive depth that fixes Newton’s constant has one construction, and a shell-space path integral would give it an independent verification. The cosmological predictions of the model, among them the shadow area and the gravitational-wave memory, are to be tested with the next generation of observatories such as LISA and the Square Kilometre Array. On the side of information, the kernel-hosted inference paths of Gyroscopic ASI are to be developed as practical applications of the structure. Two mathematical developments run alongside these, a categorical semantics for the operational requirements that would unify the core logic with the requirements imposed on continuous flows, and a uniqueness proof of the GNS representation through Tannakian reconstruction of its data.

<a id="sec-conclusions"></a>

<a id="conclusions"></a>

## Conclusions

The argument began from energy conservation and asked what a system must satisfy for a quantity to remain constant under change, and the answer is that the present state must retain the states from which it came. Two properties hold that retention together. Identity requires recoverability of the prior state, and individuality requires distinguishable outcomes. Their joint conservation under repeated operations is ancestry conservation, and it is the requirement from which everything else follows. It rests on one assumption, that every distinguishable state traces to a common source through a two-contributor descent whose two traversal orders are mirror images. From it follow two lemmas, that the two orders of composition are neither always equal nor always opposed, and two propositions, that four alternating operations close a cycle and that the cycle reconstructs the conditions that produced it. The eight states of the sequence are complete and make no reference to scale.

The requirement becomes arithmetic on a finite medium. A pedigree of depth g has 2^g ancestral positions, so on a carrier of N states every pedigree collapses at depth log_2 N. The expected time to the first meeting of two lineages has a closed form, and the route difference left by a meeting is a central translation that no later operation alters. Energy conservation is the first physical consequence, since the distinctness of routes under a restricted alphabet and the virial condition of a bound configuration are one condition read at two scales. The carrier that realizes the sequence exactly has 4096 states, the square of a horizon of 64, and its reachable set remains the square of a surviving root under every restriction of the alphabet.

The BU dual-pole loop leaves a residual, and every constant follows from it. The ratio of the loop angle to the aperture amplitude closes to 97.93 percent and leaves a gap of 2.07 percent, and the gap fixes the resolution of any prior. The speed of light and the quantum of action are the transport and action constants of the same carrier, and the complete solid angle, Newton’s constant and the fine-structure constant follow at the two anchors. Newton’s constant lies 0.101 parts per million from the CODATA value, inside its 22 ppm uncertainty, and the fine-structure constant at the kernel order lies 319.43 parts per million above the measured value. The dimension of space is fixed by the closure of the two transitions in three dimensions with six degrees of freedom. The two couplings satisfy the product identity α_0ζ = ρ⁴/(π√3), in which the aperture amplitude cancels, where α_0 is the fine-structure constant and ζ the ratio of the complete solid angle to the geometric mean action.

One gap places every scale. The energy of a state is fixed by its coordinate on a logarithmic ruler whose tick is the aperture gap, and the coordinate counts the powers of the gap that separate an energy from the electroweak scale, multiplied by integer coefficients that count shell populations. The thorium-229 isomer lies at v ρ² Δ⁶/√5 and the deuteron binding at v Δ³ plus a tensor term, and the lightest glueball is the gap applied to the grade-two sector of the carrier. Energies that span ten orders of magnitude, from the electroweak scale to a nuclear isomer of a few electronvolts, are placed by powers of one dimensionless number and integer multiplicities, with no parameter of nuclear or particle physics entering. The known interactions are not placed in one gauge group, and the model establishes instead that the scales on which all of them act are powers of one geometric quantity, the residual rotation of the BU dual-pole loop compared with the aperture through which the loop is observed.

Five extensions carry the structure outside the electroweak sector, each with the status it carries. In nuclear structure the same ruler places the thorium-229 isomer and the deuteron binding within the uncertainty of the measured values, and a register of six bits encodes the quantum numbers of a nucleus. In quantum field theory the aperture forces a strictly positive spectral floor in the gauge-invariant sector of the carrier, and the readout at the electroweak scale gives a lightest glueball at 1.582 GeV. In biology the six transport modes of the carrier give the metabolic exponents 2/3 and 3/4 that bound the measured mammalian values, and the gap fixes the activation energy of aerobic metabolism at 0.645 eV. In the genetic code a codon is a point of the 64-state horizon, the standard code is one of 512 codes that satisfy the balance condition, and every known natural variant departs from it along one of two directions. In cosmology the finite steps of the carrier become continuous gravitational depth across a shell of 5.79 steps, which is the interval in which a record of the path survives the conversion of space into time.

That requirement is stated without reference to any physical object. It names no particle, no field, no spacetime and no constant, and everything the model derives follows from it as a consequence of closure. Energy conservation is one such consequence, and so is the time-translation invariance that Noether’s theorem [2](#ref-noether1918) presupposes. Physics is therefore grounded in one requirement, and the quantities it usually postulates are derived from it. The derivation reaches the scales on which the interactions act and stops at the interactions themselves, since the model places no cross section and no scattering amplitude on the ruler, and the unification it establishes is a unification of scales.

The requirements also carry their own refutation: the four tests of Section [2](#sec-epistemic) bear against the dimensional result, the electromagnetic identification, the coupling and the mass-gap readout.

The finite-state kernel that realizes this eight-state sequence is the technical core of Gyroscopic ASI [48](#ref-gyroscopic2026), [47](#ref-bostrom2014), an infrastructure for multi-domain network coordination that establishes the structural conditions for collective superintelligence governance and for cooperation between humans and machines in the era of transformative artificial intelligence and artificial general intelligence, with accountability remaining with humans. The same short transition rule gives the environments the architecture admits low Kolmogorov complexity [9](#ref-legg2007), so its generality and its performance are consequences of one rule. The physics and the information architecture are two applications of one statement about what it is for a system to keep its history intact.

The properties physics usually postulates are consequences of that one requirement, and the residual of the BU dual-pole loop through which it is observed is the quantity that fixes the scales of the physical world.

<a id="appendix-a-proof-of-three-dimensional-necessity"></a>

## Appendix A: Proof of Three-Dimensional Necessity

The five foundational conditions yield exactly three spatial dimensions with six degrees of freedom as the unique solution. The proof proceeds through working in the completed free Lie algebra L̂(X,Y) with formal exponentials, a Baker–Campbell–Hausdorff (BCH) lemma connecting Proposition [3.22](#prop-buegress) (BU-Egress) to Lie algebra structure (yielding sl(2)), selection of the compact real form su(2) via the L²(S²) representation with Q_G = 4π, lemmas on rotational and translational degrees of freedom, and a non-existence theorem for n ≠ 3.

The operational regime of continuous flows, reachability from S, simple Lie closure, and GNS-supplied compactness is defined in Section [3.3.5](#subsec-operational-req). Its role is to supply the interpretation under which the modal conditions act on continuous unitary flows.

<a id="formal-lie-algebra-characterization"></a>

### Formal Lie Algebra Characterization

The characterization has two stages, the first an algebraic characterization in the completed free Lie algebra L̂(X,Y) with formal exponentials that constitutes sl(2) structure, and the second a representation stage that realizes the compact real form su(2) on L²(S²) via Q_G = 4π. The Lie-theoretic background is that of Hall [23](#ref-hall2015).

In the algebraic stage, we work with formal non-commutative symbols X, Y (no inner product, no skew-adjointness). The modal operators [L] and [R] must be formal exponentials exp(X) and exp(Y) in the completed free Lie group. We adjoin a central idempotent s (s² = s) encoding the S-world, where “φ holds at S” is expressed as s · φ · s. BU-Egress at S requires s · exp(X)exp(Y)exp(X)exp(Y) · s = s · exp(Y)exp(X)exp(Y)exp(X) · s.

In the representation stage, we select a faithful representation on L²(S², dΩ) with horizon normalization Q_G = 4π. The modal operators [L] and [R] are then realized as one-parameter unitary groups U_L(t) = e^(itX), U_R(t) = e^(itY) where X, Y are skew-adjoint operators (X^* = -X, Y^* = -Y) ensuring unitarity. This representation realizes the compact real form su(2) from the algebraically constituted sl(2) structure.

<a id="lemma-a0-bch-depth-4-closure"></a>

### Lemma A.0: BCH Depth-4 Closure

**Lemma A.0 (BCH Depth-4 Closure):** Working in the completed free Lie algebra L̂(X,Y) with formal exponentials, Proposition [3.22](#prop-buegress) (BU-Egress) requires s · exp(X)exp(Y)exp(X)exp(Y) · s = s · exp(Y)exp(X)exp(Y)exp(X) · s where s is the central idempotent encoding the S-world. Then s[X,Y]s = 0, and the antisymmetric difference D(X,Y) = 2(BCH(X,Y)-BCH(Y,X)) has the exact degree-four component 1/6[[X,[X,Y]],Y], so s[[X,[X,Y]],Y]s = 0. If spanX,Y,[X,Y] is closed under commutation, then [X,[X,Y]] = aY and [Y,[X,Y]] = -aX for some real a, and a ≠ 0 when the algebra is simple. Under simplicity and compactness the algebra is su(2), and the three-generator count is fixed independently by the gyration-group argument of the Remark after Lemma A.1.1.

**Proof:** For Z_1 = log(exp(X)exp(Y)) and Z_2 = log(exp(Y)exp(X)), we have the exact identity:
```
log(exp(X)exp(Y)exp(X)exp(Y)) = log(exp(Z_1)exp(Z_1)) = 2Z_1
log(exp(Y)exp(X)exp(Y)exp(X)) = log(exp(Z_2)exp(Z_2)) = 2Z_2
```

because exp(Z)exp(Z) = exp(2Z) in the free Lie group. Therefore, the exact difference is:
```
D(X,Y) = log(exp(X)exp(Y)exp(X)exp(Y)) - log(exp(Y)exp(X)exp(Y)exp(X))
= 2(BCH(X,Y) - BCH(Y,X))
```

This is a sum of antisymmetric Lie polynomials. BU-Egress at S requires s · D(X,Y) · s = 0 for all small t, which kills the antisymmetric tower in the s-sector. UNA requires [X,Y] ≠ 0 globally, so we have s[X,Y]s = 0 (killing the antisymmetric degree-2 component at S) while preserving global non-commutativity.

The Baker–Campbell–Hausdorff expansion yields:
```
BCH(X,Y) = X + Y + 1/2[X,Y] + 1/12([X,[X,Y]] + [Y,[Y,X]]) + ...
BCH(Y,X) = Y + X + 1/2[Y,X] + 1/12([Y,[Y,X]] + [X,[X,Y]]) + ...
```

The difference D(X,Y) = 2(BCH(X,Y) - BCH(Y,X)) contains only antisymmetric terms.

**Structural Lemma (s-sector closure):** If s(BCH(X,Y) - BCH(Y,X))s = 0 and [X,Y] ≠ 0, and spanX, Y, [X,Y] is closed, then [X,[X,Y]] = aY and [Y,[X,Y]] = -aX for some a ∈ R.

The antisymmetric difference of the two expansions is therefore
```
BCH(X,Y)-BCH(Y,X) = [X,Y] + 1/12[[X,[X,Y]],Y] + ...,
```

so D(X,Y) is twice this series and carries the same leading commutator. The degree-three terms of the two expansions are identical and cancel, so the first correction is of degree four. The exact Lyndon decomposition to degree 12 ([24](#ref-cgm3d2025), section 2c) confirms the degree-four component. The S-sector conditions fix the degree-two and degree-four projections, and the generating algebra is then fixed by the physical hypotheses beyond them: simplicity (all structure traces to one source), compactness (unitarity), and the gyration-group count of the Remark after Lemma A.1.1. The necessity of those hypotheses is exact: for X = i diag(1,-1,0), Y = E_23-E_32 and s=|e_1⟩⟨ e_1| on C³ every word of D(X,Y) contains a Y and Y|e_1⟩ = 0, so s[X,Y]s = sD(X,Y)s = 0, while X and Y generate the four-dimensional algebra u(2), which simplicity excludes (verified exactly in the same script). The sectoral constraint s· D(X,Y)· s = 0, together with s[X,Y]s = 0, yields
```
s[[X,[X,Y]],Y]s = 0.
```

The closure of the subalgebra on X,Y,[X,Y] is not supplied by the coefficient decomposition: a minimal-degree Hall word may have an exactly vanishing coefficient, and the projection of the remaining words is undetermined by sD(X,Y)s = 0 alone. The three-generator count is established by the gyration-group argument of the Remark after Lemma A.1.1, and the algebra is su(2) once simplicity and compactness are imposed.

Write the remaining commutators in this basis:
```
[X,[X,Y]] = α X + β Y + γ [X,Y],
[Y,[X,Y]] = α' X + β' Y + γ' [X,Y].
```

The Jacobi identity [X,[X,Y]] + [Y,[Y,X]] + [[X,Y],X] = 0 implies [X,[X,Y]] + [Y,[Y,X]] = 0, so [X,[X,Y]] = -[Y,[Y,X]]. Swapping X and Y shows α = β' = 0 and β = -α', γ = -γ'. Consequently [X,[X,Y]] = aY and [Y,[X,Y]] = -aX for some a ∈ R. If a = 0 then [X,Y] is central in spanX,Y,[X,Y] and the span is solvable, so simplicity gives a ≠ 0, and spanX,Y,[X,Y] is then isomorphic to sl(2) (up to real form).

The third-order BCH identities used, the statement that the depth-four third difference is that commutator, and the conclusions that global second-order balance entails commutation while non-commutation obstructs it, are certified in Lean under the audited axiom set.

<a id="simplicity-and-compactness-conditions"></a>

### Simplicity and Compactness Conditions

Since “The Source is Common” requires all structure to derive from a single origin, the Lie subalgebra generated by X and Y must be simple (no nontrivial ideals) and of compact type (from unitarity), which excludes direct-sum decompositions such as su(2) ⊕ su(2). The simple compact Lie algebras satisfying the BCH conditions from Proposition [3.22](#prop-buegress) (BU-Egress) reduce to su(2) of dimension three: a direct sum such as su(2)⊕su(2) is excluded by simplicity, and a larger simple factor carries generators that cannot be traced to the single source.

**Corollary A.3 (Simplicity from the requirement of a single source).**

In the Lie algebra g generated by the skew-adjoint operators X, Y from the unitary representation of U_L, U_R, the algebra g is simple.

Let g be the Lie algebra generated by the skew-adjoint operators X, Y in the GNS representation π_(ω) with cyclic vector |Ω⟩. Simplicity of g is required by “The Source is Common”.

**Proof:** Suppose g = g_1 ⊕ g_2 with both ideals nonzero. Each ideal is invariant under the representation, so H = H_1 ⊕ H_2 with π_(ω)(g_i)H_j = 0 for i ≠ j. A vector |Ω⟩ = |Ω_1⟩ ⊕ |Ω_2⟩ with both components nonzero is cyclic for the direct sum, so cyclicity alone does not exclude the decomposition. The exclusion is operational. The two factors commute, so each carries its own copy of the depth-two and depth-four conditions, and balance would close in each factor separately. The residual that fixes the aperture would then be a sum of two independent residuals, and no single source would determine it. The requirement that every distinction trace to one source, and that the balanced state reconstruct CS, UNA and ONA from that one source, admits one factor. Hence g is simple, and the compact simple algebra of Lemma A.0 is su(2).

<a id="lemma-a1-rotational-degrees-of-freedom-una"></a>

### Lemma A.1: Rotational Degrees of Freedom (UNA)

**Lemma A.1.1:** Representing the modal operators as one-parameter unitary groups, the foundational assumption, Lemmas [3.20](#lem-una) and [3.21](#lem-ona), and Proposition [3.22](#prop-buegress) (BU-Egress) imply that the Lie algebra generated by X and Y is isomorphic to su(2), requiring exactly three independent generators.

**Proof:** By Lemma A.0 (BCH Depth-4 Closure), Proposition [3.22](#prop-buegress) (BU-Egress) forces s[X,Y]s = 0 and the degree-four relations; three-dimensionality is supplied by the gyration-group count of the Remark below together with simplicity and compactness. By Lemma [3.20](#lem-una) (¬□ E), X and Y cannot commute (otherwise [L][R] = [R][L] absolutely, violating Lemma [3.20](#lem-una)). By Assumption [3.19](#ass-cs), U_R preserves the horizon constant while U_L does not, ensuring X ≠ 0 and Y ≠ 0 are independent. Compact type follows because X and Y are skew-adjoint in the GNS inner product, which excludes the non-compact real form sl(2,R). Simplicity is an operational constraint: “The Source is Common” requires all structure to trace to a single origin, prohibiting independent subsystems. Mathematically, this means the algebra must be simple (no nontrivial ideals), excluding su(2) ⊕ su(2) decompositions. Therefore the five foundational conditions together with unitarity and simplicity leave su(2) with three generators as the only algebra compatible with the operational regime.

**Remark** (Gyration-group count). Independently of Lemma A.0, the gyration group gives the same count. Each gyr[a,b] is a metric-preserving automorphism of the gyrogroup, so the gyrations generate a compact subgroup of the orthogonal group of the record. The smallest compact non-abelian Lie group is SU(2), of dimension three, so the non-trivial gyration required by UNA fixes at least three rotational generators, and the minimality condition excludes any larger simple factor whose generators would not trace to the single source. Both routes give exactly three rotational generators for UNA.

**Lemma A.1.2:** Under unitarity, BCH conditions, and simplicity requirements, dimensional structures with n ≠ 3 cannot satisfy the operational requirements for coherent measurement.

**Proof:** For n=2: Two-dimensional real Lie algebras are either abelian ([X,Y] = 0) or isomorphic to the affine algebra of the line (non-compact; nilpotent examples occur first in dimension three). Both cases fail under the modal requirements: the abelian option violates Lemma [3.20](#lem-una), and the affine option violates unitarity, since a non-compact real form has no faithful finite-dimensional representation by skew-adjoint operators.

**Analytic exclusion via uniform balance:** Even for non-abelian fibrations where U_L acts as a phase function while U_R is a rotation, Proposition [3.22](#prop-buegress) (BU-Egress) requires
```
‖P_S(U_L(t)U_R(t)U_L(t)U_R(t) - U_R(t)U_L(t)U_R(t)U_L(t))|Ω⟩‖ < ε
```

for every t in some open neighbourhood of 0. This means the depth-four commutator vanishes as an analytic function of t, not merely at isolated values. For fibered 2D unitary representations (U_L f)(φ) = exp(i t g(φ)) f(φ), (U_R f)(φ) = f(φ - t), uniform balance therefore enforces the functional equation
```
g(φ-2θ,t) = g(φ,t) for all |t|,|θ|<δ.
```

Fix t and expand g in Fourier modes
```
g(φ,t) = ∑_(n∈Z) c_n(t) e^(inφ).
```

The above condition gives c_n(t) e^(-2inθ) = c_n(t) for all θ, hence c_n(t)=0 whenever n≠ 0. Thus g(φ,t) = c_0(t) is independent of φ, making U_L a pure phase that leaves S invariant, contradicting Assumption [3.19](#ass-cs). Therefore no non-trivial 2D unitary representation satisfies BU-Egress uniformly. Numerical confirmation (companion script [25](#ref-hilbert2025)): as illustrated by the test case
```
U_L(t) = exp(it(cosφ + 0.3cos 2φ))
```

with rotation U_R(t), where BU-Egress fails on tested grids t ∈ {±0.01, ±0.005}.

For n=4: so(4) ≅ su(2) ⊕ su(2) has two independent simple factors. Since “The Source is Common” requires a single simple factor generated by X,Y; restricting to one factor collapses to n=3, while activating both violates simplicity. For n ≥ 5: dim so(n) = n(n-1)/2 ≥ 10; BCH conditions yield a 3D algebra, while so(n) has excess generators exceeding the required minimality.

<a id="lemma-a2-translational-degrees-of-freedom-ona"></a>

### Lemma A.2: Translational Degrees of Freedom (ONA)

**Lemma A.2.1:** Under ONA, bi-gyrogroup consistency requires exactly three translational degrees of freedom.

**Proof:** At ONA, ⊢ ¬□ O activates the bi-gyrogroup, with distinct lgyr[a,b] and rgyr[a,b]. Consistency of the left and right gyroassociative laws requires the group to be a semidirect product G ≅ K ⋉ N, where K is the gyroautomorphism group and N is a normal abelian subgroup on which K acts by automorphism. Lemma A.1 gives K ≅ SU(2). The minimal abelian N that accommodates both laws under the SU(2) action is R³, so G ≅ SU(2) ⋉ R³ ≅ SE(3). The adjoint action on R³ is faithful because a simple Lie algebra has trivial centre, and su(2) has no faithful real representation below dimension three, since its real irreducible representations have odd dimension and the two-dimensional complex fundamental is four-dimensional over R. SU(2) contributes three parameters and R³ three, giving six degrees of freedom.

<a id="theorem-a1-non-existence-for-n-neq-3"></a>

### Theorem A.1: Non-Existence for n ≠ 3

**Theorem A.1:** Requiring CS traceability for reachability, BU-Egress for uniform continuous closure, and BU-Ingress for simple Lie reconstruction, the five foundational conditions characterize n=3 as the only dimensional structure satisfying coherent measurement requirements within the stated operational regime, in which space is identified with the faithful representation space of the generated algebra.

**Proof:** By Lemma A.0, representing the operators as unitary groups, Proposition [3.22](#prop-buegress) (BU-Egress) characterizes a 3D Lie algebra with su(2)-type structure. By Lemma A.1.2, this is incompatible with n=2 (2D algebras are abelian or non-compact) and n ≥ 4 (violates simplicity or minimality). For n=3: so(3) ≅ su(2) satisfies all conditions. By Lemma A.2, Lemma [3.21](#lem-ona) requires the minimal abelian normal subgroup on which su(2) acts faithfully; this is R³ (standard representation), yielding SE(3) = SU(2) ⋉ R³ with 6 DOF. The gyrotriangle closure δ = 0 at angles (π/2, π/4, π/4) is satisfied in 3D. All foundational assumption, lemmas, and propositions hold. The Hilbert model on L²(S²) (Appendix E) realizes this structure; S¹ models cannot satisfy Lemmas [3.20](#lem-una) and Proposition [3.22](#prop-buegress) uniformly under unitarity; so(4) models violate simplicity.

**Explicit Exclusion for n=4.** Suppose the generators X, Y span both factors of so(4) ≅ su(2) ⊕ su(2). Write X = X_1 + X_2 and Y = Y_1 + Y_2 with (X_i,Y_i) ∈ su(2) for i=1,2. The commutator then splits as [X,Y] = [X_1,Y_1] + [X_2,Y_2]. The BCH difference contains length-three terms of the form [X,[X,Y]] and [Y,[X,Y]]; projecting into the two summands gives components in both factors because [X_1,[X_1,Y_1]] belongs to the first su(2) factor while [X_2,[X_2,Y_2]] belongs to the second. The S-sector constraint sD(X,Y) s=0 therefore forces both projections to vanish. By the structural lemma each factor must satisfy the sl(2) relations separately, but this implies that X_1,Y_1,[X_1,Y_1] and X_2,Y_2,[X_2,Y_2] are non-zero, giving two independent simple summands. Such a decomposition contradicts the simplicity requirement (memory reconstruction with a single cyclic vector). Concretely, if both summands are active the Hilbert representation splits as H = H_1 ⊕ H_2 with U_L = U_L⁽¹⁾ ⊕ U_L⁽²⁾ and similarly for U_R; the balanced state is then |Ω⟩ = |Ω_1⟩ ⊕ |Ω_2⟩ and cannot reconstruct the cross-summand modalities. The only way to satisfy BU-Ingress is to restrict to a single su(2) factor, which reduces the dimensionality to n=3. Therefore n=4 is incompatible with the operational requirements.

Numerical checks match the analytic exclusions: on the L²(S²) model with normalization Q_G = 4π, the depth-four norm stays below 10⁻¹³ for sampled t and ‖P_S[X,Y]P_S‖_(L²) = 7.9×10⁻¹⁹. Lower-dimensional (S¹) models force □ E and higher-dimensional ones violate simplicity, aligning with the lemmas above.

<a id="corollary-a1-dof-progression"></a>

### Corollary A.1: DOF Progression

**Corollary A.1:** DOF emerge as 1 → 3 → 6 → 6(closed).

**Proof:** CS: 1 DOF (chirality). UNA: +3 rotational (total 3). ONA: +3 translational (total 6). BU: Coordinates 6 DOF into closure. Uniqueness from the five foundational conditions and δ=0.

Computational verification is provided in <https://github.com/gyrogovernance/science/blob/main/experiments/cgm_3D_6DoF_analysis.py>.

<a id="appendix-b-holonomy-verification"></a>

## Appendix B: Holonomy Verification

The verification layer for the holonomy foundations of Section [4.1](#subsec-holonomy-aperture) covers the calibration of the rotation machinery, the independent reconstructions of δ_BU, and two structural theorems, palindromic conjugation and the defect identities. The half-rapidity radius used throughout is the Poincaré radius of a speed,
```
k(β) = β/(1 + √(1 − β²)),
```

so that β = 2k/(1+k²) and k(β) = tanh((1/2) artanh β). The values used throughout are
<a id="eq-holonomy-values"></a>

```
δ_BU = 4 arctan(k(π/4) k(m_a)) = 0.195342178258,
ρ = δ_BU/(m_a) = 0.979300454497, 
Δ = 1-ρ = 0.020699545503,
```

with m_a = 1/√(8π) from Equation [(26)](#eq-ma-fix) and δ_BU the loop angle of Equation [(30)](#eq-delta-bu).

<a id="b1-calibration-against-the-thomaswigner-standard"></a>

### B.1 Calibration against the Thomas–Wigner standard

The BU dual-pole and palindrome results are computed with an implementation of the gyration operator, validated before use against the analytic Thomas–Wigner rotation, for which the Wigner angle approaches ‖u × v‖/(2c²) at small speeds. On a fixed grid of 576 velocity pairs per speed bound, the error of the least-squares slope scales with the square of the speed bound (measured order 2.003) and the absolute residual with its fourth power (measured order 4.006), matching the known series structure of the Wigner angle over the whole grid. The slope rises from 1.000132 at 0.02c to 1.003330 at 0.10c, with residuals from 2.0×10⁻⁸ to 1.3×10⁻⁵. At the CGM stage-coordinate magnitudes the matrix and analytic layers agree to about 10⁻⁸, and all matrix-layer comparisons use that tolerance.

<a id="b2-independent-reconstructions-of-delta_bu"></a>

### B.2 Independent reconstructions of δ_BU

The closed form δ_BU = 4 arctan(k(π/4) k(m_a)) is checked at 80-digit precision by four independent routes for the orthogonal corner (β_1 = π/4, β_2 = m_a, θ = π/2): the raw gyration map (columns gyr(re_i)/r without SVD projection at probe radius r = 1/2), Ungar’s closed SO(3) matrix G = I + α_U K_U + β_U K_U² [16](#ref-ungar2001), the spatial block of the Lorentz factorization L(a⊕ b)⁻¹L(a)L(b), and the analytic Wigner angle; all four agree with δ_BU to residuals at the working floor (10⁻⁸¹), with SO(3) residuals and Ungar’s trace identity satisfied at the same floor. Composing the origin-gyr word R = G_ingress G_middle G_egress gives the same conjugacy angle: the middle factor is the identity (collinear poles) and the two corner angles agree, so δ_BU = 2|ε| with ε the signed Wigner orientation. Shared-axis additivity of the two corners is verified for this orthogonal configuration and does not hold for general loop compositions.

The SU(2) commutator benchmark uses only the threshold angles: with U and V the π/4 rotations about orthogonal axes, cos(φ/2) = 1 − 2 sin²(δ) sin²(β/2) sin²(γ/2) at δ = π/2, β = γ = π/4 gives cos(φ/2) = (1 + 2√2)/4 and φ_SU2 = 2 arccos((1+2√2)/4) = 0.587900762654 rad, confirmed at 80-digit precision with residual 7.4×10⁻⁸¹.

The mass-shell route uses Palge–Pfeifer [46](#ref-palge2024), for whom Thomas rotation is Levi-Civita spin-connection holonomy on the forward mass shell. Normalizing to the unit shell and taking stage speeds as Einstein betas, the geodesic holonomy of the dual-pole triangle returns the same angle, which identifies δ_BU as the spin-connection holonomy of the stage triangle.

<a id="b3-palindromic-conjugation"></a>

### B.3 Palindromic conjugation

Traversing all stages palindromically, UNA → ONA → BU⁺ → BU⁻ → ONA → UNA, the computed holonomy angle equals δ_BU while the axis differs (BU axis (-1,0,0); palindrome axis (-0.9224, 0.3863, 0)). This is Ungar’s inversion identity gyr(v,u) = gyr(u,v)⁻¹: with A = gyr(UNA,ONA), the palindrome operator factors as H_pal = A⁻¹H_BUA, so the angle is preserved and the axis transported, n_pal = A⁻¹n_BU. Each component is verified at 80-digit precision: the reverse gyration matches A⁻¹, the conjugated operator matches the direct composition, and the transported axis matches. Path memory thus splits into an invariant magnitude and a steered orientation, the finite division between central route difference and contributor exchange of Proposition [3.13](#prop-route-difference).

<a id="b4-defect-identities"></a>

### B.4 Defect identities

Two defects must be kept distinct. The stage-angle defect δ_stage = π - (θ_CS + θ_UNA + θ_ONA) = 0 closes the threshold triangle and is not the aperture. The Ungar gyrotriangle defect of the corner triangle (0, ONA, BU⁺) equals the corner Wigner angle ω = δ_BU/2, and of the closed dual-pole triangle (ONA, BU⁺, BU⁻) equals δ_BU itself, by Ungar’s gyration–defect theorem. On a space of constant sectional curvature -1 the angular defect equals hyperbolic area, so Area(ONA,BU⁺,BU⁻) = δ_BU in curvature-radius units: the dual-pole aperture is simultaneously an origin-Wigner angle, an origin-gyr word angle, an Ungar triangle defect, and a normalized hyperbolic area. Coaddition u ⊞ v = u ⊕ gyr[u,⊖ v]v is commutative on the stage vectors, and the standard gyrogroup axioms hold on (UNA, ONA, BU⁺) at the same precision.

<a id="appendix-c-gravity-derivations"></a>

## Appendix C: Gravity Derivations

The derivations behind the gravitational coupling of Section [4.4](#subsec-gravity) use Q_G = 4π, G_kernel = Q_G/D with D = 24, five bulk shells carrying symmetric trace-free (STF) anisotropy and two horizon shells carrying none, per-cycle attenuation ρ⁵, refractive depth τ_G ≈ 76.24, and the two anchors v and E_CS.

<a id="c1-the-shell-displacement-invariant-d--24"></a>

### C.1 The shell displacement invariant D = 24

The 24-bit state (A,B) decomposes into two 12-bit gyrophases over a 2 × 3 × 2 binary grid; the chirality register χ = A ⊕ B collapses to one bit per dipole pair, and the Hamming distance between the faces distributes the 4096 reachable states over seven shells with |shell_k| = 64 C(6,k). The depth-four canonical half-word W_2 acts on the coordinates as (u,v) ↦ (u ⊕ m ⊕ 63, v ⊕ m) for micro-reference mask m, whence
```
χ' = u' ⊕ v' = (u ⊕ m ⊕ 63) ⊕ (v ⊕ m) = χ ⊕ 63.
```

Since wt(χ ⊕ 63) = 6 - wt(χ), W_2 swaps shell s with shell 6-s: it is a pole swap from one horizon to the other. A full holonomy cycle traverses shell space out and back; summing the Hamming distances contributed by all six dipole pairs over the complete cycle and averaging over the ergodic measure of the 64 micro-references and the binomial shell populations gives the displacement D = 24 for every configuration, verified exhaustively across all 64 mass configurations.

The same invariant follows independently from the plaquette census. For byte pair (x,y) the plaquette holonomy is the commutator K(x,y) of Proposition [3.13](#prop-route-difference), with defect d = q(x) ⊕ q(y) in GF(2)⁶. The defect distribution over all 65536 pairs is exactly 1024C(6,k) at popcount k, since the q-map has uniform fibres of size four. Hence ∑_(x,y)wt(d(x,y)) = 1024∑_k kC(6,k) = 196608, and
```
D = 196608/(2|Γ|) = 196608/8192 = 24.
```

This reproduces the shell displacement from plaquette curvature alone. The discrete Gauss relation G_kernel = Q_G/D = π/6 is thereby fixed by two independent routes.

<a id="c2-the-refractive-depth"></a>

### C.2 The refractive depth

Gravity couples exclusively to the five bulk shells k = 1,...,5 carrying STF orientational degrees of freedom; the two horizons carry zero anisotropy and contribute no signal. Coherent survival across the bulk sector attenuates by exactly ρ⁵ per holonomy cycle. Weighting the holonomy transport over the 64 micro-references, where for popcount k all four bulk steps land on shell k, gives the transport measure
```
τ_cycle/(Δ) = 7591/7392
```

evaluated in the cosmological shell subsection of Section [5.6](#sec-extensions), where the shell populations give the numerator and the denominator. Expanding the transport integral in the aperture gap yields the closed form used in the main text,
```
τ_G = |Γ| Δ ρ⁵(1 - 4ρΔ²) ≈ 76.238.
```

The isotropic channel scalar τ_trace = |Γ|Δρ⁵ c_4 Δ⁴ with c_4 = -7/4 is fixed by two independent routes (isotropic stress trace and closure charge on gyroscopic edge increments) and does not enter the STF coupling depth.

Independently, the closed form is a Regge curvature sum [31](#ref-regge1961): with plaquette deficit angle α(d) = (wt(d)/6) δ_BU and STF shell weights w_h vanishing on the horizons, the per-cycle Regge sum evaluates to S_cycle = 0.100300491235, giving τ_cycle = 0.021256807 and τ_G = N_cycles τ_cycle = 76.237914. The cycle count over the reachable manifold is
```
N_cycles = (|Γ| ρ⁵ (1-4ρΔ²))/(τ_cycle/Δ) ≈ 3586.52,
```

with |Γ| = 4096 the carrier count, and the two evaluations agree to relative precision 3.7 × 10⁻¹⁶. The curvature spectrum of plaquette defects matches the binomial shell spectrum exactly, which is why the Regge sum closes: compactness forces the loops whose curvature is summed to be the same objects counted in the shell census.

<a id="c3-exact-vacuum-solution-and-finite-self-energy"></a>

### C.3 Exact vacuum solution and finite self-energy

The static point-mass exterior satisfies dψ/ds = -e^(g_1ψ)/s² with g_1 = τ_G + 2 ln(v/E_CS) = -0.6456 < 0 (Equation [(52)](#eq-gpsi)), where E_CS is the Planck-scale anchor of the energy ladder. Separating variables, (-1/g_1)e^(-g_1ψ) = 1/s + c_0. The boundary condition ψ → 0 as s → ∞ forces c_0 = 0, giving
```
ψ(s) = −(1/g_1) ln(1 − g_1/s),
```

which reduces to ψ = 1/s as g_1 → 0. The horizon at ψ = 1/2 sits at s_h = 1.695 r_g and the photon sphere at s_ph = 2.586 r_g (Section [4.4](#subsec-gravity)).

For the self-energy, the refractive stress density is
```
u = |g|²/(8π G(ψ)),
```

with modified Gauss relation
```
|g| = e^(g_1ψ)/(s²).
```

The rest-frame energy integral
```
I = ∫_s_h^(∞) e^(g_1ψ)s⁻² ds
```

has integrand -dψ/ds by the equation above, so
```
I = ψ(s_h) - ψ(∞) = 1/2
```

for any g_1. Hence
```
E_self = −(1/2) M_obs ψ_max c² = −M_obs c²/4
```

at the horizon ψ_max = 1/2. Self-consistent dressing gives
```
M_obs = M_bare + E_self/(c²)
 = M_bare - M_obs/4
 = 4/5 M_bare.
```

Observable mass is four fifths of bare mass, and the remaining fifth is bound into gravitational self-energy. The divergent Newtonian self-energy is replaced by a finite structural cost.

<a id="appendix-d-the-yangmills-mass-gap-on-the-carrier"></a>

## Appendix D: The Yang–Mills Mass Gap on the Carrier

This appendix contains the derivations behind the Yang–Mills mass gap of Section [5.6](#sec-extensions). The finite results are exact on the 4096-state carrier. The continuum mass is a readout whose hypotheses are stated in D.4.

<a id="d1-the-carrier-and-the-gauge-invariant-sector"></a>

### D.1 The carrier and the gauge-invariant sector

The carrier is the product Γ = U × W of Section [3.1](#subsec-carrier) with |U| = |W| = 64 and |Γ| = 4096. A byte b is transcribed against the micro-archetype by intron = b ⊕ 0xAA; the two boundary bits select one of four K_4 family labels and the six interior bits form the transport payload q_6 ∈ GF(2)⁶, which expands through the [12,6,2] code to one oriented dipole pair per payload bit. On the chirality register χ = A ⊕ B ∈ GF(2)⁶ the carrier transition is affine, χ(T_b s) = χ(s) ⊕ q_6(b), so the 256-byte alphabet covers the 64 transport classes with uniform fibre four and induces 128 distinct permutations at rest. Shadow partners b and b ⊕ 0xFE induce the same permutation with opposite spinorial phase, which is the SU(2)/SO(3) double cover at the byte level. Weighting shell k by λ^k gives the exact partition function Z_1(λ) = 64(1+λ)⁶ over the shell populations 64, 384, 960, 1280, 960, 384, 64.

**Proposition (carrier commutator defect).** For bytes x, y with induced carrier permutations T_x, T_y, the commutator defect K_comm(x,y) = T_xT_yT_x⁻¹T_y⁻¹ acts on the chirality register as translation by d(x,y) = q_6(x)⊕ q_6(y). The number of commuting ordered pairs is 1024 of 65536, a fraction 1/64.

**Proof:** The transition is affine with linear part q_6(b), so the commutator of two transitions is the translation by q_6(x)⊕ q_6(y), and it is the identity exactly when q_6(x) = q_6(y). Each of the 64 transport classes has a fibre of four bytes, so the commuting pairs number 64 · 4² = 1024.

The defect distribution over all 65536 ordered pairs is 1024C(6,k) at popcount k, the census of Appendix C.1. The bivector channel space is Λ²(GF(2)⁶) of dimension
```
C_2 = C(6,2) = 15,
```

which is the multiplicity of the grade-two sector, certified in the archived Lean module [49](#ref-cgmsoftware2025). On the defining Q_8 Wilson chart at volume 1× 1 the gauge-invariant subspace has dimension 28, the lowest magnetic eigenvalue is Δ_JW = 0.330221 with vacuum energy E_0 = 0.169779 and vacuum multiplicity one, and the chart’s automorphism group Aut(Q_8) ≅ S_4 of order 24 acts unitarily on that subspace, commutes with the Hamiltonian and fixes the vacuum.

<a id="d2-the-aperture-floor-and-the-negative-witness"></a>

### D.2 The aperture floor and the negative witness

The aperture is fixed before any gauge field is introduced. With Q_G = 4π the spinorial half-angle identity Q_G m_a² = 1/2 gives m_a = 1/(2√(2π)) = 0.199471140201, and the dual-pole loop of Appendix B gives δ_BU = 4 arctan(k(π/4) k(m_a)), ρ = δ_BU/m_a and Δ = 1-ρ = 0.020699545503 > 0. The positivity of the aperture is certified in Lean as `aperture_gap_pos`, with the dyadic bound `gap_floor_dyadic_bound`, (5/256) < Δ.

**Theorem (strictly positive gap).** On the admissible oriented quotient the infimum of the energy-momentum spectrum above the vacuum is strictly positive, Δ_phys > 0.

**Proof:** The aperture descends to a positive quadratic form on the orthogonal complement of the vacuum: for every normalized ψ ⊥ Ω_vac, ⟨ψ, H_phys ψ⟩ ≥ c_Ω Δ². The Δ-ruler assigns the scale vΔ^k to a grade-k quantity, curvature is a two-index grade-two excitation with scale vΔ², and the channel multiplicity of the saturated grade-two sector is C_2 = 15, so c_Ω = C_2 v. Hence Δ_phys ≥ 15 v Δ² > 0, since Δ > 0 and v > 0.

The gap requires the oriented reference. Let ω_avg be the unoriented average over the K_4 family fibre, which erases the micro-archetype reference. The curvature operator of that average is the two-level shadow Ĥ_W = Δ_W Π. On ℓ²(Γ) the symmetrized plaquette operator sums the commutator defects over the n(n-1)/2 = 32640 byte pairs of the complete alphabet n = 256. The carrier gate F is a fixed-point-free involution of 2048 two-cycles, so its Hilbert lift has ±1 eigenspaces of equal dimension, and the unoriented alphabet carries the uniform two-to-one SO(3) shadow. The gauge-projected spectrum is {0, Δ_W} with degeneracies 3104 and 992, and
```
Δ_W = (Tr H_W²)/(Tr H_W) = 249.948912/497.945098 = 0.5019607843 = 128/255,
```

with the exact scaling Δ_W(n) = n/(2(n-1)) at n = 256 and limit 1/2 as n→∞. The limit is the half-integer product Q_G m_a² = 1/2 of the aperture identity. The unoriented quotient therefore locks the gap at 1/2 independently of scale, and it is inadmissible because it violates reference preservation. The two gaps are distinct: the aperture gap Δ = 0.0207 is the physical one, and Δ_W → 1/2 is the shadow of the average that discards the reference.

<a id="d3-the-grade-two-sector-and-the-readout"></a>

### D.3 The grade-two sector and the readout

On a single plaquette only N_(2,active) = 9 of the 15 bivector channels couple. Three orthogonal spatial orientations restore all 15.

**Lemma (spatial transversality).** In a three-dimensional volume the intersection of the in-plane dark bivector subspaces over the xy, yz and zx plaquettes is trivial, and N_(2,active) = 15.

**Proof:** The six payload indices split into three axis pairs, {0,3} for x, {1,4} for y and {2,5} for z. The dark subspace of an xy plaquette contains no basis element carrying a z index, and correspondingly for the other two orientations. A bivector e_a ∧ e_b in the intersection would have to avoid all three axis pairs at once, and every index belongs to one of them, so no pair avoids all three. Hence every channel couples in at least one orientation.

The continuum chart is the Hopf fibration R⁴∖{0} ≅ R_+ × S³ → S² over the observation horizon, with Q_G = 4π. On the saturated multiplet Route A gives
```
m_gap = C_2 v Δ² = 15 · 246.22 · 4.284711×10⁻⁴ = 1.582473 GeV,
```

with vΔ = 5.096642 GeV the grade-one unit and vΔ² = 0.105498 GeV the grade-two curvature unit. Route B normalizes the stage actions by the aperture, S_CS = (π/2)/m_a = 7.875, and doubles the loop contribution for the two poles,
```
m_B = S_CS· 2· v Δ² = 1.661555 GeV,
```

a deviation of 4.76 percent from Route A. Route A is the readout and Route B an independent check of the same aperture and anchor. The value lies in the 1.5 to 1.7 GeV window of lattice determinations of the pure-gauge glueball spectrum [43](#ref-morningstar1999), [44](#ref-lucini2001), [45](#ref-chen2006), which is a falsification condition: a lattice determination that excludes 1.582 GeV refutes the readout.

<a id="d4-the-continuum-bridge"></a>

### D.4 The continuum bridge

The GNS triple (H_(ω), π_(ω), Ω_vac) of Appendix E carries the vacuum, H_physΩ_vac = 0. On a finite volume Λ the local gauge-invariant algebra A(Λ) is the algebra of bounded gauge-invariant cylinder functions on ℓ²(G^E), with H_(Λ) the Wilson–Kogut–Susskind Hamiltonian whose ground energy is shifted to zero. The inclusions Λ_1 ⊂ Λ_2 are injective, and A_loc is their inductive limit.

**Lemma (infinite-volume vacuum).** If the Hamiltonians H_k on an exhausting sequence Λ_k have a unique ground state Ω_k and a spectral gap gap(H_k) ≥ Δ_(*) > 0 uniform in volume, then there is a unique continuous positive functional ω_(∞) on A_loc with ω_(∞)(O) = lim_k ⟨ Ω_k, OΩ_k⟩ for every local O.

**Proof:** For local O supported in Λ_0 and Λ_0 ⊂ Λ_i ⊂ Λ_j, the boundary perturbation V_(∂) = H_j - H_i is supported on ∂Λ_i, and the Lieb–Robinson bound with the aperture-anchored velocity gives |⟨Ω_j,OΩ_j⟩ - ⟨Ω_i,OΩ_i⟩| ≤ C‖O‖‖V_(∂)‖e^(-μ dist(Λ_0,∂Λ_i)) with μ = Δ_(*)/(c J_(*)). The bound is uniform in volume, so the expectations are Cauchy, and the limit is normalized and positive definite.

The spectral floor is proved on the audited Q_8 and K_4 regional charts. Its extension to the full exhaustive family is the root SU(2) comparison sector, in which every simple root of a compact simple group G generates an embedded SU(2) with electric floor γ_e(G) ≥ 3/4 from the root Casimir and a finite contraction constant C_G, together with the quadratic-form extension hypothesis that carries the sector bound to the full gauge-invariant Hamiltonian. Uniformity of C_G over all G is not required, since the problem is posed for each G separately.

**Theorem (OS-RP).** For positive-time cylinder functions F_1,...,F_n and the Euclidean time reflection Θ realized as the BU fold at bits 3–4, the Gram matrix M_ij = E_(μ)[(Θ F_i)F_j] is positive semidefinite on every finite Wilson chart for which the transfer factorization holds.

**Proof:** The Wilson weight is a sum of characters over plaquettes, so exp(-S[U]) = F_(-) K_OS F_(+) across the t=0 hyperplane with K_OS self-adjoint and positive, and time-reflection symmetry gives F_(-) = Θ F_(+). Then E_(μ)[(Θψ)ψ] = ⟨ ψ, K_OSψ⟩ ≥ 0. Exact enumeration on the defining Q_8 chart at T× L = 2×2 and β = 1 certifies the factorization and the positivity with Gram minimum eigenvalue 0.12118169.

Reflection positivity passes to weak limits when the limiting Schwinger functions exist and Θ is compatible with the embeddings. The reconstruction then proceeds as in the theorem of Osterwalder and Schrader [32](#ref-osterwalder1973): the form ⟨ F,G⟩_OS = ω_(∞)((Θ F^*)G) has null space N_OS, the physical Hilbert space is the completion of A_(+) / N_OS, and the time-translation semigroup T(t) = e^(-tH_phys) is positive and self-adjoint, so H_phys ≥ 0 by Hille–Yosida. Analytic continuation gives the Wightman distributions of a unitary Poincaré-covariant theory with a unique vacuum, which is the axiomatic standard in which the Yang–Mills problem is posed. The clustering of connected correlators follows from the gap:
```
|⟨ Ω, O(x)O(y)Ω⟩_c| ≤ C_O e^(-μ|x-y|), 0 < μ ≤ Δ_phys/(cJ_(*)).
```

Three dependencies carry the bridge from the finite carrier to the continuum readout: the uniqueness and positivity of the oriented state ω_⋆; the existence of the inductive-limit local state with the OS regularity properties; and the identification of the saturated grade-two sector with the lightest gauge-invariant excitation. The first is the GNS construction of Appendix E. The second is the content of the two theorems above under the volume-uniform floor. The third is the channel-to-energy identification of D.3. The finite gap is proved, and the continuum mass is stated under those hypotheses.

<a id="appendix-e-a-concrete-realization-of-the-representation"></a>

## Appendix E: A Concrete Realization of the Representation

The CGM-specific data for the standard Gelfand–Naimark–Segal construction [21](#ref-gelfand1943), [22](#ref-segal1947) follow, the algebraic formulation of quantum theory resting on the same positive-functional data as the Wightman reconstruction [8](#ref-wightman1956).

<a id="e1-algebra-and-state"></a>

### E.1 Algebra and state

Let A be the free *-algebra generated by unitaries u_L, u_R with u_L u_L^* = u_R u_R^* = I. The modal operators map to [L] → u_L, [R] → u_R and [L][R] → u_L u_R, with products extending the assignment. A positive linear functional ω: A → C with ω(I) = 1 is fixed by the modal conditions:

- ω(u_R) = 1 and ω(u_L) = e^(is_p) with s_p = π/2 (Assumption [3.19](#ass-cs)).

- ω((u_L u_R - u_R u_L)^*(u_L u_R - u_R u_L))>0 and ω(C_4^*C_4)=0 with C_4 = u_L u_R u_L u_R - u_R u_L u_R u_L encode Lemmas [3.20](#lem-una), [3.21](#lem-ona), and Proposition [3.22](#prop-buegress).

- Balance implying CS, UNA, and ONA (Proposition [3.23](#prop-buingress)) is imposed as a linear condition on ω.

The horizon constant Q_G = 4π enters through the normalization of ω.

<a id="e2-the-gns-triple"></a>

### E.2 The GNS triple

Let N = {a ∈ A : ω(a^*a) = 0}. The quotient A/N carries ⟨[a],[b]⟩ = ω(a^*b), positive semidefinite by construction, and its completion is H_(ω). The cyclic vector is |Ω⟩ = [I], and π_(ω)(a)[b] = [ab] extends to a *-representation in which U_L = π_(ω)(u_L) and U_R = π_(ω)(u_R) are unitary. The triple (H_(ω), π_(ω), Ω) is unique up to unitary equivalence.

<a id="e3-the-l2s2domega-realization"></a>

### E.3 The L²(S²,dΩ) realization

Take
```
H = L²(S²,dΩ),
 
⟨f,g⟩ = (1/4π) ∫ f̄ g dΩ,
```

so that the total measure is Q_G = 4π. Set
```
U_L f = exp(iκcosθ) f,
 
U_R f = f(R⁻¹ω),
```

with R the π-rotation about the x-axis. Both are unitary, and the constant function Ω = 1 is cyclic. The parameter κ sets the strength of left alteration, and the figures below are at κ = 0.2. The realization gives
```
⟨Ω|U_R|Ω⟩ = 1,
 
⟨Ω|U_L|Ω⟩ = (sin κ)/κ = 0.9933466540,
‖[U_L,U_R]ψ‖ = 0.2535807840 > 0,
 
‖P_S[X,Y]P_S‖ ≈ 7.9×10⁻¹⁹,
‖(U_LU_R)² - (U_RU_L)²|Ω⟩‖ < 10⁻¹³.
```

where P_S projects onto the span of Ω. The last figure is a projection onto the cyclic vector only. In this realization X = iκcosθ maps l = 1 to l = 0 and l = 2, so the l = 1 block does not test su(2) closure, and the closure is established in Appendix A. The expectation is real, so the realization carries unitarity, R-preservation and L-alteration by modulus, while the exact phase e^(is_p) belongs to the algebraic functional. The figures are produced by the Hilbert-space analysis script [25](#ref-hilbert2025).

On S¹ both operators are rotations, [U_L,U_R] = 0 within 10⁻⁶, so □ E holds and UNA fails. The n = 2 case is thus excluded by an explicit realization, in agreement with Lemma A.1.2.

<a id="e4-observables"></a>

### E.4 Observables

The CGM metrics are self-adjoint operators on H with real spectra: traceability T = (U_R + U_R^*)/2; variety V = I - P_U, where P_U projects onto {ψ : U_Lψ = U_Rψ}; accountability A = I - P_O, where P_O projects onto the states in which opposition holds; and integrity B = P_B, where P_B projects onto {ψ : (U_LU_R)²ψ = (U_RU_L)²ψ}. Their spectra lie in [-1,1] and in {0,1} respectively, so each is a quantum-mechanical observable in the GNS representation.

<a id="funding"></a>

## Funding

This research received no external funding.

<a id="competing-interests"></a>

## Competing Interests

The author declares no competing interests.

<a id="data-availability-statement"></a>

## Data Availability Statement

All data and code supporting this study are available at <https://github.com/gyrogovernance/science>, with exact scripts linked in the Reproducibility section. The Gyroscopic ASI implementation is hosted at <https://github.com/gyrogovernance/superintelligence>. Detailed derivations, proofs, and numerical artifacts are archived alongside the Zenodo record.

<a id="references"></a>

## References

<a id="ref-hilbert1900"></a>**1.** Hilbert, D. (1900). Mathematical problems. *Bulletin of the American Mathematical Society*, *8*(10), 437–479. <https://doi.org/10.1090/S0002-9904-1902-00923-3>

<a id="ref-noether1918"></a>**2.** Noether, E. (1918). Invariante Variationsprobleme. *Nachrichten von der Gesellschaft der Wissenschaften zu Göttingen, Mathematisch-Physikalische Klasse*, 235–257. Reprinted in *Emmy Noether: Gesammelte Abhandlungen* (pp. 248–270), Springer, 1983. <https://doi.org/10.1007/978-3-642-61761-4_15>

<a id="ref-einstein1915"></a>**3.** Einstein, A. (1915). Die Feldgleichungen der Gravitation. *Sitzungsberichte der Königlich Preußischen Akademie der Wissenschaften*, 844–847. Reprinted in *Albert Einstein: Akademie-Vorträge* (pp. 88–92), Wiley-VCH, 2005. <https://doi.org/10.1002/3527608958.ch5>

<a id="ref-laue1911"></a>**4.** Laue, M. (1911). Zur Dynamik der Relativitätstheorie. *Annalen der Physik*, *340*(8), 524–542. <https://doi.org/10.1002/andp.19113400808>

<a id="ref-kolmogorov1933"></a>**5.** Kolmogorov, A. N. (1933). *Grundbegriffe der Wahrscheinlichkeitsrechnung*. Springer. <https://doi.org/10.1007/978-3-642-49888-6>

<a id="ref-shannon1948"></a>**6.** Shannon, C. E. (1948). A mathematical theory of communication. *The Bell System Technical Journal*, *27*(3), 379–423. <https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>

<a id="ref-debruijn1946"></a>**7.** de Bruijn, N. G. (1946). A combinatorial problem. *Proceedings of the Section of Sciences of the Koninklijke Nederlandse Akademie van Wetenschappen te Amsterdam*, *49*(7), 758–764.

<a id="ref-wightman1956"></a>**8.** Wightman, A. S. (1956). Quantum field theory in terms of vacuum expectation values. *Physical Review*, *101*(2), 860–866. <https://doi.org/10.1103/PhysRev.101.860>

<a id="ref-legg2007"></a>**9.** Legg, S., & Hutter, M. (2007). Universal intelligence: A definition of machine intelligence. *Minds and Machines*, *17*(4), 391–444. <https://doi.org/10.1007/s11023-007-9079-x>

<a id="ref-chellas1980"></a>**10.** Chellas, B. F. (1980). *Modal Logic: An Introduction*. Cambridge University Press. <https://doi.org/10.1017/CBO9780511621192>

<a id="ref-kripke1963"></a>**11.** Kripke, S. A. (1963). Semantical considerations on modal logic. *Acta Philosophica Fennica*, *16*, 83–94.

<a id="ref-mckinsey1944"></a>**12.** McKinsey, J. C. C., & Tarski, A. (1944). The algebra of topology. *Annals of Mathematics*, *45*(1), 141–191. <https://doi.org/10.2307/1969080>

<a id="ref-sahlqvist1975"></a>**13.** Sahlqvist, H. (1975). Completeness and correspondence in the first and second order semantics for modal logic. In *Proceedings of the 3rd Scandinavian Logic Symposium* (pp. 110–143). North-Holland. <https://doi.org/10.1016/S0049-237X(08)70728-6>

<a id="ref-bradfield2007"></a>**14.** Bradfield, J., & Stirling, C. (2007). Modal mu-calculi. In P. Blackburn, J. van Benthem, & F. Wolter (Eds.), *Handbook of Modal Logic* (pp. 721–756). Elsevier. <https://doi.org/10.1016/S1570-2464(07)80015-2>

<a id="ref-jonsson1951"></a>**15.** Jónsson, B., & Tarski, A. (1951). Boolean algebras with operators. Part I. *American Journal of Mathematics*, *73*(4), 891–939. <https://doi.org/10.2307/2372123>

<a id="ref-ungar2001"></a>**16.** Ungar, A. A. (2001). *Beyond the Einstein Addition Law and its Gyroscopic Thomas Precession: The Theory of Gyrogroups and Gyrovector Spaces*. Kluwer Academic Publishers. <https://doi.org/10.1007/0-306-47134-5>

<a id="ref-ungar2008"></a>**17.** Ungar, A. A. (2008). *Analytic Hyperbolic Geometry and Albert Einstein’s Special Theory of Relativity*. World Scientific. <https://doi.org/10.1142/6625>

<a id="ref-zanardi1999"></a>**18.** Zanardi, P., & Rasetti, M. (1999). Holonomic quantum computation. *Physics Letters A*, *264*(2–3), 94–99. <https://doi.org/10.1016/S0375-9601(99)00803-8>

<a id="ref-pachos2000"></a>**19.** Pachos, J., Zanardi, P., & Rasetti, M. (1999). Non-Abelian Berry connections for quantum computation. *Physical Review A*, *61*(1), 010305. <https://doi.org/10.1103/PhysRevA.61.010305>

<a id="ref-thomas1926"></a>**20.** Thomas, L. H. (1926). The motion of the spinning electron. *Nature*, *117*(2944), 514. <https://doi.org/10.1038/117514a0>

<a id="ref-gelfand1943"></a>**21.** Gelfand, I., & Naimark, M. (1943). On the imbedding of normed rings into the ring of operators in Hilbert space. *Matematicheskii Sbornik*, *12*(2), 197–213.

<a id="ref-segal1947"></a>**22.** Segal, I. E. (1947). Irreducible representations of operator algebras. *Bulletin of the American Mathematical Society*, *53*(2), 73–88. <https://doi.org/10.1090/S0002-9904-1947-08742-5>

<a id="ref-hall2015"></a>**23.** Hall, B. C. (2015). *Lie Groups, Lie Algebras, and Representations: An Elementary Introduction* (2nd ed.). Springer. <https://doi.org/10.1007/978-3-319-13467-3>

<a id="ref-cgm3d2025"></a>**24.** Korompilias, B. (2025a). CGM 3D/6DoF analysis: Proof of dimensional necessity. <https://github.com/gyrogovernance/science/blob/main/experiments/cgm_3D_6DoF_analysis.py>.

<a id="ref-hilbert2025"></a>**25.** Korompilias, B. (2025b). CGM Hilbert space representation: GNS construction and BCH verification. <https://github.com/gyrogovernance/science/blob/main/experiments/cgm_Hilbert_Space_analysis.py>.

<a id="ref-axioms2025"></a>**26.** Korompilias, B. (2025c). CGM axiomatization analysis: Z3 SMT verification of the foundational assumption and lemmas. <https://github.com/gyrogovernance/science/blob/main/experiments/cgm_axiomatization_analysis.py>.

<a id="ref-sorkin2003"></a>**27.** Sorkin, R. D. (2003). Causal sets: Discrete gravity. In G. Ellis, J. Murugan, & A. Weltman (Eds.), *Proceedings of the Valdivia Summer School in Quantum Gravity* (pp. 305–327). Springer. <https://doi.org/10.1007/0-387-24992-3_7>

<a id="ref-haag1996"></a>**28.** Haag, R. (1996). *Local Quantum Physics: Fields, Particles, Algebras* (2nd ed.). Springer. <https://doi.org/10.1007/978-3-642-61458-3>

<a id="ref-polchinski1998"></a>**29.** Polchinski, J. (1998). *String Theory* (Vols. 1–2). Cambridge University Press. <https://doi.org/10.1017/CBO9780511618123>

<a id="ref-rovelli2004"></a>**30.** Rovelli, C. (2004). *Quantum Gravity*. Cambridge University Press. <https://doi.org/10.1017/CBO9780511755804>

<a id="ref-regge1961"></a>**31.** Regge, T. (1961). General relativity without coordinates. *Il Nuovo Cimento*, *19*(3), 558–571. <https://doi.org/10.1007/BF02733251>

<a id="ref-osterwalder1973"></a>**32.** Osterwalder, K., & Schrader, R. (1973). Axioms for Euclidean Green’s functions. *Communications in Mathematical Physics*, *31*(2), 83–112. <https://doi.org/10.1007/BF01645738>

<a id="ref-bekenstein1973"></a>**33.** Bekenstein, J. D. (1973). Black holes and entropy. *Physical Review D*, *7*(8), 2333–2346. <https://doi.org/10.1103/PhysRevD.7.2333>

<a id="ref-pdg2024"></a>**34.** Particle Data Group. (2024). Review of particle physics. *Physical Review D*, *110*(3), 030001. <https://doi.org/10.1103/PhysRevD.110.030001>

<a id="ref-iaea"></a>**35.** International Atomic Energy Agency. LiveChart of nuclides. <https://www-nds.iaea.org/relnsd/vcharthtml/VChartHTML.html>

<a id="ref-codata2018"></a>**36.** Tiesinga, E., Mohr, P. J., Newell, D. B., & Taylor, B. N. (2021). CODATA recommended values of the fundamental physical constants: 2018. *Reviews of Modern Physics*, *93*(2), 025010. <https://doi.org/10.1103/RevModPhys.93.025010>

<a id="ref-aoyama2012"></a>**37.** Aoyama, T., Hayakawa, M., Kinoshita, T., & Nio, M. (2012). Tenth-order QED contribution to the electron g-2 and an improved value of the fine structure constant. *Physical Review Letters*, *109*(11), 111807. <https://doi.org/10.1103/PhysRevLett.109.111807>

<a id="ref-allegrini2012"></a>**38.** Allegrini, M., Belfi, J., Beverini, N., et al. (2012). A laser gyroscope system to detect the gravito-magnetic effect on Earth. *Journal of Physics: Conference Series*, *375*, 062005. <https://doi.org/10.1088/1742-6596/375/1/062005>

<a id="ref-tartaglia2014"></a>**39.** Tartaglia, A., Belfi, J., Beverini, N., Di Virgilio, A., Ortolan, A., & Porrovecchio, G. (2014). Light and/or atomic beams to detect ultraweak gravitational effects. *EPJ Web of Conferences*, *74*, 03001. <https://doi.org/10.1051/epjconf/20147403001>

<a id="ref-krzyzanowska2022"></a>**40.** Krzyzanowska, K. A., et al. (2022). A Bose–Einstein condensate gyroscope. *arXiv preprint* arXiv:2201.12461. <https://arxiv.org/abs/2201.12461>

<a id="ref-abbott2017"></a>**41.** Abbott, B. P., et al. (2017). GW170817: Observation of gravitational waves from a binary neutron star inspiral. *Physical Review Letters*, *119*(16), 161101. <https://doi.org/10.1103/PhysRevLett.119.161101>

<a id="ref-weisberg2005"></a>**42.** Weisberg, J. M., & Taylor, J. H. (2005). The relativistic binary pulsar B1913+16: Thirty years of observations and analysis. In *Binary Radio Pulsars* (pp. 25–32). Astronomical Society of the Pacific.

<a id="ref-morningstar1999"></a>**43.** Morningstar, C. J., & Peardon, M. J. (1999). Glueball spectrum from an anisotropic lattice study. *Physical Review D*, *60*(3), 034509. <https://doi.org/10.1103/PhysRevD.60.034509>

<a id="ref-lucini2001"></a>**44.** Lucini, B., & Teper, M. (2001). SU(N) gauge theories in four dimensions: exploring the approach to N = ∞. *Journal of High Energy Physics*, *2001*(06), 050. <https://doi.org/10.1088/1126-6708/2001/06/050>

<a id="ref-chen2006"></a>**45.** Chen, Y., Alexandru, A., Dong, S. J., et al. (2006). Glueball spectrum and matrix elements on anisotropic lattices. *Physical Review D*, *73*(1), 014516. <https://doi.org/10.1103/PhysRevD.73.014516>

<a id="ref-palge2024"></a>**46.** Palge, V., & Pfeifer, C. (2024). Thomas–Wigner rotation as a holonomy for spin-1/2 particles. *Physical Review A*, *109*(3), 032206. <https://doi.org/10.1103/PhysRevA.109.032206>

<a id="ref-bostrom2014"></a>**47.** Bostrom, N. (2014). *Superintelligence: Paths, Dangers, Strategies*. Oxford University Press.

<a id="ref-gyroscopic2026"></a>**48.** Korompilias, B. (2026). Gyroscopic ASI and hQVM kernel. GitHub repository. <https://github.com/gyrogovernance/superintelligence>

<a id="ref-cgmsoftware2025"></a>**49.** Korompilias, B. (2025d). Common Governance Model: Mathematical Physics Framework. Zenodo. <https://doi.org/10.5281/zenodo.17521384>

<a id="ref-mayer1955"></a>**50.** Mayer, M. G., & Jensen, J. H. D. (1955). *Elementary Theory of Nuclear Shell Structure*. John Wiley and Sons.

<a id="ref-nilsson1955"></a>**51.** Nilsson, S. G. (1955). Binding states of individual nucleons in strongly deformed nuclei. *Matematisk-fysiske Meddelelser*, *29*(16), 1–69. <https://cds.cern.ch/record/212345>

<a id="ref-zhang2024th"></a>**52.** Zhang, C., et al. (2024). Frequency ratio of the 229mTh nuclear isomeric transition and the ⁸⁷Sr atomic clock. *Nature*, *633*, 63–70. <https://doi.org/10.1038/s41586-024-07839-6>

<a id="ref-hardy2001"></a>**53.** Hardy, L. (2001). Quantum theory from five reasonable axioms. *arXiv preprint arXiv:quant-ph/0101012*. <https://doi.org/10.48550/arXiv.quant-ph/0101012>

<a id="ref-dariano2015"></a>**54.** D’Ariano, G. M., Chiribella, G., & Perinotti, P. (2015). Quantum Theory is an Information Theory. *Foundations of Physics*, *46*, 269–281. <https://doi.org/10.1007/s10701-015-9935-0>

<a id="ref-west1997"></a>**55.** West, G. B., Brown, J. H., & Enquist, B. J. (1997). A general model for the origin of allometric scaling laws in biology. *Science*, *276*(5309), 122–126. <https://doi.org/10.1126/science.276.5309.122>

[^1]: Here S is a designated propositional constant in the modal language. It is standard in modal correspondence settings to allow modalities to apply to propositional constants; semantically, S is evaluated by V(S) ⊆ W and [k]S is defined via the accessibility relation R_k as usual (cf. Chellas [10](#ref-chellas1980)). Its physical interpretation as the horizon solid-angle 4π is the normalization chosen for the L²(S²) model; see Section [4.3](#subsec-qg-invariant).
