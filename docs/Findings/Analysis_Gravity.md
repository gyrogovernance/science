# Analysis: Gravity

## Gravitational Theory in the Common Governance Model: Causal Preservation of Ancestry through Identity and Individuality

## 1. Introduction

Newtonian gravity and general relativity supply accurate field equations while leaving three structural inputs unexplained. The factor 4π in the Newtonian source law is the solid angle of Euclidean three-space, yet the requirement that space have exactly three dimensions is not derived from that field theory [1]. In general relativity the Einstein coupling κ = 8πG/c⁴ is fixed by matching the Newtonian limit, so Newton's constant G remains an externally measured parameter [4]. The same pattern appears in Nordström's scalar theory [3], gravitoelectromagnetism [2], and linearized spin-2 formulations [5]: the dynamical equations are complete only after those inputs are supplied independently of the theory.

This manuscript derives those inputs in the Common Governance Model (CGM). CGM is a propositional modal axiomatization whose foundational conditions are Common Source (CS), Unity-Non-Absolute (UNA), Opposition-Non-Absolute (ONA), and the dual Balance Universal propositions BU-Egress and BU-Ingress [14]. From that system the analysis obtains the gravitational angular quantum Q_G = 4π, the three-dimensional spatial realization with six mechanical degrees of freedom, a discrete Gauss law that fixes the dimensionless kernel coupling G_kernel = π/6, and a continuum gravitational theory with position-dependent coupling G(ψ) whose weak-field limit lies a few parts per million from the CODATA value of G.

The Holonomic Quantum Virtual Machine (hQVM) is the algorithm that realizes the same conditions on a finite 4096-state carrier. Its theorems supply the exact combinatorial invariants used in the continuum construction. The sections that follow take those invariants as fixed and develop the gravitational field equations, self-energy, mass dressing, and observational consequences.

Results of this analysis:

*   The modal conditions fix three spatial dimensions and six mechanical degrees of freedom. The finite algorithm that realizes those conditions supplies a discrete Gauss law whose dimensionless coupling is π/6, with the angular factor 4π as the flux quantum through any closed surface.
*   With the electroweak scale as the single dimensional energy anchor, that discrete law predicts Newton's constant to within about three parts per million of the CODATA reference. The fractional offset in G is the transmission image of the same residual in refractive depth, one comparison reported once as coupling and once as depth.
*   The continuum theory has a position-dependent gravitational coupling, an exact point-mass exterior, and an effective metric of the form f = 1 − 2ψ. The horizon lies about 15% inward of the Schwarzschild radius; the predicted shadow area is 80% of the GR value. Weak-field solar-system tests recover general relativity at part-per-billion precision.
*   Gravitational self-energy is finite: E_self = −Mc²/4. Observable mass is four fifths of bare mass. Force is the flux of stress across a closed boundary; gravity's field stress is an inward tension at positive energy density, so the field supplies its own binding. The classical 4/3 inertial factor is incomplete stress accounting; with Laue closure (the static Virial identity) the inertial mass equals the dressed mass.
*   Antimatter has the same positive gravitational mass as matter. Its gravitomagnetic spin coupling has the opposite sign, with magnitude set by the same anisotropy ratio that fixes the angular structure of gravitational radiation.
*   General covariance and equivalence are the two readings of depth-four balance: forward closure of the observable configuration, and reconstructive recovery of its ancestry. Light is the common advance rate of reconstructible spatial displacement under that cycle.

The numerical and continuum results above sit inside a smaller set of structural claims that distinguish this account from other programs seeking to derive G or to complete quantum gravity.

Couplings that standard physics treats as independent inputs appear here as positions on one logarithmic energy ladder. The tick spacing of that ladder is the residual opening of depth-four closure, Δ = 1 − δ_BU/m_a ≈ 0.0207, itself a closed-form geometric invariant from the aperture geometry. Newton's G, the base electromagnetic coupling, and the compact-geometry mass placements occupy positions on that same ladder. There is no free dimensionless content. The only measured input is one dimensional energy anchor, the electroweak scale v.

The gravitational depth coordinate ψ that enters the metric and the running of G is fixed by the algebraic constraint ψ = |Φ|/Φ_Planck and inherits the metric without independent dynamics. The same coordinate marks the renormalization scale on the ladder, the optical depth in the refractive reading of the vacuum, and the clock used for the inflationary limit. Gravitational potential depth, energy scale, absorption depth, and cosmological e-fold count are therefore one non-propagating coordinate under four readings.

Because the coupling weakens as depth increases, the dimensionless gravitational coupling flows toward zero in the ultraviolet. That is asymptotic freedom for gravity. Asymptotic safety expects a nonzero ultraviolet fixed point; the present transmission law predicts a vanishing one, with a definite logarithmic slope fixed by the accumulated refractive depth between the electroweak and Planck anchors.

The same geometric shut-off does three jobs usually assigned to separate mechanisms. It keeps the gravitational self-energy finite, it removes the ultraviolet divergence that a constant-G theory would renormalize, and it identifies gravity with the two-pass holonomy closure of the operational cycle.

A further empirical lead is qualitative but sharp. Laboratory determinations of G disagree beyond their stated uncertainties. Under the shell structure of the finite algorithm, different apparatus geometries preferentially weight different radial shells of the state space, so the scatter is predicted as physical path-dependence among experimental geometries. A method-to-shell projection map would turn that lead into a quantitative pattern test.

Supporting results appear in companion analyses within the Common Governance Model repository [14]. Load-bearing derivations from those companions are reproduced in Appendices F through I so the gravitational argument can be evaluated from this manuscript. The full proof that only three spatial dimensions and six degrees of freedom satisfy the modal conditions is the companion analysis [15]. The byte formalism specification is the companion document [17].

Every numerical claim in this manuscript comes from a deterministic computation over the finite kernel, with no fitted parameters beyond the single electroweak energy anchor. The angular quantum 4π, the displacement invariant 24, and the dimensionless coupling π/6 are integer or closed-form quantities recomputed from the transition rule.

Several research programs have sought to derive the gravitational coupling from principles. Causal set theory reconstructs spacetime from a discrete partial order with no specific value for G [35]. Loop quantum gravity and spin-foam programs build geometry from spin networks and area or volume operators, again with G unfixed [44, 45]. Entropic gravity derives field equations from thermodynamics on holographic screens [36], while Sakharov's induced gravity treats the gravitational action as vacuum elasticity arising from quantum fluctuations [37]. Dirac's large-numbers program relates G to the proton-to-Planck mass ratio through electromagnetic coupling correlations [38], and Veneziano amplitude approaches connect the coupling to analytic properties of scattering amplitudes [39]. Here G is fixed through a discrete Gauss law applied to the shell displacement of a finite operational cycle. The exact dimensionless ratio π/6 normalizes the continuum theory.

Throughout this manuscript, natural units c = ℏ = 1 are used except where SI is explicitly noted in observational predictions.

## 2. Foundations
The Common Governance Model is formalized as a propositional modal logic with two primitive modal operators representing recursive operational transitions.

**Primitive symbols:**

| Symbol | Description |
|--------|-------------|
| S | A propositional constant: the horizon constant |
| ¬ | Logical connectives: negation |
| → | Logical connectives: material implication |
| [L] | Modal operators: left transition |
| [R] | Modal operators: right transition |

Modal depth is the nesting level of modal operators. [L][R]S has depth two, [L][R][L][R]S has depth four. Depth-two operations exhibit contingent behaviour (non-absolute unity and opposition), while depth-four operations achieve necessary closure (universal balance). The whole argument is organized along this depth ladder.

The symbol S denotes the propositional constant for the horizon worlds. In the Hilbert-space representation built via the GNS construction, its expectation value in the cyclic vector state equals the quantum of gravity invariant Q_G = 4π. That invariant is the ratio λ/τ of two parameters fixed by the operational conditions [14], imposed as the GNS normalization under which the compact real form is selected.

The sequence has an operational rather than historical meaning. Common origination denotes a recoverable relation between each state and the same reference through accumulated asymmetric transitions. Identity is the persistence of that reference relation, individuality is the production of distinguishable states, and balance is the closure that retains both properties in one recursive structure. The physical interpretation follows the same order: a directional distinction at CS, its expansion into rotational variety at UNA, the addition of translational variety at ONA, and closure of the combined six-degree structure at BU.

The degree-of-freedom progression is therefore:

```text
CS  = 1 chiral degree of freedom
UNA = 3 rotational degrees of freedom
ONA = 3 translational degrees of freedom (six in total with UNA)
BU  = coordinated closure of the six-degree structure
```

The same progression determines the computational architecture. The SU(2) double cover requires a 4π return, represented by four phase positions. The three rotational and three translational modes form a six-bit payload. Two phase bits and six payload bits make one eight-bit instruction. Each payload mode acts on an oriented dipole, producing one 12-bit gyrophase, and two conjugate gyrophases form the 24-bit carrier used by the hQVM kernel.

#### Core Definitions
Four formulas capture the structural properties of the Common Governance Model, all anchored to the horizon constant S:

| Concept | Formula | Description |
|---------|---------|-------------|
| Unity (U) | [L]S ↔ [R]S | Unity holds when left and right transitions yield equivalent results at the horizon constant. |
| Two-step Equality (E) | [L][R]S ↔ [R][L]S | Two-step equality holds when depth-two modal compositions commute at the horizon constant. |
| Opposition (O) | [L][R]S ↔ ¬[R][L]S | Opposition holds when depth-two modal compositions yield contradictory results at the horizon constant. |
| Balance (B) | [L][R][L][R]S ↔ [R][L][R][L]S | Balance holds when depth-four modal compositions commute at the horizon constant. |

#### The Five Foundational Conditions
Five foundational conditions:

*   Common Source (CS): assumption.
*   Unity-Non-Absolute (UNA): lemma.
*   Opposition-Non-Absolute (ONA): lemma.
*   BU-Egress and BU-Ingress: propositions whose conjunction defines universal balance.

For independence analysis in the core modal system, all five are treated as primitives. In the operational regime, where continuous flows, reachability from S, and simple Lie closure are available, UNA and ONA follow from CS, hence the lemma designation.

### 2.1 Governance Traceability: Common Source (CS)
Every observable reference is traceable to a common unobservable self-referential source: the capacity for governance through asymptotic freedom.

Common origination is operational, not historical: each subsequent state must admit a recoverable path back to the same reference through the cyclical accumulation of asymmetric action. The Virial Lagrangian records freedom as the difference between kinetic and potential sectors:

```text
L = T - V
```

where L is the total freedom, T is the kinetic energy, and V is the potential energy. Freedom is a phase of asymmetry defined through symmetry. Conservation of symmetric asymmetry (parity violation) encodes patterns of chirality in all observable and unobservable phenomena (left- and right-handedness), while also giving rise to three-dimensional space and six degrees of freedom.

The Common Source assumption requires that all distinguishable physical structure preserve ancestry through common origination:

```text
S → ([R]S ↔ S ∧ ¬([L]S ↔ S))
```

Here → is material implication, ↔ is biconditional equivalence, and ¬ is negation. The formula states that from S it follows that right transitions preserve the reference state ([R]S ↔ S) while left transitions alter it (¬([L]S ↔ S)). Identity requires that the reference remain recoverable across transitions; individuality requires that transitions produce distinguishable outcomes. The asymmetry between preservation and alteration satisfies both simultaneously, establishing fundamental chirality. Such traceability requires an ancestral parity violation, manifesting physically as chirality.

### 2.2 Information Variety: Unity-Non-Absolute (UNA) Lemma
Common origination necessitates non-absolute unity (¬□E) as individuality prevents homogeneous collapse.

```text
S → ¬□E    where E := [L][R]S ↔ [R][L]S
```

At depth two, the order of transitions may matter, but non-commutativity remains contingent. Here ¬□E denotes that two-step equality is not necessary everywhere. If two-step equality held universally, no path-dependent structure could exist and the chiral distinction fixed by CS would carry no observable consequence. Non-absolute unity is therefore the minimal condition for indirect observation of the common source: the traceable signature of common origination requires informational variety. The lemma expands the initial chirality into rotational structure with exactly three generators. The minimal algebra for this expansion is SU(2), which has exactly three rotational degrees of freedom (full proof in the companion analysis [15]).

The three rotational generators form the first spatial expansion of the single chiral degree of freedom introduced at CS. In the kernel, these generators occupy three of the six payload modes.

### 2.3 Inference Accountability: Opposition-Non-Absolute (ONA) Lemma
Individuality necessitates non-absolute opposition (¬□¬E) as identity prevents structural fragmentation.

```text
S → ¬□¬E
```

The formula states that depth-two opposition (contradictory composition outcomes) is contingent rather than absolute. If contradiction held universally, the structural distinctions introduced by UNA would bear no recoverable relation to the common source. Non-absolute opposition is therefore the minimal condition for direct observation of non-absolute unity and the second condition for indirect observation of the common source: the accountability of inference requires that distinguishable structure remain traceable to common origination. The system avoids both perfect agreement and perfect contradiction. ONA introduces three translational degrees of freedom atop the three rotational ones, yielding the algebra of rigid-body motions SE(3) [10].

With ONA the six-mode spatial payload is complete. The three translational modes extend the three rotational modes while retaining their orientation.

### 2.4 Intelligence Integrity: Balance Universal (BU)

> **Definition:** Gravity is the universal principle of balance establishing freedom of identity and individuality through preservation of ancestry.

The definition has three load-bearing terms. Identity requires preservation of ancestry; individuality requires distinguishable displacement from that ancestry. If either requirement were absent, the other would be meaningless: preservation without variance erases structure, while variance without preservation erases origin. Balance is the condition under which both remain simultaneously satisfiable under recursive operations. Without depth-four closure, the operational variance from UNA and the reference preservation from ONA would diverge irreconcilably, and the system would lose all memory of its origin.

Balance Universal is the interaction among these six degrees of freedom: the three rotational ones from UNA and the three translational ones from ONA. Their joint closure at depth four leaves a residual vibration whose amplitude is the 2.07% aperture. Balance Universal comprises two propositions, Balance Egress and Balance Ingress.

As displacement increases, the operational cost of sustaining coherence rises, and that cost appears physically as gravitational attraction. In the relativistic limit, the two sides of that balance (Egress and Ingress) map to the gravitoelectric and gravitomagnetic fields.

Depth-four balance is reached only after the non-absolute stages. That fixed prerequisite gives the sequence under Balance Universal a direction, which appears as the arrow of time.

Composing displacements in a curved geometry yields a non-associative operation, and the gyration operator of gyrogroup algebra [8, 9] restores associativity up to that automorphism. In the continuous physical limit, accumulated gyration appears as rotational structure, and angular momentum measures the conserved gyration. Directional distinction and ancestry persist through translation.

The axioms are constructive. Preserving ancestry under operational displacement forces a specific computational architecture, and the operational sequence of balance dictates the machine that realizes it. In the informational reading of that same closure, Balance Universal is intelligence: the capacity to preserve ancestry while maintaining both identity and individuality under recursive operations. The physical and informational readings are the same BU condition, developed further in Section 7.

#### 2.4.1 BU-Egress: Depth-Four Closure
Egress Balance (BU-Egress) is the statement that four-step compositions commute across all accessible configurations.

```text
S → □B    where B := [L][R][L][R]S ↔ [R][L][R][L]S
```

Absolute closure (□B) first occurs at depth four, the minimal depth at which balance is compatible with depth-two variety. Depth three still permits asymmetry, while at depth four commutative convergence is forced. Egress marks the centrifugal limit of this outward expansion. The closure is algebraic, and the physical configuration at BU still vibrates between the depth-four poles within bounds set by the aperture.

#### 2.4.2 BU-Ingress: Memory Reconstruction
Under Ingress Balance (BU-Ingress), the closed state retains the information necessary to reconstruct the original asymmetry and earlier contingencies.

```text
S → (□B → ([R]S ↔ S ∧ ¬([L]S ↔ S) ∧ ¬□E ∧ ¬□¬E))
```

The depth-four state preserves the full operational history, including the original chirality, rotational variety, and translational expansion. Memory is encoded as the holonomy phase defect of the vibrational oscillation at BU. Ingress corresponds to the centripetal binding through which the original context is reconstructed and structural distinctions are retained.

#### 2.4.3 Measurement

Measurement is the joint completion of Balance Egress and Balance Ingress: depth-four closure of the observable configuration and reconstruction of the ancestry that makes the closed result a readable record. Under BU-Egress the four-step commutator closes. Under BU-Ingress the earlier CS, UNA, and ONA conditions remain recoverable from that closed state. The aperture measures the residual amplitude between these two readings of closure.

The palindromic organization gives the causal sequence two orientations. In the constructive orientation the conditions run forward through CS, UNA, ONA, and BU until a closed configuration is reached. In the reconstructive orientation that configuration is read back through BU, ONA, UNA, and CS, and its relation to the common source is retained. Chirality distinguishes the two directions, and holonomy records their residual disagreement. Time is the ordered relation between construction and reconstruction.

#### 2.4.4 Light and Mass

Light is the covariant spatial identity of energy self-replicating into the variant temporal individuality of mass, which is preserved through the covariance of gravitational curvature.

The accumulation of light is observable only indirectly, as measurable space, while its measures are not directly observable and are perceived as time. Time therefore appears as the shadow of light as light curves gravitationally through gyration. The accumulated gyration gives rise to unobservable electromagnetic fields and to observable inertia.


#### 2.4.5 Three-Dimensional Space

Ordinary space has three dimensions because that is the only geometry compatible with depth-four closure under the foundational conditions above. After that closure, motion separates into six independent ways of changing: three of turning and three of shifting place. The three turns form the compact rotation group SU(2), which appears in everyday geometry as ordinary rotations SO(3). The three shifts complete the rigid motions of Euclidean space, written SE(3) = SU(2) ⋉ R³. Two dimensions leave too little room for that closure. Four or more dimensions open algebraic possibilities that cannot keep a finished measurement reconstructible from its own ancestry [15]. The finite machine that realizes the same six-way count in discrete form is the hQVM kernel.

Once a measurement picks a direction in that three-dimensional space, one continuous freedom remains: rotation about the chosen axis. What still distinguishes one direction from another is therefore a sphere of possibilities,

```text
SU(2)/U(1) ≅ S²
```

and the total solid angle of that sphere is 4π. This full angular cover is the quantum of gravity invariant Q_G, tied to the observational aperture in the next section.

## 3. The Quantum of Gravity

The quantum of gravity is the full angular cover of the measurement sphere:

```text
Q_G = ∫_{S²} dΩ = 4π
```

In the Hilbert-space picture of that same sphere, the square-integrable functions L²(S², dΩ) carry this measure as the ratio λ/m_a of two parameters fixed by the operational conditions [14]. The continuous sphere is then resolved by discrete operational passes whose spacing is set by the aperture m_a. Normalizing the directional asymmetry across both transition directions yields the bridge identity:

```text
m_a² × (2π)_L × (2π)_R = π/2
m_a² = 1/(8π)
Q_G × m_a² = 1/2
m_a = 1 / √(2 Q_G)
```

(2π)_L and (2π)_R denote the angular coverage contributed by the left and right transition directions. Each contributes 2π because a full cycle in either direction covers one complete angular revolution. The last line solves the bridge identity for the aperture, which equals the inverse square root of twice the gravitational quantum.

The continuous 4π sphere therefore resolves into a half-integer quantum pass, reflecting the SU(2) double cover of the rotational degrees of freedom. In this sense Q_G quantizes gravitational angular measure.

The angular thresholds provide the geometric reading of the four-stage sequence:

```text
s_p = π/2          (CS: chiral distinction)
u_p = 1/√2         (UNA: orthogonal rotational split)
o_p = π/4          (ONA: translational diagonal)
m_a = 1/(2√(2π))  (BU: observational aperture)
```

The threshold values satisfy the zero-defect gyrotriangle relation:

```text
δ = π − (π/2 + π/4 + π/4) = 0
```

### 3.1 Frame Transport and the Dual-Pole Loop

A frame carried around a closed path in the space of relativistic velocities returns rotated by an angle equal to the hyperbolic area the path encloses. Relativistic kinematics records this rotation under three standard names. Thomas precession supplies the factor of one half in atomic spin-orbit coupling [58]. The Wigner rotation accompanies the composition of two non-collinear Lorentz boosts [59]. Geodetic precession describes the same rotation for a gyroscope carried through the field of a mass. All three measure one angle of frame rotation per closed cycle of motion. The companion analyses on holonomy and precession place the CGM thresholds in that velocity space and compute the resulting angles in full [33, 34].

The three payload thresholds provide three orthogonal velocities: u_p = 1/√2 along the first axis, o_p = π/4 along the second, and the two Balance poles at ±m_a along the third. Reading a threshold as an Einstein speed β in units of c, the Poincaré half-rapidity radius follows from the rapidity η = atanh(β):

```text
k(β) = β / (1 + √(1 − β²)) = tanh(η / 2)
```

The dual-pole loop follows the path ONA → BU+ → BU− → ONA, from the depth-two boundary out to one Balance pole, across to the opposite pole, and back. The crossing between the two collinear poles leaves no rotation. Each of the two remaining corners composes two perpendicular boosts of magnitude π/4 and m_a. A right-angle composition of boosts rotates the frame by the Wigner corner angle

```text
ω = 2 · arctan( k(π/4) · k(m_a) )
```

The two corners share one axis and add, so the loop rotates the frame by the dual-pole loop angle

```text
δ_BU = 2 ω = 4 · arctan( k(π/4) · k(m_a) ) ≈ 0.195342178258 rad ≈ 11.19°
```

with k(π/4) ≈ 0.485116 and k(m_a) ≈ 0.100748. The opposition threshold π/4 and the Balance amplitude m_a fix this angle with no further freedom. The closure ratio ρ = δ_BU/m_a and the aperture gap Δ = 1 − ρ then follow as definitions. Numerically, m_a ≈ 0.199471140201, ρ ≈ 0.979300454497, and Δ ≈ 0.020699545503. Appendix G collects these constants.

This angle is the curvature unit of the discrete manifold. Continuum preservation of ancestry under displacement identifies the dual-pole rotation with curvature, so each plaquette of the finite carrier carries δ_BU as its Regge deficit [52]. Section 4 defines the plaquettes and shells; Section 5 sums the deficit into the refractive depth that sets the Newtonian coupling.

The magnitude of the rotation and its direction separate. The angle δ_BU depends only on the Balance amplitude and the opposition threshold. The fuller traversal UNA → ONA → BU+ → BU− → ONA → UNA preserves that angle while rotating its axis, through the conjugation R_pal = A⁻¹ R_BU A with A the UNA-ONA gyration [33, 34]. The coupling strength is therefore a single number fixed by the balance geometry, while the direction of the curvature follows the surrounding configuration.

The aperture sets the geometric scale of BU closure, and its gap Δ measures the residual opening through which the closed configuration admits measurement.

The same aperture geometry defines the energy relation between the ultraviolet CS focus and the infrared BU focus. For each stage, the conjugate energies satisfy:

```text
E_i^UV × E_i^IR = (E_CS × v) / (4π²)
```

The Planck-scale CS anchor and the electroweak BU anchor form the two ends of a logarithmic energy ruler with spacing Δ. The energy scale needed to convert the dimensionless kernel coupling into the dimensional gravitational coupling is read from this ruler.

The aperture also fixes the base electromagnetic coupling at the BU focus. With δ_BU = ρ m_a, the defining formula and its equivalent expression in the gravitational quantum are:

```text
α₀ = δ_BU⁴ / m_a
α₀ = ρ⁴ / (2 Q_G)^{3/2}
```

Gravitational attenuation across the bulk involves five powers of the closure ratio, matching the STF content of the six-mode stress. The electromagnetic aperture coupling involves the fourth power of the BU dual-pole loop, matching the commutator depth of the same closed architecture. Both couplings therefore depend on one closure structure, through different projections of the six-mode payload.

With ζ = 8/(m_a√3), the shared dependence on Q_G and ρ fixes the product:

```text
α₀ × ζ = ρ⁴ / (π√3)
```

The product holds as an internal identity of the shared aperture construction. Its empirical content enters through the separate mappings of α0 to electromagnetic coupling and of the Refractive Depth to G.

The quantum of gravity invariant appears in the field equation for a point source:

```text
∇²(1/r) = −4π δ³(r)
```

The Laplacian (∇²) measures how a field spreads outward from a source, and the delta function (δ³) isolates the source to a single point. The factor 4π on the right-hand side is the solid angle of the same sphere, since complete angular coverage of three-dimensional space requires 4π steradians. Standard physics takes that factor from pre-existing spatial geometry, whereas under the closure conditions it coincides with the quantum of gravity invariant Q_G = 4π.

### 3.2 Gravitational Causality

Under the same definition, causality takes the form of a strict operational sequence. Operational coherence against dispersion follows that sequence, whose physical structure is the four-stage cycle of ancestry preservation.

In standard physics zero momentum is an arbitrary coordinate choice. With unity and opposition non-absolute, kinetic individuality comes first, so pure rest has to be maintained dynamically. Memory reconstruction fails if the configuration disperses without bound. Under coherent operational closure the shell displacement over every operational cycle is the invariant D = 24, computed across all 64 mass configurations. In the continuum, that closure appears as bounded spatial spread. With I = ∫ ρ r² d³x the second moment of the mass distribution,

```text
½ d²I/dt² = 2T + V + 3∫ p d³x
```

For a stationary bound configuration the left-hand side vanishes. With the isotropic pressure contribution carried in the stress budget below and in the field theory, the Virial condition follows:

```text
2T + V = 0
```

The condition is a strict logical consequence of ancestry preservation. The total energy T + V = −T stays finite and negative. Because gravitational binding holds the momentum of the configuration at zero, the rest energy relation E = mc2 follows from operational closure.

The Virial terms map onto the four-stage recursion. Kinetic energy T follows the translational degrees of freedom (ONA), and binding potential V follows the rotational degrees of freedom (UNA). Their depth-four closure at Balance Universal leaves a residual vibration at 2.07% aperture amplitude. Under BU-Egress the identity channel closes algebraically. Under BU-Ingress the prior conditions are reconstructed from the closed state through geometric propagation. At gravitational horizons the depth-four algebraic identity remains available, while reconstructive propagation reaches its geometric limit where the metric coefficient f vanishes.

Halting momentum requires continuous internal stress, which measures the physical exertion of preserving the causal sequence. Confining directional momentum produces a symmetric stress tensor:

```text
σ^{ij} = p δ^{ij} + π^{ij}
```

Isotropic pressure occupies the one-dimensional trace sector and governs overall spatial spread; the gravitational binding energy V of the Virial identity sits in that trace. Five independent trace-free components of π correspond to the ℓ = 2 representation of SO(3). These five components map to bulk shells 1 through 5, which carry symmetric trace-free orientational degrees, while shells 0 and 6 are horizons with zero anisotropy. The 1 + 5 split gives the spectral content of the six-mode stress. Attenuation of the coupling G comes only from the five STF components, since they carry the directional exertion of the causal sequence. The exact physical weight of this exertion, and the limit at which it exhausts spatial capacity, follow from the field equations and coupling structure derived in the field theory below.

Local momentum balance reads ∂_t(ρ v_i) + ∂_j Π_{ij} = 0. The force on a region is the flux of stress through its closed boundary, F_i = −∮ Π_{ij} n_j dA, and Q_G = 4π gives the solid-angle measure of that surface.

Under this account Newton's three laws express a single divergence structure. Persistence corresponds to UNA: the binding term V keeps the spread bounded, so with no stress flux through the boundary the total momentum stays constant. Response to interaction corresponds to ONA: the momentum flux term 2T enters dP_i/dt through the boundary flux. Closure corresponds to BU: because force is the divergence of a symmetric stress, internal forces cancel in pairs in the total. CS, the chirality seed, precedes all three laws. This reading matches the T → ONA, V → UNA assignment above and requires no separate assignment of Egress and Ingress to stress components.

## 4. The hQVM Kernel

The foundations fix the degree-of-freedom progression and the depth-four closure conditions. The aperture geometry fixes the quantum of gravity and the shared electromagnetic-gravitational product identity. What remains is combinatorial normalization, which requires a finite realization with exact numerical invariants for the continuum field equations. The Holonomic Quantum Virtual Machine kernel provides that realization. Its 8-bit instruction, 24-bit carrier, and transition rule follow from the foundations already stated. Each input byte maps to a reproducible state transition on the carrier, and the continuum field equations emerge as the limit of this discrete substrate.

### 4.0 Discrete Differential Geometry

The discrete curvature objects used in the Regge-action construction and the field theory are defined here once, with their notation.

The byte transition T_b is a permutation of Ω and acts as the transport rule on the compact manifold. The 6-bit map q(b) gives the chirality transport class induced by b on the χ6 chart. It lies in GF(2)^6 and has uniform 4-to-1 fibres over the 256-byte alphabet.

The plaquette holonomy for an ordered byte pair (x, y) is the commutator word:

```text
K(x,y) = T_x T_y T_x^-1 T_y^-1
```

The corresponding defect is the q-class difference:

```text
d(x,y) = q(x) XOR q(y)    in GF(2)^6
```

The defect magnitude popcount(d) measures discrete curvature and takes values 0 through 6.

To convert defect magnitude to an angle scale, define the plaquette deficit angle:

```text
alpha(d) = (popcount(d) / 6) x delta_BU
```

Here delta_BU is the BU dual-pole loop angle derived in Section 3.1 and collected in Appendix G, which sets the curvature unit.

A Regge action is a weighted sum of deficit angles. In this manuscript the weight comes from the symmetric trace-free (STF) sector of the shell-conditioned stress σ^{ij} = p δ^{ij} + π^{ij} introduced with the causal sequence and formalized in Appendix D. The horizons have π = 0 and therefore carry zero STF weight, so only shells 1 through 5 contribute to the gravitational attenuation τ_G.

### 4.1 The Byte Formalism and the Archetype

The eight-bit instruction follows from the foundations. The double-cover phase structure contributes two gauge bits, while the three rotational and three translational degrees of freedom contribute six payload bits:

```text
2 phase bits + 6 payload bits = 8 bits
```

Under the Common Source assumption every mutation is measured against a universal reference frame. In the binary logic of the kernel this reference is the micro-archetype, the 8-bit constant 0xAA. XOR transcription against 0xAA mutates each input byte and splits it symmetrically into structural and dynamic components relative to this reference.

```text
intron = byte XOR 0xAA
```

When byte 0xAA enters the kernel the intron is 0x00, with zero mutation and zero gyration, so the archetype plays the role of the vacuum state. The 8-bit intron groups into four palindromic pairs that map directly to the stage structure. The boundary bits at positions 0 and 7 form a 2-bit family index for the spinorial closure structure of SU(2), which fixes the complement phase of gyration. The six payload bits at positions 1 through 6 form a micro-reference for the six degrees of freedom. Each payload bit flips exactly one of the six dipole pairs in the tensor state, so the computational grain matches the physical degrees of freedom. The six-bit payload therefore expands to a 12-bit oriented face, and the double-cover carrier uses two conjugate faces for a total of 24 bits.

```text
Bit 0  (L0, CS)  -- boundary anchor
Bit 1  (LI, UNA) -- payload
Bit 2  (FG, ONA) -- payload
Bit 3  (BG, BU)  -- payload
Bit 4  (BG, BU)  -- payload
Bit 5  (FG, ONA) -- payload
Bit 6  (LI, UNA) -- payload
Bit 7  (L0, CS)  -- boundary anchor
```

### 4.2 The Tensor Grid and Spinorial Transition

The internal state is a 24-bit value composed of two 12-bit components, the active gyrophase A12 and the passive gyrophase B12. Each 12-bit component is a discrete 2×3×2 binary grid: two chiral frames, three spatial rows for the X, Y, and Z axes, and two columns for the oriented sides of each axis.

The carrier size follows from the preceding construction:

```text
6 spatial modes → 12-bit oriented face
2 conjugate faces → 24-bit state carrier
```

```text
Frame 0:  [-1, 1]  [-1, 1]  [-1, 1]   (3 rotational degrees of freedom)
Frame 1:  [ 1,-1]  [ 1,-1]  [ 1,-1]   (3 translational degrees of freedom)
```

Each component therefore contains exactly six oriented dipoles, matching the six generators of the se(3) Lie algebra. Under the spinorial transition rule chirality is fixed: the mask (variety) acts on the active phase while the passive phase is preserved. The components then undergo a complement-controlled swap, in which the past passive state enters the active position and the mutated present becomes the new passive gyrophase.

```text
A_mut   = A12 XOR mask12
A_next  = B12 XOR invert_a
B_next  = A_mut XOR invert_b
```

Every byte defines a bijection on the 24-bit carrier, so the transition preserves information. Every byte also has order 4: applying any byte four times returns the carrier to its exact starting state. The update rule thereby carries the 720-degree spinorial closure of SU(2) as a structural property.

The four-byte closure gives BU-Egress its computational form. A complete gravitational holonomy consists of two depth-four passes, represented by the 8-byte Z2 cycle. The first pass exchanges the two closure poles, and the second restores the carrier while changing the underlying sheet. The double pass gives the spin-2 structure and fixes the angular coupling normalization:

```text
8π = 2 Q_G
κ = 2 Q_G G
```

In natural units the Einstein coupling is κ = 8πG, where the factor 2 counts the two depth-four passes. The dimensional coupling strength G is determined later from the shell displacement and the Refractive Depth. The angular factor 8π = 2 Q_G counts the quantum of gravity invariant twice through the holonomy return.

### 4.3 The Reachable Manifold and Dual Horizons

From the rest state the reachable shared-moment space Ω contains exactly 4096 states accessible within two byte steps. Ω has product form induced by the 64-codeword mask space. Because the 24-bit carrier tracks six dipole pairs corresponding to spatial geometry, pairs of bytes collapse to the same geometric state. This produces exactly 128 distinct next states with uniform two-to-one multiplicity. The count reflects the discrete SO(3)/SU(2) shadow projection, under which a spatial reading identifies a global phase inversion with a spatial rotation.

This projected geometric reading will be called the carrier shadow. The projected carrier records the observable configuration, while the family sheet remains in the lifted state. A closed configuration therefore has two simultaneous contents: its visible geometric return and the retained sheet relation through which the operational path remains reconstructible. Both survive the two-pass holonomy. The projected reading gives the public configuration, while the sheet and the holonomy retain its ancestry.

Ω contains two structurally necessary 64-state boundary sets. The complement horizon holds states where chirality is maximal and every dipole mode is anti-aligned. The equality horizon holds states where chirality has locally vanished. Both horizons satisfy the holographic identity: the square of the horizon size equals the bulk size of 4096. This gives a discrete analog of the Bekenstein-Hawking area law, in which bulk degrees of freedom scale as the square of boundary degrees of freedom.

### 4.4 Shell Structure and Gravitational Attenuation

On Ω the difference between the active and passive gyrophases is always pair-diagonal and forms a 6-bit chirality register. The Hamming distance between the gyrophases places the 4096 states across seven concentric shells. Shell populations follow the binomial distribution of six independent chirality qubits.

```text
Shell 0:  64 states   (Equality horizon, zero anisotropy)
Shell 1:  384 states  (Bulk)
Shell 2:  960 states  (Bulk)
Shell 3:  1280 states (Equatorial maximum)
Shell 4:  960 states  (Bulk)
Shell 5:  384 states  (Bulk)
Shell 6:  64 states   (Complement horizon, zero anisotropy)
```

Gravitational attenuation of G is exclusive to the five bulk shells that carry the symmetric trace-free orientational degrees of freedom, so the shell partition is the gravitational attenuation profile. The two horizons have zero anisotropy and contribute no gravitational signal. Coherent survival across the bulk sector produces an attenuation factor of exactly five powers of the closure ratio per holonomy cycle, which is the algebraic origin of the ρ⁵ factor in the Refractive Depth.

### 4.5 Depth-4 Closure and the Discrete Gauss Law

The minimal closure unit in the kernel is a 4-byte frame mapping to the four stages CS, UNA, ONA, and BU. This depth-4 frame is the discrete container for the commutator cancellation under BU-Egress. The depth-4 alternation identity holds for all byte pairs, so translations cancel exactly over the 4-step cycle.

The shell displacement is the total oriented-bit distance traversed through shell space during a complete Z2 holonomy cycle. Each depth-four half-word complements all six chirality modes, changing twelve paired bits per half-cycle. The two-pass return therefore has normalized displacement D = 24, independent of the starting shell. The independent plaquette census reproduces the same value through the total commutator-defect weight. Under the kernel Gauss map this displacement invariant becomes the dimensionless coupling G_kernel = π/6. The product of the displacement and the coupling equals the quantum of gravity Q_G = 4π: the discrete Gauss law in which the flux through any closed surface is quantized in units of Q_G.

### 4.6 Plaquette Curvature and the Regge Action

The kernel connection is the byte-transition map T_b on Omega. The plaquette holonomy for a byte pair (x, y) is the commutator word K(x,y) = T_x T_y T_x^{-1} T_y^{-1}, the standard lattice-gauge curvature object. The defect d = q(x) XOR q(y) in GF(2)^6 is the chirality rotation accumulated around the plaquette. Its popcount is the quantized curvature magnitude. Because Ω is finite and reachable within depth 2, the plaquette family is complete and closed under replay. This is the compactness condition used by the Regge sum. Under the holographic identity |H|² = |Ω| the boundary cardinality for code-level curvature counting in this section is fixed.

The plaquette defect distribution across all 65536 byte pairs is exactly 1024 x C(6,k) for popcount k = 0 through 6. This histogram is forced by two facts. First, q maps 256 bytes onto 64 codewords with uniform fibre size 4. Second, for uniform independent codewords u and v in GF(2)^6, the difference u XOR v is uniform on GF(2)^6. The number of 6-bit strings with popcount k is C(6,k). Therefore the number of ordered byte pairs with defect popcount k is:

```text
count(popcount(d)=k) = 256^2 x C(6,k) / 64
                      = 1024 x C(6,k)
```

The same reasoning gives the codeword-pair histogram 64 x C(6,k) over the 64² codeword pairs. This is the same binomial distribution as the shell populations |shell_k| = C(6,k) x 64. The curvature spectrum and the state-space spectrum share one shape. Under compactness this identity is forced: the finite group action produces loops everywhere, and the curvature those loops carry is quantized in the same bins as the states themselves. The codeword-pair histogram over the 64 mask codewords confirms the same binomial at 64 x C(6,k), so the code-level curvature spectrum is identical to the shell-level spectrum.

Summing defect popcount over all byte pairs is also closed form:

```text
sum_{x,y} popcount(d(x,y))
= sum_{k=0}^6 k x [1024 x C(6,k)]
= 1024 x sum_{k=0}^6 k C(6,k)
= 1024 x (6 x 2^5)
= 196608
```

Dividing by 2|Ω| yields D = 24 exactly:

```text
D = 196608 / (2 x 4096) = 24
```

This reproduces the shell displacement invariant D = 24 from the plaquette census alone: an independent verification of the discrete Gauss law.

The deficit angle for a plaquette with defect d is:

```text
alpha(d) = (popcount(d) / 6) x delta_BU
```

This is the discrete analogue of the deficit angle in Regge calculus, where curvature at a hinge is the angular deficit. The factor delta_BU sets the curvature scale from the BU dual-pole loop angle.

The Regge action sums deficit angles weighted by hinge area. In the kernel, the hinge weight is the anisotropy (symmetric trace-free content) of the shell at which the holonomy step occurs. From Sections 4 and 5.4, gravitational attenuation of G is exclusive to the five bulk shells carrying STF degrees. Shells 0 and 6 have zero anisotropy: Tr(sigma) = 0 and ||pi||^2 = 0 on both horizons. From the plaquette census, horizons have nonzero geometric defect (alpha sum approximately 200) but zero anisotropy weight. Geometric defect exists on the horizons, but the STF weight is zero there, so horizons do not contribute to the Regge transport that defines τ_G. This is the discrete trace versus trace-free split used throughout this manuscript. The curvature proxy alpha(d) can be nonzero on the horizons, but the gravitational attenuation depends on the trace-free sector π, which vanishes on shells 0 and 6 and is nonzero only in shells 1 through 5.

The per-cycle Regge sum over bulk holonomy steps is:

```text
S_cycle = sum_h w_h alpha_h          (shells h = 1 through 5 only, w_h = STF shell weight)
tau_cycle = (6 Delta / (k_eff delta_BU)) x S_cycle
```

Here h indexes the five bulk shells visited at the four bulk transport indices of each Z2 holonomy cycle. The weight w_h is the binomial shell population factor C(6,h)/64 multiplied by the STF anisotropy at shell h. Horizons (h = 0, 6) enter with w_h = 0.

Evaluating S_cycle on the 64 micro-reference holonomy cycles (binomial-weighted by micro-ref popcount) yields S_cycle = 0.100300491235 and tau_cycle = 0.021256806515. The spatial dimension k_eff = 3 emerges from this conversion. The depth-four commutator closes on three rotational generators (companion analysis [15]), and k_eff = 3 is the numerical signature of that closure in the Regge sum.

The total Refractive Depth is:

```text
tau_G = N_cycles x tau_cycle = 76.237913573567
```

This matches the closed-form expression tau_G = |Omega| Delta rho^5 (1 - 4 rho Delta^2) to relative precision 3.7 x 10^{-16}. The closed form is the Regge sum, evaluated analytically.

The Z2 holonomy structure imposes a selection rule on the BCH correction orders [10]. The projected STF series f_k4 in tau_G = |Omega| Delta rho^5 f_k4 has nonzero coefficients only at even orders through Delta^2:

```text
order 0:  f_k4 =  1        (identity)
order 1:  f_k4 =  0        (absent)
order 2:  f_k4 = -4 rho    ([X,Y] commutator)
order 3:  f_k4 =  0        (absent)
```

The order-4 coefficient c_4 = -7/4 is a kernel theorem of the isotropic stress channel (Appendix C.4). It defines the separate scalar tau_trace = |Omega| Delta rho^5 c_4 Delta^4 and does not enter the STF attenuation that normalizes G.

The K4 algebra {id, W2, W2', F} is (Z/2)^2. Its Z2 symmetry annihilates all odd-order corrections. The commutator structure [X,Y] survives projection into the gravitational attenuation sector. The formal depth-four BCH identity Delta = 2Z1 - 2Z2 = 2[X,Y], verified by symbolic computation (Dynkin truncation at O(t^3)), confirms that the leading correction is the standard commutator term.

The non-commutativity [X,Y] is global: every state in Omega distinguishes T_x T_y from T_y T_x (4096/4096 states differ). Yet at depth four, the S-sector closes: q(F) = 0 and tau(LRLR) = tau(RLRL). Full non-commutativity and full closure coexist. Under the normative definition, that coexistence is the kernel reading of gravity: global non-commutativity is the curvature content, and depth-four closure is the balance under which curvature becomes a coherent field.

Transport comes first in this construction. The byte transition family T_b defines the connection-like transport rule on Ω. Curvature is the derived observable obtained from transport non-commutativity through plaquette holonomy K(x,y). The gravitational coupling depends on the accumulated bulk holonomy.

Reproducibility. The plaquette histograms, the closed-form popcount sum, the Regge-to-τ_G match, the Z2 BCH selection rule, and the k_eff readout are verified numerically to machine precision.

### 4.7 Gauss Law Bridge

Embedding the seven shell layers into a radial coordinate with the binomial mass profile shows that the discrete quantities reproduce the continuum Poisson equation. The boundary flux matches the product of Q_G and G_kernel to relative precision 10⁻¹⁶. In the continuum limit, spherical symmetry combined with the substitution matching the kernel profile to continuum mass-energy density yields the Poisson equation derived from the kernel Gauss law. Three independent numerical checks confirm the inverse-square behaviour: the product of the field magnitude and the square of the radius remains constant across the exterior to machine precision.

## 5. Gravitational Field Theory

The quantum of gravity and the aperture geometry fix the coupling structure. From the Virial condition, this coupling is the mass-energy stress of rest mass. The field equations that source that stress, their nonlinear extension with the hQVM kernel invariants, the effective metric, and the exact mass dressing and horizon limits are derived below.

The derivation proceeds in six steps, each entailed by the previous:

1.  Compute G_kernel = Q_G/D = π/6 from the quantum of gravity invariant Q_G and the shell displacement D = 24, both established as kernel theorems.
2.  Integrate the symmetric trace-free attenuation across the five bulk shells to obtain the Refractive Depth τ_G = |Ω|Δρ⁵(1 − 4ρΔ²).
3.  Evaluate the weak-field coupling G₀ = G_kernel exp(−τ_G)/v².
4.  Derive the position-dependent coupling G(ψ) = G₀ exp(g₁ψ) from the Refractive Depth gradient and E_ref(ψ).
5.  Construct the effective metric f = 1 − 2ψ from the exact point-mass solution.
6.  Verify the Einstein tensor, the modified Gauss law, and the equivalence principles.

The dimensionless coupling Gv²/G_kernel = exp(−τ_G) is determined entirely by kernel invariants. Converting to the dimensional gravitational coupling G requires the electroweak scale v as an energy anchor, and that anchor is the single measured input to the prediction. With the quantum of gravity invariant already fixed, the bridge identity Q_G m_a² = 1/2 determines m_a uniquely. The remaining kernel invariants (|Ω|, D, ρ, Δ) are theorems about the computational system. The parameter count is therefore: zero free parameters from the axioms, zero from the kernel, one measured input (v) to set the dimensional scale.

### 5.1 Continuum Limit of the Kernel Gauss Law

Under the mass definition, mass-energy density ρ is the traceable structure per unit volume, and gravitational potential Φ is its concentration at a point. With Φ ≤ 0 and Φ → 0 at infinity, the acceleration field is g = −∇Φ. Greater concentration lowers the action required to maintain relational traceability, so test bodies accelerate toward mass concentrations.

The kernel Gauss law of the shell attenuation has continuum limit div g = −Q_G G ρ with G = G_kernel / E_CS². With g = −∇Φ this integrates to

```text
∇² Φ = Q_G G ρ
```

The quantum of gravity invariant recovers the standard Newtonian solid-angle factor. Curvature, in this framing, is the observable gradient of mass-energy density. Uniform density yields a flat geometry with vanishing gradient despite the presence of gravity, while varying density produces curvature.

In the kernel, the curvature observable is the commutator defect of transport, read from plaquette holonomy K(x,y) and aggregated as a Regge action. In the continuum limit, this transport curvature reduces to the familiar potential-gradient description.

### 5.2 The Gravitoelectromagnetic Decomposition

The dual of Balance Universal decomposes the gravitational field into two continuum readings. The gravitoelectric field g = −∇Φ is the Egress reading: completed outward closure under displacement. The gravitomagnetic field B_g = curl A_g is the Ingress reading: reconstructive circulation that retains directional ancestry. Together they satisfy the gravitoelectromagnetic system.

```text
∇ · g   = −Q_G G ρ
∇ × g   = −∂B_g / ∂τ
∇ · B_g = 0
∇ × B_g = −(Q_G G / c²) J + (1/c²)(∂g / ∂τ)
```

J is the mass-energy current and τ is the physical time parameter. Heaviside [2] wrote these equations in 1893 as the gravitational analog of Maxwell's equations, and they emerge rigorously from the weak-field limit of general relativity [18, 19]. Under the present derivation the two fields are the Egress and Ingress readings of depth-four balance. They are continuum readings of Balance Universal, not a renaming of the UNA and ONA lemmas.

The gravitoelectric field carries a Maxwell-form stress with the Gauss source sign reversed. With g = −∇Φ and constant G,

```text
t_{ij} = (1/(Q_G G)) (g_i g_j − ½ δ_{ij} g²)
ρ g_i = −∂_j t_{ij}
```

The field energy density is u_g = |g|²/(8π G) = |g|²/(2 Q_G G), and the stress trace is tr t = −u_g. Gravity's field energy is positive; its isotropic stress is an inward tension. The electrostatic Maxwell stress has the opposite stress-trace sign at the same positive energy density: an outward pressure. The binding potential V of the Virial identity is this integrated gravitational tension. The gravitational field carries its own Poincaré stress, so ∫ t_bind^{ij} d3x = −∫ t_field^{ij} d3x holds when the binding field is gravity. This stress identity, the running-G residual, the self-energy dressing, and the 4/3-to-4/5 unification are verified together numerically.

A broader stage-to-field correspondence remains an open front for later study. One candidate order is:

```text
CS           electromagnetism as common energy relation
UNA          electricity
ONA          magnetism
BU-Egress    gravitoelectric field g
BU-Ingress   gravitomagnetic field B_g
```

The CGM stages are frame-agnostic operational conditions. The same sequence can organize different physical measures and scales. The assignment above is therefore an interpretive hypothesis for electromagnetic and gravitational readings of one energy relation, not a theorem of this manuscript. Reconstructive order along the palindrome may reverse how those readings are recovered, but that question is not required for the gravitational field equations derived here.

The decomposition also follows from the algebraic structure of displacement composition. Composing non-collinear displacements in a curved geometry yields a non-associative operation; the gyration automorphism of gyrogroup algebra restores associativity up to that correction. Accumulated gyration produces a circulation field in the continuous limit. That field is the gravitomagnetic vector potential A_g.

In the weak-field regime, wave propagation at characteristic speed c follows from the gravitoelectromagnetic system. Taking the curl of the gravitomagnetic equation and substituting the remaining identities yields a wave equation with characteristic speed fixed by the same constant c that appears in the source response normalization. The multimessenger event GW170817 bounds any difference between gravitational and electromagnetic propagation speeds to below 3 × 10⁻¹⁵ of c [28], consistent with this prediction. Static density gradients extend across space as standing structure. Perturbations propagate at c through the gravitomagnetic field.

### 5.3 The Position-Dependent Coupling

In the linear theory G is constant. That cannot hold self-consistently in strong fields because mass-energy density modifies the geometry through which the field is sourced, so the coupling must depend on position. Field strength is the gravitational potential ratio ψ = |Φ|/Φ_Planck. The symbol u is reserved for the radial wave function in the Regge-Wheeler analysis (Appendix E.2). In dimensionless units with r_g = GM/c², the coordinate s = r/r_g gives ψ(s) = GM/(rc²) in the Newtonian limit. The potential ratio ranges from 0 in the weak field to approximately 0.5 near compact-object horizons.

The coupling at a given point depends on how much ancestry structure has accumulated there. This dependence enters through a reference energy scale E_ref(ψ) that shifts with gravitational depth. Optical conjugacy is the UV-IR product E_UV E_IR = E_CS v/(4π²) of the aperture geometry, so the Planck scale and the electroweak scale form paired foci of the system (Appendix F). The energy ladder positions energy scales on a ruler with tick spacing Δ, where n(E) = ln(E_CS/E)/(Δ ln 2).

The Refractive Depth gradient τ(ψ) = τ_G(1 − ψ) follows from two independent internal routes that agree:

*   Route A (Δ-ruler). τ measures position on the energy ladder with total span τ_G from v to E_CS. Gravitational redshift shifts the IR conjugate by a fraction ψ of that span. The remaining depth is τ_G(1 − ψ).
*   Route B (kernel STF). The 8-byte Z2 holonomy transport yields dτ/dψ = −τ_G, which integrates to the same form.

Here τ_G is a kernel theorem (Appendix C). Machine-precision agreement between the algebraic and STF routes confirms closure of the construction. The linearity in ψ follows from the first-order redshift factor (1 − ψ) shared with general relativity in the weak-field limit.

Combining optical conjugacy, the Δ ruler, and the Refractive Depth gradient yields the reference energy as a function of gravitational depth.

```text
E_ref(ψ) = E_CS (v / E_CS)^(1−ψ)
```

At ψ = 0, E_ref = v, the electroweak scale. At ψ = 1, E_ref = E_CS, the Planck scale. The factor (1 − ψ) reflects the first-order gravitational redshift shared with general relativity. The E_ref formula is derived from three premises and is independent of the exact redshift expression, while the exact redshift follows from the metric. The reference energy is a ruler quantile, the energy at position τ(ψ) on the ladder. On a logarithmic scale spanning approximately 17 decades, centroid and quantile differ substantially, and the quantile is the correct object because Refractive Depth is position along the ladder. The formal proof appears in Appendix E.

Substituting τ(ψ) and E_ref(ψ) into the coupling formula gives the position-dependent coupling.

```text
G(ψ) = G_kernel exp(−τ_G(1−ψ)) / E_ref(ψ)² 
      = G₀ exp(g₁ ψ)
```

Here G₀ = G_kernel exp(−τ_G)/v² is the weak-field coupling and g₁ = τ_G + 2η with η = ln(v/E_CS). The electroweak anchor is v = 246.22 GeV, the Higgs vacuum expectation value in the standard normalization v = (√2 G_F)^{-1/2}. The sensitivity of G to v is ∂G/∂v = −2G/v, so loop-level ambiguity in v at the MeV level contributes about 20 ppm to G, well below the current experimental uncertainty. Numerically, g₁ = −0.6456.

Because d ln G / dψ = g₁ < 0, the coupling decreases as ψ increases. As mass accumulates and the local potential deepens, E_ref(ψ) shifts from the electroweak scale toward the Planck scale, weakening G(ψ) where ψ is largest. At the electroweak anchor (ψ = 0), G = G₀. At the Planck anchor (ψ = 1), G ≈ 0.524 G₀.

Gravitational attenuation of G is exclusive to the five bulk shells that carry the STF orientational degrees, so coherent survival across this sector produces an attenuation factor of exactly five powers of the closure ratio ρ per holonomy cycle. Three routes to the exponent 5 share the 6-bit kernel structure as a common axiom and verify the exponent through different mathematical objects (STF dimension, shell count, carrier trace polynomial). Those routes are cross-checks within the same axiomatic layer. The Refractive Depth τ_G is the integral of this symmetric trace-free attenuation accumulated across Z2 holonomy cycles (8 bytes per cycle) between the Planck and electroweak anchors. Here Beer-Lambert means only the exponential transmission law exp(−τ) for a cumulative depth variable τ. In this manuscript, τ_G is that depth variable, fixed as a Regge curvature sum on Ω, so the transmission law sits on verified kernel invariants. The exponential form G(ψ) = G₀ exp(g₁ψ) follows the Beer-Lambert mathematical structure, with the physical mechanism being STF attenuation through the kernel shell structure. Under that transmission law the vacuum is a polarizable medium with position-dependent gravitational permittivity. Under STF attenuation, G and the gravitational signal propagation are fixed, while the Poisson equation sources from the total mass-energy density across all stages.

The Refractive Depth τ_G is a Regge action: the sum of plaquette deficit angles weighted by anisotropy, integrated over bulk holonomy cycles, reproduces the closed-form expression to machine precision. Under the Regge identity the Refractive Depth is a curvature sum on the compact manifold.

```text
τ_G = |Ω| Δ ρ⁵ (1 − 4ρ Δ²)
```

Here |Ω| = 4096, Δ = 1 − ρ, and ρ is the closure ratio of the aperture geometry. The factor (1 − 4ρΔ²) is the lowest-order symmetric correction from the four-stage depth structure. The isotropic stress channel has a separate kernel scalar

```text
τ_trace = |Ω| Δ ρ⁵ c₄ Δ⁴,    c₄ = −7/4
```

with c₄ fixed by two independent routes (Appendix C.4). τ_trace lives in the monopole / isotropic-pressure sector and does not enter the STF attenuation exponent that normalizes G. The correction orders in Δ match the Baker-Campbell-Hausdorff (BCH) commutator hierarchy for composed transports. After projection into the Z2 holonomy sector, only the even commutator orders through Δ² contribute to τ_G. Under the Z2 involution of the holonomy cycle, odd-order corrections in Δ are absent. The order-4 coefficient c₄ records the soft breaking of this Z2 symmetry by the isotropic pressure component of the stress tensor: the monopole contribution to the mass-energy stress budget that the five STF components miss. That monopole term does not source gravitational attenuation.

Numerical evaluation gives τ_G ≈ 76.237913574. With G₀ = G_kernel exp(−τ_G)/v², the fractional offset of the predicted weak-field coupling from the reference measurement is the transmission image of the depth residual:

```text
δG/G = −(τ_G − τ_required)
```

Here τ_required is the depth that would reproduce the reference G at the same v and G_kernel. The evaluation yields τ_G − τ_required ≈ +1.01 × 10⁻⁷ and therefore δG/G ≈ −0.101 ppm: one residual, reported as depth or as coupling. The CODATA 2018 uncertainty on G is approximately 22 ppm, so the residual sits well inside metrological uncertainty. A decisive test requires substantially improved G measurements or an independent observable that constrains the same τ_G structure. The prediction is fixed once Δ and ρ are fixed by the closed-form loop angle.

### 5.4 The Effective Metric and Einstein Equations

For a point mass, the potential satisfies dψ/ds = −exp(g₁ψ)/s². The exact solution is

```text
ψ(s) = −(1/g₁) ln(1 − g₁/s)
```

reducing to ψ = 1/s in the Newtonian limit g₁ → 0. For the physical coupling g₁ < 0 the exterior solution remains real and finite for all s > 0. The horizon value of the potential is fixed by the metric condition f = 1 − 2ψ = 0, which gives ψ = 1/2.

For extended density distributions ρ(r), the full coupled system has the potential ratio ψ, the field equation g = −dΦ/dr = G(ψ)M(r)/r², the mass equation dM/dr = Q_G ρ(r) r², and the coupling function G(ψ) above. The system closes for any specified density profile.

Mass-energy density enters geometry through ψ. The effective metric for static spherical configurations is

```text
ds² = −f dt² + f⁻¹ dr² + r² dΩ²
f(r) = 1 − 2ψ(r)
```

The horizon occurs where f = 0, that is at ψ = 1/2. For the exact point-mass solution the horizon radius is s_h = 1.695 r_g, a 15.3% inward shift from the Schwarzschild radius, and the photon sphere is at s_ph = 2.586 r_g compared with 3.0 in general relativity.

The position-dependent coupling modifies the Gauss law:

```text
∇ · [(G₀/G(x)) g] = −Q_G G₀ ρ
```

For a point mass, (G₀/G(ψ)) × 4π s² g = 4π at all radii, verified to relative precision 2.83 × 10⁻¹⁶. The modified flux is exactly conserved.

The Einstein tensor [6] for f = 1 − 2ψ satisfies the component identity G_rr = −G_tt/f² (exact by construction for this metric, and verified numerically to machine precision as a computational check) at all sampled radii. Under the position-dependent coupling an effective anisotropic stress-energy appears in the exterior vacuum: the gradient of G(ψ) is a source term, and the resulting tangential pressure structurally supports the coupling gradient. Continuous energy exchange between mass-energy density and the gravitational field follows the modified Bianchi identity.

```text
∇_μ T^μ_ν = −(∂_ν G / G) T^μ_μ
```

In three spatial dimensions the same exchange appears as a residual in the force identity. With running G(ψ),

```text
−∂_j t_{ij} = ρ g_i − u_g ∂_i ln G
```

so the strong-field Virial identity acquires the correction W_res = ∫ x · f_res d³x. On the exterior point-mass solution W_res ≈ −0.145 U, where U is the integrated field energy; the correction vanishes as g₁ψ → 0. The exchange is negligible in the weak field (s > 100) and significant near compact objects (s < 10), where the tangential pressure dominates the effective stress tensor.

The continuum limit has a scalar-tensor representation in which ψ appears as a position-dependent coupling functional.

```text
S = (1/16πG₀) ∫ R exp(−g₁ψ) √(−g) d⁴x + ∫ L_m √(−g) d⁴x
```

ψ has no independent dynamical degree of freedom and is fixed algebraically by the closure structure through ψ = |Φ|/Φ_Planck. It is a derived quantity, free of its own kinetic term and its own equation of motion. In the point-mass exterior, the modified Gauss law holds. The logarithmic potential produces a nonzero Ricci curvature supported by the effective anisotropic stress associated with the position-dependent coupling.

Within the Bergmann-Wagoner classification of scalar-tensor theories [40, 41], the effective scalar is φ = exp(−g₁ψ) with formal parameter ω_BD = 0. Under the Lagrange multiplier constraint the scalar wave equation is absent. The parameter space collapses to a point where the scalar degree of freedom is absent. This alters the observational signatures of the ω_BD = 0 limit. Brans-Dicke theory at this limit predicts scalar gravitational radiation, a Nordtvedt parameter η_N = 4/3, and γ = 1/2. Under the algebraic constraint the signatures are zero scalar radiation, η_N = 0, and γ = 1, contradicting all three predictions of the unconstrained ω_BD = 0 theory. The same constraint separates this construction from f(R) gravity [42], which introduces an effective scalar through a chosen curvature function with dynamical evolution. Here the scalar is slaved to the metric and has no independent dynamics. Horndeski-class extensions similarly introduce dynamical scalars with free coupling functions. Those free functions are absent here. G(ψ) = G₀ exp(g₁ψ) and g₁ are fixed by the kernel invariants τ_G and η, and the action follows from the axioms and the hQVM kernel.

```text
div[exp(−g₁ψ)∇ψ] = 0
∇²ψ = g₁|∇ψ|²   (for g₁ ≠ 0)
```

Under the modified vacuum equation, exp(−g₁ψ) is an effective gravitational permittivity. Position-dependent screening weakens the effective coupling where the field is strongest. In Newtonian and GR formulations the permittivity is constant. Here it depends on position. The constraint is elliptic, so ψ has no independent scalar-wave channel. Energy conditions (null, weak, dominant) are satisfied for ψ ∈ [0, ½).

The general field equations for non-static, non-spherical sources follow from the scalar-tensor action of Appendix E.4 and require derivation of the dynamical consistency conditions for the algebraic constraint ψ = |Φ|/Φ_Planck under time-dependent sources. The static spherically symmetric case developed here fixes the core coupling structure, metric form, and observational predictions that can be tested independently of the general equations.

### 5.5 Self-Energy and Mass Dressing

The self-energy of a point mass is exactly −Mc²/4. The Newtonian self-energy integral diverges. The position-dependent coupling G(ψ) weakens where the gravitational field is strongest: a geometric regulator. The proof follows directly from the exterior ordinary differential equation. The refractive stress density u(r) = |g(r)|² / (8π G(ψ(r))) is the positive cost of maintaining the field per unit volume, and rest-frame energy is its volume integral. For the spherical exterior solution, the modified Gauss law gives |g| = exp(g₁ψ)/s². The rest-frame energy follows from the exterior integral.

```text
I = ∫_{s_h}^∞ exp(g₁ψ)/s² ds
```

By the ODE dψ/ds = −exp(g₁ψ)/s², the integrand equals −dψ/ds, so the integral evaluates to ψ(s_h) − ψ(∞) = 1/2. This holds for any g₁ because the ODE is satisfied by construction. Applying the identity to the self-energy yields

```text
E_self = −(1/2) M_obs ψ_h c²
```

At the horizon f = 1 − 2ψ = 0, so ψ_h = 1/2.

```text
E_self = −M_obs c²/4
```

The rest-frame energy equals +M_obs c²/4. Pointwise the positive cost u and the gravitational stress trace cancel (u + tr t = 0), so the volume integral of the stress trace is the self-energy:

```text
∫ tr t d³x = E_self = −M_obs c²/4
```

Self-consistent dressing is that integrated tension counted as mass:

```text
M_obs = M_bare + E_self/c² = M_bare − M_obs/4
M_obs = (4/5) M_bare
```

Observable mass is 80 percent of bare mass, with 20 percent bound into gravitational self-energy. The fractional binding E_self/M_obs c² = −1/4 is independent of this split. Observable mass is what remains after the structural cost of coherence is paid.

The metric relates spatial displacement to measurement time directly. For radial null propagation,

```text
0 = −f c² dt² + f⁻¹ dr²
c dt = ± dr / f = ± dr*
dr*/dr = 1/f
```

As gravitational depth increases, f decreases. The same radial distinction corresponds to a larger temporal interval. Accumulated ancestry changes the spatial and temporal decomposition required to preserve the local null balance. Increasing gravitational depth transfers the measurement of radial displacement into temporal separation. At the horizon, f → 0, the tortoise coordinate diverges, and a finite radial interval corresponds to an unbounded exterior time, while the coupling remains finite (G/G₀ = 0.724) and the depth-four algebraic identity remains available in the closed cycle.

The finite carrier supplies the discrete form of the same distinction. A spatial reading of the carrier is a shadow projection: the observable configuration of a two-sheeted state. Different lifted states may share one geometric shadow while retaining distinct sheet ancestry. The holonomy conjugacy class is preserved under that change of embedding, as the continuum invariant mass is preserved under a change of frame. Measurement joins the projected configuration with the retained ancestry that makes the configuration a record of a determinate history.

The self-energy theorem records the energetic magnitude of that retention at the exterior causal boundary. From the quantum of gravity invariant through the kernel coupling and the position-dependent gravitational coupling,

```text
Q_G → G_kernel → G(ψ) → f = 1 − 2ψ → ψ_h = 1/2 → E_self = −Mc²/4
```

The quarter binding term is obtained by integrating the regulated field from the horizon to infinity.

#### 5.5.1 Mass Decomposition

The self-energy theorem is stated at the field-equation level in terms of the total bare mass M_bare. Each foundational condition has a mass-equivalent energy from the UV ladder, but the conditions have distinct categorical statuses. UNA and ONA are the lemmas for the six degrees of freedom. BU is the depth-four closure proposition for those degrees of freedom, with Egress and Ingress as dual spectral readings of the W₂ involution.

The bare mass budget reflects this structure. UV energy ratios from the stage actions yield mass fractions:

```text
f_UNA = E_UNA / (E_UNA + E_ONA + E_BU) ≈ 0.462
f_ONA = E_ONA / (E_UNA + E_ONA + E_BU) ≈ 0.513
f_closure = E_BU / (E_UNA + E_ONA + E_BU) ≈ 0.026

M_bare = M_UNA + M_ONA + M_closure
```

UNA and ONA are the six degrees of freedom and form the gravitating sector with f_STF = f_UNA + f_ONA ≈ 0.974 of M_bare. At the stress-tensor level this sector splits into five symmetric trace-free components (the gravitational signal) and one trace component (isotropic pressure with no coupling attenuation). The trace arises from the 6-DOF stress decomposition. M_closure is the energy cost of depth-4 balance across all six degrees of freedom. The constraint on motion costs less than the motion itself.

Within the gravitating sector, the UNA/ONA split is energy-weighted. Virial stage resolution assigns T to ONA and V to UNA. The check 2f_ONA − f_UNA ≈ 0.564 reflects that UV ladder ratios are bare-mass fractions while the virial condition is stated on dressed quantities in a bound gravitational configuration. Gravitational dressing is uniform across all components, so M_obs_UNA = (4/5) M_UNA and similarly for ONA and closure. The mass fractions are invariant under dressing.

Under compact geometry, gravitational coupling sits on the same Δ ruler as electroweak masses. The stage-mass decomposition bridges the self-energy dressing M_obs = (4/5) M_bare to this particle mass ladder at compact-object potentials. The numerical kernel invariants are unchanged.

#### 5.5.2 Inertia and the 4/3 Mass Relation

The classical 4/3 problem [21, 22] arises when the momentum of a moving extended field is computed from field energy alone. To first order in velocity, the momentum of an extended system contains both energy density and stress:

```text
P^i = (v_j / c²) ∫ (T^{00} δ^{ij} + T^{ij}) d³x
```

Equivalently, the energy flux of a moving self-field is S = u v + Π · v: the advected energy density plus the work done by stress on a moving boundary. For a spherical self-field the integrated stress supplies one third of the field-energy contribution, so

```text
P_field = (4/3) (U_field / c²) v
```

The extra third is the momentum reading of stress, a contribution of the field budget itself. The same 4/3 appears for gravity's exterior field when its closing stress is omitted. For a complete stationary system, closure requires the integrated spatial stress to vanish:

```text
∫ T_total^{ij} d³x = 0
```

This Laue condition [60] is the static form of the second-moment identity from the causal sequence. Then P^i = (E_total / c²) v^i, and the total energy-momentum transforms as one four-vector. Covariant treatments restore that whole-system result by including the binding stress and by integrating the complete stress-energy tensor on the proper spacelike hypersurface [48].

For gravity's exterior field alone, the angular average is ∫ t_{ij} d³x = (E_f/3) δ_{ij} with E_f = ∫ tr t d³x = E_self. Closure ∫ Π_total = 0 therefore requires an interior isotropic contribution ∫ p d³x = −E_f/3, which is the rest-frame Virial identity V + 3∫ p = 0. With that closure the inertial mass equals the dressed mass M_obs = (4/5) M_bare. With the binding stress omitted the gravitational reading would be (11/15) M_bare, the gravitational form of the 4/3 accounting error.

Balance Universal requires both field and binding contributions in one closed stress system:

```text
∫ T_bind^{ij} d³x = −∫ T_field^{ij} d³x
```

Gravity satisfies that identity natively because its field stress has negative trace, as the gravitoelectromagnetic decomposition shows. Under that completion, the moving object carries one inertial mass across every admissible spacelike reading:

```text
P^μ[Σ] = ∫_Σ T_total^{μν} dΣ_ν
∇_μ T_total^{μν} = 0
```

The self-energy theorem supplies the energetic magnitude of the binding sector once that stress closure holds:

```text
E_self = −(1/2) M_obs ψ_h c² = −M_obs c² / 4
```

The quarter is the binding contribution relative to observed rest energy. Relative to bare mass the same binding cost is one fifth, and the dressing is

```text
M_obs = (4/5) M_bare
```

The 4/3 coefficient is incomplete stress accounting under motion. The 4/5 coefficient is the same stress budget read as dressed rest mass. They are one account: Laue closure is the Virial identity, and the gravitational field carries its own binding stress.

The energy-momentum invariant identifies the relation among light, motion, and rest mass:

```text
E² − p² c² = m² c⁴
```

Null propagation has no rest residue: E = p c. A massive state retains a positive invariant after its displacement contribution is removed. In the rest frame that invariant is E₀ = m c². In the gyrogroup realization the moving readout is

```text
E = γ M_obs c²
P = γ M_obs v
```

Inertia is the preservation of the invariant mass under that change of motion. The quantum of gravity invariant Q_G and the dimensional gravitational coupling G enter the field equation that preserves this closed relation under displacement.

### 5.6 Antimatter Gravitational Interaction

Antimatter corresponds to the involution 𝒞 that exchanges the conjugate 12-bit faces of the macro state and reverses the family order of the canonical word. Under 𝒞, the 8-byte Z2 holonomy closure invariants split with definite parity between the gravitoelectric and gravitomagnetic fields.

The gravitoelectric field is even under 𝒞. The displacement invariant D = 24 and the return-to-carrier-rest condition hold identically for standard and reversed word paths, and the coupling function G(ψ) depends only on the potential ratio ψ, which is invariant under 𝒞. Under the face-swap involution the mass observable is invariant across all 4096 states of the reachable manifold Ω, so antimatter possesses positive gravitational mass identical to matter.

The gravitomagnetic field is odd under 𝒞. The chirality register χ₆, defined as the 6-bit collapse of the conjugate face difference, transforms as χ₆ → χ₆ ⊕ 63 under the radial reflection that maps shell N to shell 6 − N. The signed observable H_spin = 3 − popcount(χ₆) is distance from the equatorial shell N = 3 and changes sign under the gravitomagnetic involution. Exhaustive computational verification across the 4096 states of Ω confirms H_spin(𝒞(s)) = −H_spin(s) for all states. The 1280 equatorial states with H_spin = 0 are the fixed points of this sign reversal. The remaining 2816 states have a nontrivial sign flip. From that odd parity, the spin-gravity coupling for antimatter has the opposite sign to that of matter. The magnitude of the chiral correction scales as (4/75)ψ², derived from the constant anisotropy ratio ‖π‖²/Tr(σ)² = 2/75 across the bulk shells. At a neutron star surface where ψ ≈ 0.15, the correction reaches 0.12%. The same kernel invariant ‖π‖²/Tr(σ)² = 2/75 that sets the angular distribution of gravitational radiation also fixes the magnitude of this gravitomagnetic correction, unifying radiation structure and matter-antimatter distinction in a single combinatorial constant.

## 6. Observational Signatures
The nonlinear field theory produces distinct observational consequences across gravitational regimes. This section quantifies them, moving from weak-field solar system tests to strong-field compact objects and constant-product tests.

### 6.1 Weak-Field Regime
Gravitational redshift follows from the metric coefficient f = 1 − 2ψ. A photon emitted at radius r and received at infinity is shifted by

```text
z = 1 / √(1 − 2ψ) − 1
z_GR  = 1 / √(1 − 2ψ_Newton) − 1
```

The deviation from the Newtonian-potential form arises because ψ < ψ_Newton at every finite radius. The position-dependent coupling G(ψ) weakens the accumulated potential relative to a constant-G theory. The redshift for the same mass and radius is therefore smaller. This is a direct gravitational signature of the decreasing coupling.

The weak-field limit of both formulas is z ≈ ψ, the first-order expansion shared with general relativity. This first-order form (1 − ψ) appears in the physical motivation for the Refractive Depth gradient τ(ψ) = τ_G(1 − ψ) used in the E_ref derivation. The E_ref formula depends only on its three founding premises and is independent of the exact redshift formula, while the exact redshift follows directly from the metric via the equivalence principle.

Three equivalence principles follow from the closure structure:

*   Weak Equivalence Principle: free-fall acceleration depends on the local field ψ alone, independent of test body composition.
*   Einstein Equivalence Principle: the rotational-translational structure at each point is local isotropy and frame equivalence, with gravitational redshift matching the metric prediction.
*   Strong Equivalence Principle: G(ψ) depends on position alone, independent of the internal structure of the body.

The Nordtvedt parameter η_N = 0, consistent with lunar laser ranging bounds |η_N| < 2.2 × 10⁻⁵ [29]. For the Earth-Moon system in the solar field, both bodies have ψ ≈ 10⁻⁹, so the self-potential contribution to ψ is negligible relative to the external potential. G(ψ) is therefore identical for both bodies at the same position, to a precision far exceeding the lunar ranging bound.

The perturbative expansion of the exact point-mass solution in powers of 1/s gives

```text
ψ(s) = 1/s + a₂/s² + a₃/s³ + ⋯
a_n = g₁^(n−1) / n
```

The coefficients are a₁ = 1, a₂ = −0.3228, a₃ = 0.1389, a₄ = −0.0673, a₅ = 0.0347. From this expansion, γ = 1 exactly, consistent with the Cassini measurement γ = 1 ± 2.3 × 10⁻⁵ [29]. The leading deflection term is 4GM/c²b, identical to GR.

The coefficient a₂ = g₁/2 yields β = 1 − g₁/2 = 1.3228 at leading order. This value does not govern weak-field perihelion precession, and the standard PPN formula (2 + 2γ − β)/3 cannot be applied here. The Parameterized Post-Newtonian framework assumes constant parameters and a metric whose expansion truncates at order 1/s². Neither assumption holds under the position-dependent coupling G(ψ), which generates an infinite series of correction terms. Applying the constant-β formula with β = 1.3228 would predict a precession 11% below the GR value, excluded by observation. Perihelion precession is therefore computed from geodesics in the full metric f = 1 − 2ψ(s).

In the weak field, the exact potential ψ(s) = −(1/g₁) ln(1 − g₁/s) reduces to 1/s with corrections of order g₁/s. The leading correction to perihelion precession relative to GR is

```text
δφ / δφ_GR = 1 + g₁/(6 s_a) + O(s_a⁻²)
```

where s_a is the semi-latus rectum in units of r_g. For Mercury, s_a = 3.92 × 10⁷ and ψ ≈ 2.55 × 10⁻⁸, giving

```text
GR:      5.0185806280 × 10⁻⁷ rad/orbit = 42.9793 arcsec/century
Present: 5.0185806143 × 10⁻⁷ rad/orbit = 42.9793 arcsec/century
Ratio:   0.9999999973  (0.003 ppm)
```

The nonlinearity is controlled by the dimensionless potential ψ. An effective β characterizing the precession at a given gravitational depth is

```text
β_eff(ψ) = 1 + |g₁| ψ / 2
```

At Mercury's potential this evaluates to β_eff = 1 + 1.6 × 10⁻⁹, indistinguishable from the GR value of unity. The value β = 1.3228 extracted from the 1/s² coefficient reflects higher-order structure that activates only when ψ is appreciable. This depth-dependent activation has no analogue in constant-parameter theories. The nonlinearity becomes observationally significant at ψ > 0.01, placing the observable deviation firmly in the compact-object regime. Table 1 summarizes the effective parameters and precession ratios across the full range of gravitational depth.

**Table 1.** Effective PPN parameters and perihelion precession by gravitational depth. β_eff is defined for comparison with PPN analyses; it is a derived readout of ψ-depth, not a free parameter of the theory.

| ψ | β_eff | Precession/GR |
|--------|-------|---------------|
| 10⁻⁸ | 1.0000 | 1.0000 |
| 10⁻⁴ | 1.0000 | 1.0000 |
| 10⁻² | 1.0032 | 0.9989 |
| 5 × 10⁻² | 1.0161 | 0.9946 |
| 10⁻¹ | 1.0323 | 0.9892 |
| 2 × 10⁻¹ | 1.0646 | 0.9785 |
| 3 × 10⁻¹ | 1.0968 | 0.9677 |

The coefficient a₂ = g₁/2 yielding β = 1.3228 at leading order is a property of the 1/s² term in the exact potential expansion. It has no direct physical interpretation as a constant PPN parameter because the position-dependent coupling generates an infinite series of independent correction terms. The physically meaningful object is the full metric f = 1 − 2ψ(s), from which all observable effects must be computed.

### 6.2 Gravitational Radiation
The canonical operational cycle traces a shell path with two symmetric excursions per half-cycle. Fourier decomposition of the shell displacement signal places the dominant spectral component at k = 2, with the shell modulation factor reaching 2C(6,2)/C(6,3) = 1.5 for the depth-four half-cycle. The full Z2 holonomy path gives |A₂| ≈ 1.25 as the dominant non-DC mode. The next-strongest mode at k = 4 has |A₄| ≈ 1.02, about 82% of |A₂|, and is the discrete precursor of the hexadecapole (ℓ = 4) correction to gravitational radiation. It is subdominant to but structurally paired with the quadrupole channel. The quadrupolar character of gravitational radiation arises directly as the dominant spectral mode of the finite kernel's shell dynamics. Two equal peaks per cycle identify the quadrupole structure at the level of the finite shell dynamics. In the continuous limit, a spin-2 field radiates predominantly through quadrupole emission, matching the kernel's dominant spectral mode at k = 2.

Gravitational memory appears as a permanently embedded gyration left by an interrupted Z2 holonomy cycle. The cycle is depth-four egress closure (W₂) followed by completion of the second depth-four factor (W₂') in the 8-byte word F ∘ F. A gravitational wave that interrupts the cycle after the first F-cycle but before F ∘ F restores carrier rest leaves an unresolved orientation correction permanently embedded in the system state. In the continuum limit, this residual gyration appears as the static metric displacement recorded by gravitational wave memory.

Under the scalar-tensor representation of the action there is no propagating scalar degree of freedom. The potential ratio ψ is an auxiliary field algebraically slaved to the metric through the Lagrange multiplier constraint ψ = |Φ|/Φ_Planck. The action takes the form

```text
S = (1/16π G₀) ∫ R exp(−g₁ψ) √(−g) d⁴x 
  − ∫ λ(ψ − |Φ|/Φ_Planck) √(−g) d⁴x 
  + ∫ L_m √(−g) d⁴x
```

Effective kinetic terms for ψ vanish under the slaving constraint. Independent wave propagation is absent. In the vacuum exterior the modified Gauss law is satisfied exactly. The identity s² exp(−g₁ψ) |dψ/ds| = 1 holds to machine precision across all radii. Exactly two tensor polarization modes follow, consistent with LIGO and Virgo observations.

The position-dependent coupling modifies the orbital dynamics at all post-Newtonian orders. The leading correction to the orbital phase scales as δΦ/Φ_GR ≈ (5g₁/8)(v/c)². For GW150914 at peak orbital velocity v/c ≈ 0.4, this phase correction reaches −6.5%. Extracting this signal requires dedicated waveform templates for the position-dependent coupling, as the correction is currently degenerate with mass parameters in standard analyses.

The quasinormal mode spectrum shifts due to the modified photon sphere and effective potential. Computing the tortoise coordinate r* shows that the peak of the Regge-Wheeler axial effective potential moves inward to s ≈ 2.84 r_g, compared with the Schwarzschild value of 3.28 r_g. A Pöschl-Teller fit to the barrier shape yields the estimate that the fundamental ringdown frequency is about 12.5% above the GR value. This is an approximation. A full Regge-Wheeler analysis on this background would be required for precise bounds.

The modified Gauss law is a Klein-Gordon equation on the metric f = 1 − 2ψ. For a scalar perturbation, the radial equation in tortoise coordinates yields a Regge-Wheeler potential V_l(s). Matching the wavefunction and its first derivative across a sharp step in the metric requires the scalar wave impedance Z = f k = ω to remain constant across the step. Fresnel formulas apply to vector waves at refractive boundaries. For scalar and gravitational perturbations, impedance continuity is an exact mathematical property of the Klein-Gordon equation on this metric. All vacuum reflection therefore comes from smooth tunneling through the Regge-Wheeler potential, with zero reflection at sharp metric interfaces. Numerical integration across multiple frequencies and angular momenta confirms exact flux conservation (R + T = 1) in the vacuum exterior.

Gravitational wave strain is calibrated against the Hulse-Taylor binary pulsar. For the Hulse-Taylor system, ψ_orbital ≈ 2.1 × 10⁻⁶, so G(ψ)/G₀ = 0.9999986. The resulting orbital period derivative differs from the GR prediction by 0.0003%, below current observational precision. Strong-field sources exhibit larger corrections. A neutron-star binary at 20 km orbital separation has ψ ≈ 0.10, so G/G₀ ≈ 0.935 and gravitational wave luminosity is reduced by 6.5%.

### 6.3 Strong-Field Compact Objects
Under G(ψ) the observational consequences across compact objects are distinct. The photon sphere yields an impact parameter b/r_g = 4.648. Shadow area is 80% of the GR Schwarzschild prediction. Table 2 compares shadow angular diameters for two Event Horizon Telescope targets. The Schwarzschild-sector predictions fall 1.7 to 2.0 standard deviations below EHT measurements [31, 32]. The spin-sector column is the wavefunction Z2 deficit on the analytic exterior, solving the null-geodesic condition on f_eff = 1 − 2ψ − h, with h drawn from the gravitomagnetic shell coupling. The inputs are the EHT spin priors: M87* with a* = 0.5, θ_o = 163°; Sgr A* with a* = 0.9, θ_o = 17°. This shifts the predicted diameters toward GR Kerr (36.2 and 48.0 μas, versus 35.5 and 45.3 μas for Schwarzschild). A full axisymmetric Kerr extension of this metric is still open. The linear gravitomagnetic expansion of h is controlled for a* < 0.3, and the deficit null-geodesic solve is the high-spin spin-sector estimate from the repository, which should be read as approximate at a* > 0.5 until a dedicated Kerr solution exists. At present precision both this construction and GR remain consistent with the data. Improved EHT observations at 1 μas or better would distinguish the models at the 3σ level. If next-generation EHT observations at ≤1 μas precision confirm shadow diameters consistent with GR Kerr and exclude the Schwarzschild-sector predictions at 3σ, the specific coupling function G(ψ) = G₀ exp(g₁ψ) with the kernel-derived g₁ would be falsified for the Schwarzschild sector.

**Table 2.** Shadow angular diameters (μas). Present (Schwarzschild): kernel prediction. Present (spin): Z2 deficit null-geodesic solve at EHT spin priors (approximate at a* > 0.5; full Kerr extension still open). GR (Kerr): standard benchmark from EHT analyses.

| Source | Present (Schwarzschild) | Present (spin) | GR (Kerr) | EHT measurement |
|--------|---------------------|------------|-----------|-----------------|
| M87*   | 35.5               | 36.2       | 36.0      | 42.0 ± 3.0      |
| Sgr A* | 45.3               | 48.0       | 47.2      | 51.8 ± 2.3      |

Perihelion precession around compact objects provides an additional strong-field diagnostic. For an orbit at s = 10 r_g around a neutron star (ψ ≈ 0.1), the present precession is 1.1% below the GR prediction. For an orbit at s = 6 r_g around a stellar black hole (ψ ≈ 0.16), the reduction reaches 2.2%. These deviations scale as |g₁|ψ/2 and are accessible through precision timing of compact binary pulsars with orbital separations below 20 r_g.

A neutron star with M = 1.4 M☉ and R = 12 km has surface potential ψ_surface ≈ 0.153. The position-dependent coupling gives G/G₀ ≈ 0.906 at the surface. The core coupling remains near G₀ because the central potential is small for a polytropic equation of state. A self-consistent Tolman-Oppenheimer-Volkoff [54, 55] integration with G(ψ) confirms this. For a γ = 2 polytrope with central density 8 × 10¹⁷ kg/m³, the integration yields R ≈ 15.4 km and enclosed mass 1.25 M☉. The coupling increases from G/G₀ ≈ 0.906 at the surface to 1.000 at the center. The gravitational redshift at the surface is z ≈ 0.200, which is 15% below the GR prediction of z_GR ≈ 0.235 for the same mass and radius. This redshift reduction is a direct signature of the position-dependent coupling and is testable with X-ray spectroscopy of neutron star surfaces.

Table 3 summarizes the coupling reduction across astrophysical objects. Earth and the Sun are in the linear regime with negligible corrections. White dwarfs show a 0.02% reduction. Neutron stars enter the strongly nonlinear regime: −10.5% at the Newtonian surface potential, −9.4% at the self-consistent TOV surface (ψ ≈ 0.153). Stellar black holes at the horizon show a 27.6% reduction.

**Table 3.** Astrophysical coupling reduction. ψ values use the Newtonian estimate GM/(Rc²) unless noted.

| Object | ψ | G/G₀ | δG/G |
|--------|---|------|------|
| Earth surface | 7.0 × 10⁻¹⁰ | 1.000000 | −0.45 ppb |
| Sun surface | 2.1 × 10⁻⁶ | 0.999999 | −1.4 ppm |
| White dwarf (1 M☉) | 3.0 × 10⁻⁴ | 0.999809 | −0.019% |
| Neutron star (1.4 M☉, 12 km; Newtonian ψ) | 0.172 | 0.895 | −10.5% |
| Neutron star (1.4 M☉; TOV ψ) | 0.153 | 0.906 | −9.4% |
| Stellar BH (10 M☉) | 0.501 | 0.724 | −27.6% |

Orbital period corrections scale as T/T_Newton = 1/√(G/G₀). For Earth at 1 AU, the correction is negligible. For a neutron star close orbit at s = 11.6, T/T_N = 1.027 and v/v_N = 0.974. For a black hole innermost stable circular orbit at s = 6.0, T/T_N = 1.052 and v/v_N = 0.951.

The horizon at s_h ≈ 1.69 r_g (ψ = ½) yields surface gravity κ ≈ 1.01 κ_GR (temperature ~0.9% higher) but horizon area ~72% of the Schwarzschild value at r = 2 r_g. The estimated Hawking luminosity scales as κ⁴ times area. The ratio is L/L_GR ≈ 0.74 (~26% lower than GR). This is an order-of-magnitude estimate from the exterior metric, and greybody factors on this background would refine it.

Table 4 details the redshift comparison across the neutron star and compact object regime. The deviation grows with compactness because the potential gap ψ_Newton − ψ increases with depth. At solar potentials (ψ ~ 10⁻⁸) the two theories are indistinguishable. The redshift difference becomes observationally accessible at ψ > 0.1, placing it firmly in the neutron star regime.

**Table 4.** Gravitational redshift versus GR for a 1.4 M☉ source.

| R (km) | ψ_Newton | ψ | z_GR | z | δz/z_GR |
|--------|----------|-------|------|-------|---------|
| 15 | 0.138 | 0.122 | 0.161 | 0.147 | −8.7% |
| 12 | 0.172 | 0.153 | 0.235 | 0.200 | −15% |
| 10 | 0.207 | 0.183 | 0.306 | 0.254 | −17% |
| 8 | 0.258 | 0.227 | 0.439 | 0.342 | −22% |

Existing neutron star redshift measurements (e.g., EXO 0748-676 at z = 0.35, measured via Fe absorption lines) probe systems with higher compactness than the 1.4 M☉ models in Table 4. A systematic comparison of these redshift predictions against NICER and XMM-Newton observations is a priority for future work.

The position-dependent coupling G(ψ) modifies gravity in the high-potential regime ψ > 0.01, corresponding to the compact-object domain tabulated above. This is a disjoint physical domain from Modified Newtonian Dynamics (MOND) [7], which modifies gravity in the low-acceleration regime below a₀ ≈ 1.2 × 10⁻¹⁰ m/s² to address galaxy rotation curves, and from the Bekenstein-Milgrom relativistic formulation TeVeS [43], which adds tensor, vector, and scalar fields to reproduce the same phenomenology. At neutron star surfaces, where gravitational accelerations exceed 10¹² m/s², MOND predicts no deviation from general relativity, while the coupling and redshift reductions tabulated above are direct signatures of the position-dependent coupling. At galactic peripheries, where accelerations fall below a₀, the potential ratio ψ stays below 10⁻⁶ even for the most massive galaxies, and G(ψ) reduces to the constant G₀. The two frameworks therefore address different phenomenological regimes, the combinatorial normalization of the coupling near compact objects versus the force law at galactic scales, and arise from different structural principles.

### 6.4 Coupling and Constant Signatures
Electromagnetic and gravitational couplings share the aperture geometry of the quantum of gravity. With ζ = 8/(m_a √3) = 16√(2π/3) ≈ 23.155 and

```text
α₀ = δ_BU⁴ / m_a = ρ⁴ / (2 Q_G)^{3/2}
```

the shared dependence on Q_G and ρ fixes the product

```text
α₀ ζ = ρ⁴ / (π √3) = 0.169025926127
```

This is the internal constant-product identity of the shared aperture construction. Its empirical content enters through the separate mappings of α₀ to electromagnetic coupling and of the Refractive Depth to G. The laboratory fine-structure constant α_CODATA [11, 13] differs from α₀ by about +319.43 ppm. The transport-corrected value (Appendix H) is about 33.7 ppb from CODATA 2018. Gravity and the kernel invariant use α₀ and leave that correction chain aside, so the product identity is stated in α₀. Given α_CODATA, the product α ζ = ρ⁴/(π√3) gives ζ ≈ 23.163. Any independent constraint on G or ζ that disagrees with this propagation, after explicit identification of which α definition is used, constrains that product identity at the stated layer.

The shell opacity structure modulates the fine-structure constant across cosmological depth. Binomial shell weights, carrier-trace weighting, and coupling sensitivity dα/α per dΔ/Δ = 4/ρ project onto the Δ ruler. The modulation is anchored on α₀ = δ_BU⁴/m_a with period Δ ≈ 0.0207 in ln(1+z) and fractional amplitude approximately 4.8 × 10⁻⁴. Seven sub-cycles per main period arise from the shell structure, with sub-cycle period Δ/7 ≈ 0.0030. A survey spanning at least one full period in ln(1+z) and detecting no modulation at 3σ confidence with the stated period and amplitude would falsify the shell-opacity link to electromagnetic coupling.

Different experimental methods for measuring G yield systematically different values [13]. Under the shell-weighting structure, systematic offsets among methods correlate with the effective shell weighting of the experimental configuration. Coupling strength across the seven shells follows the binomial weight C(6,k)/64. Experiments that preferentially activate different geometric configurations therefore measure systematically different effective values of G. The per-family Refractive Depth variance is exactly zero across all four families, confirming that the variation emerges between experimental geometries. Deriving the method-to-shell projection map for each experimental type would convert this qualitative prediction into a quantitative one. The prediction is path-dependence. Supernova bounds on time variation of G remain consistent with that structure.

The correction to gravitational wave luminosity is consistent with Hulse-Taylor observations, while strong-field corrections reach several percent for neutron-star mergers.

Under dual-pole symmetry the next correction to the fine-structure constant prediction is negative. A positive O(δ_BU⁶) correction at the Thomson limit would falsify the geometric identification.

### 6.5 Ultraviolet Completion and the Inflationary Limit

Quadratic gravity extends general relativity with higher-curvature terms. Liu, Quintin, and Afshordi [46] couple R² and Weyl² with running ξ(μ) and λ(μ) and recover slow-roll parameters compatible with CMB data. Their construction still treats the quadratic sector, asymptotic freedom, the scale μ, the effective mode count N, and infrared Einstein-Hilbert dominance as inputs.

Each of those inputs is already fixed by the coupling structure derived above. The scalar-tensor action is f(R) = R exp(−g₁ψ) with ψ slaved to curvature. On a homogeneous background E_ref(ψ) is the renormalization scale, and the de Sitter relation μ = R^(1/2) makes ψ linear in ln R. The Taylor expansion yields the Einstein-Hilbert term plus a quadratic correction whose coefficient is fixed by g₁. The BCH sector contributes Δ² and Δ⁴ terms on the same route.

```text
1 / ξ_eff = −g₁ / (2 ln(E_CS / v)) ≈ 8.40 × 10⁻³
```

Because g₁ = −0.6456 < 0, the coupling weakens toward the ultraviolet and α_G = exp(−τ) flows toward zero as μ increases along the ladder. Asymptotic freedom is the Refractive Depth law read on the energy ladder.

```text
d ln α_G / d ln μ = −τ_G / ln(E_CS / v) ≈ −0.017 < 0
```

The scale μ = E_ref(ψ) is the ruler quantile at gravitational depth ψ (Appendix E.1). On a near-de Sitter background this reduces to |R|^(1/2). The identification ψ(R) is invertible on the ladder.

Effective mode count follows from kernel combinatorics. The plaquette census gives denominator 4·C(6,2) = 60 and sector weights 1/60, 1/5, and 1/20 on trace, translational, and rotational content. Quotienting the 32-bit lift by the K4 algebra, the family fiber, and the holographic projection yields N_eff ≈ 10⁵ to 10⁶, inside the window used in [46]. The physical running of these quadratic-gravity couplings has been computed independently [47].

Infrared general relativity follows because G(ψ) → G₀ at ψ = 0 and the Einstein-Hilbert term dominates where |R²|/|EH| ≪ 1.

Inflationary observables follow on the Δ ruler. The coordinate ψ is optical depth. Accumulation from the UV anchor ψ = 1, where E_ref = E_CS, sets the onset. Reheating sits at ψ = 1/e where τ/τ_G reaches 1 − 1/e. In the R² limit f(R) = R + a₂R², slow roll gives n_s ≈ 0.972 and r ≈ 2.4 × 10⁻³. The amplitude closes as A_s = A_s^pl · Π_H with Π_H = ρ⁸Δ⁴/(π²|Ω|). The Weyl sector vanishes on an FRW background (C² = 0), consistent with the C-odd spectral split of the gravitational-radiation modes and the massless-graviton requirement for holographic reconstruction.

The Planck anchor E_CS is the UV focus of optical conjugacy (E_UV E_IR = E_CS v/(4π²)), the endpoint E_ref(1) of the depth coordinate, and the limit where optical redshift z_opt = 1/(1−ψ) − 1 diverges. Metric redshift from f = 1 − 2ψ diverges at ψ = 1/2. The point-mass exterior satisfies 0 ≤ ψ ≤ 1/2, so the UV anchor is a ruler position. Every IR measurement carries a UV conjugate through K. Holographic closure |H|² = |Ω| and r_s/R_H ≈ 1 place the observable universe on the Schwarzschild threshold in the interior read.

## 7. Implications and Conclusion
This manuscript derived gravity from a single requirement, the Preservation of Ancestry, in the explicit form given by the formal Definition: Gravity is the universal principle of balance establishing freedom of identity and individuality through preservation of ancestry. The field equation, the coupling constant structure, the spin-2 character, and the nonlinear extension to the Einstein equations follow as entailments.

Three results anchor the derivation:

*   The shell displacement invariant D = 24, verified exhaustively across all 64 mass configurations, is the discrete Gauss law and fixes G_kernel = π/6.
*   The depth-four / 8-byte holonomy distinction proves that the gravitational cycle is two depth-four passes (F then F). The factor 2 in 8π = 2 Q_G and the spin-2 angular momentum structure follow from that double pass.
*   The Refractive Depth model

    ```text
    τ_G = |Ω| Δ ρ⁵ (1 − 4ρΔ²)
    ```

    yields G_pred about 0.101 ppm below the reference measurement, and the exponent 5 is confirmed by three independent arguments (STF dimension, bulk shell count, and carrier-trace polynomial).

The Virial condition 2T + V = 0 is a structural consequence of ancestry preservation. Under coherent closure, net displacement is zero every cycle, and the kernel invariant D = 24 is the discrete witness of this fact: the rest frame is held against dispersion by the same closure. The rest energy relation E = mc2 is then an entailment of closure.

The nonlinear extension closes analytically. The position-dependent coupling G(ψ) = G₀ exp(g₁ψ) follows from optical conjugacy, the Δ ruler, and STF attenuation, with g₁ fixed by kernel invariants. The point-mass solution ψ(s) = −(1/g₁) ln(1 − g₁/s) is exact, and the effective metric f = 1 − 2ψ satisfies the Einstein field equations through a scalar-tensor representation in which ψ is algebraically slaved to the closure structure. Under the Lagrange multiplier the propagating scalar of ω_BD = 0 Brans-Dicke theory is absent, so γ = 1, η_N = 0, and there is no scalar gravitational radiation. PPN parameters γ = 1 and β_eff(ψ) = 1 + |g₁|ψ/2 satisfy the Cassini and lunar-ranging constraints, and the position-dependent activation has no analogue in constant-parameter theories.

Two unique structural results follow from the same closure. The self-energy of a point mass is E_self = −Mc²/4, with self-consistent dressing M_obs/M_bare = 4/5. The classical 4/3 factor is incomplete stress accounting under motion, resolved when binding stress enters the same closed state. Under the antimatter involution 𝒞, the gravitoelectric invariants are even (D = 24 holds for matter and antimatter alike, with identical positive gravitational mass), while the gravitomagnetic invariants are odd, exhaustively verified across all 4096 reachable states. The chiral correction (4/75)ψ² reaches 0.12% at neutron-star potentials and is in principle distinguishable from matter under spin-polarized antimatter measurements.

Observational signatures span the gravitational hierarchy. Solar-system tests recover GR at part-per-billion precision. Compact objects show a 15.3% horizon shift, a shadow area 80% of the GR Schwarzschild value, a 9.4% coupling reduction at neutron-star surfaces, a 12.5% upward shift in the fundamental ringdown frequency (Pöschl-Teller estimate), a Hawking luminosity 26% below GR, and a gravitational-wave inspiral phase shift of order −6.5% at v/c ≈ 0.4. Electromagnetic and gravitational couplings are tied through the shared-aperture forms α₀ = δ_BU⁴/m_a = ρ⁴/(2 Q_G)^{3/2} and α₀ ζ = ρ⁴/(π √3). This is the internal constant-product identity of the shared aperture construction, with empirical content entering through the separate mappings of α₀ to electromagnetic coupling and of the Refractive Depth to G.

Perturbative quantization of gravity meets a structural obstacle. Gravity corresponds to the 8-byte Z2 holonomy closure of the operational cycle (F ∘ F), so quantization of h_μν as an independent excitation is circular. In the kernel this holonomy appears as carrier recovery to complement-horizon rest. The balance invariants Q_G, δ_BU, and m_a set the aperture structure. The construction is quantum-mechanical at foundation, independent of a graviton propagator. The relevant question is how this holonomy manifests in the regime where both quantum and gravitational effects are significant.

Three-dimensional spatial structure is logically prior to four-dimensional spacetime in the operational construction. Time is the ordered relation between the constructive and reconstructive readings of CS, UNA, ONA, and BU. Einstein placed general covariance and equivalence at the physical center of gravitation. Minkowski geometry supplies the invariant continuum representation of relativistic causality. The representation establishes how space, time, and light transform. The operational sequence supplies the condition under which those transformations constitute a common measurement.

Under Balance Universal that account is supplied. General covariance is the Egress reading of balance: the closed relation holds across admissible readings. Equivalence is the Ingress reading of balance: every closed local reading recovers the same common ancestry. Under the light definition above, every admissible measurement preserves the same advance rate of reconstructible spatial translation, which the continuum writes as the null condition c² dt² − dℓ² = 0. A change of observer redistributes the spatial and temporal components while leaving that rate unchanged. The fourth coordinate is continuum packaging of the prior operational sequence, and under the algebraic kernel the 3+1 split follows from the SO(3)/SU(2) shadow projection. Four-dimensional tensors remain a valid packaging of the continuum limit. The Z2 period is an intrinsic gravitational clock: T_Z2 = (6/π)GM/c³ multiplied by the surface gravity yields the commit advance rate 3c/(2π) at ψ = 0, locking D = 24 and the quantum of gravity invariant Q_G to c. At the horizon ψ = 1/2 that commit readout for exterior observers becomes unbounded in time while the depth-four algebraic identity remains available.

The same structure gives the causal completion of quantum propagation. Schrödinger evolution carries a state through a chosen time parameter and preserves the amplitude structure of that evolution:

```text
iℏ ∂|ψ⟩/∂t = H|ψ⟩
```

A measurement record requires the completed balance of the cycle. The observable configuration closes under BU-Egress, and the ancestry of that configuration remains recoverable under BU-Ingress. Under the normative definition, that closure is the causal continuity through which a propagated state becomes a stable record under displacement. Nonrelativistic Schrödinger evolution supplies amplitude propagation within an already available time parameter, while the finite causal cone enters through the light-rate boundary already fixed above [49].

The finite kernel contains the corresponding uncertainty structure. On the chirality register x ∈ GF(2)⁶, translation and phase operators

```text
T_a |x⟩ = |x + a⟩
M_k |x⟩ = (−1)^(k·x) |x⟩
```

satisfy the finite Weyl relation

```text
M_k T_a = (−1)^(k·a) T_a M_k
```

State localization and phase localization are conjugate readings of the carrier. For every nonzero state function Ψ on GF(2)⁶,

```text
|supp Ψ| · |supp Ψ̂| ≥ 64
```

This is the finite uncertainty theorem on the 64-state register [50]. Complete localization in the carrier basis requires complete extension across the conjugate phase basis. The aperture identity built from the quantum of gravity invariant, Q_G m_a² = 1/2, supplies the geometric normalization of that conjugate pair. The continuum form ΔX ΔP ≥ ℏ/2 remains the familiar dimensional readout once the finite translation-phase pair is mapped to continuous conjugate observables [51]. The aperture gap Δ = 1 − δ_BU/m_a > 0 retains the residual opening through which both conjugate readings remain available to measurement while remaining jointly attributable to a common source.

Schrödinger evolution describes change within an established causal ordering. UNA and ONA preserve the conjugate distinction expressed by uncertainty. Balance Universal closes that distinction as a reconstructible event. A physical event is a closed state whose relation to its origin remains recoverable.

The vacuum refractive index is n = 1/√(1 − 2ψ), originating from the two Z2 gyrophase sheets. For scalar and gravitational perturbations, the wave impedance is constant across any sharp metric step. Interface reflection is zero. All vacuum reflection is therefore a smooth tunneling phenomenon under the Regge-Wheeler potential. The UV-IR interface density ρ_MU(ψ) = ρ_MU(0)(v/E_ref(ψ))² depletes by a factor of order 10⁻⁶ near a black hole horizon. The product ρ_MU E_ref² is preserved across all ψ.

Coupling constants emerge from the BU invariants Q_G, δ_BU, and m_a as derived parameters. The gravitational coupling follows from kernel invariants, aperture geometry, and one energy anchor (v). The electromagnetic coupling follows from the same aperture geometry at a different depth. Their product is fixed by the closure ratio alone. The shell structure has both a monopole (1 component) and a quadrupole (5 components) decomposition, which is the spectral room for the full Standard Model. Under the companion compact geometry analysis (Analysis_Compact_Geometry.md), electroweak, lepton, and quark mass coordinates sit on the same Δ ruler, with the W/Z ratio recovering Δ to 8.34 × 10⁻¹⁰. The CKM closure ansatz and a full SU(3) colour derivation are active research leads pending predeclared null-model audits.

The same closure structure has two readings. In the physical reading, the BU condition is the operational realization of the normative gravity definition under displacement. In the informational reading, the same BU condition is intelligence, defined operationally as preserving ancestry while maintaining both identity and individuality under recursive operations. Under the hQVM kernel this cycle is a deterministic transport rule. Curvature is the derived observable of transport non-commutativity, read from plaquette holonomy and accumulated as the Regge action τ_G. The coupling G(ψ) is the continuum projection of this accumulated holonomy under the aperture ruler.

Under the normative definition, causality is preserved through ancestry preservation under displacement. Light is the common advance rate of reconstructible spatial displacement. Mass is accumulated ancestry structure. Inertia is the invariance of that ancestry under motion. Curvature redistributes spatial and temporal measure so the light rate remains locally preserved. The same closed structure yields the quarter binding energy, the stress resolution of the 4/3 factor, the 4/5 dressing of bare mass, and the causal completion of quantum evolution as a reconstructible record.

---
## Appendix A: Formal Modal Logic
The Common Governance Model is formalized as a propositional modal logic with two primitive modal operators [L] and [R] representing recursive operational transitions, evaluated over Kripke frames F = (W, R_L, R_R, V) with serial accessibility relations and nonempty valuation V(S).

**Primitive symbols:**

| Symbol | Description |
|--------|-------------|
| S | A propositional constant: the horizon constant |
| ¬ | Logical connective: negation |
| → | Logical connective: material implication |
| [L] | Modal operator: left transition |
| [R] | Modal operator: right transition |

**Defined symbols:**

| Symbol | Definition |
|--------|------------|
| φ ∧ ψ | ¬(φ → ¬ψ) |
| φ ∨ ψ | ¬φ → ψ |
| φ ↔ ψ | (φ → ψ) ∧ (ψ → φ) |
| ⟨L⟩φ | ¬[L]¬φ |
| ⟨R⟩φ | ¬[R]¬φ |
| □φ | [L]φ ∧ [R]φ |
| ◇φ | ⟨L⟩φ ∨ ⟨R⟩φ |

[L]φ means φ holds after a left transition. [R]φ means φ holds after a right transition. □φ means φ holds after both transitions. Modal depth refers to the nesting level of modal operators.

**Core definitions:**

| Concept | Formula | Description |
|---------|---------|-------------|
| Unity (U) | [L]S ↔ [R]S | Left and right transitions yield equivalent results at the horizon |
| Two-step Equality (E) | [L][R]S ↔ [R][L]S | Depth-two compositions commute at the horizon |
| Opposition (O) | [L][R]S ↔ ¬[R][L]S | Depth-two compositions yield contradictory results at the horizon |
| Balance (B) | [L][R][L][R]S ↔ [R][L][R][L]S | Depth-four compositions commute at the horizon |

Absoluteness: Abs(φ) = □φ (φ is invariant under both transitions). NonAbs(φ) = ¬□φ.

**The five foundational conditions:**

| Constraint | Name | Type | Formula |
|------------|------|------|---------|
| CS | Common Source | Assumption | S → ([R]S ↔ S ∧ ¬([L]S ↔ S)) |
| UNA | Unity-Non-Absolute | Lemma | S → ¬□E |
| ONA | Opposition-Non-Absolute | Lemma | S → ¬□¬E |
| BU-Egress | Balance Universal (egress) | Proposition | S → □B |
| BU-Ingress | Balance Universal (ingress) | Proposition | S → (□B → ([R]S ↔ S ∧ ¬([L]S ↔ S) ∧ ¬□E ∧ ¬□¬E)) |

Under the CS axiom there is fundamental chirality. Right transitions preserve S while left transitions alter it. Under Unity-Non-Absolute (UNA), non-commutativity is contingent at depth two, so variety remains available across accessible states. Under Opposition-Non-Absolute (ONA), opposition is contingent at depth two, so distinct paths remain comparable. Balance Universal egress (BU-Egress) is commutative closure at depth four. Under Balance Universal ingress (BU-Ingress), the balanced state retains enough information to reconstruct all prior conditions.

In the core modal system with Kripke semantics, all five conditions are logically independent. For each condition there are counterexample frames that falsify it while preserving the others. Consistency is verified via a three-world Kripke frame satisfying all five simultaneously. In the operational regime with continuous flows, reachability from S, and simple Lie closure, UNA and ONA follow from CS. The two-layer structure (modal axioms plus operational requirements) blocks circular reasoning.

## Appendix B: Kernel Topology and Combinatorics
### B.1 The Reachable Manifold
The kernel is a finite algebraic system with 4096 reachable states organized into seven shells. Shell k has ab-distance 2k for k = 0 through 6, with shell 0 at the equality horizon and shell 6 at the complement horizon. Shell populations follow |shell_k| = C(6,k) × 64.

### B.2 The K4 Operator Algebra
The depth-4 canonical half-word W₂ maps shell s to 6 − s (pole swap). Its square is the identity on all 4096 states, with eigenspace dimensions dim(+1) = dim(−1) = 2048. The full canonical word F = W₂ ∘ W₂' composes two such involutions through the Klein four-group (K4) algebra {id, W₂, W₂', F}. Gate F preserves shell while acting as a two-state flip on the positional coordinate within each shell. The holonomy cycle is F ∘ F = id.

### B.3 Carrier Trace Theorems
The shell transition operator M_q for byte weight q acts on the seven-dimensional shell space. The transition probability from shell w to shell t under weight q is

```text
P(w → t | q) = C(w,t) C(6−w, q−t) / C(6,q)
```

For even weights q = 2k, the Chu-Vandermonde identity yields the diagonal sum

```text
Tr(M_{2k}) = [Σ_w C(w,k) C(6−w,k)] / C(6,2k) 
            = C(7, 2k+1) / C(6,2k) 
            = 7/(2k+1)
```

For odd weights, the byte swap alters shell parity, forcing Tr(M_q) = 0. The return trace C(q) = Tr(M_q²) is obtained from the Krawtchouk spectral decomposition. The shell transition matrices are μ-symmetric with respect to the binomial measure μ(w) = C(6,w)/64. The Krawtchouk polynomials K_w(k) form an orthogonal eigenbasis, and the eigenvalues λ_k are computed exactly as rationals. Summing λ_k² yields the odd-weight traces. These values are verified by three independent computational routes: two-hop transition product, matrix squaring, and spectral eigenvalue summation.

### B.4 Chirality Inversion
Each depth-4 half-word fully inverts chirality: q(W₂) = q(W₂') = 63 for all 64 micro-reference configurations m. The full canonical word composes two such inversions, so q(F) = 63 ⊕ 63 = 0. Gate F preserves chirality while acting on the positional state, verified exhaustively across all micro-references.

### B.5 Holographic Identity and the [12,6,2] Code

The kernel payload masks form a self-dual binary [12,6,2] code. A [12,6,2] code has length 12, dimension 6, and minimum distance 2: any nonzero codeword has Hamming weight at least 2. Self-duality means the code equals its dual under the standard inner product on F_2^12.

The weight enumerator lists codeword counts by Hamming weight w:

| w | 0 | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| count | 1 | 6 | 15 | 20 | 15 | 6 | 1 |

These are the binomial coefficients C(6, w/2) for even weights. Each payload configuration selects a weight class. The horizon size 64 (2 boundary-bit family phases times 32 micro-reference configurations per class) converts code weights to shell populations:

```text
|shell_k| = C(6,k) × 64
```

The code chart and the seven-shell state chart are the same binomial structure in coding coordinates and in ab_distance coordinates.

The boundary horizons H with 64 states each and the full manifold Ω with 4096 states satisfy |H|² = |Ω| (64² = 4096). The entropy relation ln|Ω| = 2 ln|H| follows from the two-pass holonomy of the hQVM kernel.

## Appendix C: Refractive Depth Construction
### C.1 Exact Per-Cycle Depth
The exact per-cycle Refractive Depth is derived from the binomial-weighted holonomy transport over the 64 micro-references. For a micro-reference at popcount k, all four bulk steps land on shell k, contributing 4 × C(6,k)/64 per step. Weighting by the ergodic measure and summing gives

```text
τ_cycle / Δ = 4 Σ_k C(6,k)³ / (64 Σ_k C(6,k)²)
```

With Σ_{k=1}^{5} C(6,k)³ = 15182 and Σ_{k=0}^{6} C(6,k)² = 924 = C(12,6), this evaluates to 60728/59136 = 7591/7392.

### C.2 The K Factor
The transport measure τ_cycle/Δ = 7591/7392 and the anisotropy measure 5/99 (from the trace-free magnitude with the same binomial weighting) differ by the exact rational factor K = 22773/1120. This factor decomposes as K = (3 × 7591)/1120, where 1120 = 224 × 5 and 224 = 7392/33. The numerator is three times the half-cube-sum. The denominator derives from binomial moment identities.

### C.3 Series Expansion
Expanding the closed form τ_G = |Ω| Δ (1−Δ)⁵ (1−4(1−Δ)Δ²) as a polynomial in Δ produces a finite series through degree nine with coefficients c_n/|Ω| = [0, 1, −5, 6, 14, −55, 79, −60, 24, −4]. The series converges to the closed form exactly at machine precision.

### C.4 The c₄ Trace Scalar
The isotropic-channel scalar τ_trace = |Ω| Δ ρ⁵ c₄ Δ⁴ with c₄ = −7/4 is fixed by two independent routes. Route A gives c₄ = −(1 + Tr(σ_iso)) = −7/4 from the isotropic stress trace. Route B gives c₄ = q_W from the closure charge on gyroscopic edge increments. The two routes agree. Route A is a second-moment statement about the payload bit distribution. Route B is an edge-increment statement about K4 gate composition. Both sit on the kernel and use different theorems about different objects. τ_trace belongs to the isotropic pressure / monopole sector. The STF coupling depth is τ_G = |Ω| Δ ρ⁵ (1 − 4ρΔ²), with τ_G − τ_required ≈ +1.01 × 10⁻⁷. Under G ∝ exp(−τ) that depth residual is the same comparison as the −0.101 ppm weak-field offset of the coupling prediction.

### C.5 Cycle Count
The number of Z2 holonomy cycles (8 bytes each) is N_cycles = |Ω| ρ⁵ f_K4 / (τ_cycle/Δ), where f_K4 = 1 − 4ρΔ². This evaluates to N_cycles ≈ 3586.52. The product N_cycles × τ_cycle = τ_G confirms exact agreement with the closed form.

### C.6 Per-Family Uniformity
The per-family depth-4 Refractive Depth is identical across all four family phases, with τ_word = 0.009408891 and zero variance. This uniformity supports the equal-weight assignment in the f_K4 correction factor.

## Appendix D: Translational Payload Stress
### D.1 Definition
The translational payload stress σ is computed from the translational payload bits. With the translational activation vector v = (b₆, b₅, b₄) and components in {0,1}, the stress is the centered second moment

```text
σ^{ij} = ⟨v^i v^j⟩ − ⟨v^i⟩⟨v^j⟩
```

where the averages are taken over the micro-reference ensemble within a cell.

### D.2 Decomposition
The tensor decomposes into isotropic and trace-free parts:

```text
σ^{ij} = p δ^{ij} + π^{ij}
```

where p = (1/3) Tr(σ) and π^{ij} is symmetric and trace-free. The trace component represents isotropic pressure. The five independent components of π form the trace-free sector corresponding to the ℓ = 2 representation of SO(3).

### D.3 Shell-Conditioned Values
Conditioning on popcount w, the trace evaluates to Tr(σ(w)) = w(6−w)/12. The anisotropy ratio ‖π‖² / Tr(σ)² is constant across all bulk shells. Over the uniform ensemble, the unconditional trace is Tr(σ_iso) = 3/4, decomposing as E[Tr(σ|w)] + 3 Var(E[v^i|w]) = 5/8 + 3/24 = 3/4.

### D.4 Nariai Bound
The interior-shell anisotropy ratio equals √6/9 ≈ 0.2722, matching the Nariai ultracold mass bound for stable extremal compact objects [23]. A dynamical derivation linking the two lies beyond the scope of this manuscript.

## Appendix E: Nonlinear Extension Details
### E.1 E_ref(ψ) Proof
Define L(E) = ln(E_CS/E) as the position on the energy ladder. At ψ = 0, L(v) = |η| and τ(0) = τ_G. At general ψ, τ(ψ) = τ_G(1−ψ) by the refractive depth gradient (Routes A and B of the position-dependent coupling). The Refractive Depth per unit ladder length is α = τ_G/|η|. Setting τ(ψ) = α L(ψ) gives L(ψ) = |η|(1−ψ), hence

```text
E_ref(ψ) = E_CS exp(−|η|(1−ψ)) 
          = E_CS (v/E_CS)^(1−ψ)
```

Verification: E_ref(0) = v and E_ref(1) = E_CS, both matching the required endpoints.

### E.2 Einstein Tensor Components
For the metric f = 1 − 2ψ(s) with s = r/r_g, the Einstein tensor components are

```text
G_tt = −2f(ψ + s ψ′) / s²
G_rr = −2(ψ + s ψ′) / (s² f)
G_θθ = (s/2f) [f″ + f′/s − f′²/(2f)]
```

The component identity G_rr = G_tt/f² is verified numerically in the effective-metric construction.

### E.3 Modified Bianchi Identity
The modified Bianchi identity ∇_μ T^μ_ν = −(∂_ν G / G) T^μ_μ is verified numerically. The exchange magnitude is computed at each sampled radius, confirming the behavior described in the effective-metric construction.

### E.4 Scalar-Tensor Representation
The continuum limit has the following scalar-tensor representation:

```text
S = (1/16πG₀) ∫ R exp(−g₁ψ) √(−g) d⁴x
  − ∫ λ(ψ − |Φ|/Φ_Planck) √(−g) d⁴x
  + ∫ L_m √(−g) d⁴x
```

Here ψ is a position-dependent coupling functional constrained algebraically to the metric through the Lagrange multiplier λ. ψ has no kinetic term of its own and no equation of motion of its own. Under the constraint, ψ = |Φ|/Φ_Planck at the action level, so there is no propagating scalar degree of freedom. In the point-mass exterior, the modified Gauss law holds and div[exp(−g₁ψ)∇ψ] = 0. The logarithmic potential produces a nonzero Ricci curvature supported by the effective anisotropic stress of the position-dependent coupling. The field ψ remains slaved to the metric and does not propagate independently.

### E.5 PPN Derivation
The perturbative expansion of ψ(s) = −(1/g₁) ln(1 − g₁/s) in powers of 1/s gives

```text
ψ(s) = 1/s + a₂/s² + a₃/s³ + ⋯
a_n = g₁^(n−1) / n
```

The coefficients are a₁ = 1, a₂ = −0.3228, a₃ = 0.1389, a₄ = −0.0673, a₅ = 0.0347. The leading deflection term is 4GM/c²b, identical to GR. The parameter β at leading order follows as β = 1 − g₁/2, matching the weak-field regime.

### E.6 Neutron Star TOV Integration
The self-consistent TOV equation with G(ψ) is

```text
dP/dr = −G(ψ) ρ m/r² × [(1 + P/ρ)(1 + 4πr³P/m)] / [1 − 2G(ψ)m/(rc²)]
```

with dm/dr = 4πr²ρ and ψ solved self-consistently from ψ = G(ψ)m/(rc²). For a γ = 2 polytrope with central density 8 × 10¹⁷ kg/m³, the integration yields R ≈ 15.4 km, M ≈ 1.25 M☉, and ψ_surface ≈ 0.153.

### E.7 Gravitational Wave Strain
For a binary with total mass M_total, chirp mass M_chirp, and orbital separation a, the strain ratio h/h_GR = G(ψ)/G₀ where ψ = GM_total/(a c²). For the Hulse-Taylor binary: ψ = 2.14 × 10⁻⁶, ratio = 0.9999986, difference = 0.0003%. For NS-NS at 20 km: ψ = 0.103, ratio = 0.935, difference = 6.5%.

### E.8 Self-Energy Theorem
For the metric f = 1 − 2ψ(s) with s = r/r_g, the self-energy of a point mass equals E_self = −(1/2) M ψ_h c². Under the horizon condition f = 0, ψ_h = ½. Therefore E_self = −Mc²/4.

The operational rest-frame energy equals (M_obs c²/2) I, where I = ∫_{s_h}^∞ exp(g₁ψ)/s² ds. From the ODE dψ/ds = −exp(g₁ψ)/s², the integrand equals −dψ/ds. Thus I = ψ(s_h) − ψ(∞) = ½ for any g₁. The rest-frame energy equals +M_obs c²/4, balancing E_self = −M_obs c²/4 locally. Self-consistent dressing gives M_obs/M_bare = 4/5, where M_bare includes contributions from all stages.

## Appendix F: Optical Conjugacy and the Delta Ruler

This appendix records the energy-ladder structure used in Sections 3 and 6.3. Sources: companion analyses [25, 26].

### F.1 Stage Thresholds and Actions

The four stages carry threshold parameters:

| Stage | Threshold | Value |
|-------|-----------|-------|
| CS | s_p | π/2 |
| UNA | u_p = cos(π/4) | 1/√2 |
| ONA | o_p | π/4 |
| BU | m_a | 1/(2√(2π)) ≈ 0.1995 |

Stage actions follow S_stage = threshold/m_a (with S_BU = m_a at the BU fixed point):

```text
S_CS  = s_p / m_a  ≈ 7.875
S_UNA = u_p / m_a  ≈ 3.545
S_ONA = o_p / m_a  ≈ 3.937
S_BU  = m_a       ≈ 0.199
```

Dimensionless energy ratios before anchoring to GeV include E_UNA/E_CS = 0.450158, E_ONA/E_CS = 0.500000, and E_BU/E_CS = 0.025330.

### F.2 Optical Conjugacy

For each stage i in {CS, UNA, ONA, BU, GUT}, UV and IR energy conjugates satisfy

```text
E_i^UV × E_i^IR = (E_CS × v) / (4π²)
```

where v = 246.22 GeV is the electroweak anchor (Higgs vacuum expectation value in standard normalization). The factor 1/(4π²) is geometric dilution through complete solid angle coverage. With E_CS anchored at the Planck scale (1.22 × 10¹⁹ GeV), optical conjugacy fixes all IR conjugates, including E_BU^IR = v.

The CS chirality threshold links to this factor: s_p/m_a² = 4π², connecting primordial chirality at the source to UV-IR pairing.

### F.3 The Delta Ruler

Energy scales sit on a logarithmic ruler with tick spacing set by the aperture gap Δ (Appendix G):

```text
n(E) = ln(E_CS / E) / (Δ ln 2)
```

L(E) = ln(E_CS/E) is position on the ladder. At the electroweak anchor, L(v) = |η| with η = ln(v/E_CS). The Refractive Depth τ_G spans the full ladder from v to E_CS, and the position-dependent coupling relates τ(ψ) to position on this ruler.

## Appendix G: Aperture Constants

This appendix defines m_a, ρ, and Δ as used throughout Sections 3, 5, and 6. Source: companion analysis [27].

### G.1 The Aperture m_a

The observational aperture has the exact closed form

```text
m_a = 1 / (2√(2π))  ≈  0.199471140201
```

It is the maximum amplitude consistent with a π-radian observable horizon. Left and right SU(2) phase ranges (each 2π) combine with the CS threshold α = π/2 through A² × (2π)_L × (2π)_R = α. Then m_a² = 1/(8π) and Q_G × m_a² = 1/2 with Q_G = 4π.

The gyrotriangle defect δ = π − (π/2 + π/4 + π/4) = 0 fixes the angular structure uniquely.

### G.2 BU Dual-Pole Loop and Closure

The BU Dual-Pole Loop δ_BU is the phase accumulated on the path ONA → BU+ → BU− → ONA:

```text
δ_BU = 4 · arctan(k(π/4) · k(m_a))  ≈  0.195342178258 rad
```

The closure ratio and aperture gap are

```text
ρ = δ_BU / m_a  ≈  0.979300454497
Δ = 1 − ρ = 1 − δ_BU / m_a  ≈  0.020699545503
```

The aperture gap Δ is the residual opening of the closed configuration that admits measurement. Δ is the expansion parameter for STF attenuation and for fine-structure corrections.

## Appendix H: Fine-Structure Constant

This appendix defines α₀ and the transport-corrected α used in Sections 3 and 6.4. Source: companion analysis [24].

### H.1 Base Formula at the IR Focus

Electromagnetic coupling at the observable BU (IR) focus begins with

```text
α₀ = δ_BU⁴ / m_a = ρ⁴ / (2 Q_G)^{3/2}  ≈  0.007299683573
```

with δ_BU = 4 · arctan(k(π/4) · k(m_a)) and m_a = 1/√(2 Q_G). Quartic scaling reflects dual commutators and dual poles. Division by m_a ties the result to the observational aperture. Relative to CODATA 2018 this differs by about 319.43 ppm.

### H.2 Transport-Corrected Alpha

Three geometric corrections in powers of Δ yield the full prediction:

```text
α = (δ_BU⁴ / m_a)
    × [1 − (3/4) R Δ²]
    × [1 − (5/6)((φ_SU2/(3 δ_BU)) − 1) Δ² / (4π √3)]
    × [1 + (1/ρ) diff Δ⁴]
```

R = 0.993434896272 is the Thomas-Wigner curvature ratio [58, 59], φ_SU2 = 2 arccos((1 + 2√2)/4) is the exact SU(2) commutator holonomy, and diff = φ_SU2 − 3 δ_BU. Evaluating with the closed-form δ_BU gives α ≈ 0.007297352815, about 33.7 ppb from CODATA 2018.

The product α₀ ζ = ρ⁴/(π √3) is the gravitational coupling product test. The transport correction chain applies to electromagnetic precision tests; the kernel G prediction is stated in α₀.

## Appendix I: Companion Dependency Map

| Result | Used in | Status in this manuscript |
|--------|---------|---------------------------|
| Modal axioms CS, UNA, ONA, BU | Sec 2, App A | Stated; App A |
| Degree-of-freedom ladder 1→3→6 | Sec 2 | Stated; proof in companion [15] |
| n = 3, SE(3) uniqueness | Sec 2.4.5, Sec 5.5 | Stated; proof in companion [15] |
| Q_G, m_a, bridge identity | Sec 3 | Derived; App G |
| Stage thresholds s_p, u_p, o_p, m_a | Sec 3 | Stated; App F |
| ρ, Δ, δ_BU | Sec 3.1, 4, 5 | Derived in Sec 3.1; App G; companions [33, 34] |
| Optical conjugacy, Δ ruler | Sec 3, Sec 5.3 | Stated; App F |
| α₀ and α₀ζ product identity | Sec 3, Sec 6.4 | Stated; App H |
| α₀ = ρ⁴/(2 Q_G)^{3/2} | Sec 3, Sec 6.4, App H | Equivalent form |
| 8-bit instruction, 24-bit carrier | Sec 2, Sec 4.1-4.2 | Derived from foundations |
| Two-pass holonomy, 8π = 2 Q_G | Sec 4.2 | Stated |
| Kernel manifold, K4, D = 24, τ_G | Sec 4, App B-C | Derived here |
| [12,6,2] code, holographic identity | App B.5 | Derived here |
| E_ref(ψ), G(ψ), metric | Sec 5, App E | Derived here |
| α transport corrections | Sec 6.4, App H | Defined; App H |
| Byte transition rule (full) | Sec 4 | Spec in [17]; kernel theorems in App B |

## References
[1] Newton, I. (1687). Philosophiae Naturalis Principia Mathematica. London: Royal Society.
[2] Heaviside, O. (1893). A gravitational and electromagnetic analogy. The Electrician, 31, 281-282 and 359.
[3] Nordström, G. (1913). Zur Theorie der Gravitation vom Standpunkt des Relativitätsprinzips. Annalen der Physik, 347(13), 533-554.
[4] Einstein, A. (1915). Die Feldgleichungen der Gravitation. Sitzungsberichte der Preussischen Akademie der Wissenschaften zu Berlin, 844-847.
[5] Fierz, M. and Pauli, W. (1939). On relativistic wave equations for particles of arbitrary spin in an electromagnetic field. Proceedings of the Royal Society of London A, 173(953), 211-232.
[6] Lovelock, D. (1971). The Einstein tensor and its generalizations. Journal of Mathematical Physics, 12(3), 498-501.
[7] Bekenstein, J. D. and Milgrom, M. (1984). Does the missing mass problem signal the breakdown of Newtonian gravity? Astrophysical Journal, 286, 7-14.
[8] Ungar, A. A. (2008). Analytic Hyperbolic Geometry and Albert Einstein's Special Theory of Relativity (2nd ed.). Singapore: World Scientific.
[9] Bruck, R. H. (1958). A Survey of Binary Systems. Berlin: Springer-Verlag.
[10] Hall, B. C. (2015). Lie Groups, Lie Algebras, and Representations (2nd ed.). New York: Springer.
[11] Morel, L., Yao, Z., Clade, P. and Guellati-Khelifa, S. (2020). Determination of the fine-structure constant with an accuracy of 81 parts per trillion. Nature, 588, 61-65.
[12] Christodoulou, D. (1991). Nonlinear nature of gravitation and gravitational-wave memory. Physical Review Letters, 67(12), 1486-1489.
[13] Tiesinga, E., Mohr, P. J., Newell, D. B. and Taylor, B. N. (2021). CODATA recommended values of the fundamental physical constants: 2018. Reviews of Modern Physics, 93(2), 025010.
[14] Korompilias, B. (2025). Common Governance Model: Mathematical Physics Framework. Zenodo. DOI: 10.5281/zenodo.17521384.
[15] Korompilias, B. (2025). Formal proof of three-dimensional necessity and six degrees of freedom in the Common Governance Model. Companion analysis (docs/Findings/Analysis_3D_6DOF_Proof.md).
[16] Korompilias, B. (2025). Compact geometry: Spectral algebra of the electroweak mass spectrum. Companion analysis (docs/Findings/Analysis_Compact_Geometry.md).
[17] Korompilias, B. (2025). Gyroscopic byte formalism: The 6-bit runtime and depth-4 closure. Companion specification (https://github.com/gyrogovernance/superintelligence/blob/main/docs/specs/hQVM_Specs_Formalism.md).
[18] Mashhoon, B. (2003). Gravitoelectromagnetism: A Brief Review. In The Measurement of Gravitomagnetism: A Challenging Enterprise, 31-42. New York: Nova Science.
[19] Mashhoon, B. (2008). Gravitoelectromagnetism. In Reference Frames, 29-39. Berlin: Springer.
[20] Arnowitt, R., Deser, S. and Misner, C. W. (1962). The dynamics of general relativity. In Gravitation: An Introduction to Current Research, 227-265. New York: Wiley.
[21] Poincaré, H. (1912). L'espace et le temps. Scientia, 12, 159-170.
[22] Pais, A. (1982). 'Subtle is the Lord...': The Science and the Life of Albert Einstein. Oxford: Oxford University Press.
[23] Chen, C., Li, B. and Wang, A. (2024). Mass bounds of compact objects in gravity theories. Physical Review D, 109, 084025.
[24] Korompilias, B. (2025). The fine-structure constant from geometric first principles. Companion analysis (docs/Findings/Analysis_Fine_Structure.md).
[25] Korompilias, B. (2025). Energy scale structure in the Common Governance Model. Companion analysis (docs/Findings/Analysis_Energy_Scales.md).
[26] Korompilias, B. (2025). CGM units from observational geometry. Companion analysis (docs/Findings/Analysis_CGM_Units.md).
[27] Korompilias, B. (2025). CGM constants and aperture geometry. Companion analysis (docs/Findings/Analysis_CGM_Constants.md).
[28] Abbott, B. P. et al. (2017). GW170817: Observation of gravitational waves from a binary neutron star inspiral. Physical Review Letters, 119(16), 161101.
[29] Bertotti, B., Iess, L. and Tortora, P. (2003). A test of general relativity using radio links with the Cassini spacecraft. Nature, 425, 374-376.
[30] Weisberg, J. M. and Taylor, J. H. (2005). The relativistic binary pulsar B1913+16: Thirty years of observations and analysis. In Binary Radio Pulsars, 25-32. San Francisco: Astronomical Society of the Pacific.
[31] The Event Horizon Telescope Collaboration (2019). First M87 Event Horizon Telescope results. I. The shadow of the supermassive black hole. Astrophysical Journal Letters, 875(1), L1.
[32] The Event Horizon Telescope Collaboration (2022). First Sagittarius A* Event Horizon Telescope results. I. The shadow of the supermassive black hole in the center of the Milky Way. Astrophysical Journal Letters, 930(2), L12.
[33] Korompilias, B. (2025). Path memory in the Common Governance Model: continuous structure and finite realization. Companion analysis (docs/Findings/Analysis_Holonomy.md).
[34] Korompilias, B. (2025). Frame transport in the Common Governance Model: pairwise precession on stage geometry. Companion analysis (docs/Findings/Analysis_Precession.md).
[35] Bombelli, L., Lee, J., Meyer, D. and Sorkin, R. D. (1987). Spacetime as a causal set. Physical Review Letters, 59(5), 521.
[36] Verlinde, E. P. (2011). On the origin of gravity and the laws of Newton. Journal of High Energy Physics, 2011(4), 29.
[37] Sakharov, A. D. (1968). Vacuum quantum fluctuations in curved space and the theory of gravitation. Soviet Physics Doklady, 12, 1040.
[38] Dirac, P. A. M. (1937). The cosmological constants. Nature, 139(3512), 323.
[39] Veneziano, G. (1968). Construction of a crossing-symmetric, Regge-behaved amplitude for linearly rising trajectories. Il Nuovo Cimento A, 57(1), 190-197.
[40] Bergmann, P. G. (1968). Comments on the scalar-tensor theory. International Journal of Theoretical Physics, 1(1), 25-36.
[41] Wagoner, R. V. (1970). Scalar-tensor theory and gravitational waves. Physical Review D, 1(12), 3209.
[42] Buchdahl, H. A. (1970). Non-linear Lagrangians and cosmological theory. Monthly Notices of the Royal Astronomical Society, 150(1), 1-8.
[43] Bekenstein, J. D. (2004). Relativistic gravitation theory for the modified Newtonian dynamics paradigm. Physical Review D, 70(8), 083509.
[44] Rovelli, C. and Smolin, L. (1995). Discreteness of area and volume in quantum gravity. Nuclear Physics B, 442(3), 593-619.
[45] Perez, A. (2012). Spin foam models for quantum gravity. Classical and Quantum Gravity, 20(6), R43.
[46] Liu, R., Quintin, J. and Afshordi, N. (2026). Ultraviolet completion of the big bang in quadratic gravity. Physical Review Letters, 136(11), 111501.
[47] Buccio, D., Donoghue, J. F., Menezes, G. and Percacci, R. (2024). Physical running of couplings in quadratic gravity. Physical Review Letters, 133(2), 021604.
[48] Bini, D., Geralico, A., Jantzen, R. T. and Ruffini, R. (2024). On Fermi's resolution of the "4/3 problem" in the classical theory of the electron. Foundations of Physics, 54(35).
[49] Coutinho, F. A. B. and Wreszinski, W. F. (2016). Instantaneous spreading versus space localization for nonrelativistic quantum systems. arXiv:1607.02961.
[50] Donoho, D. L. and Stark, P. B. (1989). Uncertainty principles and signal recovery. SIAM Journal on Applied Mathematics, 49(3), 906-931.
[51] Weyl, H. (1927). Quantenmechanik und Gruppentheorie. Zeitschrift für Physik, 46(1-2), 1-46.
[52] Regge, T. (1961). General relativity without coordinates. Il Nuovo Cimento, 19(3), 558-571.
[53] Regge, T. and Wheeler, J. A. (1957). Stability of a Schwarzschild singularity. Physical Review, 108(4), 1063-1069.
[54] Tolman, R. C. (1939). Static solutions of Einstein's field equations for spheres of fluid. Physical Review, 55(4), 364-373.
[55] Oppenheimer, J. R. and Volkoff, G. M. (1939). On massive neutron cores. Physical Review, 55(4), 374-381.
[56] Bekenstein, J. D. (1973). Black holes and entropy. Physical Review D, 7(8), 2333-2346.
[57] Hawking, S. W. (1975). Particle creation by black holes. Communications in Mathematical Physics, 43(3), 199-220.
[58] Thomas, L. H. (1927). The kinematics of an electron with an axis. Philosophical Magazine, 3(13), 1-22.
[59] Wigner, E. P. (1939). On unitary representations of the inhomogeneous Lorentz group. Annals of Mathematics, 40(1), 149-204.
[60] von Laue, M. (1911). Zur Dynamik der Relativitätstheorie. Annalen der Physik, 340(8), 524-542.