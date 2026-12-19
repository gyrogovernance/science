# Analysis: Gyroscopic Dynamics

## The Force of Special Invariance through General Covariance

**Citation:** Korompilias, B. (2025). Common Governance Model: Mathematical Physics Framework. Zenodo. https://doi.org/10.5281/zenodo.17521384

**Verification:** `experiments/hqvm_cgm_gyroscopic_dynamics.py`, with results in `experiments/hqvm_cgm_gyroscopic_dynamics_results.txt` and our Lean derivations at `experiments_lean/hqvm_gyroscopic_dynamics_analysis.lean`.

## Abstract

Physics relies on conservation, but it does not derive what keeps a physical record the same across changing observers. This paper derives that conservation from one operation, the exchange, in which the two sides of a record take each other’s place while each keeps its own pedigree from a common origin. One side is fixed by six binary distinctions, three of place and three of orientation, so the two sides form a finite carrier of 4096 configurations, which we enumerate exactly.

Two exchanges in opposite orders leave one residual displacement. Read as a rotation of the frame, that residual is curvature, the geometric form of gravitational force. Read as a shift common to both sides, it is mass, and because the shift is common every mass gravitates with the same strength. A closed surface measures this residual over the full solid angle 4π, fixing a single quantization of gravity at every scale. The accumulated exchange is time, the instantaneous relation is space, one mass read at two pedigrees is superposition, and a common shift removed from the record is gauge freedom.

## 1. The Physical Question

Physics is organised around conserved quantities, yet conservation is usually taken as a starting rule. Special relativity fixes one conserved quantity for inertial observers, the interval between two events. General covariance requires that the same quantity remain conserved when observers accelerate or rotate, so the record must be carried along a curved route. The curvature of that route appears as relative acceleration and as tidal deformation, effects that no change of frame removes. In general relativity this curvature is the geometric form of gravitational force, and the question here is what conservation structure makes that force possible.

Mechanics defines a force by its action on a body, which appears as a change of velocity or a deformation of shape. In modern physics, forces are attributed to four fundamental interactions (gravity, electromagnetism, the weak interaction and the strong interaction), each represented by a field, and general relativity attributes the gravitational interaction to the curvature of spacetime. Although the acceleration of a single freely falling body vanishes in a co-moving frame, the relative acceleration of two neighbouring bodies persists in every frame and deforms any extended body. The persistent deformation is the action of force, and the curvature produced by transport around a closed route is its geometric expression. When a reference frame is carried around a closed loop, it returns rotated by the holonomy of the loop, the relativistic form of which is Thomas precession. The same holonomy governs the relative acceleration of neighbouring trajectories through geodesic deviation, so tidal acceleration and frame rotation are two forms of a single geometric quantity.

Newton's gravity acted at a distance, Faraday and Maxwell filled space with a field, and the aether was discarded, leaving the field itself as the medium [31, 32]. Relational mechanics makes this medium explicit as a configuration space, the set of all states of a system, with a history a route through it [2]. In the construction used here, a state is a record with two sides, and the states that remain traceable to one origin and distinguishable from one another form its carrier. A closed surface in that carrier subtends the complete solid angle 4π, which section 7 derives as the single quantization of gravity.

An observer in arbitrary motion has no single inertial frame, so general covariance is the form that the special-relativistic conservation takes once the frame is allowed to accelerate or rotate. The record keeps its form along the route, and the conserved interval survives only when the relation between the two sides curves. An interaction is a relation, so it describes a relative configuration of two physical systems, a reference side and its counterpart, whether the reference side is an instrument, a clock, or a photon. The two sides of section 2 are this pair.

Rotation shows why a physical record is anchored in the configuration of the surrounding universe. A gyroscope maintains the direction of its axis, which prompted Mach to ask how orientation is defined relative to the surrounding universe [1]. In Newton's bucket experiment, the water surface becomes concave as it spins and remains concave when co-rotating with the bucket, showing that rotational deformation registers motion against the surrounding configuration of matter. Einstein adopted this principle as the foundation for a relational mechanics, and Barbour and Bertotti formulated it mathematically through best matching, in which two configurations are displaced and rotated relative to one another until their difference reaches an extremum [2]. Shape dynamics applies this comparison to conformal geometry [4], while Barbour, Koslowski, and Mercati trace the arrow of time to the accumulation of physical records [5]. Those constructions provide the rule for comparing configurations, leaving open the operation that generates change, the coordinate that stores the record, and the mechanism by which a finite system retains its history.

The operation and the record follow from two simultaneous requirements. First, every state reached by the relation must remain traceable to one common origin; this traceability is the identity of the pedigree. Second, each side must retain a distinct record of its displacement from that origin; this distinguishable history is the individuality of the pedigree. Freedom is the capacity to distinguish a departure from that origin from the reverse departure. A record exists only while both properties hold, and because each side must keep its ancestry and its own displacement at once, the balance between them must be maintained through every change. Gravity is the universal principle of balance establishing freedom of identity and individuality through conservation of ancestry, and its force appears as the deficit of a route that fails to close. Mass is the memory that the route leaves.

Maintaining this balance across successive changes of state restricts how the two sides can evolve. If one side advanced independently of the other, the trajectory of the second side would lose its connection to the shared origin, breaking identity, and if the two sides advanced by identical parameters throughout, their individual histories would merge into one undifferentiated record. Combining both requirements demands that each side pass into the role of the other while carrying a distinct displacement, an operation that is the exchange, the swap of the two sides together with the displacement each one brings. Under the exchange the pair is preserved as a pair, since the first side becomes the second and the second becomes the first, so the ancestry continues through both, while the displacement attached to each side keeps their histories distinct. The identity permutation changes nothing, so the exchange is the only nontrivial permutation of the pair.

Because each exchange advances the relational difference by a discrete increment and accumulates that increment as path memory, a description that preserves its form across the exchange is covariant. The instantaneous relation is space, and time is this accumulated record of exchange. When a sequence of exchanges returns to an earlier relational configuration along a closed route, the accumulated path memory differs from its starting value. That residual difference is the memory of the route, which appears physically as mass, while the fraction of the closure that remains open is the aperture, the opening through which observation occurs. Because every observation takes place at the focus of balance, the common origin remains unobservable in isolation [11], and physical units arise by calibrating the dimensionless cycle against an observed orbital period and the electroweak energy scale.

## 2. The Least Relation

Establishing a directional relation requires a minimum of three references. Two points define an unoriented line, whereas three points admit two distinct cyclic orderings, clockwise and counter-clockwise. On n references, the number of oriented triples is T(n) = 2·C(n,3), giving T(2) = 0 and T(3) = 2, so three references form the smallest configuration capable of distinguishing two directions. The choice between the two orders is an orientation, and this binary directional distinction is the minimal structural cost of freedom.

To specify one side of a record in three dimensions requires three coordinates of position and three of orientation, six parameters per side. For the origin to remain differentiated, the rotational generators must belong to a non-commuting algebra, and for the two cyclic orders to remain distinct, the exchange operation must fail to commute with translation. This non-commutation generates a directional algebra whose invariant is chirality. The differentiated origin supplies the three rotational generators of su(2), and the distinction between cyclic orders adds three translational generators, extending the group to the six-parameter Euclidean group SE(3). Across the four stages of the relational cycle, the stage angles π/2, π/4, and π/4 sum to the full turn π, so the closure defect δ = π - (π/2 + π/4 + π/4) vanishes uniquely in three spatial dimensions [16]. Registering the minimal binary distinction on each of the six parameters yields 64 discrete group elements per side. A pedigree is the repeated application of this smallest oriented relation, with two contributors and one result at each generation [7].

We evaluate the finite construction by exhaustive enumeration on the hQVM [12], a machine used here for simulation and measurement. The holonomic name refers to the path-dependent rotation of a reference frame transported around a closed loop. Each configuration is a pair of faces, the two sides of the record, and each face is defined by six binary distinctions, three of place and three of orientation, which is the least a record can carry. The reachable configurations form a carrier Ω of 4096 states. A step specifies a reference displacement μ and two offsets ε_a and ε_b, each either zero or all six coordinates set, and it swaps the two faces and displaces each. The transition rule is

```
u' = v ⊕ ε_a
v' = u ⊕ μ ⊕ ε_b
```

In this operation, the swap executes the elementary gyration σ that reverses the cyclic order of the pair [6], while the displacements supply the local content of the step. Together they advance the configuration while preserving its traceability to the common origin.

The gyroscope is one mechanical description of the same four conditions, and the model permits other descriptions because its terms are scale agnostic. In this description the conditions occupy the components of the instrument. The central axis carries the common source condition, since every other component turns about it and no motion of the axis itself is observed. The rotor carries the non-absolute unity condition, since its spin supplies the rotational degrees of freedom. The gimbal carries the non-absolute opposition condition, since its translational freedom keeps the spin of the rotor comparable across orientations. The supporting frame carries the balance condition, since it holds the two poles of the balanced configuration in one structure. The descendant pedigree of a common ancestor and its root nodes is the record on which ancestry is conserved under the same conditions.

## 3. Shape and Gauge

Because a record is read by comparing one side with the other, shifting both faces by a common displacement w transforms the pair (u, v) into (u ⊕ w, v ⊕ w) and leaves their relative configuration invariant. This common shift represents the overall placement of the pair and forms the diagonal gauge subgroup Diag of the carrier, serving as the finite counterpart of the translational and rotational freedom removed by best matching. A frame of reference fixes an observer's state of motion, while a coordinate system is one language used in it [33]. The shape is what survives every such change. In this notation the two faces are the two sides of the record, the shape is their gauge-invariant difference, and the accumulated difference of the placement face along a route is the path memory of that route.

Removing the common placement leaves the six-coordinate relational difference

```
χ = u ⊕ v
```

which defines the shape of the configuration. The carrier of 4096 states partitions into 64 distinct shapes, each realised by 64 placement states corresponding to the value of the first face u. The 64 shapes form a six-dimensional binary cube that admits a Hamiltonian cycle via the reflected binary Gray code, stepping through all 64 relational configurations one coordinate at a time before closing [30]. In any comparison between two states, a difference in the shape χ registers an objective physical change, whereas a difference restricted to the first face u is a pure placement shift removed by changing the origin.

## 4. The Skew Product

Because relational dynamics operates in the absence of an external background clock, time must be extracted from the internal change of the configuration itself [3]. Extracting a temporal parameter requires one variable that sets the local rate of change at each step and a second variable that integrates those changes along a route. Rewriting the transition rule in terms of the shape χ and the placement face u separates the dynamics into the skew product

```
χ' = χ ⊕ q_b
u' = u ⊕ χ ⊕ ε_a
q_b = μ ⊕ ε_a ⊕ ε_b
```

These identities follow directly from the transition rule because the updated shape is χ' = u' ⊕ v' = (v ⊕ ε_a) ⊕ (u ⊕ μ ⊕ ε_b) = χ ⊕ q_b and the updated placement face is u' = v ⊕ ε_a = u ⊕ χ ⊕ ε_a. Because the increment q_b depends solely on the step parameters, the sequence of shapes evolves autonomously from the initial shape and the applied steps. Simultaneously, the hidden placement coordinate u advances by adding the current shape χ shifted by ε_a. The first face is the placement, hidden because the shape does not see it, and its accumulated difference along a route is path memory. In this separation, q_b is the impulse of the step and χ is the rate that converts it into a path-memory increment before any continuum is taken.

Exhaustive enumeration across all 1,048,576 combinations of 256 steps, 64 shapes, and 64 faces confirms that this skew-product structure holds across the six-coordinate carrier and persists across carrier dimensions two through seven [15]. At six coordinates, the chirality-blind holonomy group spans all 64 placement translations of rank six, and the full translation group acts transitively on the 4096 states. The hidden-coordinate increment χ ⊕ ε_a vanishes exclusively at the two boundary shapes χ = 0 and χ = 63.

## 5. Time

Evaluating the skew product along a trajectory of L steps from an initial state (χ_0, u_0) yields the accumulated path memory

```
u_L ⊕ u_0 = ⊕_{i=0..L-1} (χ_i ⊕ ε_a,i)
χ_i = χ_0 ⊕ ⊕_{j=0..i-1} q_j
```

Although a single placement coordinate u_0 depends on the arbitrary choice of origin, a common gauge displacement shifts u_L and u_0 equally and cancels out of their difference. The accumulated displacement u_L ⊕ u_0 is therefore gauge-invariant and records the integral of the shape along the trajectory. As the covariant relation is transported from step to step, this integrated displacement measures the elapsed relational time, and the instantaneous shape χ together with the accumulated path memory u_L ⊕ u_0 constitutes spacetime. In accordance with the equivalence principle, a local clock at any step registers the local increment χ ⊕ ε_a supplied by the shape at that point.

Because a propagating photon and a material clock are both relational records governed by this single accumulation law, both are attenuated by the same accumulated depth along a trajectory. In a static configuration where the depth of a route is determined by its endpoints, successive photons emitted from a distant source accumulate identical depth and undergo the same frequency attenuation, while the arrival interval between successive signals dilates according to the accumulated depth of the receiving clock. Cosmological redshift and time dilation are consequently two forms of one clock-rate ratio, stretching the observed light curve of a distant source by the same factor 1 + z that redshifts its spectrum and scales its thermal temperature. Measuring a supernova light-curve stretch exponent of unity tests whether redshift belongs to the shared accumulation or requires a separate photon-attenuation law.

The local rate of accumulation χ ⊕ ε_a reaches zero only at the two limiting shapes

```
χ = 0
χ = 63
```

where the two faces either agree in all six coordinates or differ in all six coordinates. Because the offset ε_a takes one of those two extremal values at every step, 128 of the 256 steps leave the hidden coordinate momentarily stationary at χ = 0, and the remaining 128 leave it stationary at χ = 63. The carrier rests at the complement configuration χ = 63 where chirality is maximal [8], and these two stationary shapes define the boundaries of the gravitational interval and the two surfaces of the cosmological shell.

## 6. Memory and the Pedigree

A pedigree is the ancestral tree of a record, with two contributors at each generation. Conservation of pedigree means that distinct routes remain distinguishable in that tree. While the sequence of steps can continue indefinitely, the observable shape is restricted to 64 values and the full carrier to 4096 states, so an arbitrarily long history exceeds the capacity of the instantaneous state. The arrow of time arises from the divergence between the unbounded growth of trajectory histories and the finite support of the carrier, which forces distinct ancestral positions to converge on the same state.

In a binary pedigree of depth g, the 2^g ancestral positions begin to share states across the 4096-element carrier near the birthday threshold at depth six, while two independent lineages require a time of the order of the total state count to meet [7]. The meeting is probabilistic: two lineages start at distinct states and each receives an independent uniformly distributed byte at every generation, so coalescence is a random event with exact statistics. When two lineages reach the same state, a coalescence closes a path made of two routes between the same pair of states, and the difference between those routes is path memory. The mean meeting time follows from a three-class Markov chain defined on the state differences. The single-step difference increments form a set H of size M = |H| = 128, and the linear map S induced on differences has an overlap J = |H ∩ S(H)| = 4, giving a state count N = M²/J = 4096. The nonzero differences partition into the image class C = S(H) \ {0} and its complement O.

In one generation, a state in C transitions to C with probability (J − 1)/M, to O with probability (M − J)/M, and to a meeting at zero difference with probability 1/M, whereas a state in O transitions to C with probability J/M and remains in O with probability (M − J)/M. Solving the first-passage equations gives E[T|C] = N and E[T|O] = N + M/J, yielding an overall mean meeting time of E[T] = N + (N − M)·M/((N − 1)·J) = 16900096/4095 = 4127.007570 generations [7]. Because two steps suffice to mix a lineage across the carrier, while position sharing begins near depth six and full lineage convergence requires over four thousand generations, the carrier retains a distinct historical record across intermediate scales.

The pedigree is also stochastic in a second sense. When the alphabet is restricted at random, with each byte included independently with probability p, the reachable set becomes a percolation problem on the carrier [34]. Deterministic identities fix the structure of the carrier, while probabilistic inclusion fixes which routes and closed paths are realized. Full transport rank, spanning, and holonomy coverage therefore appear at distinct thresholds, each at its own inclusion depth.

When two trajectories with step increments q_a and q_b meet at the same shape, the closed loop leaves a central translation residue

```
K(a, b) = (q_a ⊕ q_b, q_a ⊕ q_b)
```

which shifts both faces equally by q_a ⊕ q_b and lies entirely within the diagonal subgroup Diag. This route difference is independent of the starting state and commutes with every later step, so the path memory of a coalescence is a permanent property of the pair of routes. Its value is uniformly distributed over the 64 diagonal translations, and a random coalescence carries nontrivial path memory with probability 63/64 [7].

On the carrier V = (GF(2)⁶)², the transgression map δ(t) = t ⊕ σ(t) sends any pair t = (a, c) to the diagonal element (a ⊕ c, a ⊕ c). Because both the kernel and the image of δ equal Diag, the transgression induces a canonical rank-six isomorphism V/Diag → Diag between the space of observable shape changes and the space of diagonal records [9]. A six-coordinate vector therefore represents either an active change of shape or the conserved record left when a loop of shape changes closes. Quantum superposition is the physical case of this isomorphism: one system and one mass is carried across two distinct diagonal records. The state decomposes into the symmetric and antisymmetric eigenstates (|s⟩ ± |σ(s)⟩)/√2 of the exchange operator σ. This structure gives the carrier form of wave-particle duality [36, 37]: the shape carries the distributed phase, while the diagonal record carries the localized residue, and the two are one object under the transgression map. Entanglement is the same common-pedigree structure across separated route records, as tested by Bell-inequality measurements [38, 39].

The same carrier supports a finite occupation measure over Ω induced by byte transport. Weighting shell k by λ^k gives the exact partition function

```
Z_1(λ) = 64(1 + λ)^6
```

with the factor 64 counting the uniform horizon degeneracy and (1+λ)^6 the six binary transport modes. We call this occupied finite medium a QuBEC (Quantum Bose-Einstein Computational) climate [35]. Its condensed regime is concentrated near one horizon shell, and its thermal regime is spread across Ω, so many records sharing one common pedigree enter a macroscopic coherent state by the same shell occupation that defines superposition for two records. This places Bose-Einstein condensation and superfluid coherence in the same shell-occupation regime [40, 41].

Storing the loop residue in the diagonal subgroup accounts for both the persistence of physical memory and the universality of gravity. Because Diag is the gauge direction removed by instantaneous comparison, the accumulated memory is isolated from local shape variations, and because the diagonal translation acts identically on all 4096 configurations, the resulting coupling acts with equal strength on every state. Grouping the 64 diagonal charges by their Hamming weight k, which counts the number of active coordinates from zero to six, partitions the 65,536 step pairs into the binomial distribution

```
count(k) = 1024 · C(6, k),   k = 0, ..., 6
```

Closed geometric loops and converging genealogical lineages therefore obey a single binomial counting law, with a Wright-discounted return probability of 33/8192 per state when generational weights halve at each step [7]. Coalescence is the process that generates closed paths at a known rate, and each closed path deposits a diagonal route difference. The extremal weights k = 0 and k = 6 correspond to the two stationary boundaries where half of the steps pause the record, while the hidden coordinate moves through the five interior weights k = 1, ..., 5.

## 7. Gravity

Gravity is the universal principle of balance established in section 1, and its force is the curvature of the exchange connection, the frame rotation that a closed route induces. The commutator of two steps is the diagonal translation K(a, b) = (q_a ⊕ q_b, q_a ⊕ q_b), an identity over all 65,536 ordered pairs, and because K is central it commutes with every step and acts on all 4096 configurations alike, which is the universality of the force. The transgression δ maps the frame rotation to that translation, so one deficit appears in two sectors, as curvature in the rotation and as mass in the translation it leaves as memory. The magnitude of that deficit is invariant under conjugation, while its orientation depends on the route [9]. In the continuum the rotation is the Regge deficit angle at a hinge, whose weighted sum over the carrier is the gravitational depth.

For one side of the relation to observe the other, the loop must stop short of complete closure, leaving an open fraction Δ that serves as the observational aperture. In the geometric balance of the four-stage cycle [8, 10], the ratio of the loop angle δ_BU to the aperture amplitude m_a defines the closure ratio ρ and the residual aperture Δ

```
ρ = δ_BU / m_a = 0.979300454497
Δ = 1 − ρ = 0.020699545503
```

Here m_a = 1/(2√(2π)) is the aperture amplitude. The dual-pole holonomy defect δ_BU is fixed by the gyrogroup composition of the two stage speeds,

```
δ_BU = 4·arctan(k(π/4)·k(m_a))
k(β) = β/(1 + √(1 − β²))
```

where k(β) is the Poincaré half-rapidity radius of stage speed β. This closed form fixes ρ and Δ, and through them the depth τ_G and the gravitational coupling. The residual displacement is measured on a closed route, and a complete closure is measured by the full solid angle of a closed surface. Enclosing a charge within that surface converts the discrete loop sum into a continuous flux whose angular quantum Q_G is bound to the aperture amplitude by Q_G·m_a² = 1/2, yielding the complete solid angle

```
Q_G = 4π
G_kernel = Q_G / D = π/6
```

where D = 24 = 196608/(2·4096) is the total Hamming displacement across the weight classes over a complete holonomy cycle, and G_kernel is the bare carrier coupling obtained from these two theorems. Because the holonomy is two depth-four passes, the angular quantum enters twice, so in natural units the Einstein coupling is κ = 8πG with 8π = 2·Q_G. There is one quantization of gravity, the solid angle 4π of a closed surface, which is the complete angular cover of one measurement sphere. The Gauss law gives it as the flux unit through any closed surface, and the field equation gives it as the factor 2·Q_G in the Einstein coupling. The aperture identity gives it as the angular cover against which the opening is measured, so every coupling of the force descends from this one number, since G_kernel = Q_G/D, κ = 2·Q_G·G, and m_a follows from Q_G·m_a² = 1/2. The two-record superposition of section 6 supplies its quantum-mechanical content.

The stage angles also fix the commutator quantum. Each stage action is its threshold angle in aperture units,

```
S_X = θ_X / m_a,
```

with θ_CS = π/2, θ_UNA = π/4 and θ_ONA = π/4. The closure identity θ_CS = θ_UNA + θ_ONA gives S_CS = 2 S_ONA, hence

```
S_ONA = S_CS / 2.
```

The commutator of a rotation with a translation is a translation, [J_i, P_j] = ε_ijk P_k, so the commutator lies along the ONA translation and carries no scale of its own. The ONA action is its scale, and the central diagonal translation K(a, b) established above is measured in the same units. The commutator quantum is therefore

```
K_QG = S_ONA = S_CS / 2 = (π/4) / m_a.
```

With m_a = 1/(2√(2π)) from Q_G·m_a² = 1/2,

```
K_QG = (π/2)·√(2π) = π²/√(2π) = 3.937402.
```

The relation [X, P] = i K_QG states this quantum for the canonical pair. The value is dimensionless, like Q_G and m_a.

Summing the Regge deficits over all 4096 carrier configurations with the aperture weighting across the five active interior weight classes yields the gravitational refractive depth

```
τ_G = 4096 · Δ · ρ^5 · (1 − 4ρΔ²) = 76.237913574
```

where Δ registers the open fraction of the loop, ρ^5 weights transmission across the five moving classes, and the factor (1 − 4ρΔ²) incorporates the four-stage K4 cycle correction [8]. Transmitting the bare coupling G_kernel through this refractive depth and anchoring the energy scale at the electroweak vacuum expectation value v = 246.22 GeV determines the weak-field Newton constant

```
G₀ = G_kernel · exp(−τ_G) / v²
```

This expression yields a gravitational coupling 0.101 parts per million below the CODATA measured value, lying within the 22 ppm experimental uncertainty on G and the 20 ppm loop-level ambiguity in the electroweak anchor v [8]. The depth is what separates the scales. The factor exp(−τ_G) suppresses the carrier coupling by about thirty-three orders of magnitude, which is the interval between the electroweak anchor and the measured strength of gravity.

## 8. The Shell

The cosmological shell is the transition interval over which discrete carrier steps convert into continuous refractive depth. Under the shape projection π(u, v) = u ⊕ v, which maps the 4096 carrier states onto the 64 shapes, the differential along the fibre is the hidden-coordinate velocity χ ⊕ ε_a. At the five interior weight classes the projection acts as a submersion, whereas at the equality horizon χ = 0 and the complement horizon χ = 63 the fibre velocity vanishes for half of the steps, causing the hidden record direction to become tangent to the shape base. At these two horizons the spatial increment vanishes and the conserved record continues as temporal depth. Because the projection degenerates exclusively at these two extremal shapes, they serve simultaneously as the stationary turning points of the motion, the bounds of the gravitational interval, the empty and full classes of the binomial census, and the inner and outer faces of the shell.

The carrier dynamics across the shell obeys a reflection symmetry. Complementing a single face defines an involution R that commutes with every step S up to the maximal diagonal translation, S ∘ R = R ∘ S ⊕ Diag(63). Because Diag is the placement gauge group, the projected shape dynamics is invariant under the mirror map χ ↦ χ ⊕ 63, which exchanges the two horizons and pairs each weight class k with its complement 6 − k.

Over the four-step word F = W₂ ∘ W₂', built from the two-step depth-four half-word W₂, the shape increments for any reference m follow the palindromic sequence m, 63 ⊕ m, 63 ⊕ m, m, and the eight-step Z2 holonomy cycle is F applied twice [8]. The return leg retraces the outgoing shapes χ, χ ⊕ m, χ ⊕ 63, χ ⊕ m, χ while shifting the hidden record by Diag(m) between legs and by Diag(63) between half-cycles, so an interrupted cycle retains the permanent diagonal memory Diag(63) while preserving the observable shape. This palindromic traversal preserves the magnitude of path memory while transporting its orientation, so the amount of memory is set at the balance stage and its direction is carried by the surrounding stages [9]. Taking the quotient of the 64-shape base by the free involution χ ↦ χ ⊕ 63 reduces the base to 32 unoriented orbits, identifying the two horizons into a single base point so that the Z2 excursion forms a closed loop in which the outer boundary returns directly into the interior.

The two depth-four passes carry distinct roles, and they are ordered. BU-Egress closes the observable configuration, and it is authority, the capacity to determine an outcome and assert it as settled. BU-Ingress reconstructs the prior conditions from the record that closure leaves, and it is agency, the capacity to act from a recovered history. Egress comes first, since a record must be closed before it can be recovered, and Ingress depends on the closure Egress establishes. Authority without agency asserts an outcome that nothing can account for, while agency without authority reconstructs a history that was never settled. The cycle externalizes at Egress and internalizes at Ingress, so the two passes are the outward and inward directions of one closure.

The kernel transport measure is the ratio of the eight-step Z2 cycle depth τ_cycle = 0.0212567979 [8] to the aperture Δ, and it governs the conversion of discrete steps into continuous depth across this loop. Evaluating the binomial moments across the weight classes, we express this transport measure as the rational ratio

```
τ_cycle / Δ = 7591 / 7392
            = 4 · Σ_{k=1..5} C(6,k)³ / (64 · Σ_{k=0..6} C(6,k)²)
            = 4 · 15182 / (64 · 924)
            = 60728 / 59136
            = 1.026920995671
```

where the numerator sums the cubed multiplicities of the five active interior classes and the denominator scales the Vandermonde sum of squares Σ C(6,k)² = C(12,6) = 924 over all seven classes. Since one carrier step advances the depth by τ_cycle / 8, the accumulated depth reaches the aperture threshold Δ at d = 8Δ / τ_cycle = 59136 / 7591 = 7.7902779607 steps, corresponding to 0.9737847451 of a complete eight-step cycle. The inner conversion face lies at d = 2.000 steps, where the depth-four half-word W₂ completes its involution and cancels all six chirality components, bounding a conversion zone of width 43954 / 7591 = 5.7902779607 steps between spatial extension and temporal depth.

## 9. Distance Forms

Measuring cosmological distance along the depth coordinate of the shell yields three algebraic forms depending on whether the gravitational depth ψ of [8] is taken as a logarithmic ruler position, an optical conjugacy ratio, or a metric coefficient. Applying the differential relation dD/dz = c/H(z) between source distance D and expansion rate H(z) [18], where a power-law scale factor a(t) ∝ t^β produces H(z) = H₀(1 + z)^(1/β), maps each form to a specific exponent. In the ruler form, depth is measured in aperture ticks n(z) = ln(1 + z)/(Δ ln 2) [14], giving 1 + z = 2^(nΔ), dD/dz ∝ (1 + z)⁻¹, H(z) ∝ 1 + z, and β = 1. In the optical form, z = 1/(1 − ψ) − 1 gives ψ = z/(1 + z), dD/dz ∝ (1 + z)⁻², H(z) ∝ (1 + z)², and β = 1/2. In the metric form, z = (1 − 2ψ)^(−1/2) − 1 gives ψ = [1 − (1 + z)⁻²]/2, dD/dz ∝ (1 + z)⁻³, H(z) ∝ (1 + z)³, and β = 1/3.

The same depth sets the vacuum refractive index n = 1/√(1 − 2ψ) [8], which is the optical property behind the first two distance forms and the weak-field propagation of light in the same potential ψ.

Empirical fits to cosmic chronometers select the linear ruler form (β = 1) among the three forms. Ryan obtains β = 1.013 (+0.070/−0.104) from chronometers and 0.9211 ± 0.0165 from baryon acoustic oscillations [18], Melia and Yennapureddy find that Gaussian-process reconstructions of chronometer data favour the β = 1 coasting profile over six competing models [19], and Gahlaut confirms consistency with strong gravitational lensing within 1σ [20]. When standard-candle supernova samples (Pantheon+) and high-redshift rulers are combined with chronometers, however, the joint dataset favours ΛCDM over every constant-β power law, assigning the constant-β family a relative probability of 4.151 × 10⁻⁹ at z ≲ 8 [18, 20].

The same shell coordinate governs observables beyond distance. The shell structure is periodic in the ruler coordinate with period Δ, so a coupling tied to the shell inherits a modulation of period Δ. For the fine-structure constant, this modulation has a predicted fractional amplitude of about 4.8 × 10⁻⁴, with seven sub-cycles per period corresponding to the seven weight classes [8].

In the line-of-sight projection of the cosmic microwave background, the observed temperature anisotropy is an integral along the past light cone combining a model-independent geometric projection with a dynamical source term [21, 22], for which the shell coordinate provides the radial depth variable. Under the horizon quotient of Section 8, the two extremal boundaries of the shell are identified into a single point, corresponding to the antipodal CPT identification on black-hole horizons [23] and the elliptic topology of an Einstein-Rosen bridge [24].

Across the conversion zone between 2.000 and 7.790 steps, the projection to the spatial shape base degenerates and further progression is carried entirely by the hidden record coordinate. When that accumulated temporal depth is parameterised as radial spatial extension, the static carrier appears as a sequence of expanding shells [13]. Because the depth between two stationary endpoints remains constant in a static configuration, this static form predicts zero redshift drift over time.

## 10. The Scale Ladder

The same residual opening Δ that weights the gravitational depth τ_G and sets the conversion threshold of the shell also defines the logarithmic ruler for particle and nuclear energy scales. Measuring energy excitations E downward from the electroweak vacuum anchor v = 246.22 GeV assigns each state the dimensionless tick coordinate

```
n(E) = log₂(v / E) / Δ
```

On this ruler, rational combinations of the carrier's binomial weight-class multiplicities determine the placement of the fundamental mass thresholds [11, 14]. Evaluating the coordinate at the measured gauge boson masses m_W = 80.379 GeV and m_Z = 91.1876 GeV places them at 78.0238 and 69.2304 ticks, separated by 8.7934 aperture units. Because Δ is derived from the geometric loop angle δ_BU prior to introducing particle masses, comparing the measured W/Z mass ratio against this spacing independently recovers the D³ fixed-point kernel aperture Δ_* of the self-consistent closure equation to within 7.9 × 10⁻¹⁰ [12, 14]. Extending the same logarithmic coordinate to the nuclear domain places the nuclear magic numbers, Coulomb barriers, and the low-lying Th-229m isomeric transition on a single continuous scale normalised by the 4π flux quantum [12], uniting the microscopic mass gap and macroscopic gravitational mass within one relational structure.

## 11. Gyroscopic dynamics as a physical relation

A gyroscope preserves an oriented relation while its support changes orientation. The axis supplies the common direction, the rotor supplies the cyclic degree of freedom, the gimbal supplies comparison across orientations, and the frame supplies the balanced reference. The mechanical degrees of freedom separate into two coordinates for the axis on $S^2$ and one coordinate for rotation about that axis. Nested gimbals give the cumulative count

$$
1+2+3=6=\dim SE(3).
$$

The rotor has the spinor closure

$$
360^\circ\ \text{for the spatial configuration},
\qquad
720^\circ=4\pi=Q_G\ \text{for the oriented state}.
$$

A torque produces a reaction in the orthogonal direction. The corresponding carrier operation is the quarter-turn relation

$$
\theta_{\rm CS}=\frac\pi2,
\qquad
*^2=-1.
$$

A gimbal is a physical comparison frame. Its purpose is the preservation of an axis relation under changes of orientation. The carrier has the corresponding global frame because the placement states form a transitive parallelizable action, while the accumulated placement displacement retains the route-dependent record.

## 12. Ring-laser gyroscopes

A ring-laser gyroscope compares the propagation of two coherent modes around the same closed path [42, 43]. For area $A$, perimeter $P$, angular velocity $\boldsymbol\Omega$, wavelength $\lambda$, and mode frequency $\nu_m$,

$$
\Delta\phi
 =\frac{8\pi\,\boldsymbol\Omega\cdot\mathbf A}{\lambda c}
 =2Q_G\frac{\boldsymbol\Omega\cdot\mathbf A}{\lambda c},
$$

$$
\Delta\nu
 =\frac{4\,\boldsymbol\Omega\cdot\mathbf A}{\lambda P},
\qquad
\lambda=\frac{P}{m},
\qquad
\nu_m=\frac{mc}{P}.
$$

The mode form is

$$
\Delta\nu=\frac{4m\,\boldsymbol\Omega\cdot\mathbf A}{P^2},
\qquad
P=\sqrt{\frac{4m\,\boldsymbol\Omega\cdot\mathbf A}{\Delta\nu}},
\qquad
c=\frac{P\nu_m}{m}.
$$

For a regular $n$-gon of circumradius $R$,

$$
\frac{4A}{P}=2R\cos\frac\pi n.
$$

The triangular path gives $4A/P=R$, the square path gives $4A/P=\sqrt2R$, and the circular limit gives $4A/P=2R$. The triangular cavity supplies the three-edge loop, while a four-mirror square cavity supplies the four-stage optical closure. A three-axis ring-laser assembly supplies the three orthogonal projections of the angular-velocity vector. Two rings per axis provide the paired readings of the record.

The finite carrier contains the same optical criticalities. The grade-two count is

$$
 m=\binom62=15.
$$

The oriented stage angles are

$$
48^\circ=\frac{Q_G}{15},
\qquad
45^\circ=\frac{Q_G}{16},
\qquad
24^\circ=\frac{Q_G}{30},
$$

and their closure is

$$
15\cdot48^\circ=16\cdot45^\circ=720^\circ=Q_G.
$$

The number $15$ is therefore the six-coordinate grade-two mode count. The number $48$ is the full oriented turn divided by that mode count. The number $16$ is the four-stage turn count. These numbers arise from the carrier's coordinate and closure structure.

The ring response is a rotation readout. A static metric strain contributes equally to the two oppositely traversed round-trip integrals and therefore cancels from their difference. A time-dependent strain changes the propagation history and enters the beat response through the time-dependent path integral. The same closed-path distinction separates ordinary rotation from the gravitomagnetic correction.

## 13. The action channel of a rotating superconductor

A rotating superconductor produces the London field

$$
\mathbf B=-\frac{2m_e}{e}\boldsymbol\Omega.
$$

Flux quantization gives

$$
\Phi=n\Phi_0,
\qquad
\Phi_0=\frac{h}{2e}.
$$

With $\mathit{A}_L$ the loop area, $\Phi=BA_L$ yields

$$
 h=\frac{2eBA_L}{n}
  =-\frac{4m_eA_L\Omega}{n}.
$$

The optical cavity and the superconducting loop share the angular variable $\Omega$. The optical channel measures the transport relation through the Sagnac phase; the London channel measures the action relation through the quantized flux. Their common carrier is the gyroscopic comparison of two orientations around a closed path.

The action closure follows from the two-sheet solid-angle factor:

$$
 h=\frac{Q_G}{2}\hbar=2\pi\hbar.
$$

The flux relation then becomes

$$
\Phi_0=\frac{Q_G\hbar}{4e},
\qquad
A_L=\frac{nQ_G\hbar}{8m_e|\Omega|}.
$$

## 14. Matter-wave gyroscopes and the QuBEC medium

A matter-wave interferometer measures the phase accumulated by two paths enclosing an oriented area. For mass $m$,

$$
\phi_{\rm matter}
 =\frac{2m\,\boldsymbol\Omega\cdot\mathbf A}{\hbar}
 =Q_G\frac{m\,\boldsymbol\Omega\cdot\mathbf A}{h}.
$$

The optical and matter-wave phases have the same loop factor. The optical measurement contains two counter-propagating sheets,

$$
\Delta\phi_{\rm light}
 =2Q_G\frac{\boldsymbol\Omega\cdot\mathbf A}{\lambda c},
$$

whereas the matter-wave trajectory carries one worldline,

$$
\phi_{\rm matter}=Q_G\frac{m\,\boldsymbol\Omega\cdot\mathbf A}{h}.
$$

For the BEC gyroscope [44], Bragg momentum transfer produces the two matter-wave arms. Its phase and angular random walk are

$$
\phi_{\rm Sagnac}=\frac{2m\,\boldsymbol\Omega\cdot\mathbf A}{\hbar},
\qquad
\operatorname{ARW}=\frac{\hbar}{2m\sqrt{N\nu}}.
$$

For a circular loop,

$$
\operatorname{ARW}_{\rm circ}
=\frac{\hbar\pi}{2mv^2T^{3/2}\sqrt N}.
$$

The QuBEC occupation measure is

$$
Z_1(\lambda)=64(1+\lambda)^6,
\qquad
N=\operatorname{popcount}(\chi),
\qquad
\eta=\frac{1-\lambda}{1+\lambda}.
$$

The discrete carrier phase is the accumulated placement record

$$
\mathcal P_L
=u_L\oplus u_0
=\bigoplus_i(\chi_i\oplus\varepsilon_{a,i}).
$$

Its continuous gyroscopic limit is the matter-wave Sagnac phase. The shape supplies the local rate, the path memory supplies the integrated phase, and the two faces supply the two interferometric arms. The aperture is the enclosed area in the continuous instrument.

## 15. The carrier derivation of c and h

The carrier supplies the dimensionless transport and action structures before a physical instrument is specified. The transport constant is the maximum displacement completed in one carrier step,

$$
 c_{\rm carrier}=1.
$$

The action constant is the closure of the oriented two-sheet phase,

$$
 h_{\rm carrier}=\frac{Q_G}{2}\hbar=2\pi\hbar.
$$

The optical realization uses the four-stage closure and the grade-two mode. With $m=15$,

$$
\lambda=\frac{P}{15},
\qquad
\nu_{15}=\frac{15c}{P},
\qquad
c=\frac{P\nu_{15}}{15}.
$$

The phase closure fixes the mode count through

$$
15=\binom62,
\qquad
48^\circ=\frac{720^\circ}{15},
\qquad
16=\frac{720^\circ}{45^\circ}.
$$

The action realization uses the London field and flux quantum,

$$
B=-\frac{2m_e}{e}\Omega,
\qquad
\Phi_0=\frac{h}{2e},
\qquad
2eBA_L=nh.
$$

The optical and flux equations form the coupled gyroscopic closure

$$
\Delta\phi=\frac{2Q_GA\Omega}{\lambda c},
\qquad
2eBA_L=nh.
$$

The BEC branch carries the same closure in matter-wave form,

$$
\phi_{\rm BEC}=\frac{2mA\Omega}{\hbar}.
$$

The three instruments express one carrier relation in three physical media: optical propagation, quantized superconducting flux, and matter-wave phase. The kernel calculation fixes the finite path structure and its criticalities. The gyroscopic measurements provide the corresponding rotation, phase, and action observables.
## 16. The Result

A conserved record carried along a curved route yields the structure derived in the preceding sections. The exchange is the operation that preserves the pedigree of that record, and its residual displacement is the quantity that appears as curvature, as mass, and as the deficit through which observation occurs.

The exact results are identities on the carrier, and the skew product holds on all 1,048,576 combinations of step, shape and face and in every dimension from two to seven. The 4096 configurations partition into 64 shapes of 64 placements, the residue of every closed route is central, and the charges distribute as 1024·C(6,k). The mirror law closes in eight steps, the transport measure is 7591/7392, and the aperture sits at 59136/7591 steps. The commutator of two steps equals the diagonal translation over all 65,536 ordered pairs, so the force that appears as curvature and the memory that appears as mass are one object in two sectors.

There is one quantization of gravity, Q_G = 4π, the full solid angle of a closed surface. It determines every coupling of the force, from the bare kernel coupling G_kernel = Q_G/D to the Einstein coupling κ = 2·Q_G·G and the aperture amplitude fixed by Q_G·m_a² = 1/2. The two stationary shapes bound the gravitational interval and form the two faces of the shell. The same accumulation law gives a photon and a clock one rate, and the same aperture sets the ruler on which the electroweak and nuclear thresholds sit.

The carrier identities, the gyroscopic transport relation, the London action relation, and the matter-wave Sagnac relation form one geometric chain. The same path memory appears as optical phase, mechanical orientation, quantized flux, and matter-wave phase. The gravitational, optical, and matter-wave gyroscopes therefore occupy distinct physical realizations of one carrier relation.

## References

1. Mach, E. The Science of Mechanics (1883/1893).
2. Barbour, J. B., and Bertotti, B. "Mach's principle and the structure of dynamical theories." Proceedings of the Royal Society A 382 (1982): 295.
3. Barbour, J. The End of Time. Oxford University Press (1999).
4. Gomes, H., Gryb, S., and Koslowski, T. "Einstein gravity as a 3D conformally invariant theory." Classical and Quantum Gravity 28 (2011): 045005.
5. Barbour, J., Koslowski, T., and Mercati, F. Identification of a gravitational arrow of time. Physical Review Letters 113 (2014): 181101.
6. Ungar, A. A. Beyond the Einstein Addition Law and Its Gyroscopic Thomas Precession. Kluwer (2001).
7. Korompilias, B. Analysis_Pedigree_Collapse.md.
8. Korompilias, B. Analysis_Gravity.md.
9. Korompilias, B. Analysis_Holonomy.md.
10. Korompilias, B. Analysis_BH_Aperture.md.
11. Korompilias, B. Analysis_Energy_Scales.md.
12. Korompilias, B. Analysis_hQVM_CGM_Trestleboard.md.
13. Korompilias, B. Analysis_BH_Universe.md.
14. Korompilias, B. Analysis_Compact_Geometry.md.
15. hqvm_cgm_gyroscopic_dynamics.py and its result file.
16. Korompilias, B. Analysis_3D_6DOF_Proof.md.
17. Korompilias, B. Analysis_Universal_Corrections.md.
18. Ryan, J. Constraints on power law cosmology from cosmic chronometer, standard ruler, and standard candle data. Journal of Cosmology and Astroparticle Physics 08 (2021): 051.
19. Melia, F., and Yennapureddy, M. K. Model selection using cosmic chronometers with Gaussian processes. Journal of Cosmology and Astroparticle Physics 02 (2018): 034.
20. Gahlaut, S. Testing linearly coasting cosmology by strong lensing system and Pantheon+ data. Pramana 98 (2024): 22.
21. Seljak, U., and Zaldarriaga, M. A line of sight approach to cosmic microwave background anisotropies. The Astrophysical Journal 469 (1996): 437.
22. Lewis, A., Challinor, A., and Lasenby, A. Efficient computation of CMB anisotropies in closed FRW models. The Astrophysical Journal 538 (2000): 473.
23. 't Hooft, G. Black hole unitarity and antipodal entanglement. Foundations of Physics 49 (2016): 1185.
24. Poplawski, N. J. Radial motion into an Einstein-Rosen bridge. Physics Letters B 687 (2010): 110.
25. Voglis, N. Invariant manifolds, phase correlations of chaotic orbits and the spiral structure of galaxies. Monthly Notices of the Royal Astronomical Society 373 (2006): 280.
26. Byrd, G. G., Ousley, D., and Dalla Piazza, C. Barred galaxy resonance rings: analytically explaining morphology and predicting dissipative misalignment. Monthly Notices of the Royal Astronomical Society 298 (1998): 78.
27. Dobbs, C., and Baba, J. Dawes Review 4: Spiral structures in disc galaxies. Publications of the Astronomical Society of Australia 31 (2014): e035.
28. Reid, M. J., Dame, T. M., Menten, K. M., and Brunthaler, A. A parallax-based distance estimator for spiral arm sources. The Astrophysical Journal 823 (2016): 77.
29. Sanna, A., Reid, M. J., Dame, T. M., et al. Mapping spiral structure on the far side of the Milky Way. Science 358 (2017): 227.
30. Savage, C. D. A survey of combinatorial Gray codes. SIAM Review 39 (1997): 605.
31. Faraday, M. Experimental Researches in Electricity (1839-1855).
32. Maxwell, J. C. A Treatise on Electricity and Magnetism. Clarendon Press (1873).
33. Norton, J. D. General covariance and the foundations of general relativity: eight decades of dispute. Reports on Progress in Physics 56 (1993): 791.
34. Korompilias, B. Analysis_hQVM_Percolation.md.
35. Korompilias, B. hQVM_QuBEC_Theory.md.
36. de Broglie, L. Recherches sur la theorie des quanta. Annales de Physique 10 (1925): 22.
37. Davisson, C., and Germer, L. H. Diffraction of electrons by a crystal of nickel. Physical Review 30 (1927): 705.
38. Aspect, A., Dalibard, J., and Roger, G. Experimental test of Bell's inequalities using time-varying analyzers. Physical Review Letters 49 (1982): 1804.
39. Hensen, B., et al. Loophole-free Bell inequality violation using electron spins separated by 1.3 kilometres. Nature 526 (2015): 682.
40. Anderson, M. H., et al. Observation of Bose-Einstein condensation in a dilute atomic vapor. Science 269 (1995): 198.
41. Kapitza, P. Viscosity of liquid helium below the lambda point. Nature 141 (1938): 74.
42. Allegrini, M., Belfi, J., Beverini, N., et al. A laser gyroscope system to detect the gravito-magnetic effect on Earth. Journal of Physics: Conference Series 375 (2012): 062005.
43. Tartaglia, A., Belfi, J., Beverini, N., Di Virgilio, A., Ortolan, A., and Porrovecchio, G. Light and/or atomic beams to detect ultraweak gravitational effects. EPJ Web of Conferences 74 (2014): 03001.
44. Krzyzanowska, K. A., Ferreras, J., Changhyun, C., et al. A Bose-Einstein condensate gyroscope. arXiv:2201.12461v2 (2022).
