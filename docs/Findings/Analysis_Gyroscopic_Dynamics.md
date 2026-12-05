# Analysis: Gyroscopic Dynamics

## Orientation, Time, Memory, and Gravity in a Finite Relational Medium

**Citation:** Korompilias, B. (2025). Common Governance Model: Mathematical Physics Framework. Zenodo. https://doi.org/10.5281/zenodo.17521384

**Verification:** `experiments/hqvm_cgm_gyroscopic_dynamics.py`, with results in `experiments/hqvm_cgm_gyroscopic_dynamics_results.txt`. The Lean file `experiments_lean/hqvm_gyroscopic_dynamics_analysis.lean` certifies the skew-product identities, the fibre velocity, the two static ends, the shell mirror, the complementary shape increments of the two W₂ families, the F-cycle displacement by Diag(0x3f), and the closure of the eight-byte cycle.

## Abstract

In a relational medium, orientation, time, memory and gravity are fixed by the relations among configurations, with no external frame. This paper reads them from one operation on a finite carrier, the exchange of two conjugate faces, and the carrier is the Holonomic Quantum Virtual Machine, so the carrier statements are settled by computation. In the coordinates (χ, u), the exchange becomes a skew product. The shape advances by an increment fixed by the instruction, and the hidden coordinate advances by the current shape, so the shape is the lapse and the hidden coordinate is its integral. The step vanishes at two shapes, which bound the motion and return as the bounds of the gravitational interval. A meeting of two histories deposits a central charge, the charges distribute by a binomial law, and the gravitational weighting uses the same binomial profile. The angular quantum 4π normalizes the flux, the aperture Δ sets the energy ruler, and the shell is the conversion zone between the equality horizon and the aperture crossing. The shell mirrors the motion up to a gauge element, and one accumulation law makes the stretch of a clock and the redshift of a photon one reading. The construction presents the relational programme of Mach and Barbour in finite, executable form.

## 1. The Physical Question

A gyroscope keeps its axis pointing in one direction. Mach asked what that direction is relative to, and whether the axis would survive if the rest of the universe were removed [1]. On the relational view, orientation is produced by the configuration of the universe itself. The source is common and unobservable in itself, and every observation occurs at the balance focus, so a direct search for the source returns null by construction [11]. The same view fixes units by calibration: one byte step is one light-year because the Earth's orbital period is the observed cycle, and the energy ruler is anchored at the electroweak scale v.

Newton's bucket states the problem: when the bucket rotates the water climbs the walls, and when the water turns with the bucket the surface stays flat. Mach read the inertial frame as fixed by the surrounding bodies, so the local frame should follow from the global configuration, and Einstein took that as the guide from which the relational programme follows.

Barbour and Bertotti made the principle into a construction [2]: two configurations are compared by displacing and rotating one against the other until their relation is extremal, and the residual is the physical difference. Shape dynamics is that construction applied to gravity on conformal geometry [4], with refoliation traded for spatial Weyl symmetry. Barbour, Koslowski and Mercati locate the arrow of time in the growth of complexity, the accumulation of records as the universe evolves [5].

These programmes leave open the operation that produces the change, the material of a record, and the carrying of history by a finite medium. This paper supplies them on one carrier. The operation is the exchange of two conjugate faces, a record is the residue left when a closed path fails to return, and the medium is finite, so the record is exact and the statistics of history are counted rather than sampled.

## 2. Why This Medium

Orientation already needs three references. Two points fix a line, which carries no arrow, while three points admit two cyclic orders, clockwise and counter-clockwise, the two readings of one triple that a directional medium must compare. The number of oriented triples on n points is T(n) = 2·C(n,3), so T(2) = 0 and T(3) = 2. Three is the least number of references on which two inequivalent directions exist, and the choice between them is one binary degree of freedom.

The carrier is the exact finite realization of the modal conditions that define the framework. Every distinction traces to a common source (CS). Unity is non-absolute (UNA): the source stays differentiated, and the minimal continuous realization carries a non-commuting pair of generators. Opposition is non-absolute (ONA): the two orders stay distinct, and the realization extends to a bi-gyrogroup, with left and right gyration kept apart. At balance (BU) the sequence closes at depth four. The Holonomic Quantum Virtual Machine (hQVM) is the finite register on which these conditions are exact and executable.

Six bits follow from these conditions. Non-absolute unity gives the su(2) factor with three rotational generators, and non-absolute opposition extends it to SE(3) with three translational parameters. The stage angles π/2, π/4 and π/4 sum to the full turn π, and the closure defect δ = π − (π/2 + π/4 + π/4) = 0 vanishes only at three spatial dimensions [16]. The carrier therefore has six degrees of freedom, three rotational and three translational.

A configuration is a pair of six-bit faces, u and v, one for each side of the relation, so the carrier has 2^12 = 4096 configurations. An instruction carries a micro-reference μ and two family offsets ε_a and ε_b, each either 0 or the full word 0x3f. Applying an instruction exchanges the two faces and then translates each:

```
u' = v ⊕ ε_a
v' = u ⊕ μ ⊕ ε_b
```

Exchange is the elementary gyration σ [6], the part sensitive to which side is which, and translation carries the local content of the instruction, so the two together preserve the relation to the origin while distinguishing a direction. A descent has two contributors and one result, which is the triple of three references. On the carrier the contributors are the two faces and the result is the relation they close, so exchanging the contributors is the exchange of the two cyclic orders.

## 3. Shape and Gauge

A state is a pair of faces, and a relational description refers only to the relation between them. Moving both faces by the same word w sends (u, v) to (u ⊕ w, v ⊕ w) and leaves every relation unchanged, which is the finite counterpart of the translation and rotation freedom that best matching removes.

What remains observable is the difference of the faces,

```
χ = u ⊕ v
```

a six-bit word. There are 64 shapes, each realized by 64 states, one for each choice of the first face. The shape is the objective observable, and the first face is the hidden coordinate that records how the shape is realized, invisible to comparison.

Best matching is then a finite procedure. Two states of one shape differ only in the hidden coordinate, which is removed exactly, while two states of different shapes differ irreducibly, so comparison separates into a comparison of shapes, which is physical, and a comparison of hidden coordinates, which is gauge.

## 4. The Skew Product

Relational time has to be read from the change itself [3], since no background exists against which an external parameter could flow, so the reading requires a quantity that measures change at each step and a quantity into which it accumulates, and the two coordinates of the medium are exactly this pair. The shape is what an operation adds to the first face, and the first face is the coordinate into which those additions accumulate.

In these coordinates an operation advances the shape by an increment q_b fixed by the instruction alone, and advances the first face by the current shape shifted by ε_a:

```
χ' = χ ⊕ q_b
u' = u ⊕ χ ⊕ ε_a
q_b = μ ⊕ ε_a ⊕ ε_b
```

The two identities follow from the transition rule. The shape is χ' = u' ⊕ v' = (v ⊕ ε_a) ⊕ (u ⊕ μ ⊕ ε_b) = χ ⊕ q_b, and the first face is u' = v ⊕ ε_a = u ⊕ χ ⊕ ε_a. The increment depends on the instruction alone, and the fibre advance depends on the shape and on ε_a alone.

Because q_b depends only on the instruction, the shape sequence runs autonomously from the initial shape and the instruction stream. The first face is a running sum of the shapes it has passed through. The shape plays the role of the lapse: it converts each operation into a displacement of the record, and the conversion sits in the transition rule before any continuum is taken.

Exactness on the carrier is checked by the script. It covers all 1,048,576 combinations of operation, shape and face at six modes, which is 2^20, and repeats the check at every carrier dimension from two to seven modes. The count is 256 instructions times 64 shapes times 64 faces, and its state content is the 4096 configurations. The two shapes χ = 0 and χ = 0x3f are where the fibre velocity χ ⊕ ε_a vanishes. At six modes the chirality-blind holonomy group is the full fibre, 64 of rank 6, and the byte group is transitive on the 4096 states; both properties hold at every dimension from two to seven [15]. The skew product belongs to the construction and to every dimension in the family.

## 5. Time

Along a sequence of instructions the hidden coordinate accumulates. Starting from u_0, repeated substitution gives

```
u_L ⊕ u_0 = ⊕_{i=0..L-1} (χ_i ⊕ ε_a,i)
χ_i = χ_0 ⊕ ⊕_{j=0..i-1} q_j
```

Each step contributes the shape before it, shifted by its offset. The hidden coordinate is the integral of the shape along the route, the record that the shape's motion leaves behind, and time is that accumulated shape, the pair (χ, u) that the transition rule already contains.

A photon and a clock are both records, and one accumulation law governs both. The redshift is the depth accumulated along a route between its ends, so the frequency of a photon and the rate of a clock are attenuated by the same factor. A light curve from a distant source is stretched by 1+z while its photons are redshifted by 1+z, and both readings share the lapse. The temperature of a thermal source carries the same energy factor. The stretch exponent is the discriminator. An exponent of one places the redshift in the lapse, shared by photons and clocks, while an exponent of zero places it in the photon alone, which needs a second accumulation law, one for light and one for clocks, where the carrier has one.

Two shapes leave the hidden coordinate still. The step is χ ⊕ ε_a, and ε_a takes two values, so

```
χ = 0
χ = 0x3f
```

are the shapes in which the faces agree and in which they differ in every bit. At each end 128 of the 256 instructions leave the hidden coordinate momentarily static. The rest placement of the carrier sits at the complement end χ = 0x3f, where chirality is maximal [8], so rest is a relation between a configuration and an operation. The two ends bound the motion, and they return as the bounds of the gravitational interval [8] and as the inner face of the cosmological shell.

## 6. Memory and the Pedigree

Six bits cannot hold an arbitrarily long history, so the configuration keeps a residue, an accumulated charge, while the route survives in the population.

The arrow of time comes from the gap between a bounded state space and an unbounded number of routes through it. Two histories can share a state while differing in route, and the growth of route multiplicity against a fixed support is the source of direction.

Two histories that end at one state become visible to each other when they meet. A binary pedigree has 2^g positions at depth g against 4096 states, so positions begin to share states at the birthday scale, and a meeting takes of order the state count in generations [7].

The mean meeting time follows from a three-class chain. Let H be the set of differences one byte can add, S the induced linear map on differences, M = |H|, J = |H ∩ S(H)| and N = M²/J. The nonzero differences split into C = S(H) minus zero and the rest O. One generation moves C to C with probability (J − 1)/M, to O with (M − J)/M, and to a meeting with 1/M, while O moves to C with J/M and to O with (M − J)/M. Hence E[T|C] = N, E[T|O] = N + M/J, and E[T] = N + (N − M)·M/((N − 1)·J). At full rank M = 128, J = 4 and N = 4096, so E[T] = 16900096/4095 = 4127.007570 [7].

A meeting closes a path whose two routes differ by a central translation. For instructions a and b with chirality words q_a and q_b the route difference is

```
K(a, b) = T(q_a ⊕ q_b, q_a ⊕ q_b)
```

where T(x, y) adds x to the first face and y to the second. The difference is central and invisible in the shape, and it is uniformly distributed over the 64 diagonal translations. The carrier is V = (GF(2)⁶)², with Diag = {(w, w)} the diagonal subgroup and σ the face exchange. The transgression δ(t) = t ⊕ σ(t) sends t = (a, c) to (a ⊕ c, a ⊕ c), so its image and kernel are both Diag and it descends to an isomorphism V/Diag → Diag of rank six [9]. The space of shape changes and the space of records are canonically isomorphic. The same six-bit quantity is a change of configuration or the record left when that change closes.

Charges fall into Hamming shells by the number of set bits of the six-bit value. Across all pairs of instructions

```
count(shell k) = 1024 · C(6, k),   k = 0, ..., 6
```

The difference of two independent uniform instruction increments is uniform on the 64 shapes, so a closed route read as geometry and a meeting of two lineages read as history obey one counting law. The two end shells are where the fibre step vanishes for half of the instructions, and the five interior shells are where every instruction moves it. The Wright-weighted return through one state is 33/8192, the expected discounted number of closed paths, with the weight halving at each generation [7].

The pedigree has three scales: two byte steps mix a lineage over the carrier [7], sharing of positions begins near depth six, where 2^g reaches the square root of 4096 [7], and two lineages meet slowly, on the scale of the state count [7]. A record is informative because the first scale is short, the second is the birthday scale, and the third is of order the state count.

## 7. Gravity

Gravity is the preservation of a recoverable relation to a common origin. The gravitational action is a sum of deficit angles in the manner of Regge, and on the carrier the deficit is the central translation of a closed path that fails to return. The aperture geometry fixes the closure ratio and the residual opening:

```
ρ = δ_BU / m_a = 0.979300454497
Δ = 1 − ρ = 0.020699545503
```

The closure ratio is the fraction of the aperture amplitude filled by the loop angle, and the residual opening is the part left open [8, 10]. The loop angle is δ_BU = 4·arctan(k(π/4)·k(m_a)) with k(β) = β/(1 + √(1 − β²)) and m_a = 1/(2√(2π)), and the solid angle and the aperture are bound by Q_G·m_a² = 1/2.

The refractive depth is the Regge sum over the carrier, with the aperture weighting:

```
τ_G = 4096 · Δ · ρ^5 · (1 − 4ρΔ²)
```

Here 4096 counts the configurations, Δ is the opening that lets a charge register, and ρ^5 is the transmission through the five moving shells. The bracket is the K4 correction of the four-stage cycle [8], so its coefficient 4 counts the four stages. The weak-field coupling is the carrier coupling G_kernel = π/6 transmitted through that depth, with the electroweak anchor v = 246.22 GeV setting the scale. Against the measured coupling the residual is +2.99 parts per million, and the CODATA uncertainty on G is about 22 ppm [8]. The full Regge derivation of this sum is in [8]; here it is read as the depth accumulated by the charges that the pedigree counts.

Through a closed surface the same charge sum becomes a flux, whose quantum is the complete solid angle:

```
Q_G = G_kernel · D = 4π
```

D = 24 is the depth-four displacement invariant, the number of independent single-step displacements in the four-stage cycle, and it equals 196608/(2·4096). The solid angle turns a count of closed loops into a field through an enclosing surface, which is the step at which the discrete population of charges becomes a continuous field. The 4π here is the solid angle of a closed surface, so it normalizes the flux at every scale.

The binomial profile of section 6 appears here as the weighting of the depth. The gravitational weighting uses the same six bits with the aperture factors, and the pedigree weighting uses the Wright discount. Both sums run over one binomial support, and each is exact in its own analysis.

## 8. The Shell

The two static shapes are the turning points of the Z2 excursion, the complement horizon and the equality horizon. The shape projection π sends the 4096 states to the 64 shapes by (u, v) ↦ u ⊕ v. Its differential is the fibre velocity χ ⊕ ε_a, which vanishes at χ = 0 and χ = 0x3f. At those shapes 128 of the 256 instructions leave the fibre static, the fibre direction becomes tangent to the base, and the projection stops being a submersion. In the language of Lagrangian maps, the two end shapes are the caustic of the shape fibration: the critical value set, where the projection to the shape base has rank one against rank two on the 62 interior shapes. The fold is a pair of points, so the base carries no caustic curve: the shell is read in the depth coordinate, and the two end shapes are the only places where the projection degenerates.

At the shell the dynamics has a mirror. Complementing one face and fixing the other is an involution R, and an instruction S commutes with it up to the diagonal gauge, S ∘ R = R ∘ S ⊕ Diag(0x3f). Since Diag is the gauge group, the shape dynamics is exactly reflection-symmetric under χ ↦ χ ⊕ 0x3f, and the two horizons are the mirror pair. Along the Z2 cycle the shape increments of a micro-reference are palindromic, m, 0x3f ⊕ m, 0x3f ⊕ m, m, so the return leg retraces the outgoing shapes: χ, χ ⊕ m, χ ⊕ 0x3f, χ ⊕ m, χ. The return carries a displaced record. The fibre shift between the legs is the diagonal Diag(m) for micro-reference m, the two halves of the cycle differ by Diag(0x3f), and the full cycle closes with the identity. The image returns displaced by a gauge element, the discrete form of a delayed reflection. The eight-byte cycle is the square of a four-byte word, W₂ followed by W₂', for all 64 micro-references [8]. An interrupted cycle keeps the residue of one pass, Diag(0x3f) with the shape unchanged, and that residue is the carrier's memory [8].

Carrier arithmetic gives the transport measure, and the two faces of the conversion zone are read in gyration units. The Z2 holonomy cycle is eight byte steps with depth τ_cycle = 0.021256806515 [8], so one step carries τ_cycle/8, and the transport measure is the exact rational

```
τ_cycle/Δ = 7591/7392
          = 4·Σ_{k=1..5} C(6,k)³ / (64·Σ_{k=0..6} C(6,k)²)
          = 4·15182 / (64·924)
          = 60728/59136
          = 1.026920995671
```

A gyration unit is one byte step of the carrier, and in the solar calibration one byte step is one light-year, the distance light travels in one Julian year. The depth accumulated in d steps is (τ_cycle/8)·d, and the aperture opens where that depth reaches Δ, at d = 8Δ/τ_cycle = 59136/7591 = 7.7902779607 steps, which is 7392/7591 = 0.9737847451 of one Z2 cycle. The other face is the equality horizon, where the depth-four half-word W₂, the two-byte word of families 00 and 01 [8], has completed its two-step involution and cancelled all six chirality components. The conversion zone between the faces runs from 2.000 to 7.790 steps, with width 43954/7591 = 5.7902779607. The aperture fixes the spacing of the ruler, and the length per tick is the observer's cycle. Distance is then proportional to the ruler position, and each redshift form of [8] gives a power law for the expansion rate: H ∝ 1+z from the ruler ratio, H ∝ (1+z)² from the optical form, and H ∝ (1+z)³ from the metric form. The selection among them is the open step, and the cosmological reading of the shell is a lead from [13].

The aperture also counts redshift. The ruler coordinate of a photon is n(z) = ln(1+z)/(Δ ln2), so 1+z = 2^(nΔ): one aperture doubles the factor, and the z = 1 landmark sits at n = 1/Δ [14]. Because the shell structure is periodic in that coordinate, a coupling tied to the shell inherits a modulation of period Δ. For the fine-structure constant the predicted fractional amplitude is about 4.8 × 10⁻⁴, with seven sub-cycles per period from the seven shells [8]. A map from the shell to the microwave sky is not constructed here.

In the solar calibration the equality horizon sits at 126,482 AU and the aperture at 492,666 AU, which are calibration readings and not density claims. The Oort cloud extends from about 2,000 to 200,000 AU, so the equality horizon falls inside it and the aperture lies beyond it, and no density edge is expected at either face. The conversion zone spans 366,183 AU, and it is where the reading of the medium changes from spatial extension to temporal depth. A galactic reading needs a disk map from orbit labels to present positions, whose fold is a spiral arm. The shape base is a six-bit cube with no circle, so the carrier's fold stays at the horizons.

Space becomes time through the conversion zone. Inside it gyration extends space: the rotational modes act on the forward pass, and the translational modes act on the reverse pass, where extension turns into time. At the end shapes the base coordinate no longer separates the fibre, so the continuation is carried by the fibre, and a spatial description of it is a sequence of expanding shells. Apparent expansion is temporal depth misread as distance [13]. In the static reading the depth of a source does not change with observation time, so the predicted drift is zero, and a measured drift would falsify that reading. The drift does not separate the readings of the redshift, which the stretch exponent does.

Source and observer are the two faces of one relation. The Sun is the source face and the Earth the observer face, since the orbital cycle that fixes the gyration unit is the Earth's. The year and the light-year are one closure cycle read as time and as radius, and the Earth is the observational phase-centre in the operational sense that its cycle is the one measured. The angular quantum is the same at every scale, since 4π is the solid angle of a closed surface.

## 9. The Scale Ladder

Distance from the electroweak anchor is measured in units of the residual opening. The ruler coordinate of an excitation of energy E is

```
n(E) = log2(v / E) / Δ
```

one tick per residual opening. The electroweak masses sit on this coordinate, and the ruler that places them is the same Δ that weights the gravitational depth and measures the shell depth of section 8. The coefficients of the placements are fixed rationals drawn from the shell multiplicities of the carrier [11, 14].

The W and Z bosons give one placement. For m_W = 80.379 and m_Z = 91.1876 GeV their coordinates are 78.0238 and 69.2304 ticks, a separation of 8.7934 ticks. The spacing Δ is fixed from the loop angle before either mass enters, so the separation in ticks is the measured mass ratio read against that spacing. The kernel aperture Δ_* is the D³ fixed point of the byte-aperture self-consistency equation [14], and with the same pair the W/Z ratio recovers it to 7.9 × 10⁻¹⁰ [12, 14].

At the nuclear scale the same ruler applies. Nuclear binding energies and isomeric excitations receive a coordinate on it, and the nuclear grammar uses Δ as its unit. The Trestleboard analysis gives coordinates for the magic numbers, the Coulomb barriers and the Th-229m isomer on this ruler with every nuclear parameter fixed [12]. The ruler is one object from the electroweak scale to the nuclear scale.

## 10. The Calibration Ladder

The ratios of this construction are dimensionless, and a unit enters only through a cycle. One gyration unit is the distance light travels in the observer's orbital period, so each cycle carries the same shell at its own scale:

```
cycle           period         one step      equality horizon   aperture
Earth rotation  1 day          173.1 AU      346.3 AU           1,348.8 AU
lunar orbit     27.32 days     4,730.6 AU    9,461.2 AU         36,852.7 AU
Earth orbit     1 year         63,241.1 AU   126,482 AU         492,666 AU
solar galactic  about 230 Myr  230 Mly       460 Mly            1.79 Gly
```

The same ratios appear at every rung, and no rung is privileged: the observer's cycle fixes which one is read. The galactic acceleration scale is the horizon acceleration per full turn, a0 = cH0/(2π) = 1.0401 × 10⁻¹⁰ m/s² for H0 = 67.27 km/s/Mpc, against the SPARC value 1.20 × 10⁻¹⁰ m/s² [17]. The bare horizon value falls 15 percent short, and that difference is the open part of the galactic reading.

## 11. The Result

Exchanging two faces on a finite relational carrier produces a skew product: the shape advances by the instruction alone, and the hidden coordinate integrates the shape. The step vanishes at exactly two shapes, which bound the motion and reappear as the bounds of the gravitational interval; the shell is the conversion zone between the equality horizon and the aperture crossing. The same exchange leaves a central residue when two histories meet, and the binomial law of that residue weights the gravitational depth. The shell returns the motion as a mirror displaced by gauge, and one accumulation law ties the redshift of a photon to the stretch of a clock. The mechanism is exact on the carrier.

## References

1. Mach, E. The Science of Mechanics (1883/1893).
2. Barbour, J. B., and Bertotti, B. "Mach's principle and the structure of dynamical theories." Proceedings of the Royal Society A 382 (1982): 295.
3. Barbour, J. The End of Time. Oxford University Press (1999).
4. Gomes, H., Gryb, S., and Koslowski, T. "Einstein gravity as a 3D conformally invariant theory." Classical and Quantum Gravity 28 (2011): 045005.
5. Barbour, J., Koslowski, T., and Mercati, F. Arrow of time in shape dynamics.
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
