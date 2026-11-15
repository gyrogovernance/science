# Pedigree Collapse on a Finite Carrier

Internal working notes. Not a public Finding.

-----

## 1. Ancestry on a finite carrier

The framework derives its structure from a single requirement, the preservation of ancestry under recursive operations. Traceability means that an operational moment can be reconstructed from the public sequence of operations and the transition law. Identity asks that the origin of every state remain recoverable. Individuality asks that operations continue to produce distinguishable outcomes. Gravity is defined as the universal principle of balance that establishes freedom of identity and individuality through preservation of ancestry. Holonomy is the residual transformation that records which route was taken when a system returns to its starting point. Between those two treatments one question has remained without a dedicated answer. What do these requirements do to a population of states that evolves over many generations on a finite carrier?

The answer is that they force a specific, well-structured phenomenon. On a finite state space the number of histories grows without bound while the number of states does not, so distinct histories must eventually share ancestors. Demography knows this phenomenon as pedigree collapse. The claim developed here is that pedigree collapse is not an analogy imported from demography. It is the necessary consequence of the five modal conditions when they act on an ensemble of lineages rather than on a single configuration. Its constants are derivable from the same conditions that produce the rest of the framework, and two results follow that are not present in the static geometry alone. The first is a set of dynamical constants, time scales measured in generations rather than angles measured in radians. The second is a production mechanism for the loops whose residues appear in holonomy and gravity.

Forward reachability under restricted alphabets and backward ancestry under pedigrees are two faces of one finite-capacity invariant. Percolation states the forward face as product geometry of surviving transport rank. Pedigree collapse states the backward face as coalescence, support saturation, and reconstructible ancestry.

-----

## 2. The five conditions on an ensemble of lineages

The foundational conditions are five modal forms arranged as a palindrome. The common source assumption asserts an oriented origin. The unity and opposition lemmas assert that route order is contingent but that reordered routes remain comparable. The balance propositions assert that the observable configuration closes while its ancestry remains recoverable.

| Condition | Modal form | Content for lineages |
| --- | --- | --- |
| CS | S → ([R]S ↔ S ∧ ¬([L]S ↔ S)) | Oriented common origin. Chirality of descent. Minimal oriented seed is a triple. |
| UNA | S → ¬□([L][R]S ↔ [R][L]S) | Route order remains contingent. Multiplicity survives shared endpoints. |
| ONA | S → ¬□¬([L][R]S ↔ [R][L]S) | Lineages remain comparable. Meetings are allowed, not forced. |
| BU-Egress | S → □([L][R][L][R]S ↔ [R][L][R][L]S) | Forward growth closes on a finite carrier. |
| BU-Ingress | S → (□B → (CS ∧ UNA ∧ ONA)) | Backward reconstruction recovers prior structure from the closed record. |

The usual application of this palindrome is the transport of a single configuration. Balance egress closes the configuration forward, and balance ingress reconstructs its ancestry backward. The same conditions applied to an ensemble of lineages give each condition a generational meaning.

**Oriented origin.** A descent relation carries an orientation relative to its source. Orientation is chirality, and chirality requires three reference points, because two points admit no cyclic order and hence nothing to orient. The minimal oriented branching structure is therefore the triple of two parents and one child, where the two parent slots are distinguished only by the orientation they induce on the triple. On the kernel this minimality is exact. Oriented triangles number zero on two points, two on three points, and eight on four points. Energy Scales already states that chirality requires a minimum of three reference points. The open question is whether that triple is a gyrotriangle, which would fuse chirality necessity and branching necessity into one geometric axiom.

**Contingency of route order.** If every reordering of steps led to the same endpoint, routes would carry no information and individuality would die at depth two. Contingency states that order matters, and its finite measure is the rank of the set of commutator-induced displacements. When that rank is full, every state of the carrier is reachable as an order-dependent displacement, so two routes between the same endpoints are distinguishable histories almost everywhere. On the kernel the swapped-word translations at depth one span the full twelve-dimensional state space.

**Comparability with generic residue.** If reordering never preserved anything, lineages would be incomparable and no meeting could be recognized. Comparability states that reordered routes can agree without being forced to agree. On the kernel every ordered pair of bytes closes a loop from some state, every start state admits exactly sixteen closing words, and only one byte in two hundred fifty-six closes with zero residue. Meetings are therefore uniformly available, and almost every meeting leaves a residue.

**Forward closure.** A population growing on N states with k parent slots per node produces k^g ancestral routes at generation depth g against at most N distinct ancestors. Collision is arithmetic necessity once k^g > N, which occurs at depth log_k N.

**Backward reconstruction.** If the step law is invertible, the collapsed record remains legible. The set of distinct ancestors at any depth is recoverable exactly, while the number of pedigrees consistent with one coalesced support grows as 2^(g·k·(k−1)), independently of N. Reconstruction recovers who the ancestors were and cannot recover in how many ways they were reached.

Under this application the palindrome states something new. Forward growth and backward reconstruction are one process run in opposite directions on an ensemble of lineages.

-----

## 3. The forcing theorem

The five conditions assemble into a single statement.

**Theorem (forcing of collapse).** Let a population evolve on a finite carrier of N states with branching number k ≥ 2, an oriented origin, contingent route order, and comparable lineages. Then pedigree collapse occurs with probability one, at depth scale log_k N. If the step law is invertible, the collapsed structure remains exactly reconstructible at the level of ancestor support, with route multiplicity growing as 2^(g·k·(k−1)).

The proof is a composition of elementary facts. Pigeonhole forces collisions past depth log_k N. Independent meeting opportunities give a per-generation collision probability of 1/N and a geometric waiting time with mean N. Contingency guarantees that routes sharing endpoints remain distinguishable, so collapse identifies ancestors without identifying histories. Comparability guarantees that meetings are recognizable. Invertibility converts the collapsed configuration into an exact record of its support. Nothing in the argument depends on the specific carrier, which is why the same constants appear in human demography and in the kernel.

On the executable kernel the same chain is verified step by step. Rest-state chirality is preserved under the realizable horizon gates, and oriented triangles appear first at three points. Depth-one swapped-word translations span all 4096 states. All 65536 depth-one swapped word pairs close a loop from some state, with exactly sixteen closing words per start state and palindrome closures at measure 1/256. Binary lineages collide at rate 1/N per generation, with stationary collision mass 2/(N+1) and support saturation at log_2 N = 12. Shared-byte maps keep distinct states distinct, support recovery has ratio 1, and route multiplicity grows as stated.

-----

## 4. Constructions and scales on the kernel

Three constructions must not be confused.

1. A **word cone** enumerates all byte histories. Every byte is a bijection. Repeated endpoints mean many histories share one endpoint.
2. A **shared-byte map** applies the same permutation to all lineages. Full state distinctions are preserved even when a coarse observation merges them.
3. A **parent map** assigns each state and generation its own parent byte. Repeated visits reuse that parent, so lineages stay joined. Two parent maps per generation make a binary pedigree.

Exact meeting predictions follow from the affine inverse rule x ↦ S·x + t, where S swaps the two coordinates and t is uniform on a binary subspace H. Restricted alphabets of transport rank r live on carriers of size 2^(2r+1) for r < 6 and 4096 for r = 6, giving the ladder 2, 8, 32, 128, 512, 2048, 4096. That ladder is the affine difference-orbit size including the boundary bit. It is related to, but not identical with, the percolation reachability sizes (2^r)^2 for fiber-complete restrictions. Both are square-root style holography on the same bipartite carrier, obtained by different constructions.

Binary branching depths on N = 4096 line up with the stage depths already used elsewhere. Depth 2^2 = 4 sits at the early CS scale. Depth 2^6 = 64 sits at the UNA birthday and shell scale. Depth 2^12 = 4096 is binary saturation. The classical identical-ancestors depth is approximately 1.77 log_2 N ≈ 22. Byte dynamics saturate the carrier already at depth two. Binary pedigrees saturate later. Alphabet resolution and sexual-style pedigrees are therefore distinct clocks on one carrier.

The dual balance forces a palindrome of stages, and the finite realization is an eight-bit input unit transcribed against archetype 0xAA. The carrier itself is bipartite, with a present face and a record face. That bipartition is already a minimal two-sided ancestry structure.

-----

## 5. Two time scales of the finite carrier

Applied to lineages on a finite carrier, the five conditions determine two characteristic times.

The first is the **saturation time** log_2 N, the depth at which the ancestor support of a binary pedigree exhausts the carrier. The second is the **universal ancestry time**, the depth at which essentially every state is an ancestor of every descendant. For random binary mixing this depth is α log_2 N with α ≈ 1.77, a universal constant of the mixing process that does not depend on the kernel. Between the two scales lies the regime in which collapse is total but ancestry is not yet universal, and it is in this regime that loop structure accumulates.

On the kernel, where N = 4096, the saturation time is twelve generations and the universal ancestry time is approximately twenty-two. The exact mean first-meeting time of two lineages under the kernel affine step law is

E[T] = N + (N−M)M / ((N−1)J),

which at full rank M = 64 and J = 16 evaluates to 16900096 / 4095 ≈ 4127.007570 generations. The stationary probability that two coexisting lineages occupy the same state is 2/(N+1). At large depth the ancestor support converges to a fixed fraction of approximately 0.7968 of the carrier, and the effective ancestor count converges to (N+1)/2.

Observation at one time yields three resolutions of the same capacity fact. Two lineages collide in state with probability 1/4096, in chirality with probability 1/64, and in shell with probability 924/4096. The thermal shell partition identity is Z(λ) = 64(1+λ)^6.

These are the first dynamical constants of the carrier. Every invariant previously derived for it is static, an angle, a rank, or a census. Characteristic times are invariants of a different kind, derived from the same conditions rather than from a fitted dynamics.

-----

## 6. Coalescence manufactures holonomy

An uncollapsed pedigree is a tree. A tree contains exactly one route between any two of its nodes, so it contains no loop and offers nothing for a loop operator to measure. Collapse is the event that creates the first loop, two distinct routes from one shared ancestor to one descendant, and every further coalescence creates another. A growing lineage system on a finite carrier is therefore a loop production process, and its production rate is known. Each pair of lineages coalesces with probability 1/N per generation.

On the kernel each such loop is a plaquette, and the plaquette content is computable exactly. Traversing the loop and comparing the two routes yields a commutator, and every such commutator is a diagonal central translation

K(a,b) = (d,d),   d = q(a) ⊕ q(b),

an element of the center of the engine group G = (GF(2)^6 × GF(2)^6) ⋊ C₂. That object is the finite holonomy of the carrier, its path memory. The parental-route form of the identity is the theorem `HQVM.parental_route_commutator_eq_translateBoth`. A coalescence thus manufactures a quantum of path memory where the tree had none.

In the gravity construction every plaquette of the finite carrier carries δ_BU of Regge deficit, mass is identified with accumulated ancestry structure, and inertia is identified with the invariance of that structure under motion. Coalescence is the microscopic process behind those identifications. Ancestry accumulates through coalescence. Each coalescence deposits one plaquette of central holonomy. The coalescence density along a line of descent is a candidate discrete form of the accumulated ancestry that enters the Regge sum as curvature. Whether the Regge sum over a collapsing pedigree reproduces the refractive depth that fixes the gravitational coupling remains to be computed.

The classical demographer's measure of accumulated loop content is Wright's implex,

F = Σ_c (1/2)^(n₁ + n₂ + 1),

a discounted sum over the loops of one pedigree, indexed by common ancestors c. The implex is therefore the natural pedigree-scale analogue of an accumulated deficit angle. A first probe on a toy pedigree gives F = 3/16, against which the dual-pole loop residual δ_BU = 4 arctan(k(π/4)·k(m_a)) = 0.1953421782576621 yields the ratio F/δ_BU ≈ 0.9599. This is one pedigree and one number. It identifies the question that a systematic implex suite on kernel pedigrees would answer, namely whether the discrete loop sum stands in a definite ratio to the continuum loop residual.

-----

## 7. The orientation of a loop

A plaquette has two independent attributes. Its content is the central translation described above. Its orientation is the order in which the two routes are traversed, maternal first or paternal first. The kernel possesses a distinguished order-two, non-central operation that exchanges the two carrier faces,

σ : (u,v) ↦ (v ⊕ τu, u ⊕ τv),

which is the finite gyration component, the odd-parity half of every byte word. The parental swap shares the algebraic signature of σ, since it is an order-two face-exchanging operation, but signature alone does not establish identity. The precise question is whether swapping the maternal and paternal routes from a coalescent state to a child acts on the carrier as σ acts. The proof route is explicit. Express the two parental routes as byte words, exchange them, and compare the resulting action against (u,v) ↦ (v ⊕ τu, u ⊕ τv) pointwise on the carrier.

On the genomic carrier a strand and its reverse complement occupy opposite chirality poles, and the second strand is the conjugate record required for ancestry reconstruction, with temporality at the gene scale residing in path ordering and reconstructible genealogy. A maternal and a paternal route have exactly this shape, two conjugate records of one ancestry related by an order-two exchange. Asking whether the parental swap equals σ on the kernel is the same question as asking whether reverse complement realizes the finite gyration component on the genomic carrier. A single kernel computation would answer both.

In the continuum the same question has a settled form. Gyrocommutativity exchanges the order of a sum at the price of a gyration, u ⊕ v = gyr[u,v](v ⊕ u), and the gyrovector machinery in `experiments/stages/` implements this exchange together with the associated holonomy and coaddition measurements. That machinery has not yet been applied to parental route order or to coalescence events. Applying it converts the comparison of this section into measurement.

The continuous modal stages already have established gyrogroup realizations. CS is left gyroassociativity only. UNA is gyrocommutativity. ONA is bi-gyroassociativity. BU-Egress sends gyration to the identity with coaddition commutative and associative, and admits a unique gyrotriangle closure at (π/2, π/4, π/4). BU-Ingress retains the residual loop operator. The modal operators [L] and [R] are gyration operations. Continuously they are left and right Thomas-Wigner rotations. Finitely they are odd-word face exchange. What remains open is whether parental route order and coalescence realize those same operations on pedigrees.

-----

## 8. Relations to holonomy, gravity, units, and related work

**Holonomy.** The magnitude of path memory is fixed at the balance stage while its orientation is transported by the surrounding stages, and palindromic traversal conjugates the holonomy, preserving its angle while steering its axis. That treatment presupposes loops. Pedigree collapse is the process by which loops come to exist, at a rate of one per N lineage-pair generations, so that path memory in a population is not a static property but an accumulating one with a computable accumulation law.

**Gravity.** Gravity is defined through the preservation of ancestry and takes curvature to be plaquette holonomy accumulated into a Regge action. Pedigree collapse supplies genealogical ancestry in the literal sense, and coalescence as the mechanism by which that ancestry accumulates. Egress as closure of the observable configuration and ingress as recovery of its ancestry are the same pair as forward mixing and backward reconstruction of lineages.

**Units.** Observation is possible because the residual aperture is positive. The three collision rates of section 5, together with the affine rank ladder that interpolates the exact meeting-time formula, are the observation budget of a finite carrier in its purest form.

**Gyroscopic multiplication.** The lemon billiard at shape parameter B = 0.1953 possesses a uniquely balanced mixed phase space, agreeing with δ_BU to four significant figures. A pedigree lives on the same axis between integrability and mixing. The uncollapsed tree is the integrable limit, a system with zero loops, and the fully collapsed population is the mixed limit. The implex measures where a given pedigree lies between the two. The nearness of F/δ_BU to unity in the toy probe raises the possibility that the balance point of genealogical mixing and the balance point of the lemon billiard are one number.

**Percolation and neighboring genealogy work.** Pedigree collapse belongs structurally beside percolation as a finite-carrier ancestry chapter, the backward dual of forward reachability. Genomics and Moments Fiat share vocabulary of genealogy openings and receipt-frame archives. They do not yet share a theorem linking those openings to pedigree implex on the carrier.

-----

## 9. Exact, sampled, and open

**Exact on the living certificate and Lean module.**

- Rest state (0, ε) is fixed under the byte-realizable horizon gates S and C. Gates permute chirality content. Gate F is the complement action. It is not single-byte realizable, has no fixed point on the carrier, and is even-word realizable by a q=63 palindrome.
- Oriented triangles number 0, 2, and 8 at 2, 3, and 4 points.
- Depth-one swapped-word translations span all 4096 states at rank 12 of 12.
- All 65536 depth-one swapped word pairs close a loop from some state. Each start state admits exactly 16 closing words. Palindrome closures are exactly 1/256 of loop hits.
- Two independent lineages collide with probability 1/N per generation. Stationary binary collision is 2/(N+1). Occupancy saturates at log_2 N = 12.
- Ingress support recovery has ratio 1. Route multiplicity has lower bound 2^(g·k·(k−1)), independent of N.
- Full alphabet word cones. Depth one has 128 endpoints with multiplicity 2. Depth at least two saturates 4096 with uniform endpoint entropy 12 bits.
- Affine carriers and first-meeting means for ranks 0 through 6, including the full-rank mean 16900096/4095.
- Shared-byte maps keep distinct full states distinct for every history.
- Observation collisions at one time. State 1/4096, chirality 1/64, shell 924/4096.
- Thermal shell partition Z(λ) = 64(1+λ)^6.
- Parental-route commutator equals `translateBoth` of q(a) ⊕ q(b), the central holonomy defect.

**Sampled.**

- Rank-wise first-meeting curves track the exact survival means within sampling error.
- Kernel and uniform-parent pedigree support, effective-ancestor, and collision tables through 24 generations.
- Late-generation support fraction near 0.80, against the stated fixed point ≈ 0.7968. Effective ancestors near (N+1)/2.

**Open.**

1. Whether the parental route swap acts on the carrier as the face exchange σ, which is also the question whether reverse complement realizes the finite gyration component on the genomic carrier.
2. Whether continuous gyrovector machinery applied to maternal and paternal route order and to coalescence events reproduces the finite commutator structure measured on the kernel.
3. Whether a systematic suite of implex, kinship, and coefficient-of-relationship computations on kernel pedigrees reveals a definite ratio between the discrete loop sum F and the continuum residual δ_BU, and whether that ratio connects to the lemon billiard balance point.
4. Whether the minimal oriented triple of two parents and one child is a gyrotriangle.
5. Whether one byte realizes one [L][R] modal step, which would make depth-two byte uniformization the finite image of depth-four closure.
6. Whether the three observation collision rates admit a unified statement as resolutions of one finite-capacity fact.
7. Whether the Regge sum over a collapsing pedigree reproduces the refractive depth that fixes the gravitational coupling.
8. Whether the classical identical-ancestors depth ≈ 22 has an interpretation in the modal stages beyond ONA saturation at depth 12.
9. Whether Genomics and Moments Fiat genealogy vocabulary can be linked by theorem to pedigree implex on the carrier.

-----

## 10. Related files

Executable material under `experiments/`.

- `cgm_pedigree_collapse_analysis_common.py`
- `cgm_pedigree_collapse_analysis_1.py` (meetings, pedigrees, affine laws)
- `cgm_pedigree_collapse_analysis_2.py` (modal certificates P1-P6 and bridges B1-B4)
- `cgm_pedigree_collapse_analysis_run.py`
- `cgm_pedigree_collapse_analysis_results.txt`

Formal material under `experiments_lean/`.

- `cgm_pedigree_collapse_analysis.lean`, claim `PC-MODAL-KERNEL`

Default run. Seed 7, 4000 pair trials, horizon 20000, 64 pedigree trials, 24 generations.

Neighbor experiments, not pedigree collapse itself. `hqvm_percolation_analysis_*`, `hqvm_moments_fiat_analysis_*`, `hqvm_cgm_genomics_*`, `cgm_axiomatization_analysis.py`, and the stage scripts under `experiments/stages/`.

Foundation sources for the ancestry and gyrogroup vocabulary used above. `docs/CGM_Logic.md`, `docs/CGM_Program.md`, `docs/Findings/Analysis_Axiomatization.md`, `docs/Findings/Analysis_Energy_Scales.md`, `docs/Findings/Analysis_Holonomy.md`, `docs/Findings/Analysis_Gravity.md`, `docs/Findings/Analysis_CGM_Units.md`, `docs/Findings/Analysis_CGM_Constants.md`, `docs/Findings/Analysis_Gyroscopic_Multiplication.md`, `docs/Findings/Analysis_hQVM_CGM_Group_Theory.md`, `docs/Findings/Analysis_hQVM_Percolation.md`, `docs/Findings/Analysis_hQVM_CGM_Genomics.md`, `docs/Findings/Analysis_hQVM_Moments_Fiat.md`, and `docs/Findings/Analysis_hQVM_CGM_Allometry.md`.
