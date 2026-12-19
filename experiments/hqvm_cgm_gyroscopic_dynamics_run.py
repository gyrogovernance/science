#!/usr/bin/env python3
"""Gyroscopic Dynamics runner — combines part 1 and part 2 probes into one run.

This is the entry point for new work on c and h derivation. It imports all
probe functions from hqvm_cgm_gyroscopic_dynamics_1 and hqvm_cgm_gyroscopic_dynamics_2
and runs them together, writing a single results file.

Run:
  python experiments/hqvm_cgm_gyroscopic_dynamics_run.py
Output:
  experiments/hqvm_cgm_gyroscopic_dynamics_results.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_EXP = Path(__file__).resolve().parent
_REPO_ROOT = _EXP.parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hqvm_cgm_gyroscopic_dynamics_1 import (  # noqa: E402
    probe_d0_structural,
    probe_best_matching_orientation_gauge,
    probe_fiber_after_chi_match,
    probe_chirality_alignment_cost,
    probe_skew_product,
    probe_delta_isomorphism,
    probe_flatness_and_holonomy,
    probe_path_integral,
    probe_diag_equivariance,
    probe_static_chirality,
    cite_owned as cite_owned_1,
    D, EPS, N_STATES, MASK, C_LIGHT, JULIAN_YEAR_S, LY_M, AU_M, AU_PER_LY,
    RESULTS_PATH as RESULTS_PATH_1,
    PEDIGREE_RESULTS as PEDIGREE_RESULTS_1,
    G_KERNEL as G_KERNEL_1,
    SHELL_D as SHELL_D_1,
    DELTA_BU as DELTA_BU_1,
    RHO as RHO_1,
    DELTA as DELTA_1,
)
from hqvm_cgm_gyroscopic_dynamics_2 import (  # noqa: E402
    probe_fold_rank,
    probe_gyration_unit,
    probe_shell_mirror,
    probe_mirror_quotient,
    probe_square_theorem,
    probe_dimension_scaling,
    probe_inert_bytes,
    comparison_notes,
    cite_owned as cite_owned_2,
)

RESULTS_PATH = Path(__file__).with_name("hqvm_cgm_gyroscopic_dynamics_results.txt")


def run(seed: int = 0) -> list[str]:
    lines: list[str] = []
    lines.append("Gyroscopic Dynamics probes (combined run)")
    lines.append(f"d={D} |Omega|={N_STATES}  seed={seed}")
    lines.append("")
    lines.extend(cite_owned_1())

    D0 = probe_d0_structural()
    lines.append("D0. STRUCTURAL DERIVATIONS (exhaustive on the carrier)")
    lines.append(
        f"  D0.1 every byte acts as T(t_b) o sigma: verified on all "
        f"{1 << (D + 2)} bytes x {N_STATES} states (translation part constant)"
    )
    lines.append(
        f"  D0.2 delta(t_b) = t_b^sigma t_b is diagonal: {D0['delta_diagonal']}; "
        f"equals q_word_d(b): {D0['delta_matches_q']}"
    )
    lines.append(
        f"  D0.3 distinct t_b = {D0['n_distinct_t']} (of {1 << (D + 2)} bytes), "
        f"GF(2)-rank = {D0['rank_t']}, sigma-stable = {D0['sigma_stable']}"
    )
    lines.append(
        "       T = {t_b} is a sigma-COSET of a rank-%d hyperplane, hence not closed: "
        "the alphabet's translation parts form no group" % D0['rank_t']
    )
    lines.append(
        f"       span(T u sigmaT) has rank {D0['rank_t_union']} => "
        f"G = <g_b> = W x| C2 has order {D0['g_order']}, "
        f"{D0['g_orbits']} orbit(s) on Omega"
    )
    lines.append(
        "       W is transitive, so G-orbits carry no chi information. The "
        "chi-carrying quotient is Omega/Diag:"
    )
    lines.append(
        f"       Diag = translateBoth(GF(2)^6): {D0['n_diag_orbits']} orbits of size "
        f"{D0['diag_orbit_sizes']}, chi constant on each: {D0['chi_const']}, "
        f"chi separates them: {D0['chi_separates']}"
    )
    lines.append(
        "  chi is fixed by Diag and by all of V, and Diag is inert; "
        "chi-changing directions are V/Diag"
    )
    lines.append(
        f"  D0.4 commutator [T(ta),T(tb)] against translateBoth(q(a)^q(b)): "
        f"{D0['commutator_mismatches']} mismatches / {D0['commutator_trials']} ordered pairs"
    )
    lines.append(
        f"  D0.5 alphabet -> chirality: {D0['n_shapes']} shapes, all 64 reached;"
    )
    lines.append(
        f"       bytes per shape = {D0['alpha_shape_mult']} (256 bytes / 64 shapes = 4-to-1); "
        f"translations per shape = {D0['trans_shape_mult']} (128 / 64 = 2-to-1); "
        f"states per shape = {D0['cover_multiplicity']} (4096 / 64 = 64-to-1)"
    )
    lines.append(
        f"       state weight profile = 64*C(6,k): {D0['weight_hist']} "
        f"(sums to {sum(D0['weight_hist'])}) = |Omega| * binomial(6,k)"
    )
    lines.append(
        f"       bytes with q_b = 0: {D0['ker_bytes']} (a GF(2) subspace: {D0['ker_closed']}) "
        f"-> {D0['ker_ts']} diagonal translations, all diagonal: {D0['ker_all_diagonal']}"
    )
    lines.append(
        "  => those bytes translate inside Diag: chi fixed, fibre permuted"
    )
    lines.append(
        f"  D0.6 word metric on Omega from rest: reachable {D0['reachable']}/{N_STATES}, "
        f"diameter {D0['diameter']}, distance hist {D0['dist_hist']}"
    )
    lines.append("")

    B = probe_best_matching_orientation_gauge()
    lines.append("B. Best matching under face + diagonal (orientation gauge)")
    lines.append(f"  ordered pairs={B['n_pairs']} (exhaustive)")
    lines.append(f"  mean raw chi Hamming={B['mean_raw_chi']:.6f}")
    lines.append(f"  mean best chi Hamming={B['mean_best_chi']:.6f}")
    lines.append(f"  reduction_ratio={B['reduction_ratio']:.6f}")
    lines.append(f"  frac exact={B['frac_exact']:.6f}")
    lines.append(
        f"  sigma strictly better on {B['frac_sigma_strict']:.6f} of pairs; "
        f"tied on {B['frac_sigma_tie']:.6f}"
    )
    lines.append(f"  chi hist={B['hist']}")
    lines.append(
        f"  chirality inert under this gauge: {B['chi_inert']}  "
        f"[Diag is identity on chi; sigma negates it, |neg chi| = |chi|]"
    )
    lines.append("")

    B2 = probe_fiber_after_chi_match()
    lines.append("B2. Fiber residual after the chirality-matching translation")
    lines.append(f"  ordered pairs={B2['n_pairs']} (exhaustive)")
    lines.append(f"  mean raw bit={B2['mean_raw_bit']:.6f}")
    lines.append(f"  mean bit after chi match={B2['mean_after_chi']:.6f}")
    lines.append(f"  mean offset weight |chi1^chi2|={B2['mean_offset_weight']:.6f}")
    lines.append(f"  frac exact fiber match={B2['frac_exact_fiber']:.6f}")
    lines.append(
        f"  closed form min_H |s1 ^ h.s2'| = 0: {B2['mismatches']} counterexamples"
    )
    lines.append("       (zero is forced: chi match makes the mismatch diagonal, and Diag "
        "is transitive on diagonals)")
    lines.append("")

    C = probe_chirality_alignment_cost()
    lines.append("B3. Chirality-alignment cost")
    lines.append(
        f"  chi-increments reachable in one byte: {C['n_chi_increments']}/{1 << D} "
        f"(all): {C['all']}"
    )
    lines.append(f"  Hamming weight profile of the shape offset: {C['weight_profile']}")
    lines.append(f"  mean shape offset = {C['mean_offset']:.6f}")
    lines.append(
        "       => any two shapes are one byte apart; the shape carrier is diameter 1"
    )
    lines.append("")

    lines.extend(comparison_notes())

    S = probe_skew_product()
    lines.append("D1. SKEW-PRODUCT STRUCTURE")
    lines.append(
        f"  in (chi,u) coordinates, exhaustive over {S['trials']} triples "
        f"(byte x chi x u):"
    )
    lines.append(
        f"    chi' = chi ^ q_b          : {S['bad_chi']} violations  "
        f"(no dependence on u)"
    )
    lines.append(
        f"    u'   = u ^ chi ^ eps_a    : {S['bad_u']} violations  "
        f"(fibre increment = chi ^ eps_a)"
    )
    lines.append(
        f"  eps_a in {[hex(x) for x in S['eps_a_vals']]}; |{{q_b}}| = {S['n_q_vals']}; "
        f"fibre increments per byte = {S['du_per_byte_counts']}, "
        f"global union = {S['du_global_count']} of {1 << D}"
    )
    lines.append(
        f"  du = chi ^ eps_a, so each byte realises EXACTLY the 64 increments of the "
        f"coset chi ^ eps_a: the alphabet is fibre-TRANSITIVE at every base point"
    )
    lines.append(
        "  => chi advances independently of u: base coordinate chi, fibre coordinate u"
    )
    lines.append(
        "  => fibre increment = chi ^ eps_a; zero only at chi = eps_a, "
        "i.e. chi = 0 and chi = 0x3f"
    )
    lines.append("")

    DL = probe_delta_isomorphism()
    lines.append("D2. Transgression is an ISOMORPHISM, and the extension SPLITS")
    lines.append(
        f"  delta(a,b) = a^b : image = Diag: {DL['im_is_diag']}; "
        f"kernel = Diag: {DL['ker_is_diag']}"
    )
    lines.append(
        f"  => delta : V/Diag -> Diag is an isomorphism of rank {DL['delta_rank']} "
        f"(SELF-DUAL: kernel = image = Diag)"
    )
    lines.append(
        f"  g = T(w,w) o sigma has order 2 (exhaustive {DL['split_trials']}: "
        f"{DL['split_bad']} violations), and sigma T(a,b) sigma = T(b,a) "
        f"({DL['conj_trials']} trials, {DL['conj_bad']} violations)"
    )
    lines.append(f"  => G = V x| C2 splits: {DL['split']}")
    lines.append("")

    F = probe_flatness_and_holonomy()
    lines.append("D3. Flatness and the holonomy group")
    lines.append(
        f"  chi-preserving words tested: {F['n_loops']}; fibre displacement at fixed "
        f"chi independent of u: {F['is_flat']} ({F['flat_fail']} failures over all "
        f"4096 states each)"
    )
    lines.append(
        "  => transport independent of u at fixed chi: connection is flat"
    )
    lines.append(
        f"  holonomy group of chi-blind words: |H| = {F['holonomy_size']}, "
        f"closed under XOR: {F['holonomy_closed']}, rank {F['holonomy_rank']}, "
        f"full fibre: {F['holonomy_full']}"
    )
    lines.append(
        "  => chi-blind words surject onto the fibre"
    )
    lines.append("")

    P = probe_path_integral()
    lines.append("D4. PATH-INTEGRAL: u is the integral of chi")
    lines.append(
        f"  u_final ^ u_0 depends only on the word and chi_0 (not on u_0): "
        f"{P['violations']} violations / {P['n_words']} random words"
    )
    lines.append(
        "  closed form: u_final^u_0 = [L odd ? chi_0 : 0] ^ (alternating sum of q_b) "
        "^ (parity of eps_a)"
    )
    lines.append("")

    EQ = probe_diag_equivariance()
    lines.append("D5a. Diag EQUIVARIANCE")
    lines.append(
        f"  step(u^w, v^w, b) = step(u, v, b) ^ (w, w): {EQ['equivariant']} "
        f"({EQ['bad']} failures / {EQ['trials']} checks)"
    )
    lines.append("")

    DT = probe_static_chirality()
    lines.append("D5b. STATIC FIBRE")
    lines.append(
        f"  du = chi ^ eps_a vanishes iff chi = eps_a; eps_a in {{0, {hex(MASK)}}}, "
        f"so static chirality values are {[hex(c) for c in DT['static_chis']]} "
        f"(count {DT['n_static_chis']} of {1 << D})"
    )
    lines.append(
        f"  bytes giving static fibre at chi = eps_a: {DT['max_bytes_per_chi']} of "
        f"{DT['n_bytes']}; exactly half = {DT['static_frac_is_half']}"
    )
    lines.append(
        f"  rest chi = {hex(DT['rest_chi'])} is a static end with "
        f"{DT['rest_static_bytes']}/{DT['n_bytes']} bytes static there; "
        f"chi = 0x3f is not preserved by a step (q_b != 0)"
    )
    lines.append("")

    I = probe_inert_bytes()
    lines.append("D5. STABILISER AND REST STATE")
    lines.append(
        f"  bytes changing NEITHER chi NOR u: {[hex(x) for x in I['inert']]}  "
        f"(count {I['n_inert']})"
    )
    lines.append(
        f"  rest_uv(D) = (u,v) = "
        f"({I['rest_uv'][0]}, {hex(I['rest_uv'][1])}) so chi_rest = "
        f"{hex(I['rest_chirality'])} (shell {I['rest_shell']}/{I['max_shell']})"
    )
    lines.append(
        f"  shell(chi) + shell(~chi) = {D} for every chi: {I['weight_profile_flat']}"
    )
    lines.append(
        f"  states of maximal shell: {I['max_shell_states']}"
    )
    lines.append("")

    DS = probe_dimension_scaling()
    lines.append("D6. DIMENSION SCALING, d = 2 .. 7")
    for r in DS["rows"]:
        lines.append(
            f"  d={r['d']}: |alphabet|={r['alphabet']}, |Omega|={r['n_states']}, "
            f"|H| at chi=0 = {r['holonomy']} (fibre {r['fibre']}, full={r['holonomy_full']}, "
            f"rank={r['holonomy_rank']}), byte-group orbits = {r['orbits']} "
            f"(transitive={r['transitive']})"
        )
    lines.append(
        "  => both properties hold at every d in 2..7: generic = " + str(DS['generic'])
    )
    lines.append(
        "  the coset property is a d=6 fact (at d=2 the translation set is a "
        "subspace); transitivity and full holonomy hold at every d"
    )
    lines.append("")

    SQ = probe_square_theorem()
    lines.append("D6b. FULL HOLONOMY VIA PALINDROME THEOREM")
    lines.append(
        "  cited Lean: palindrome_signature, palindrome_is_translation, "
        "palindrome_chirality_neutral, uniform_q_cover "
        "(HQVM, cgm_pedigree_collapse_analysis / hqvm_kernel_analysis)"
    )
    lines.append(
        f"  composition check q_b = mu ^ eps_a ^ eps_b: {SQ['all_hold']}"
    )
    for r in SQ["rows"]:
        lines.append(
            f"  d={r['d']}: q identity {r['q_identity_holds']}, "
            f"square is diagonal translation by q_b {r['square_theorem_holds']} "
            f"({r['square_checks']} checks), q surjective {r['q_surjective']}, "
            f"q multiplicities {r['q_multiplicities']}"
        )
    lines.append(
        "  the word (b,b) is chi-blind and displaces the fibre by exactly q_b; "
        "q surjects onto the base"
    )
    lines.append("")

    FR = probe_fold_rank()
    lines.append("D7. RANK DROP OF THE SHAPE PROJECTION")
    lines.append(
        f"  static shapes: {FR['static_chi']} "
        f"(count {FR['n_static_chi']}, two ends = {FR['rank_drops_at_two_ends']})"
    )
    lines.append(
        f"  static bytes at chi=0: {FR['static_bytes_at_zero']}/{FR['n_bytes']}; "
        f"at chi=MASK: {FR['static_bytes_at_mask']}/{FR['n_bytes']}"
    )
    lines.append(
        f"  static fraction is half the alphabet at each end: {FR['static_frac_is_half']}"
    )
    lines.append("")

    GU = probe_gyration_unit()
    lines.append("D8. THE TWO SHELL FACES IN BYTE STEPS")
    lines.append(
        f"  one gyration unit = one byte step = one light-year = {GU['ly_m']:.6f} m "
        f"(c = {C_LIGHT:.0f} m/s, Julian year = {JULIAN_YEAR_S:.0f} s)"
    )
    lines.append(
        f"  aperture crossing = {GU['egress_steps']:.10f} steps = "
        f"{GU['egress_cycles']:.10f} of a Z2 cycle = {GU['egress_au']:.0f} AU"
    )
    lines.append(
        f"  equality horizon (W2) = {GU['ingress_steps']:.10f} steps = "
        f"{GU['ingress_au']:.0f} AU"
    )
    lines.append(
        f"  conversion zone = {GU['conversion_zone_steps']:.10f} steps"
    )
    lines.append("")

    MR = probe_shell_mirror()
    lines.append("D9. SHELL MIRROR")
    lines.append(
        f"  R complements one face and fixes the other: involution {MR['involution_ok']}"
    )
    lines.append(
        f"  step(R(x), b) = R(step(x, b)) ^ Diag(MASK) over "
        f"{MR['equivariance_checks']} state-byte pairs: {MR['equivariance_ok']}"
    )
    lines.append(
        f"  Z2 cycle word is the square of a four-byte word: "
        f"{MR['cycle_words_are_squares']}/{MR['n_micro']}"
    )
    lines.append(
        f"  shape increments palindromic about the equality horizon: "
        f"{MR['palindrome']}/{MR['n_micro']}"
    )
    lines.append(
        f"  return leg is the outgoing leg shifted by Diag(m): "
        f"{MR['leg_shift_is_m']}/{MR['n_micro']}"
    )
    lines.append(
        f"  one pass leaves Diag(MASK): {MR['one_pass_residue_is_mask']}/{MR['n_micro']}; "
        f"two passes close: {MR['two_pass_closes']}/{MR['n_micro']}"
    )
    lines.append("")

    MQ = probe_mirror_quotient()
    lines.append("D10. MIRROR QUOTIENT OF THE SHAPE BASE")
    lines.append(
        f"  chi |-> chi ^ {hex(MASK)} fixes {MQ['n_fixed']} of {MQ['n_shapes']} "
        f"shapes; orbits of size {MQ['orbit_sizes']}; quotient of "
        f"{MQ['n_orbits']} elements"
    )
    lines.append(
        f"  the two horizons 0 and {hex(MASK)} lie in one orbit: "
        f"{MQ['horizons_one_orbit']}"
    )
    lines.append(
        f"  states per Hamming shell = {MQ['shell_counts']} = 64*C(6,k): "
        f"{MQ['shell_counts_binomial']} over {MQ['n_states']} states"
    )
    lines.append(
        f"  paired census 128*C(6,k) for k<3 and 64*C(6,3): "
        f"{MQ['paired_census']} = {MQ['census_sum']}, formula "
        f"{MQ['census_formula']}"
    )
    lines.append("")

    lines.append("DISCOVERY FLAGS")
    lines.append(f"  orientation_gauge_chi_inert={B['chi_inert']}")
    lines.append(f"  fiber_always_exact={B2['mismatches'] == 0}")
    lines.append(f"  byte_action_is_sigma_coset={D0['delta_matches_q']}")
    lines.append(f"  byte_translations_form_group={D0['sigma_stable']}")
    lines.append(f"  span_T_sigmaT_is_full={D0['rank_t_union'] == 2 * D}")
    lines.append(f"  group_is_transitive={D0['g_orbits'] == 1}")
    lines.append(f"  chi_lives_on_Omega_over_Diag={D0['n_diag_orbits'] == 1 << D}")
    lines.append(f"  commutator_matches_q_word={D0['commutator_mismatches'] == 0}")
    lines.append(f"  shape_diameter_is_one={C['all']}")
    lines.append(f"  chi_is_a_base_coordinate={S['bad_chi'] == 0}")
    lines.append(f"  fibre_increment_equals_chi_xor_eps_a={S['bad_u'] == 0}")
    lines.append(f"  transgression_is_isomorphism={DL['im_is_diag'] and DL['ker_is_diag']}")
    lines.append(f"  reflection_extension_splits={DL['split']}")
    lines.append(f"  bundle_is_flat={F['is_flat']}")
    lines.append(f"  holonomy_is_full_fibre={F['holonomy_full']}")
    lines.append(f"  fibre_is_path_integral_of_chi={P['holds']}")
    lines.append(f"  rest_state_has_maximal_shell={I['rest_chirality'] == MASK}")
    lines.append(f"  static_chirality_is_two_valued={DT['n_static_chis'] == 2}")
    lines.append(f"  diag_action_is_a_symmetry={EQ['equivariant']}")
    lines.append(f"  static_bytes_are_half_the_alphabet={DT['static_frac_is_half']}")
    lines.append(f"  transitivity_is_dimension_independent={all(r['transitive'] for r in DS['rows'])}")
    lines.append(f"  holonomy_full_is_dimension_independent={all(r['holonomy_full'] for r in DS['rows'])}")
    lines.append(f"  square_theorem_holds_at_every_d={SQ['all_hold']}")
    lines.append(f"  square_of_a_byte_is_chi_blind={all(r['square_theorem_holds'] for r in SQ['rows'])}")
    lines.append(f"  q_identity_holds_at_every_d={all(r['q_identity_holds'] for r in SQ['rows'])}")
    lines.append(f"  fold_rank_drops_at_two_ends={FR['rank_drops_at_two_ends'] and FR['static_frac_is_half']}")
    lines.append(f"  gyration_unit_is_byte_step={abs(GU['egress_steps'] - 59136.0 / 7591.0) < 1e-12 and GU['ingress_steps'] == 2.0}")
    lines.append(f"  shell_mirror_is_an_involution={MR['involution_ok']}")
    lines.append(f"  shell_mirror_commutes_up_to_gauge={MR['equivariance_ok']}")
    lines.append(f"  cycle_word_is_a_square={MR['cycle_words_are_squares'] == MR['n_micro']}")
    lines.append(f"  shape_increments_are_palindromic={MR['palindrome'] == MR['n_micro']}")
    lines.append(f"  return_leg_shift_is_diag_m={MR['leg_shift_is_m'] == MR['n_micro']}")
    lines.append(f"  one_pass_residue_is_diag_mask={MR['one_pass_residue_is_mask'] == MR['n_micro']}")
    lines.append(f"  two_pass_cycle_closes={MR['two_pass_closes'] == MR['n_micro']}")
    lines.append(
        f"  mirror_quotient_is_32_elements={MQ['n_orbits'] == 32 and MQ['n_fixed'] == 0 and MQ['horizons_one_orbit']}"
    )
    lines.append(
        f"  paired_shell_census_sums_to_4096={MQ['census_formula'] and MQ['shell_counts_binomial'] and MQ['census_sum'] == N_STATES}"
    )
    lines.append("")
    lines.append("END")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = p.parse_args()
    text = "\n".join(run(args.seed)) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()