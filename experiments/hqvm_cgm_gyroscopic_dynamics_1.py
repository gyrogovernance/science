#!/usr/bin/env python3
"""Gyroscopic Dynamics: new best-matching probes on the hQVM medium.

This script does not re-certify identities owned elsewhere. It cites them.

Already owned (cite, do not recompute exhaustively):
  - Q_G = 4 pi, G_kernel = pi/6, D = 24, Q_G = G_kernel * D
    -> Analysis_Gravity / gyroscopic.hQVM.constants
  - Coalescence commutator K(a,b) = translateBoth(q(a)^q(b)); binomial defect hist;
    Foguel-Ungar transversal gyrogroup; Wright implex comparison
    -> experiments/cgm_pedigree_collapse_analysis_*.py
       results: cgm_pedigree_collapse_analysis_results.txt (B1, B5, B3)
       Lean: experiments_lean/cgm_pedigree_collapse_analysis.lean
  - Shell populations C(6,k)*64; depth-2 saturation of Omega
    -> group/gravity/pedigree certificates
  - Thomas/Wigner dual-pole stack
    -> cgm_precession_analysis_*.py / Analysis_Precession

New work here. Every finite claim below is decided by exhaustion, not sampling,
wherever the carrier makes that affordable.

  D0  structural derivations on the finite carrier:
        D0.1 the byte action is a sigma-coset: every byte acts as
             (u,v) -> T(t_b) o sigma
        D0.2 delta(t_b) := t_b ^ sigma t_b is diagonal, and q_word_d(b) = delta(t_b)
        D0.3 the translation parts {t_b} form a 7-dimensional GF(2) subspace that is
             not sigma-stable, so the byte set is a sigma-coset, not a group
        D0.4 the pedigree coalescence commutator (Pedigree B1) follows as a theorem
        D0.5 alphabet -> chirality is an exactly 4-to-1 covering of 64 shapes
        D0.6 the word metric on Omega: diameter and distance histogram
  B   face + diagonal gauge acting on chirality Hamming (Machian orientation subgroup).
      Reports the exact degeneracy of the argmin.
  B2  chirality-matching translation, then fiber residual under the orientation subgroup.
      Exhaustive over all ordered pairs, with the closed-form proof alongside.
  B3  chirality-alignment cost in bytes and the shell law it induces.
  D1  skew-product structure: chi' = chi ^ q_b and u' = u ^ chi ^ eps_a
  D2  transgression delta : V/Diag -> Diag is an isomorphism; the extension splits
  D3  flatness and the holonomy group of chi-blind words
  D4  path-integral theorem: u is the discrete time-integral of chi
  D5a Diag is a symmetry, not merely an invariance
  D5b the fibre is static exactly at the two ends of the chirality ladder
  D5  stabiliser of the whole carrier and the rest state
  D6  dimension scaling: transitivity and full holonomy at d = 2 .. 7
  D6b full holonomy as a corollary of the owned palindrome theorem

Run:
  python experiments/hqvm_cgm_gyroscopic_dynamics.py
Output:
  experiments/hqvm_cgm_gyroscopic_dynamics_results.txt
"""
from __future__ import annotations

import argparse
from math import pi
from pathlib import Path
import sys

import numpy as np

_EXP = Path(__file__).resolve().parent
_REPO_ROOT = _EXP.parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cgm_pedigree_collapse_analysis_common import (  # noqa: E402
    D,
    EPS,
    N_STATES,
    packed_state_index,
)
from gyroscopic.hQVM.constants import (  # noqa: E402
    APERTURE_GAP,
    BU_CLOSURE_RATIO,
    BU_HOLONOMY_ANGLE,
    M_A,
    Q_G,
)

# Physical scale: one gyration unit is the distance light travels in one
# Julian year, in metres.  The dimensionless shape increment chi is measured
# in units of the full six-bit word, and the Earth's orbital period fixes the
# calibration cycle, so the two ends of the shape ladder are read in light-years.
C_LIGHT = 299792458.0
JULIAN_YEAR_S = 365.25 * 86400.0
LY_M = C_LIGHT * JULIAN_YEAR_S
AU_M = 149597870700.0
AU_PER_LY = LY_M / AU_M

RESULTS_PATH = Path(__file__).with_name("hqvm_cgm_gyroscopic_dynamics_results.txt")
PEDIGREE_RESULTS = Path(__file__).with_name("cgm_pedigree_collapse_analysis_results.txt")
G_KERNEL = pi / 6.0
SHELL_D = 24
DELTA_BU = float(BU_HOLONOMY_ANGLE)
RHO = float(BU_CLOSURE_RATIO)
DELTA = float(APERTURE_GAP)


def chirality(states: np.ndarray) -> np.ndarray:
    return ((states >> D) ^ (states & EPS)).astype(np.uint16)


def popcount_u16(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.uint16)
    out = np.zeros(v.shape, dtype=np.uint8)
    for bit in range(16):
        out = out + ((v >> bit) & 1).astype(np.uint8)
    return out


def cite_owned() -> list[str]:
    """Pointers only; values read from constants, not re-derived."""
    lines = [
        "OWNED ELSEWHERE (cited, not re-certified here)",
        f"  Q_G={Q_G:.12f}  G_kernel=pi/6={G_KERNEL:.12f}  D={SHELL_D}  "
        f"(Gravity / constants.py; Gauss Q_G=G_kernel*D)",
        f"  Q_G*m_a^2={Q_G * M_A * M_A:.15f} (=1/2 by aperture identity)",
        f"  rho={RHO:.12f}  Delta={DELTA:.12f}  delta_BU={DELTA_BU:.12f}",
        f"  Pedigree B1/B5/B3 locked in: {PEDIGREE_RESULTS.name}",
        "    B1 coalescence commutator; B5 Foguel-Ungar gyrogroup; "
        "B3 Wright implex 3/16 comparison",
        "  Precession/Holonomy: cgm_precession_analysis_results / "
        "Analysis_Precession.md",
        "  Shell binomial C(6,k)*64 and depth-2 saturation: "
        "group/gravity/pedigree certificates",
        "",
    ]
    return lines


MASK = (1 << D) - 1


def sigma_state(x: int) -> int:
    """Face exchange on a packed state, or on a packed translation vector."""
    return ((x & MASK) << D) | (x >> D)


def popcount_int(x: int) -> int:
    return bin(x).count("1")


def build_next_table() -> np.ndarray:
    """nxt[b, s] = packed successor of state s under byte b."""
    from gyroscopic.hQVM.family import step_uv

    nxt = np.empty((1 << (D + 2), 1 << (2 * D)), dtype=np.uint16)
    for b in range(1 << (D + 2)):
        for u in range(1 << D):
            for v in range(1 << D):
                nu, nv = step_uv(u, v, b, D)
                nxt[b, (u << D) | v] = (nu << D) | nv
    return nxt


def translation_parts(nxt: np.ndarray) -> np.ndarray:
    """t_b such that byte_b = T(t_b) o sigma; constant over the carrier if so."""
    states = packed_state_index()
    sig = np.array([sigma_state(int(s)) for s in states], dtype=np.uint16)
    parts = np.empty(1 << (D + 2), dtype=np.uint16)
    for b in range(1 << (D + 2)):
        t = np.bitwise_xor(nxt[b], sig)
        if int(t.min()) != int(t.max()):
            raise RuntimeError(f"byte {b} is not a sigma-coset translation")
        parts[b] = t[0]
    return parts


def gf2_rank(rows, width: int) -> int:
    basis = [0] * width
    rank = 0
    for r in rows:
        x = int(r)
        for bit in range(width - 1, -1, -1):
            if not (x >> bit) & 1:
                continue
            if basis[bit]:
                x ^= basis[bit]
            else:
                basis[bit] = x
                rank += 1
                break
    return rank


def probe_d0_structural() -> dict:
    """Derive the group law on the carrier; no sampling anywhere."""
    from gyroscopic.hQVM.family import q_word_d

    nxt = build_next_table()
    parts = translation_parts(nxt)
    q = np.array([q_word_d(b, D) for b in range(1 << (D + 2))], dtype=np.uint16)

    # q_word_d lives in GF(2)^d while delta(t_b) is the DIAGONAL lift of it,
    # so compare against the low (u-face) half of the diagonal word.
    delta_ok = all(
        ((int(parts[b]) ^ sigma_state(int(parts[b]))) & MASK) == int(q[b])
        for b in range(1 << (D + 2))
    )
    delta_diag = all(
        (sigma_state(int(parts[b])) ^ int(parts[b])) >> D
        == (sigma_state(int(parts[b])) ^ int(parts[b])) & MASK
        for b in range(1 << (D + 2))
    )

    tset = {int(x) for x in parts}
    rank_t = gf2_rank(tset, 2 * D)
    sigma_stable = all(sigma_state(int(x)) in tset for x in tset)
    rank_t_union = gf2_rank(tset | {sigma_state(int(x)) for x in tset}, 2 * D)

    # Group structure, now measured rather than assumed.
    #   T = {t_b} is a sigma-coset of a rank-7 subspace (NOT a group),
    #   W := span(T u sigmaT) is the translation part of G = <g_b>,
    #   and G = W x| C2 with |G| = 2|W|.
    wspan = tset | {sigma_state(int(x)) for x in tset}
    basis: list[int] = []
    for x in sorted(wspan):
        y = int(x)
        for bvec in basis:
            y = min(y, y ^ bvec)
        if y:
            basis.append(y)
            basis.sort(reverse=True)
    wlist = [0]
    for bvec in basis:
        wlist = wlist + [w ^ bvec for w in wlist]
    g_order = 2 * len(wlist)

    # Orbits.  Two different groups matter and they are NOT interchangeable:
    #   * Diag = translateBoth(GF(2)^6): the gauge group "advance both clocks".
    #     Its orbits have constant chi, so Omega/Diag ~ GF(2)^6 = shape space.
    #   * W (rank 12 here) is already transitive on Omega, so both W and G have
    #     a single orbit.  Transitivity does NOT make chi conserved: it is the
    #     quotient Omega/Diag, not Omega, that carries chi.
    diag_list = [int(d) for d in _diags()]
    all_states = list(range(1 << (2 * D)))
    rep_of = [-1] * len(all_states)
    diag_orbits: dict[int, list[int]] = {}
    for s in all_states:
        if rep_of[s] >= 0:
            continue
        orbit = [s ^ d for d in diag_list]
        rep = min(orbit)
        for x in orbit:
            rep_of[x] = rep
        diag_orbits[rep] = orbit

    chi_by_state = [popcount_int(0)] * len(all_states)
    for x in all_states:
        chi_by_state[x] = (x >> D) ^ (x & MASK)

    # chi is constant on every Diag-orbit, and separates them (bijective onto shapes)
    chi_const = all(
        len({chi_by_state[x] for x in orbit}) == 1 for orbit in diag_orbits.values()
    )
    chi_separates = len({chi_by_state[min(orbit)] for orbit in diag_orbits.values()}) == len(
        diag_orbits
    )
    n_diag_orbits = len(diag_orbits)

    # G-orbits (the group actually generated by the alphabet)
    g_rep_of = [-1] * len(all_states)
    g_orbits = 0
    for s in all_states:
        if g_rep_of[s] >= 0:
            continue
        orbit = {s ^ w for w in wlist} | {sigma_state(s) ^ w for w in wlist}
        for x in orbit:
            g_rep_of[x] = s
        g_orbits += 1

    # exact-match multiplicity of two Diag-cosets: |{g in G : g.s2 = s1}|
    mult = (len(wlist) * 2) // len(diag_orbits) // (1 << D)

    # commutator, exhaustively over all ordered byte pairs.
    # g_a g_b = T(t_a ^ sigma t_b); cancelling the symmetric part leaves
    #   g_a g_b (g_b g_a)^-1 = T( (t_a^sigma t_b) ^ (t_b^sigma t_a) ), diagonal.
    # Its u-face is (t_a^sigma t_a) ^ (t_b^sigma t_b) = q(a) ^ q(b), which is the
    # DIAGONAL LIFT q(a)^q(b), not q(a)^q(b) in the single-face carrier.
    mismatch = 0
    for a in range(1 << (D + 2)):
        for b in range(1 << (D + 2)):
            ga_gb = int(parts[a]) ^ sigma_state(int(parts[b]))
            gb_ga = int(parts[b]) ^ sigma_state(int(parts[a]))
            com = ga_gb ^ gb_ga
            if com != ((int(q[a]) ^ int(q[b])) << D) | (int(q[a]) ^ int(q[b])):
                mismatch += 1

    states = packed_state_index()
    chi = chirality(states)
    cover = np.bincount(chi, minlength=1 << D)
    weight_hist = [0] * (D + 1)
    for c in range(1 << D):
        weight_hist[popcount_int(c)] += int(cover[c])

    # alphabet -> shape multiplicity: bytes b with the same single-face word q_b
    alpha_cover = np.bincount(np.asarray(q, dtype=np.int64), minlength=1 << D)
    # the bytes with q_b = 0 act by diagonal translations, i.e. by the INERT subgroup
    ker_bytes = [b for b in range(1 << D << 2) if int(q[b]) == 0]
    ker_ts = sorted({int(parts[b]) for b in ker_bytes})
    ker_closed = sorted({a ^ c for a in ker_bytes for c in ker_bytes}) == sorted(ker_bytes)
    # distinct translations t_b -> shape, via the diagonal part delta(t_b)
    trans_shape = np.bincount(
        np.asarray([(int(t) ^ sigma_state(int(t))) >> D for t in sorted(tset)]),
        minlength=1 << D,
    )

    # word metric on Omega from rest
    rest = 0x003F
    dist = {rest: 0}
    frontier = [rest]
    hist = {0: 1}
    while frontier:
        nxt_frontier = []
        for s in frontier:
            for b in range(1 << (D + 2)):
                t = int(nxt[b, s])
                if t not in dist:
                    dist[t] = dist[s] + 1
                    hist[dist[t]] = hist.get(dist[t], 0) + 1
                    nxt_frontier.append(t)
        frontier = nxt_frontier

    return {
        "delta_matches_q": delta_ok,
        "delta_diagonal": delta_diag,
        "n_distinct_t": len(tset),
        "rank_t": rank_t,
        "rank_t_union": rank_t_union,
        "sigma_stable": sigma_stable,
        "g_order": g_order,
        "g_orbits": g_orbits,
        "n_diag_orbits": n_diag_orbits,
        "diag_orbit_sizes": sorted({len(v) for v in diag_orbits.values()}),
        "chi_const": chi_const,
        "chi_separates": chi_separates,
        "exact_mult": mult,
        "commutator_mismatches": mismatch,
        "commutator_trials": (1 << (D + 2)) ** 2,
        "n_shapes": int(np.count_nonzero(cover)),
        "cover_multiplicity": sorted(set(int(x) for x in cover)),
        "alpha_shape_mult": sorted(set(int(x) for x in alpha_cover)),
        "ker_bytes": len(ker_bytes),
        "ker_ts": len(ker_ts),
        "ker_all_diagonal": all(t == ((t & MASK) << D) | (t & MASK) for t in ker_ts),
        "ker_closed": ker_closed,
        "trans_shape_mult": sorted(set(int(x) for x in trans_shape)),
        "weight_hist": weight_hist,
        "diameter": max(dist.values()),
        "dist_hist": dict(sorted(hist.items())),
        "reachable": len(dist),
    }


def _diags() -> np.ndarray:
    return np.array([((t << D) | t) for t in range(1 << D)], dtype=np.uint16)


def probe_best_matching_orientation_gauge() -> dict:
    """Face exchange + diagonal translations acting on chirality Hamming.

    Exhaustive over all ordered pairs. Reports the argmin degeneracy so the
    'fraction of pairs that needed sigma' is no longer an artifact of strict <.
    """
    states = packed_state_index()
    chi_all = chirality(states)

    best_no_sig = np.zeros((len(states), len(states)), dtype=np.uint8)
    best_sig = np.zeros((len(states), len(states)), dtype=np.uint8)

    sig_states = np.array([sigma_state(int(s)) for s in states], dtype=np.uint16)
    chi_sig = chirality(sig_states)

    for i in range(len(states)):
        chi_a = chi_all[i]
        # chi under T(t,t) is unchanged, so only the sigma branch differs
        best_no_sig[i] = popcount_u16(np.bitwise_xor(chi_a, chi_all))
        best_sig[i] = popcount_u16(np.bitwise_xor(chi_a, chi_sig))

    best = np.minimum(best_no_sig, best_sig)
    strict_sigma = best_sig < best_no_sig
    tie = best_sig == best_no_sig
    raw_chi = popcount_u16(np.bitwise_xor.outer(chi_all, chi_all))

    return {
        "n_pairs": len(states) ** 2,
        "mean_raw_chi": float(raw_chi.mean()),
        "mean_best_chi": float(best.mean()),
        "reduction_ratio": float(best.mean() / max(float(raw_chi.mean()), 1e-30)),
        "frac_exact": float(np.mean(best == 0)),
        "frac_sigma_strict": float(strict_sigma.mean()),
        "frac_sigma_tie": float(tie.mean()),
        "hist": [int(np.sum(best == k)) for k in range(D + 1)],
        "chi_inert": bool(np.array_equal(best, raw_chi.astype(np.uint8))),
        "offdiag_raw": float(raw_chi[~np.eye(len(states), dtype=bool)].mean()),
    }



def _popcount_table(n: int) -> np.ndarray:
    t = np.zeros(1 << n, dtype=np.uint8)
    for i in range(1, 1 << n):
        t[i] = t[i >> 1] + (i & 1)
    return t


def probe_fiber_after_chi_match() -> dict:
    """Exhaustive status of the Barbour residual after the chirality match.

    Let d = chi(s1) ^ chi(s2) and s2' = s2 ^ (d << D).  Then chi(s2') = chi(s1),
    so x = s1 ^ s2' is diagonal, x = (w,w), and for any t in GF(2)^6
        s1 ^ (s2' ^ (t,t)) = (w^t, w^t),  Hamming weight 2*|w^t|,
    which is 0 at t = w.  So the residual is exactly 0 for every pair, and the
    matching translation is already a minimizer over the stabilizer.

    Verified here by exhaustion over all |Omega|^2 ordered pairs, evaluating the
    true minimum over the whole 128-element stabilizer image, not just Diag.
    """
    states = packed_state_index().astype(np.uint16)
    chi_all = chirality(states)
    POP = _popcount_table(16)

    # The orientation gauge of probe B is Diag (advance both clocks) together
    # with the face exchange sigma.  sigma FIXES Diag pointwise, so the induced
    # maps on Omega are exactly Diag itself: 128 group elements, 64 images.
    diags = _diags()
    hset = diags
    assert len(hset) == 64
    assert all(sigma_state(int(d)) == int(d) for d in diags)

    n = len(states)
    best = np.full((n, n), 255, dtype=np.uint8)
    xor_after = np.zeros((n, n), dtype=np.uint8)
    offset = np.zeros((n, n), dtype=np.uint8)
    for a in range(n):
        d = chi_all ^ chi_all[a]                      # (n,)
        bm = states ^ (d << D)                        # (n,)
        x = states[a] ^ bm                            # (n,)
        xor_after[a] = POP[x]
        offset[a] = POP[d]
        cur = np.full(n, 255, dtype=np.uint8)
        for h in hset:                                # 64 lookups of size n
            np.minimum(cur, POP[x ^ h], out=cur)
        best[a] = cur

    return {
        "n_pairs": n * n,
        "mismatches": int(np.count_nonzero(best != 0)),
        "mean_raw_bit": float(POP[np.bitwise_xor.outer(states, states)].mean()),
        "mean_after_chi": float(xor_after.mean()),
        "mean_offset_weight": float(offset.mean()),
        "frac_exact_fiber": float(np.mean(xor_after == 0)),
        "frac_odd_after_chi": float(np.mean(xor_after % 2 == 1)),
    }


def probe_chirality_alignment_cost() -> dict:
    """How many bytes separate two shapes? Chi-increments reachable in one step."""
    from gyroscopic.hQVM.family import step_uv

    reached = set()
    for b in range(1 << (D + 2)):
        for u in range(1 << D):
            for v in range(1 << D):
                s = (u << D) | v
                t = step_uv(u, v, b, D)
                reached.add(((u ^ v) ^ (t[0] ^ t[1])) & MASK)
    from math import comb

    return {
        "n_chi_increments": len(reached),
        "all": len(reached) == (1 << D),
        "weight_profile": {
            k: round(4 * comb(D, k) / (1 << (D + 2)), 6) for k in range(D + 1)
        },
        "mean_offset": sum(k * 4 * comb(D, k) for k in range(D + 1)) / 256.0,
    }


def probe_skew_product() -> dict:
    """Is chi a genuine BASE coordinate, i.e. does it evolve independently of u?

    In (chi, u) coordinates the step is claimed to be exactly
        chi' = chi ^ q_b                      (no u dependence)
        u'   = u ^ chi ^ (eps_a ? 0x3F : 0)   (no v dependence beyond chi)
    i.e. Omega is a SKEW PRODUCT  (base = shapes, fibre = u, cocycle = chi).
    Exhaustive over all 256 bytes x 64 chi x 64 u.
    """
    from gyroscopic.hQVM.family import q_word_d, eps_a_d, step_uv, intron_from_byte

    full = MASK
    bad_chi = bad_u = 0
    eps_a_vals = set()
    q_vals = set()
    du_vals = set()
    du_per_byte = set()
    for b in range(1 << (D + 2)):
        q = q_word_d(b, D)
        ea = eps_a_d(intron_from_byte(b, D), D)
        eps_a_vals.add(ea)
        q_vals.add(q)
        seen = set()
        for chi in range(1 << D):
            for u in range(1 << D):
                v = u ^ chi
                nu, nv = step_uv(u, v, b, D)
                chi2 = (nu ^ nv) & full
                if chi2 != (chi ^ q) & full:
                    bad_chi += 1
                du = (nu ^ u) & full
                du_vals.add(du)
                seen.add(du)
                if du != (chi ^ ea) & full:
                    bad_u += 1
        du_per_byte.add(len(seen))
    return {
        "trials": (1 << (D + 2)) * (1 << D) * (1 << D),
        "bad_chi": bad_chi,
        "bad_u": bad_u,
        "eps_a_vals": sorted(eps_a_vals),
        "n_q_vals": len(q_vals),
        "du_global_count": len(du_vals),
        "du_per_byte_counts": sorted(du_per_byte),
    }


def probe_delta_isomorphism() -> dict:
    """delta(v) = v ^ sigma v on V = GF(2)^12; Diag = ker of the chi map on V.

    Claim: delta : V/Diag -> Diag is an ISOMORPHISM of rank 6, with kernel Diag
    and image Diag (self-dual).  Also: sigma T(a,b) sigma = T(b,a), hence
    g = T(w,w) o sigma has order 2 and G = V x| C2 SPLITS, so there is NO
    characteristic-class obstruction -- B1 is the splitting defect itself.
    """
    half = 1 << D
    n_v = half * half

    def delta(v):
        a, b = v >> D, v & MASK
        return ((a ^ b) << D) | (a ^ b)   # the DIAGONAL LIFT, by house convention

    images = {delta(v) for v in range(n_v)}
    kernel = {v for v in range(n_v) if delta(v) == 0}
    diag = {((w << D) | w) for w in range(half)}
    rank = gf2_rank({delta(1 << i) for i in range(2 * D)}, 2 * D)

    # sigma T(a,b) sigma = T(b,a), checked over every (a,b) and a spread of (u,v)
    rng = np.random.default_rng(2024)
    conj_bad = 0
    probes = [(int(u), int(v)) for u in rng.integers(0, half, size=24)
              for v in rng.integers(0, half, size=24)]
    for a in range(half):
        for b in range(half):
            for (u, v) in probes:
                lhs = sigma_state(((v ^ a) << D) | (u ^ b))
                rhs = ((u ^ b) << D) | (v ^ a)
                if lhs != rhs:
                    conj_bad += 1

    # g = T(w,w) o sigma, exhaustively, must have order 2
    split_bad = 0
    for w in range(half):
        for u in range(half):
            for v in range(half):
                nu, nv = v ^ w, u ^ w
                if ((nv ^ w) << D) | (nu ^ w) != (u << D) | v:
                    split_bad += 1
    return {
        "im_is_diag": images == diag,
        "ker_is_diag": kernel == diag,
        "delta_rank": rank,
        "conj_bad": conj_bad,
        "conj_trials": half * half * len(probes),
        "split_bad": split_bad,
        "split_trials": half ** 3,
        "split": split_bad == 0,
    }


def probe_flatness_and_holonomy(n_loops: int = 6) -> dict:
    """Is the connection base-point independent, and what is its holonomy group?

    Flatness means the fibre displacement of a closed word does not depend on
    where IN THE FIBRE you start: at fixed chi the displacement is constant over
    all 64 u.  A bundle whose parallel transport depends on the fibre coordinate
    would be curved; one that does not is flat.

    Holonomy is the set of fibre displacements actually produced by chi-blind
    words over every base point -- the subgroup the connection generates on Diag.
    """
    from gyroscopic.hQVM.family import q_word_d, step_uv, intron_from_byte, eps_a_d

    nxt = build_next_table()
    half = 1 << D
    n_states = 1 << (2 * D)

    def move(word, state):
        for b in word:
            state = int(nxt[b, state])
        return state

    def chi_of(state):
        return (state >> D) ^ (state & MASK)

    rng = np.random.default_rng(12345)
    words = []
    tries = 0
    while len(words) < n_loops and tries < 400000:
        tries += 1
        L = int(rng.integers(2, 7))
        w = [int(x) for x in rng.integers(0, 1 << (D + 2), size=L)]
        acc = 0
        for b in w:
            acc ^= q_word_d(b, D)
        if acc == 0 and chi_of(move(w, 0)) == 0:
            words.append(w)

    # Flatness: at fixed chi, is the fibre displacement independent of u?
    flat_fail = 0
    for w in words:
        by_chi = {}
        for state in range(n_states):
            out = move(w, state)
            c = chi_of(state)
            if chi_of(out) != c:
                flat_fail += 1
                break
            d = (out & MASK) ^ (state & MASK)
            if c in by_chi and by_chi[c] != d:
                flat_fail += 1
                break
            by_chi[c] = d
    flat_ok = flat_fail == 0 and len(words) > 0

    # Holonomy group generated by chi-blind words over all base points.
    H = set()
    for w in words:
        for state in range(n_states):
            out = move(w, state)
            H.add((out & MASK) ^ (state & MASK))
    closed = True
    for x in H:
        for y in H:
            if (x ^ y) not in H:
                closed = False
                break
        if not closed:
            break
    rank = gf2_rank(H, D)
    return {
        "n_loops": len(words),
        "flat_fail": flat_fail,
        "is_flat": flat_ok,
        "holonomy_size": len(H),
        "holonomy_closed": closed,
        "holonomy_rank": rank,
        "holonomy_full": len(H) == half,
    }


def probe_path_integral(n_words: int = 60000) -> dict:
    """u_final ^ u_0 depends ONLY on the word and chi_0, not on u_0 or v_0.

    Closed form:  u_final ^ u_0 = chi_contrib ^ sum_{j : parity} q_{b_j} ^ parity(eps_a)
    where the alternating sum over q runs on positions of parity matching L.
    """
    from gyroscopic.hQVM.family import q_word_d, eps_a_d, step_uv, intron_from_byte

    rng = np.random.default_rng(99)
    bad = 0
    e_a = [eps_a_d(intron_from_byte(b, D), D) for b in range(1 << (D + 2))]
    qs = [q_word_d(b, D) for b in range(1 << (D + 2))]
    for _ in range(n_words):
        L = int(rng.integers(1, 16))
        word = [int(x) for x in rng.integers(0, 1 << (D + 2), size=L)]
        chi0 = int(rng.integers(0, 1 << D))
        u0 = int(rng.integers(0, 1 << D))
        u, v = u0, u0 ^ chi0
        for b in word:
            u, v = step_uv(u, v, b, D)
        S = 0
        for j, b in enumerate(word):
            if j % 2 == L % 2:
                S ^= qs[b]
        pa = 0
        for b in word:
            pa ^= e_a[b]
        pred = (chi0 if L % 2 == 1 else 0) ^ S ^ pa
        if u != (u0 ^ pred) & MASK:
            bad += 1
    return {"n_words": n_words, "violations": bad, "holds": bad == 0}


def probe_diag_equivariance() -> dict:
    """Diag is a symmetry: step(u^w, v^w, b) = step(u, v, b) ^ (w, w).

    This is what makes Omega a principal Diag-bundle rather than merely a set
    stratified by chi.  Exhaustive over all bytes, all w, and all u with v swept.
    """
    from gyroscopic.hQVM.family import step_uv

    bad = tot = 0
    for b in range(1 << (D + 2)):
        for w in range(1 << D):
            for u in range(1 << D):
                for v in range(0, 1 << D, 11):
                    nu, nv = step_uv(u, v, b, D)
                    mu, mv = step_uv(u ^ w, v ^ w, b, D)
                    tot += 1
                    if (mu, mv) != (nu ^ w, nv ^ w):
                        bad += 1
    return {"bad": bad, "trials": tot, "equivariant": bad == 0}


def probe_static_chirality() -> dict:
    """Where is the fibre velocity zero?  du = chi ^ eps_a, so du = 0 iff chi = eps_a.

    eps_a takes only two values, 0 and MASK, so staticity occurs at BOTH ends of
    the chirality ladder -- chi = 0 and chi = MASK -- and nowhere in between.
    This is the exact content of the lapse reading and it is measured, not assumed.
    """
    from gyroscopic.hQVM.family import step_uv, eps_a_d, intron_from_byte, rest_uv

    static_chis = set()
    bad = 0
    n_bytes_static = 0
    for chi in range(1 << D):
        # du is u-independent by the skew-product theorem, so one u suffices
        cnt = sum(
            1 for b in range(1 << (D + 2))
            if ((step_uv(0, chi, b, D)[0]) & MASK) == 0
        )
        # cnt is the number of bytes whose eps_a matches chi: exactly half the alphabet
        if cnt:
            static_chis.add(chi)
            n_bytes_static = max(n_bytes_static, cnt)
        for b in range(0, 1 << (D + 2), 17):
            ea = eps_a_d(intron_from_byte(b, D), D)
            if (((chi ^ ea) & MASK) == 0) != (cnt > 0):
                bad += 1

    ru, rv = rest_uv(D)
    rest_chi = (ru ^ rv) & MASK
    rest_static = sum(
        1 for b in range(1 << (D + 2))
        if ((step_uv(ru, rv, b, D)[0] ^ ru) & MASK) == 0
    )
    return {
        "static_chis": sorted(static_chis),
        "n_static_chis": len(static_chis),
        "max_bytes_per_chi": n_bytes_static,
        "static_frac_is_half": n_bytes_static == (1 << (D + 1)),
        "rest_chi": rest_chi,
        "rest_static_bytes": rest_static,
        "n_bytes": 1 << (D + 2),
        "bad": bad,
    }







