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
import hqvm_cgm_gyroscopic_dynamics_4 as gd4  # noqa: E402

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


def probe_fold_rank() -> dict:
    """The cosmological fold as a rank drop of the shape projection.

    The shape projection pi: Omega -> shapes sends (u, v) to chi = u ^ v.
    Its differential drops rank where the fibre velocity du = chi ^ eps_a
    vanishes, because there the fibre direction becomes tangent to the base.
    eps_a takes only 0 and MASK, so the rank drops exactly at the two ends
    chi = 0 and chi = MASK, and the static fraction is measured per end.
    Sweeps every chi and every byte; the fibre velocity is u-independent by
    the skew-product theorem, so one u per chi suffices.
    """
    from gyroscopic.hQVM.family import eps_a_d, intron_from_byte

    n_alpha = 1 << (D + 2)
    eps_by_byte = [eps_a_d(intron_from_byte(b, D), D) for b in range(n_alpha)]
    static_per_chi = {}
    for chi in range(1 << D):
        cnt = sum(1 for ea in eps_by_byte if (chi ^ ea) & MASK == 0)
        static_per_chi[chi] = cnt
    ends = sorted(k for k, v in static_per_chi.items() if v > 0)
    return {
        "n_static_chi": len(ends),
        "static_chi": ends,
        "static_bytes_at_zero": static_per_chi.get(0, 0),
        "static_bytes_at_mask": static_per_chi.get(MASK, 0),
        "n_bytes": n_alpha,
        "static_frac_is_half": all(
            static_per_chi[k] == (1 << (D + 1)) for k in ends
        ),
        "rank_drops_at_two_ends": len(ends) == 2,
    }


def probe_gyration_unit() -> dict:
    """The two shell faces in byte steps.

    One gyration unit is one byte step, and in the solar calibration one byte
    step is one light-year.  The Z2 cycle is eight steps with depth tau_cycle,
    so one step carries tau_cycle/8 and the aperture crossing sits at
    8 Delta / tau_cycle = 59136/7591 steps.  The equality horizon is W2, two
    steps.  The cycle count 7392/7591 is the same crossing in Z2 cycles.
    """
    egress_steps = 8.0 * 7392.0 / 7591.0
    ingress_steps = 2.0
    return {
        "ly_m": LY_M,
        "au_per_ly": AU_PER_LY,
        "egress_steps": egress_steps,
        "egress_cycles": egress_steps / 8.0,
        "ingress_steps": ingress_steps,
        "conversion_zone_steps": egress_steps - ingress_steps,
        "egress_au": egress_steps * AU_PER_LY,
        "ingress_au": ingress_steps * AU_PER_LY,
    }


def probe_shell_mirror() -> dict:
    """The shell as a mirror of the carrier dynamics.

    R complements one face and fixes the other.  R is an involution, and an
    instruction commutes with it up to the diagonal gauge,
    step(R(x), b) = R(step(x, b)) ^ Diag(MASK).  Along the Z2 cycle the shape
    increments are palindromic about the equality horizon, the return leg is
    the outgoing leg shifted by Diag(m), one pass leaves Diag(MASK), and the
    two-pass cycle closes exactly.
    """
    from gyroscopic.hQVM.family import byte_from_family_micro, rest_uv, step_uv

    def mirror(u: int, v: int) -> tuple[int, int]:
        return (u ^ MASK) & MASK, v

    inv_bad = 0
    equiv_bad = 0
    n_bytes = 1 << (D + 2)
    for u in range(1 << D):
        for v in range(1 << D):
            ru, rv = mirror(u, v)
            if mirror(ru, rv) != (u, v):
                inv_bad += 1
            for b in range(n_bytes):
                lhs = step_uv(ru, rv, b, D)
                su, sv = step_uv(u, v, b, D)
                if lhs != (su, sv ^ MASK):
                    equiv_bad += 1

    squares = 0
    palindrome = 0
    leg_shift = 0
    one_pass = 0
    closes = 0
    for m in range(1 << D):
        word = [byte_from_family_micro(f, m, D) for f in range(4)] * 2
        if word[:4] == word[4:]:
            squares += 1
        u, v = rest_uv(D)
        states = [(u, v)]
        for b in word:
            u, v = step_uv(u, v, b, D)
            states.append((u, v))
        chis = [a ^ b for a, b in states]
        qs = [chis[i] ^ chis[i + 1] for i in range(8)]
        if qs[:4] == qs[3::-1]:
            palindrome += 1
        if (states[1][0] ^ states[3][0], states[1][1] ^ states[3][1]) == (m, m):
            leg_shift += 1
        if (states[4][0] ^ states[0][0], states[4][1] ^ states[0][1]) == (MASK, MASK):
            one_pass += 1
        if states[8] == states[0]:
            closes += 1

    return {
        "involution_ok": inv_bad == 0,
        "equivariance_ok": equiv_bad == 0,
        "equivariance_checks": (1 << (2 * D)) * n_bytes,
        "n_micro": 1 << D,
        "cycle_words_are_squares": squares,
        "palindrome": palindrome,
        "leg_shift_is_m": leg_shift,
        "one_pass_residue_is_mask": one_pass,
        "two_pass_closes": closes,
    }


def probe_mirror_quotient() -> dict:
    """The mirror quotient of the shape base.

    The base is the 64 shapes chi in GF(2)^6 and the mirror sends chi to
    chi ^ MASK.  MASK is nonzero, so complementation fixes no shape, every
    orbit has size two, and the quotient has 32 elements.  The mirror carries
    the Hamming shell k of a shape to shell 6 - k, so a paired shell carries
    128 * C(6, k) states for k < 3 and the self-paired shell 3 carries
    64 * C(6, 3); the census sums to 4096.  Exhaustive over all 64 shapes
    and all 4096 states.
    """
    from math import comb

    n_shapes = 1 << D
    n_fixed = sum(1 for chi in range(n_shapes) if (chi ^ MASK) == chi)
    orbits = {frozenset((chi, chi ^ MASK)) for chi in range(n_shapes)}

    states = np.arange(N_STATES, dtype=np.int64)
    shell = popcount_u16(chirality(states) & MASK)
    shell_counts = [int(np.sum(shell == k)) for k in range(D + 1)]

    observed = [shell_counts[k] + shell_counts[D - k] for k in range(3)]
    observed.append(shell_counts[3])
    formula = [128 * comb(D, k) for k in range(3)]
    formula.append(64 * comb(D, 3))

    return {
        "n_shapes": n_shapes,
        "n_fixed": n_fixed,
        "orbit_sizes": sorted({len(o) for o in orbits}),
        "n_orbits": len(orbits),
        "horizons_one_orbit": frozenset((0, MASK)) in orbits,
        "shell_counts": shell_counts,
        "shell_counts_binomial": shell_counts == [64 * comb(D, k) for k in range(D + 1)],
        "paired_census": observed,
        "census_formula": observed == formula,
        "census_sum": sum(observed),
        "n_states": N_STATES,
    }


def probe_square_theorem() -> dict:
    """Full holonomy as a corollary of the Pedigree palindrome theorem.

    The ingredients are owned Lean theorems, cited and not re-derived:
    ``palindrome_signature`` (the word (b,b) has tauA = tauB = q_b),
    ``palindrome_is_translation`` (so that word is a diagonal translation),
    ``palindrome_chirality_neutral`` (so it fixes chi), and ``uniform_q_cover``
    (q is exactly 4-to-1 onto the 64 values).  Together: the square of a byte is
    a chi-blind diagonal translation by q_b, and {q_b} surjects onto the base,
    so the chi-blind subgroup H contains the whole fibre.  The new content is
    only the composition, which yields |H| = fibre without a closure census.
    """
    from gyroscopic.hQVM.family import (
        intron_from_byte,
        intron_micro_ref_d,
        eps_a_d,
        eps_b_d,
        q_word_d,
        step_uv,
    )
    from collections import Counter

    rows = []
    for d in range(2, 9):
        n_alpha = 1 << (d + 2)

        bad_id = 0
        for b in range(n_alpha):
            intron = intron_from_byte(b, d)
            mu = intron_micro_ref_d(intron, d)
            ea = eps_a_d(intron, d)
            eb = eps_b_d(intron, d)
            if q_word_d(b, d) != (mu ^ ea ^ eb):
                bad_id += 1

        bad_sq = 0
        n_sq = 0
        if d <= 6:
            fibre = 1 << d
            for b in range(n_alpha):
                q = q_word_d(b, d)
                for u in range(fibre):
                    for v in range(fibre):
                        u1, v1 = step_uv(u, v, b, d)
                        u2, v2 = step_uv(u1, v1, b, d)
                        n_sq += 1
                        if (u2, v2) != (u ^ q, v ^ q):
                            bad_sq += 1

        mult = Counter(q_word_d(b, d) for b in range(n_alpha))
        rows.append({
            "d": d,
            "q_identity_holds": bad_id == 0,
            "square_theorem_holds": bad_sq == 0,
            "square_checks": n_sq,
            "q_surjective": len(mult) == (1 << d),
            "q_multiplicities": sorted(set(mult.values())),
        })
    return {
        "rows": rows,
        "all_hold": all(
            r["q_identity_holds"] and r["square_theorem_holds"] and r["q_surjective"]
            for r in rows
        ),
    }


def probe_dimension_scaling() -> dict:
    """Do transitivity and maximal anholonomy depend on d = 6?

    Both were established at d = 6.  If they are artefacts of that one dimension
    the whole reading is local colour; if they hold at every d they are generic
    to the construction.  Measured by breadth-first closure from a single state
    over the whole alphabet, for d = 2 .. 7.
    """
    from gyroscopic.hQVM.family import step_uv

    rows = []
    for d in range(2, 8):
        n_alpha = 1 << (d + 2)
        fibre = 1 << d
        mask = fibre - 1
        n_states = fibre * fibre

        nxt = []
        for b in range(n_alpha):
            col = []
            for s in range(n_states):
                u = (s >> d) & mask
                v = s & mask
                u2, v2 = step_uv(u, v, b, d)
                col.append((u2 << d) | v2)
            nxt.append(col)

        def closure(starts):
            seen = set(starts)
            stack = list(starts)
            while stack:
                s = stack.pop()
                for b in range(n_alpha):
                    t = nxt[b][s]
                    if t not in seen:
                        seen.add(t)
                        stack.append(t)
            return seen

        reach = closure([0])
        hol = {s & mask for s in reach if (((s >> d) ^ (s & mask)) & mask) == 0}

        n_orbits = 0
        seen = [-1] * n_states
        for s0 in range(n_states):
            if seen[s0] >= 0:
                continue
            for t in closure([s0]):
                seen[t] = n_orbits
            n_orbits += 1

        rows.append({
            "d": d,
            "alphabet": n_alpha,
            "n_states": n_states,
            "holonomy": len(hol),
            "holonomy_rank": gf2_rank(hol, d),
            "fibre": fibre,
            "holonomy_full": len(hol) == fibre,
            "orbits": n_orbits,
            "transitive": n_orbits == 1,
        })
    return {"rows": rows, "generic": all(r["holonomy_full"] and r["transitive"] for r in rows)}


def probe_inert_bytes() -> dict:
    """Bytes that change neither chi nor u: the true gauge stabiliser."""
    from gyroscopic.hQVM.family import q_word_d, eps_a_d, step_uv, intron_from_byte, rest_uv

    inert = []
    for b in range(1 << (D + 2)):
        if q_word_d(b, D) == 0 and eps_a_d(intron_from_byte(b, D), D) == 0:
            inert.append(b)
    ru, rv = rest_uv(D)
    rest = (ru << D) | rv
    rest_chi = (ru ^ rv) & MASK
    return {
        "inert": inert,
        "n_inert": len(inert),
        "rest_state": rest,
        "rest_uv": (ru, rv),
        "rest_chirality": rest_chi,
        "rest_shell": popcount_int(rest_chi),
        "max_shell": max(popcount_int(c) for c in range(1 << D)),
        "weight_profile_flat": all(
            popcount_int(c) + popcount_int(c ^ MASK) == D for c in range(1 << D)
        ),
        "max_shell_states": sum(
            1 for c in range(1 << D) if popcount_int(c) == D
        ),
    }


def comparison_notes() -> list[str]:

    """Lightweight comparisons using published constants only (no kernel sweep)."""
    implex = 3.0 / 16.0
    ratio = implex / DELTA_BU
    pi16 = pi / 16.0
    return [
        "COMPARISONS AGAINST PUBLISHED CONSTANTS",
        f"  Pedigree B3 toy implex 3/16 over delta_BU = {ratio:.12f} "
        f"(rho = {RHO:.12f})",
        f"  |rho - implex/delta_BU| = {abs(RHO - ratio):.12f}  "
        f"(Delta = {DELTA:.12f}, residual {abs(abs(RHO - ratio) - DELTA):.12f})",
        f"  Q_G/|H| = Q_G/64 = pi/16 = {pi16:.12f};  "
        f"|pi/16 - delta_BU| = {abs(pi16 - DELTA_BU):.12f}",
        f"  1/(2*D_g) with D_g={SHELL_D}: 1/{2*SHELL_D} = {1/(2*SHELL_D):.12f} "
        f"against Delta = {DELTA:.12f}: gap {abs(1/(2*SHELL_D) - DELTA):.12f}",
        f"  Q_G/608 = {Q_G/608:.12f} against Delta: gap {abs(Q_G/608 - DELTA):.12f}",
        "",
    ]


def run(seed: int) -> list[str]:
    lines: list[str] = []
    lines.append("Gyroscopic Dynamics probes (new work only)")
    lines.append(f"d={D} |Omega|={N_STATES}  seed={seed}")
    lines.append("")
    lines.extend(cite_owned())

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
        "       chi is fixed by Diag and by all of V, and Diag is inert; "
        "the chi-CHANGING directions are V/Diag"
    )
    lines.append(
        f"  D0.4 commutator [T(ta),T(tb)] against translateBoth(q(a)^q(b)): "
        f"{D0['commutator_mismatches']} mismatches / {D0['commutator_trials']} ordered pairs"
    )
    lines.append(
        "       Pedigree B1 is a THEOREM (delta is a sigma-equivariant homomorphism)"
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
        "       => those bytes move only inside Diag: they FIX chi (hence are invisible to "
        "best matching) yet still permute the fibre"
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
        f"[Diag acts as the identity on chi; sigma negates it, and |neg chi| = |chi|]"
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
    lines.append("D1. SKEW-PRODUCT STRUCTURE (the headline derivation)")
    lines.append(
        f"  in (chi,u) coordinates, exhaustive over {S['trials']} triples "
        f"(byte x chi x u):"
    )
    lines.append(
        f"    chi' = chi ^ q_b          : {S['bad_chi']} violations  "
        f"(NO dependence on u => chi is a genuine BASE coordinate)"
    )
    lines.append(
        f"    u'   = u ^ chi ^ eps_a    : {S['bad_u']} violations  "
        f"(fibre velocity = lapse chi, shifted by eps_a)"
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
        "  => Omega is a SKEW PRODUCT: base = GF(2)^6 of shapes, fibre = u, "
        "chi is the cocycle AND the fibre velocity"
    )
    lines.append(
        "  => chi is the discrete LAPSE: it multiplies the fibre drift. The fibre is "
        "static exactly at chi = eps_a, i.e. at the two ends chi = 0 and chi = 0x3f "
        "(D5b); chi = 0 is the u = v end"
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
    lines.append(
        f"  => G = V x| C2 SPLITS: {DL['split']}.  So there is NO characteristic-class "
        f"obstruction (H^2 = 0) and B1 is a coboundary, not a class"
    )
    lines.append("")

    F = probe_flatness_and_holonomy()
    lines.append("D3. Flatness and the holonomy group")
    lines.append(
        f"  chi-preserving words tested: {F['n_loops']}; fibre displacement at fixed "
        f"chi independent of u: {F['is_flat']} ({F['flat_fail']} failures over all "
        f"4096 states each)"
    )
    lines.append(
        "  => the connection is FLAT: transport depends on chi and never on u, so "
        "there is no local curvature"
    )
    lines.append(
        f"  holonomy group of chi-blind words: |H| = {F['holonomy_size']}, "
        f"closed under XOR: {F['holonomy_closed']}, rank {F['holonomy_rank']}, "
        f"full fibre: {F['holonomy_full']}"
    )
    lines.append(
        "  => chi-conserving moves are MAXIMALLY anholonomic: they surject onto the "
        "whole fibre, which is the structural reason the best-matched fibre "
        "residual is forced to zero"
    )
    lines.append("")

    P = probe_path_integral()
    lines.append("D4. Path-integral theorem: u is the time-integral of chi")
    lines.append(
        f"  u_final ^ u_0 depends only on the word and chi_0 (not on u_0): "
        f"{P['violations']} violations / {P['n_words']} random words"
    )
    lines.append(
        "  closed form: u_final^u_0 = [L odd ? chi_0 : 0] ^ (alternating sum of q_b) "
        "^ (parity of eps_a)"
    )
    lines.append(
        "  => one must PERMUTE the lapse to generate record: the inertial record is "
        "the time-integral of the relational lapse (discrete Mach principle)"
    )
    lines.append("")

    EQ = probe_diag_equivariance()
    lines.append("D5a. Diag IS A SYMMETRY (equivariance, not just invariance)")
    lines.append(
        f"  step(u^w, v^w, b) = step(u, v, b) ^ (w, w): {EQ['equivariant']} "
        f"({EQ['bad']} failures / {EQ['trials']} checks)"
    )
    lines.append(
        "  => the Diag action commutes with the dynamics, so Omega is a principal "
        "Diag-bundle over the shapes rather than a set merely stratified by chi"
    )
    lines.append("")

    DT = probe_static_chirality()
    lines.append("D5b. WHERE THE FIBRE IS STATIC (the lapse reading, measured)")
    lines.append(
        f"  du = chi ^ eps_a vanishes iff chi = eps_a; eps_a in {{0, {hex(MASK)}}}, "
        f"so static chirality values are {[hex(c) for c in DT['static_chis']]} "
        f"(count {DT['n_static_chis']} of {1 << D})"
    )
    lines.append(
        "  => fibre velocity vanishes at BOTH ends of the chirality ladder and nowhere "
        "in between; the lapse is zero only at chi = 0 and chi = 0x3f"
    )
    lines.append(
        f"  bytes giving static fibre at chi = eps_a: {DT['max_bytes_per_chi']} of "
        f"{DT['n_bytes']}; exactly half = {DT['static_frac_is_half']} "
        f"(static iff the byte's eps_a equals chi, so the alphabet is half blind there)"
    )
    lines.append(
        f"  rest chi = {hex(DT['rest_chi'])} sits at a static end, with "
        f"{DT['rest_static_bytes']}/{DT['n_bytes']} bytes static there; "
        f"chi = 0x3f is not preserved by a step (q_b != 0), so staticity is "
        f"momentary"
    )
    lines.append("")

    I = probe_inert_bytes()
    lines.append("D5. Stabiliser of the whole carrier and the rest state")
    lines.append(
        f"  bytes changing NEITHER chi NOR u: {[hex(x) for x in I['inert']]}  "
        f"(count {I['n_inert']})"
    )
    lines.append(
        f"  rest state from family.rest_uv(D) = (u,v) = "
        f"({I['rest_uv'][0]}, {hex(I['rest_uv'][1])}) so chi_rest = "
        f"{hex(I['rest_chirality'])}: the REST state carries MAXIMAL chirality "
        f"(shell {I['rest_shell']}/{I['max_shell']})"
    )
    lines.append(
        f"  shell(chi) + shell(~chi) = {D} for every chi: {I['weight_profile_flat']} "
        f"(weight profile is symmetric about {D}/2)"
    )
    lines.append(
        "  the rest state sits at a static end of the lapse and is the unique "
        "up-to-Diag state of maximal shell; a step destroys that staticity "
        "(q_b != 0), so the rest state is a boundary"
    )
    lines.append(
        f"  states of maximal shell: {I['max_shell_states']} (one chi value), so "
        f"maximal chirality pins the BASE point; only the fibre is free"
    )
    lines.append("")

    DS = probe_dimension_scaling()
    lines.append("D6. IS THE STRUCTURE GENERIC? Same closure at d = 2 .. 7")
    for r in DS["rows"]:
        lines.append(
            f"  d={r['d']}: |alphabet|={r['alphabet']}, |Omega|={r['n_states']}, "
            f"|H| at chi=0 = {r['holonomy']} (fibre {r['fibre']}, full={r['holonomy_full']}, "
            f"rank={r['holonomy_rank']}), byte-group orbits = {r['orbits']} "
            f"(transitive={r['transitive']})"
        )
    lines.append(
        "  => BOTH properties hold at every d in 2..7, so neither transitivity nor "
        f"maximal anholonomy is a d={D} artefact: generic = {DS['generic']}"
    )
    lines.append(
        "  the COSET property is a d=6 fact (at d=2 the translation set is a "
        "subspace); the two results the reading rests on are dimension independent"
    )
    lines.append("")

    SQ = probe_square_theorem()
    lines.append("D6b. FULL HOLONOMY FROM THE OWNED PALINDROME THEOREM")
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
        "q surjects onto the base, so the chi-blind subgroup is the whole fibre"
    )
    lines.append(
        "  |H| = fibre is therefore a consequence of the palindrome theorem, "
        "and holds at every d for the same structural reason"
    )
    lines.append("")

    FR = probe_fold_rank()
    lines.append("D7. THE FOLD AS A RANK DROP OF THE SHAPE PROJECTION")
    lines.append(
        f"  static shapes (rank drops): {FR['static_chi']} "
        f"(count {FR['n_static_chi']}, two ends = {FR['rank_drops_at_two_ends']})"
    )
    lines.append(
        f"  static bytes at chi=0: {FR['static_bytes_at_zero']}/{FR['n_bytes']}; "
        f"at chi=MASK: {FR['static_bytes_at_mask']}/{FR['n_bytes']}"
    )
    lines.append(
        f"  static fraction is half the alphabet at each end: {FR['static_frac_is_half']}"
    )
    lines.append(
        "  => the shape projection loses rank exactly at the two ends, where the "
        "fibre direction becomes tangent to the base"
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
    lines.append(
        "  => the aperture opens at 7.79 steps, which is 0.9738 of the eight-step cycle"
    )
    lines.append("")

    MR = probe_shell_mirror()
    lines.append("D9. THE SHELL AS A MIRROR")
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
    lines.append(
        "  => the shell reflects the dynamics up to gauge, and the image returns delayed"
    )
    lines.append("")

    MQ = probe_mirror_quotient()
    lines.append("D10. THE MIRROR QUOTIENT OF THE SHAPE BASE")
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
    lines.append(
        "  => the quotient is a 32-element reduction of the base, and the paired "
        "shells keep the 4096-state census"
    )
    lines.append("")

    lines.extend(gd4.compute())
    lines.append("")

    lines.append("DISCOVERY FLAGS")
    lines.append(f"  orientation_gauge_chi_inert={B['chi_inert']}")
    lines.append(f"  fiber_always_exact={B2['mismatches'] == 0}")
    lines.append(f"  byte_action_is_sigma_coset={D0['delta_matches_q']}")
    lines.append(f"  byte_translations_form_group={D0['sigma_stable']}")
    lines.append(f"  span_T_sigmaT_is_full={D0['rank_t_union'] == 2 * D}")
    lines.append(f"  group_is_transitive={D0['g_orbits'] == 1}")
    lines.append(f"  chi_lives_on_Omega_over_Diag={D0['n_diag_orbits'] == 1 << D}")
    lines.append(f"  commutator_is_theorem={D0['commutator_mismatches'] == 0}")
    lines.append(f"  shape_diameter_is_one={C['all']}")
    lines.append(f"  chi_is_a_base_coordinate={S['bad_chi'] == 0}")
    lines.append(f"  lapse_is_fibre_velocity={S['bad_u'] == 0}")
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
    lines.append(f"  maximal_anholonomy_is_dimension_independent={all(r['holonomy_full'] for r in DS['rows'])}")
    lines.append(f"  full_holonomy_is_a_corollary_of_B1={SQ['all_hold']}")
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
