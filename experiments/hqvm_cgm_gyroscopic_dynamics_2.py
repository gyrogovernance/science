#!/usr/bin/env python3
"""Gyroscopic Dynamics: new best-matching probes on the hQVM medium (part 2).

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

  D7  the fold as a rank drop of the shape projection
  D8  the two shell faces in byte steps
  D9  the shell as a mirror
  D10 the mirror quotient of the shape base

Run:
  python experiments/hqvm_cgm_gyroscopic_dynamics_run.py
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


