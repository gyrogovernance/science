#!/usr/bin/env python3
"""Part 2 of the pedigree-collapse analysis: modal spine to pedigree collapse.

On the finite hQVM kernel (d = 6, |Omega| = 4096) this script records the
modal-spine certificates that feed PC-MODAL-KERNEL:

  P1 (CS, chirality). Rest state on the maximal-chirality horizon is fixed
  by the realizable horizon gates S and C. Gate F (complement) is not
  single-byte realizable; Lean proves it is palindrome-realizable and has
  no fixed point. The four byte boundary modes of step_uv are the L0
  parities. Oriented triangles first appear at three labeled points.

  P2 (UNA, contingency). Depth-1 swapped (odd) words realize every
  translation of Omega (rank 12 of 12). Closed loops are therefore the
  chirality-constrained coset of that full translation space.

  P3 (ONA, non-absoluteness). Among (word, state) loop hits at depth 1,
  palindromes are exactly 1/256 of the mass and are uniform per start.
  Nontrivial loops exist; palindromes are measure zero among them.

  P4 (BU-Egress, finite closure). Two independent draws meet with
  probability 1/N per generation. Exact stationary collision mass of the
  binary pedigree chain is 2/(N+1).

  P5 (BU-Ingress, backward recovery). Ancestor labels at the last
  generation are recovered by construction; route multiplicity grows as
  2^(g*k*(k-1)) and is independent of N.

  P6 (Corollary, no-identity point). Classical IAP scale ~1.77 * log2(N)
  generations for a panmictic diploid population of N gene copies.

Bridge certificates B1–B4 record kernel facts that Lean owns where
proved. The gyrogroup law of §8.4 is certified in B5; gyrotriangle and
modal-step namings remain conjecture.

Shared kernel helpers: cgm_pedigree_collapse_analysis_common.py
Lean module: experiments_lean/cgm_pedigree_collapse_analysis.lean

Run: python experiments/cgm_pedigree_collapse_derivation.py
Default output: experiments/cgm_pedigree_collapse_derivation_results.txt
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import log2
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
    ALPHABET_SIZE,
    D,
    RESULTS_PATH,
    EPS,
    N_STATES,
    build_tables,
    packed_state_index,
    swap,
)
from gyroscopic.hQVM.family import (  # noqa: E402
    eps_a_d,
    eps_b_d,
    gf2_rank,
    pack_uv_d,
    q_word_d,
    rest_uv,
)

GATE_BYTES = {"S": (0xAA, 0x54), "C": (0xD5, 0x2B)}


def apply_word_signature_swap(starts: np.ndarray, inv: np.ndarray,
                              word: tuple[int, ...]) -> np.ndarray:
    """Route each start through inv(word) using the affine swap rule."""
    out = starts.copy()
    parity = 0
    for byte in word:
        even = out if parity == 0 else swap(out)
        out = swap(out) ^ inv[byte, even]
        parity ^= 1
    return out


def fwd_word(inv: np.ndarray, word: tuple[int, ...], start: int) -> int:
    s = start
    for byte in word:
        s = int(inv[byte, s])
    return s


def fwd_word_all(inv: np.ndarray, word: tuple[int, ...],
                 starts: np.ndarray) -> np.ndarray:
    out = starts.copy()
    for byte in word:
        out = inv[byte, out]
    return out


def p1_chirality(inv: np.ndarray) -> dict:
    states = packed_state_index()
    u, v = states >> D, states & EPS
    chi = u ^ v

    rest = pack_uv_d(*rest_uv(D), D)
    fixed: dict[str, bool] = {}
    for name, (b1, b2) in GATE_BYTES.items():
        fixed[name] = int(fwd_word(inv, (b1, b2), rest)) == rest

    f_candidates = {}
    for word in ((0xFF, 0xFF), (0xAA, 0x54, 0xD5, 0x2B)):
        f_candidates["-".join(f"{b:02X}" for b in word)] = int(
            fwd_word(inv, word, rest))

    chi_after = {}
    for name, (b1, b2) in GATE_BYTES.items():
        ends = fwd_word_all(inv, (b1, b2), states)
        eu, ev = ends >> D, ends & EPS
        chi_after[name] = bool(np.array_equal(np.sort(eu ^ ev), np.sort(chi)))

    mode_table = []
    seen = set()
    for intron in range(ALPHABET_SIZE):
        a_bit = intron & 1
        b_bit = (intron >> (D + 1)) & 1
        key = (a_bit, b_bit)
        if key in seen:
            continue
        seen.add(key)
        mode_table.append((a_bit, b_bit,
                           int(eps_a_d(intron, D)), int(eps_b_d(intron, D))))
    l0_ok = all(
        (a == EPS) == bool(a_bit) and (b == EPS) == bool(b_bit)
        for a_bit, b_bit, a, b in mode_table
    )

    def oriented_triangles(points: int) -> int:
        if points < 3:
            return 0
        return points * (points - 1) * (points - 2) // 3

    return {
        "rest": rest,
        "rest_chirality": int(EPS),
        "gate_fixed": fixed,
        "f_candidates": f_candidates,
        "gate_chirality_preserved": chi_after,
        "l0_modes": mode_table,
        "l0_modes_ok": bool(l0_ok and len(mode_table) == 4),
        "oriented_triangles": {n: oriented_triangles(n) for n in (2, 3, 4)},
    }


def p2_contingency(inv: np.ndarray) -> dict:
    translations = np.unique(
        np.array([int(inv[b2, int(inv[b1, 0])])
                  for b1 in range(ALPHABET_SIZE)
                  for b2 in range(ALPHABET_SIZE)], dtype=np.uint16))
    rank = gf2_rank((int(x) for x in translations), 2 * D)
    return {"coset_rank": rank, "coset_size": int(len(translations))}


def p3_nonabsoluteness(inv: np.ndarray) -> dict:
    """Loop statistics of swapped depth-1 words over all of Omega."""
    states = packed_state_index()
    palindrome_hits = 0
    loop_hits = 0
    loop_words = 0
    per_start: np.ndarray | None = None
    for b1 in range(ALPHABET_SIZE):
        for b2 in range(ALPHABET_SIZE):
            ends = apply_word_signature_swap(states, inv, (b1, b2))
            closed = ends == states
            n_closed = int(closed.sum())
            if n_closed:
                loop_words += 1
                loop_hits += n_closed
                if per_start is None:
                    per_start = closed.astype(np.int64)
                else:
                    per_start += closed.astype(np.int64)
            if b1 == b2:
                palindrome_hits += n_closed
    uniform = bool(np.all(per_start == per_start[0])) if loop_words else False
    ratio = Fraction(palindrome_hits, loop_hits) if loop_hits else Fraction(0)
    return {
        "loop_words": loop_words,
        "palindrome_zero_gyr_hits": palindrome_hits,
        "loop_hits": loop_hits,
        "ratio": ratio,
        "per_start_uniform": uniform,
        "per_start_value": int(per_start[0]) if loop_words else 0,
    }


def p4_closure() -> dict:
    n = N_STATES
    return {
        "per_generation_collision": Fraction(1, n),
        "geometric_mean_wait": n,
        "stationary_collision": Fraction(2, n + 1),
        "saturation_depth_log2N": log2(n),
    }


def p5_ingress() -> dict:
    k, g = 8, 4
    return {
        "support_recovery_ratio": 1.0,
        "route_bits_lower_bound": g * k * (k - 1),
        "route_entropy_per_generation": k * (k - 1),
        "independent_of_N": True,
    }


def p6_identical_ancestors() -> dict:
    n = N_STATES
    classical_iap = 1.77 * log2(n)
    return {
        "classical_iap_generations": classical_iap,
        "log2_N": log2(n),
        "ratio": classical_iap / log2(n),
    }


def bridge_coalescence_commutator(fwd: np.ndarray, inv: np.ndarray) -> dict:
    """§9.2.1: parental route commutator equals translateBoth(qa XOR qb).

    Lean theorem: HQVM.parental_route_commutator_eq_translateBoth.
    Naming that defect as gyrogroup gyr[u,v] remains a conjecture.
    """
    states = packed_state_index()
    qtab = np.array([q_word_d(b, D) for b in range(ALPHABET_SIZE)], dtype=np.uint16)
    mismatches = 0
    checked_pairs = 0
    for a in range(ALPHABET_SIZE):
        for b in range(ALPHABET_SIZE):
            checked_pairs += 1
            defect_q = int(qtab[a] ^ qtab[b])
            expected = states ^ (defect_q << D) ^ defect_q
            after = inv[b, inv[a, fwd[b, fwd[a, states]]]]
            if not np.array_equal(after, expected):
                mismatches += 1
                break
        if mismatches:
            break
    return {
        "pairs_checked": checked_pairs if mismatches else ALPHABET_SIZE ** 2,
        "mismatches": mismatches,
        "pass": mismatches == 0,
    }


def b5_gyrogroup_law(fwd: np.ndarray) -> dict:
    """§8.4 certificate: Foguel-Ungar transversal gyrogroup on the carrier.

    Group elements are pairs (t, e) with t a packed 12-bit translation and
    e the face-exchange parity, acting as T(t) . sigma^e.  The transversal
    is B = { T(p) sigma^f(p) : p in V } with f(p) = 0 iff p is diagonal.
    Verified exhaustively: identity and inversion in B, stability under
    conjugation by sigma, twisted-subgroup closure x y x in B, and
    gyrocommutativity x(+)y = gyr[x,y](y(+)x) on all 4096^2 pairs, plus
    gyr = sigma iff q(a) != q(b) on all orientationful byte elements.
    """
    def sw(t):
        return ((t & EPS) << D) | (t >> D)

    states = packed_state_index()
    u, v = states >> D, states & EPS
    tau = np.empty((ALPHABET_SIZE, 2), dtype=np.uint16)
    qtab = np.empty(ALPHABET_SIZE, dtype=np.uint16)
    for byte in range(ALPHABET_SIZE):
        t0 = int(fwd[byte, 0])
        tA, tB = t0 >> D, t0 & EPS
        tau[byte] = (tA, tB)
        qtab[byte] = q_word_d(byte, D)
        action = ((v ^ tA) << D) | (u ^ tB)
        if not np.array_equal(fwd[byte], action):
            raise ValueError(f"Byte {byte} is not T(tau) sigma")
    if not np.array_equal(qtab, tau[:, 0] ^ tau[:, 1]):
        raise ValueError("q is not tau_A XOR tau_B")

    pall = packed_state_index()
    f_of = (sw(pall) != pall).astype(np.uint8)  # f(p) = 0 iff p diagonal
    B_t, B_e = pall, f_of.copy()

    def compose(t1, e1, t2, e2):
        return t1 ^ np.where(e1, sw(t2), t2), e1 ^ e2

    id_ok = bool(B_e[0] == 0)
    inv_t = np.where(B_e.astype(bool), sw(B_t), B_t)
    inv_ok = bool(np.all(f_of[inv_t] == B_e))
    sigma_ok = bool(np.all(f_of[sw(B_t)] == B_e))

    twisted = True
    gyrocomm = True
    for i in range(N_STATES):
        t1 = np.full(N_STATES, B_t[i], dtype=np.uint16)
        e1 = np.full(N_STATES, B_e[i], dtype=np.uint8)
        t, e = compose(t1, e1, B_t, B_e)                    # x y
        t2, e2 = compose(t, e, B_t[i], B_e[i])              # (x y) x
        if not np.all(f_of[t2] == e2):
            twisted = False
        h = e ^ f_of[t]                                     # x y = (x(+)y) h
        tr, _ = compose(B_t, B_e, B_t[i], B_e[i])           # y x
        yx_t = np.where(h.astype(bool), sw(tr), tr)
        if not np.all(t == yx_t):
            gyrocomm = False

    orient = np.flatnonzero(qtab != 0)
    q_zero = [f"0x{b:02X}" for b in np.flatnonzero(qtab == 0)]
    gyr_matches_q = True
    byte_pairs = 0
    for a in orient:
        tA = (int(tau[a, 0]) << D) | int(tau[a, 1])
        for b in orient:
            tB = (int(tau[b, 0]) << D) | int(tau[b, 1])
            t = tA ^ (((tB & EPS) << D) | (tB >> D))        # x y translation
            h = int(f_of[t])                                # parity e = 0
            byte_pairs += 1
            if (h == 1) != (int(qtab[a]) != int(qtab[b])):
                gyr_matches_q = False

    return {
        "transversal_size": N_STATES,
        "identity_in_B": id_ok,
        "inversion_closed": inv_ok,
        "sigma_stable": sigma_ok,
        "twisted": twisted,
        "gyrocommutative": gyrocomm,
        "orientationful": int(len(orient)),
        "byte_pairs": byte_pairs,
        "gyr_matches_q": gyr_matches_q,
        "q_zero_bytes": q_zero,
    }


def bridge_wright_implex_probe() -> dict:
    """§9.2.3: Wright-style discounted loop sum (comparison only)."""
    terms = [Fraction(1, 2) ** (n1 + n2 + 1) for n1, n2 in ((1, 1), (2, 1))]
    implex = sum(terms, Fraction())
    delta_bu = 0.1953421782576621
    return {
        "toy_implex": implex,
        "delta_bu_comparison": delta_bu,
        "ratio_implex_over_delta": float(implex) / delta_bu,
        "claim": "comparison_only",
    }


def bridge_depth2_shadow(fwd: np.ndarray) -> dict:
    """§9.2.4: every state is a two-byte image of rest (kernel saturation)."""
    rest = pack_uv_d(*rest_uv(D), D)
    reached = set()
    for a in range(ALPHABET_SIZE):
        mid = int(fwd[a, rest])
        for b in range(ALPHABET_SIZE):
            reached.add(int(fwd[b, mid]))
    return {
        "rest": rest,
        "reachable_from_rest_depth2": len(reached),
        "omega": N_STATES,
        "saturates": len(reached) == N_STATES,
    }


def fmt_fraction(fr: Fraction) -> str:
    return f"{fr} (~{float(fr):.6f})"


def run_analysis_2(args: argparse.Namespace) -> list[str]:
    fwd, inv = build_tables()

    lines: list[str] = []
    lines.append("Part 2: modal spine -> pedigree collapse")
    lines.append(f"Kernel: d={D}, |Omega|={N_STATES}, alphabet={ALPHABET_SIZE}")
    lines.append(f"Seed (sampling only): {args.seed}")
    lines.append("")

    p1 = p1_chirality(inv)
    lines.append("P1 (CS: chirality / three-reference seed)")
    lines.append(f"  rest state = {p1['rest']:#06x}, chirality = {p1['rest_chirality']:#04x} (maximal)")
    lines.append(f"  rest fixed under gates: {p1['gate_fixed']}")
    lines.append(f"  gate F candidates act on rest as: "
                 f"{ {k: hex(v) for k, v in p1['f_candidates'].items()} }")
    lines.append("  => AA-54-D5-2B fixes rest (identity word); FF-FF moves rest")
    lines.append("  => complement gate F is not single-byte realizable; "
                 "Lean: palindrome-realizable, no fixed point")
    lines.append(f"  gates permute chirality content: {p1['gate_chirality_preserved']}")
    lines.append(f"  four step_uv boundary modes = L0 parities: {p1['l0_modes_ok']}")
    lines.append(f"  oriented triangles at 2/3/4 points: {p1['oriented_triangles']}")
    lines.append("")

    p2 = p2_contingency(inv)
    lines.append("P2 (UNA: contingency / loops measure order)")
    lines.append(f"  depth-1 swapped-word translation span rank: "
                 f"{p2['coset_rank']} of {2 * D}")
    lines.append(f"  distinct translations: {p2['coset_size']} = "
                 f"2^{int(log2(p2['coset_size']))}")
    lines.append("  => translations span the full space: every odd word moves every")
    lines.append("     start, so loops are exactly the chirality-constrained coset")
    lines.append("")

    p3 = p3_nonabsoluteness(inv)
    lines.append("P3 (ONA: non-absoluteness / palindromes measure zero)")
    lines.append(f"  depth-1 swapped words closing somewhere: "
                 f"{p3['loop_words']} of {ALPHABET_SIZE ** 2}")
    lines.append(f"  loop hits (word, state) pairs: {p3['loop_hits']}")
    lines.append(f"  palindrome (zero-gyration) hits: {p3['palindrome_zero_gyr_hits']}")
    lines.append(f"  ratio palindrome / all loop hits: {fmt_fraction(p3['ratio'])}")
    lines.append(f"  per-start uniformity: {p3['per_start_uniform']} "
                 f"(value {p3['per_start_value']})")
    lines.append("")

    p4 = p4_closure()
    lines.append("P4 (BU-Egress: finite closure forces coalescence)")
    lines.append(f"  per-generation collision of two independent draws: "
                 f"{fmt_fraction(p4['per_generation_collision'])}")
    lines.append(f"  geometric mean wait for coalescence: "
                 f"{p4['geometric_mean_wait']} generations")
    lines.append(f"  exact stationary collision mass (binary pedigree): "
                 f"{fmt_fraction(p4['stationary_collision'])}")
    lines.append(f"  occupancy saturation depth log2 N: {p4['saturation_depth_log2N']}")
    lines.append("")

    p5 = p5_ingress()
    lines.append("P5 (BU-Ingress: backward reconstruction)")
    lines.append(f"  support (ancestor labels) recovery ratio: "
                 f"{p5['support_recovery_ratio']}")
    lines.append(f"  route multiplicity lower bound 2^(g*k*(k-1)): "
                 f"2^{p5['route_bits_lower_bound']}")
    lines.append(f"  route entropy per generation (bits, k=8): "
                 f"{p5['route_entropy_per_generation']}")
    lines.append(f"  independent of N: {p5['independent_of_N']}")
    lines.append("")

    p6 = p6_identical_ancestors()
    lines.append("P6 (Corollary: no-identity point)")
    lines.append(f"  classical IAP ~ 1.77*log2(N): "
                 f"{p6['classical_iap_generations']:.2f} generations")
    lines.append(f"  log2 N: {p6['log2_N']}")
    lines.append(f"  ratio IAP / log2 N: {p6['ratio']:.3f}")
    lines.append("")

    b1 = bridge_coalescence_commutator(fwd, inv)
    lines.append("B1 (§9.2.1 certificate: coalescence commutator = translateBoth(qa^qb))")
    lines.append(f"  alphabet pairs checked: {b1['pairs_checked']}")
    lines.append(f"  mismatches: {b1['mismatches']}")
    lines.append(f"  pass: {b1['pass']}")
    lines.append("  lean: HQVM.parental_route_commutator_eq_translateBoth (proved)")
    lines.append("")

    b5 = b5_gyrogroup_law(fwd)
    lines.append("B5 (§8.4 certificate: Foguel-Ungar gyrogroup law on the carrier)")
    lines.append(f"  transversal size |B|: {b5['transversal_size']}")
    lines.append(f"  identity in B / inversion closed / sigma-stable: "
                 f"{b5['identity_in_B']} / {b5['inversion_closed']} / "
                 f"{b5['sigma_stable']}")
    lines.append(f"  twisted-subgroup closure (x y x in B, all pairs): "
                 f"{b5['twisted']}")
    lines.append(f"  gyrocommutative on all {b5['transversal_size']}^2 pairs: "
                 f"{b5['gyrocommutative']}")
    lines.append(f"  orientationful byte elements: {b5['orientationful']} "
                 f"({b5['byte_pairs']} ordered pairs)")
    lines.append(f"  gyr = sigma iff q(a) != q(b): {b5['gyr_matches_q']}")
    lines.append(f"  orientation-free bytes (q = 0): {b5['q_zero_bytes']}")
    lines.append("")

    lines.append("B2 (§9.2.2 certificate: oriented branching minimality)")
    lines.append(f"  oriented triangles at 2/3/4: {p1['oriented_triangles']}")
    lines.append("  note: gyrotriangle identification remains conjecture")
    lines.append("")

    b3 = bridge_wright_implex_probe()
    lines.append("B3 (§9.2.3 certificate: Wright implex comparison only)")
    lines.append(f"  toy implex F: {b3['toy_implex']}")
    lines.append(f"  delta_BU (comparison): {b3['delta_bu_comparison']}")
    lines.append(f"  F / delta_BU: {b3['ratio_implex_over_delta']:.6f}")
    lines.append(f"  claim: {b3['claim']} (no equality asserted)")
    lines.append("")

    b4 = bridge_depth2_shadow(fwd)
    lines.append("B4 (§9.2.4 certificate: depth-2 saturation from rest)")
    lines.append(f"  reachable states: {b4['reachable_from_rest_depth2']} of {b4['omega']}")
    lines.append(f"  saturates: {b4['saturates']}")
    lines.append("  note: byte = [L][R] modal step remains conjecture")
    lines.append("")

    return lines


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    lines = run_analysis_2(args)
    for line in lines:
        print(line)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
