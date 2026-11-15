#!/usr/bin/env python3
"""Descent, common ancestry and observation loss on the finite hQVM kernel.

Three constructions have different meanings here:

* A word cone enumerates all byte histories. Every byte acts bijectively;
  repeated endpoints describe histories with a common endpoint.
* A shared byte applies the same permutation to all lineages. Distinct
  states remain distinct, even when a coarse observation identifies them.
* A parent map draws an independent byte for each state and generation.
  Repeated visits to a state reuse that parent, so lineages stay joined.
  Two parent maps per generation define a binary pedigree.

Exact predictions follow from the affine inverse rule x -> S*x + t,
where S swaps the two coordinates and t is uniform on a binary subspace
H. The sampled experiments compare first meetings and shared-parent
pedigrees with those predictions and with uniform-parent controls.

Shared kernel helpers live in cgm_pedigree_collapse_analysis_common.py.
Lean ownership of the exact kernel identities is in
experiments_lean/cgm_pedigree_collapse_analysis.lean (PC-MODAL-KERNEL).

Run: python experiments/cgm_pedigree_collapse_analysis.py
Default output: experiments/cgm_pedigree_collapse_analysis_results.txt
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from math import comb, expm1, log, log1p, log2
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
    RESULTS_PATH,
    D,
    EPS,
    N_STATES,
    build_tables,
    packed_state_index,
    swap,
)
from gyroscopic.hQVM.family import (  # noqa: E402
    gf2_rank,
    pack_uv_d,
    rest_uv,
)


def state_shell_table() -> np.ndarray:
    return np.array([((s >> D) ^ (s & EPS)).bit_count()
                     for s in range(N_STATES)], dtype=np.uint8)


def restricted_alphabets(qtab: np.ndarray) -> dict[int, np.ndarray]:
    """All bytes with q in each canonical coordinate subspace Q_r."""
    return {
        rank: np.flatnonzero((qtab & (EPS ^ ((1 << rank) - 1))) == 0)
        for rank in range(D + 1)
    }


@dataclass(frozen=True)
class AffineGeometry:
    """Uniform translation subspace and its orbit through one origin."""

    alphabet: np.ndarray
    carrier: np.ndarray
    translation_size: int
    overlap_size: int

    @property
    def size(self) -> int:
        return len(self.carrier)

    @property
    def mean_meeting_distinct(self) -> Fraction:
        """Mean first meeting for a uniformly chosen distinct pair.

        Let C = S(H) minus zero and O = K minus S(H), with K=H+S(H).
        Conditional means are N and N+M/J, where M=|H|, J=|H intersect
        S(H)|, and N=M*M/J. The initial difference is uniform on K minus zero.
        """
        n, m, j = self.size, self.translation_size, self.overlap_size
        if n == 1:
            raise ValueError("A singleton carrier has no distinct pair")
        return Fraction(n) + Fraction((n - m) * m, (n - 1) * j)

    def transient_matrix(self) -> tuple[tuple[Fraction, Fraction], ...]:
        m, j = self.translation_size, self.overlap_size
        return ((Fraction(j - 1, m), Fraction(m - j, m)),
                (Fraction(j, m), Fraction(m - j, m)))


def affine_geometry(inv: np.ndarray, alphabet: np.ndarray,
                    origin: int) -> AffineGeometry:
    """Recover H and K from the implemented maps, including the boundary bit.

    For q in Q, H={(q+a*eps, a*eps): q in Q, a in GF(2)}.
    Thus |K|=|Q|*|Q+span(eps)|. The coordinate rank-r carriers have
    2^(2r+1) states for r<d and 2^(2d) states for r=d.
    """
    translations, multiplicities = np.unique(inv[alphabet, 0],
                                             return_counts=True)
    rank = gf2_rank((int(x) for x in translations), 2 * D)
    if (0 not in translations or len(translations) != 1 << rank
            or np.any(multiplicities != multiplicities[0])):
        raise ValueError("Alphabet must give a uniform translation subspace")
    states = packed_state_index()
    for byte in alphabet:
        if not np.array_equal(inv[byte], swap(states) ^ inv[byte, 0]):
            raise ValueError("Inverse map does not have the common swap rule")
    swapped = swap(translations)
    differences = np.unique((translations[:, None] ^ swapped).ravel())
    overlap = len(np.intersect1d(translations, swapped))
    if len(differences) * overlap != len(translations) ** 2:
        raise ValueError("Translation subspace dimensions disagree")
    offset = int(swap(np.array([origin], dtype=np.uint16))[0]) ^ origin
    if offset not in differences:
        raise ValueError("Origin has a separate alternating affine orbit")
    carrier = np.sort(differences ^ origin)
    return AffineGeometry(alphabet, carrier, len(translations), overlap)


def word_layers(start: int, inv: np.ndarray, alphabet: np.ndarray,
                max_depth: int):
    """Yield exact history multiplicities using arbitrary-size integers.

    Every previous multiplicity contributes to each successor. Retaining
    only the distinct frontier would discard repeated words after depth 1.
    """
    counts = np.zeros(N_STATES, dtype=object)
    counts[start] = 1
    for depth in range(max_depth + 1):
        if sum(counts) != len(alphabet) ** depth:
            raise ValueError("History multiplicity failed conservation")
        yield depth, counts
        if depth < max_depth:
            following = np.zeros(N_STATES, dtype=object)
            for byte in alphabet:
                # Each map is a permutation, so every indexed target is unique.
                following[inv[byte]] += counts
            counts = following


def occupancy_expectation(population: int, slots: int) -> float:
    """Distinct labels in independent uniform draws into one generation."""
    if population < 1 or slots < 0:
        raise ValueError("Population must be positive and slots nonnegative")
    if population == 1:
        return float(slots > 0)
    return -population * expm1(slots * log1p(-1 / population))


def no_collision_probability(population: int, slots: int) -> float:
    """Exact occupancy probability, evaluated as a stable finite product."""
    if population < 1 or slots < 0:
        raise ValueError("Population must be positive and slots nonnegative")
    if slots > population:
        return 0.0
    probability = 1.0
    for occupied in range(slots):
        probability *= 1 - occupied / population
    return probability


def exact_meeting_profile(geometry: AffineGeometry, horizon: int) -> dict:
    """First-hit survival from the two transient difference classes.

    Each lineage draws its own byte before meeting. Equivalently, the
    two lineages follow a generation-specific random parent map whose
    parent choices are independent across distinct current states.
    """
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    n, m, j = geometry.size, geometry.translation_size, geometry.overlap_size
    if n < 2:
        raise ValueError("First-hit calculation requires distinct states")
    c, other = (m - 1) / (n - 1), (n - m) / (n - 1)
    survival = np.empty(horizon + 1, dtype=float)
    hazard = np.empty(horizon, dtype=float)
    survival[0] = 1.0
    for step in range(1, horizon + 1):
        hazard[step - 1] = c / (m * (c + other)) if c + other else 0.0
        c, other = (c * (j - 1) + other * j) / m, (c + other) * (m - j) / m
        survival[step] = c + other
    return {
        "survival": survival,
        "hazard": hazard,
        "restricted_mean": float(survival[:-1].sum()),
        "mean": geometry.mean_meeting_distinct,
    }


def sample_pair_meetings(inv: np.ndarray, geometry: AffineGeometry,
                         trials: int, horizon: int, seed: int) -> dict:
    """Draw distinct starting states on this carrier and retain censoring.

    The first meeting identifies a shared parent in the random parent-map
    interpretation. A common byte for every state gives a different
    coupling: its permutation preserves every distinction.
    """
    if trials < 1 or horizon < 1 or geometry.size < 2:
        raise ValueError("Use positive trials/horizon and at least two states")
    rng = np.random.default_rng(seed)
    n = geometry.size
    a_index = rng.integers(0, n, size=trials)
    b_index = (a_index + rng.integers(1, n, size=trials)) % n
    a, b = geometry.carrier[a_index].copy(), geometry.carrier[b_index].copy()
    times = np.full(trials, -1, dtype=np.int64)
    meeting_states = np.full(trials, -1, dtype=np.int64)
    for step in range(1, horizon + 1):
        active = np.flatnonzero(times < 0)
        if len(active) == 0:
            break
        a[active] = inv[rng.choice(geometry.alphabet, len(active)), a[active]]
        b[active] = inv[rng.choice(geometry.alphabet, len(active)), b[active]]
        met = active[a[active] == b[active]]
        times[met], meeting_states[met] = step, a[met]
    observed = times > 0
    durations = np.where(observed, times, horizon)
    return {
        "times": times,
        "states": meeting_states,
        "events": int(observed.sum()),
        "censored": int((~observed).sum()),
        "restricted_mean": float(durations.mean()),
        "restricted_mean_se": (float(durations.std(ddof=1) / np.sqrt(trials))
                               if trials > 1 else float("nan")),
        "event_only_mean": float(times[observed].mean()) if observed.any() else None,
    }


def binary_collision_prediction(geometry: AffineGeometry, generations: int,
                                 uniform_parents: bool = False) -> np.ndarray:
    """Expected sum of squared ancestry weights at each generation.

    Two routes at the same ancestor choose the same parent slot with
    probability 1/2. Otherwise they follow independently assigned parents.
    This gives a three-class chain on zero, C and O. Its stationary
    zero mass is 2/(N+1): halving the departure rate from zero doubles its
    stationary weight relative to each of the other N-1 differences.
    """
    n, m, j = geometry.size, geometry.translation_size, geometry.overlap_size
    collision = np.ones(generations + 1, dtype=float)
    if uniform_parents:
        for generation in range(generations):
            collision[generation + 1] = 1 / n + (1 - 1 / n) * collision[generation] / 2
        return collision
    transition = np.array([
        [(m + 1) / (2 * m), (j - 1) / (2 * m), (m - j) / (2 * m)],
        [1 / m, (j - 1) / m, (m - j) / m],
        [0, j / m, (m - j) / m],
    ])
    distribution = np.array([1.0, 0.0, 0.0])
    for generation in range(generations):
        distribution = distribution @ transition
        collision[generation + 1] = distribution[0]
    return collision


def binary_pedigree_profile(inv: np.ndarray, geometry: AffineGeometry,
                            origin: int, trials: int, generations: int,
                            seed: int, uniform_parents: bool = False) -> dict:
    """Sample two generation-specific parents per distinct ancestor.

    Parent slots are independent, with repeated parents allowed. Once two
    paths reach the same state in one generation, they reuse both parents
    in the next generation. Multiplicity counts retain those paths.
    """
    if trials < 1 or not 0 <= generations <= 60:
        raise ValueError("Use positive trials and between 0 and 60 generations")
    if origin not in geometry.carrier:
        raise ValueError("Origin must lie in the selected carrier")
    rng = np.random.default_rng(seed)
    support = np.zeros((trials, generations + 1), dtype=np.int64)
    effective = np.zeros_like(support, dtype=float)
    entropy = np.zeros_like(support, dtype=float)
    for trial in range(trials):
        counts = np.zeros(N_STATES, dtype=np.int64)
        counts[origin] = 1
        for generation in range(generations + 1):
            active = np.flatnonzero(counts)
            probabilities = counts[active].astype(float) / float(1 << generation)
            support[trial, generation] = len(active)
            effective[trial, generation] = 1 / float(probabilities @ probabilities)
            entropy[trial, generation] = -float(probabilities @ np.log2(probabilities))
            if generation == generations:
                break
            if uniform_parents:
                parents = rng.choice(geometry.carrier, size=(2, len(active)))
            else:
                parent_bytes = rng.choice(geometry.alphabet, size=(2, len(active)))
                parents = inv[parent_bytes, active]
            following = np.zeros_like(counts)
            for parent_slot in parents:
                np.add.at(following, parent_slot, counts[active])
            if int(following.sum()) != 1 << (generation + 1):
                raise ValueError("Binary pedigree lost path multiplicity")
            counts = following
    return {"support": support, "effective": effective, "entropy": entropy}


def thermal_collision(weight: Fraction) -> tuple[Fraction, Fraction]:
    """Partition sum and state-collision probability for weight^shell.

    Shell k contains 2^d * C(d,k) states, each with weight^k. Squaring
    the normalized state probabilities gives Z(weight^2)/Z(weight)^2.
    """
    if weight < 0:
        raise ValueError("Shell weight must be nonnegative")
    partition = sum((Fraction(1 << D) * comb(D, k) * weight ** k
                     for k in range(D + 1)), Fraction())
    squared_weights = sum((Fraction(1 << D) * comb(D, k) * weight ** (2 * k)
                           for k in range(D + 1)), Fraction())
    collision = squared_weights / partition ** 2
    formula = (1 + weight ** 2) ** D / ((1 << D) * (1 + weight) ** (2 * D))
    if collision != formula:
        raise ValueError("Shell census and partition formula disagree")
    return partition, collision


def run_analysis_1(args: argparse.Namespace) -> list[str]:
    lines: list[str] = []

    def emit(message: str = "") -> None:
        print(message)
        lines.append(message)

    emit("Descent and ancestry on the hQVM kernel")
    emit("Exact finite calculations and sampled parent-map experiments")
    emit(f"Parameters: seed={args.seed}, pair_trials={args.pair_trials}, "
         f"horizon={args.horizon}, pedigree_trials={args.pedigree_trials}, "
         f"generations={args.generations}")
    emit()
    _fwd, inv, qtab = build_tables(with_q=True)
    rest = pack_uv_d(*rest_uv(D), D)
    alphabets = restricted_alphabets(qtab)
    geometries = {rank: affine_geometry(inv, alphabet, rest)
                  for rank, alphabet in alphabets.items()}
    full = geometries[D]
    shells = state_shell_table()

    emit("[1] Exact word counts, endpoint uncertainty and return probabilities")
    emit("depth | distinct | multiplicity min/max | H(endpoint) | "
         "H(word | endpoint) | P(return)")
    for depth, counts in word_layers(rest, inv, full.alphabet, 8):
        positive = [int(count) for count in counts if count]
        total = ALPHABET_SIZE ** depth
        probabilities = np.asarray(positive, dtype=float) / float(total)
        endpoint_entropy = -float(probabilities @ np.log2(probabilities))
        route_entropy = depth * log2(ALPHABET_SIZE) - endpoint_entropy
        return_probability = Fraction(int(counts[rest]), total)
        emit(f"{depth:5d} | {len(positive):8d} | {min(positive)}/{max(positive)} | "
             f"{endpoint_entropy:.6f} | {route_entropy:.6f} | {return_probability}")
    emit("Word histories have 256 choices per step. Binary parent histories "
         "have two choices per generation.")
    emit("For the full alphabet: H(endpoint)=7 bits at depth 1 and 12 bits "
         "at depth >=2. H(word|endpoint)=1 and 8*depth-12 bits respectively.")
    discount = Fraction(1, 2)
    return_one = Fraction(int(np.count_nonzero(inv[:, rest] == rest)), ALPHABET_SIZE)
    discounted_return = (discount * return_one
                         + discount ** 2 / (full.size * (1 - discount)))
    emit(f"Normalized discounted return sum, sum_(n>=1) (1/2)^n P^n(x,x): "
         f"{discounted_return} = {float(discounted_return):.9f}")
    emit()

    emit("[2] Exact affine carriers and first-meeting predictions")
    emit("r | bytes | |H| | |H intersect S(H)| | carrier | E[T] distinct starts")
    for rank, geometry in geometries.items():
        predicted = 1 << (2 * rank + (rank < D))
        if geometry.size != predicted:
            raise ValueError("Coordinate-subspace carrier formula disagrees")
        mean = geometry.mean_meeting_distinct
        emit(f"{rank} | {len(geometry.alphabet):5d} | {geometry.translation_size:3d} | "
             f"{geometry.overlap_size:19d} | {geometry.size:7d} | "
             f"{mean} = {float(mean):.6f}")
    emit("K=H+S(H), N=|K|, M=|H|, J=|H intersect S(H)|, N=M^2/J.")
    emit("First-hit transient classes: C=S(H) minus zero; O=K minus S(H).")
    emit("Q=[[(J-1)/M, (M-J)/M], [J/M, (M-J)/M]].")
    emit("E[T|C]=N; E[T|O]=N+M/J. Mean for uniform distinct starts: "
         "N + (N-M)*M/((N-1)*J).")
    emit("One shared byte per generation sends the difference to S(difference); "
         "distinct full states remain distinct for every history.")
    emit()

    emit("[3] Sampled first meetings under independently assigned parents")
    emit("Starts are uniform distinct pairs on each stated carrier.")
    emit("RMST is mean min(T,horizon); it includes every censored pair.")
    emit("r | trials | horizon | events | censored | RMST observed+/-SE/exact | "
         "tail observed/exact")
    full_sample = None
    for rank, geometry in geometries.items():
        trials = args.pair_trials if rank == D else min(args.pair_trials, 800)
        horizon = args.horizon if rank == D else min(args.horizon, max(64, 5 * geometry.size))
        exact = exact_meeting_profile(geometry, horizon)
        sampled = sample_pair_meetings(inv, geometry, trials, horizon, args.seed + rank)
        if rank == D:
            full_sample = sampled
        emit(f"{rank} | {trials:6d} | {horizon:7d} | {sampled['events']:6d} | "
             f"{sampled['censored']:8d} | {sampled['restricted_mean']:.4f}"
             f"+/-{sampled['restricted_mean_se']:.4f}/"
             f"{exact['restricted_mean']:.4f} | {sampled['censored']/trials:.6f}/"
             f"{exact['survival'][-1]:.6f}")
        first_hazards = ", ".join(f"{value:.9f}" for value in exact["hazard"][:2])
        emit(f"    hazards from step 1 onward: {first_hazards}; "
             f"unrestricted exact mean {float(exact['mean']):.6f}")
    emit("For a shared parent map, both paths use the same parent after their "
         "first meeting. Independent walkers can subsequently separate.")
    emit()

    emit("[4] State identity and equality of observations")
    shell_counts = np.bincount(shells, minlength=D + 1)
    shell_collision = sum((Fraction(int(count), N_STATES) ** 2
                           for count in shell_counts), Fraction())
    emit(f"Uniform independent states: P(same state)=1/{N_STATES}; "
         f"P(same chirality)=1/{1 << D}; P(same shell)={shell_collision} "
         f"= {comb(2*D, D)}/{1 << (2*D)}.")
    emit("These collision probabilities refer to samples at one time. "
         "First-hit waiting times also depend on temporal correlations.")
    if full_sample is not None:
        meeting_states = full_sample["states"]
        events = meeting_states[meeting_states >= 0]
        event_shells = np.bincount(shells[events], minlength=D + 1)
        emit("First-meeting shell counts, conditional on a recorded meeting:")
        for shell, count in enumerate(event_shells):
            observed = count / len(events) if len(events) else float("nan")
            emit(f"  shell {shell}: count={count}, observed={observed:.6f}, "
                 f"uniform-carrier prediction={shell_counts[shell]/N_STATES:.6f}")
    emit("Independent draws with shell weight lambda^k:")
    emit("Z(lambda)=64*(1+lambda)^6; C(lambda)=Z(lambda^2)/Z(lambda)^2.")
    for weight in (Fraction(), Fraction(1, 4), Fraction(1, 2), Fraction(1)):
        partition, collision = thermal_collision(weight)
        emit(f"  lambda={weight}: Z={partition}, collision={float(collision):.9f}, "
             f"effective states={float(1/collision):.6f}")
    emit("Thermal collision counts describe draws from the stated distribution; "
         "a dynamical return time also requires its transition rule.")
    emit()

    emit("[5] Flat occupancy and two-parent pedigrees")
    emit("Each pedigree reuses both parents of a repeated ancestor within "
         "each generation. Parent assignments are resampled between generations.")
    emit("The uniform control samples both parents from the whole carrier. "
         "The kernel pedigree samples them through inverse byte transitions.")
    kernel_pedigree = binary_pedigree_profile(
        inv, full, rest, args.pedigree_trials, args.generations, args.seed + 101)
    uniform_pedigree = binary_pedigree_profile(
        inv, full, rest, args.pedigree_trials, args.generations, args.seed + 202,
        uniform_parents=True)
    collision_k = binary_collision_prediction(full, args.generations)
    collision_u = binary_collision_prediction(full, args.generations, uniform_parents=True)
    emit("g | slots | flat E[support] | kernel support/effective | "
         "uniform-parent support/effective | kernel/uniform entropy")
    for generation in range(args.generations + 1):
        slots = 1 << generation
        support_k = kernel_pedigree["support"][:, generation].mean()
        support_u = uniform_pedigree["support"][:, generation].mean()
        effective_k = kernel_pedigree["effective"][:, generation].mean()
        effective_u = uniform_pedigree["effective"][:, generation].mean()
        entropy_k = kernel_pedigree["entropy"][:, generation].mean()
        entropy_u = uniform_pedigree["entropy"][:, generation].mean()
        emit(f"{generation:2d} | {slots:18d} | {occupancy_expectation(full.size, slots):.3f} | "
             f"{support_k:.3f}/{effective_k:.3f} | {support_u:.3f}/{effective_u:.3f} | "
             f"{entropy_k:.6f}/{entropy_u:.6f}")
    emit("Effective ancestors = 1/sum(p_i^2), where p_i is the fraction of "
         "binary histories reaching ancestor i. Counts and weights retain "
         "different parts of the ancestry.")
    emit("Mean collision across pedigrees, compared with exact finite-generation expectations:")
    emit("g | kernel observed+/-SE/predicted | uniform-parent observed+/-SE/predicted")
    for generation in range(args.generations + 1):
        values_k = 1 / kernel_pedigree["effective"][:, generation]
        values_u = 1 / uniform_pedigree["effective"][:, generation]
        observed_k, observed_u = values_k.mean(), values_u.mean()
        if args.pedigree_trials > 1:
            se_k = values_k.std(ddof=1) / np.sqrt(args.pedigree_trials)
            se_u = values_u.std(ddof=1) / np.sqrt(args.pedigree_trials)
        else:
            se_k = se_u = float("nan")
        emit(f"{generation:2d} | {observed_k:.9f}+/-{se_k:.9f}/{collision_k[generation]:.9f} | "
             f"{observed_u:.9f}+/-{se_u:.9f}/{collision_u[generation]:.9f}")
    emit("Stationary expected collision is 2/(N+1) in both parent-map ensembles. "
         "The reciprocal of this mean is (N+1)/2; averaging the reciprocal "
         "collision of individual pedigrees is a separate statistic.")
    emit("Uniform-parent conditional expectation: E[A_(g+1)|A_g=a] = "
         "N*(1-(1-1/N)^(2*a)). Its large-N support fraction obeys "
         "x_(g+1)=1-exp(-2*x_g), with positive fixed point about 0.796812.")
    emit("This conditional recurrence uses distinct current ancestors; the "
         "flat occupancy curve treats all 2^g slots as independent draws.")
    emit("For N=4096, 2^6=64 slots give occupancy no-collision probability "
         f"{no_collision_probability(N_STATES, 1 << 6):.6f}. At 2^12=N "
         f"slots, expected coverage is {occupancy_expectation(N_STATES, N_STATES)/N_STATES:.6f}.")
    emit("The sqrt(N) collision scale and N-slot coverage scale describe "
         "different observables. Complete independent-draw coverage has "
         "the coupon-collector scale N*log(N).")
    emit(f"N*log(N) = {N_STATES * log(N_STATES):.3f} independent slots.")

    return lines


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    parser.add_argument("--pair-trials", type=int, default=4000)
    parser.add_argument("--horizon", type=int, default=20000)
    parser.add_argument("--pedigree-trials", type=int, default=64)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.pair_trials, args.horizon, args.pedigree_trials) < 1:
        parser.error("Trial counts and horizon must be positive")
    if not 0 <= args.generations <= 60:
        parser.error("Generations must lie between 0 and 60")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    return args


def main() -> None:
    args = _parse_args()
    lines = run_analysis_1(args)
    for line in lines:
        print(line)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
