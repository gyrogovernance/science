#!/usr/bin/env python3
"""Shared hQVM kernel helpers for the pedigree-collapse analysis.

Companions:
  experiments/cgm_pedigree_collapse_analysis_1.py
  experiments/cgm_pedigree_collapse_analysis_2.py
  experiments/cgm_pedigree_collapse_analysis_run.py

Locked certificate:
  experiments/cgm_pedigree_collapse_analysis_results.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gyroscopic.hQVM.family import (  # noqa: E402
    enumerate_bytes,
    eps_a_d,
    eps_b_d,
    intron_from_byte,
    intron_micro_ref_d,
    mask_d,
    q_word_d,
)

D = 6
N_STATES = 1 << (2 * D)
ALPHABET_SIZE = 1 << (D + 2)
EPS = mask_d(D)
RESULTS_PATH = Path(__file__).with_name(
    "cgm_pedigree_collapse_analysis_results.txt")


def packed_state_index() -> np.ndarray:
    """All packed Omega states as uint16.

    Uses array(range(...)) because NumPy 2.4.4 on this Python 3.15 host
    rejects np.arange(..., dtype=uint16) with 'cannot compute length'.
    """
    return np.array(range(N_STATES), dtype=np.uint16)


def swap(states: np.ndarray) -> np.ndarray:
    """Swap the two d-bit coordinates of packed states."""
    return ((states & EPS) << D) | (states >> D)


def build_tables(*, with_q: bool = False
                 ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct and check the full forward and inverse permutations.

    When with_q is true, also return the per-byte q table.
    """
    states = packed_state_index()
    u, v = states >> D, states & EPS
    fwd = np.empty((ALPHABET_SIZE, N_STATES), dtype=np.uint16)
    inv = np.empty_like(fwd)
    qtab = np.empty(ALPHABET_SIZE, dtype=np.uint8) if with_q else None
    for byte in enumerate_bytes(D):
        intron = intron_from_byte(byte, D)
        a, b = eps_a_d(intron, D), eps_b_d(intron, D)
        micro = intron_micro_ref_d(intron, D)
        fwd[byte] = ((v ^ a) << D) | (u ^ micro ^ b)
        if not np.array_equal(np.sort(fwd[byte]), states):
            raise ValueError(f"Byte {byte} fails the permutation condition")
        inv[byte, fwd[byte]] = states
        if qtab is not None:
            qtab[byte] = q_word_d(byte, D)
    for byte in range(ALPHABET_SIZE):
        if not np.array_equal(inv[byte, fwd[byte]], states):
            raise ValueError("Forward and inverse tables disagree")
    if qtab is not None:
        return fwd, inv, qtab
    return fwd, inv
