"""Direct frozen hQVM imports and data extraction. No duplicate transition law."""
from __future__ import annotations

from cgm_common import ROOT, source_hashes
from gyroscopic.hQVM import api, constants, family, kernel, sdk

FROZEN_SOURCES = tuple(f"gyroscopic/hQVM/{name}.py" for name in
                       ("__init__", "api", "constants", "family", "kernel", "sdk"))


def frozen_hashes() -> dict[str, str]:
    return source_hashes(FROZEN_SOURCES)


def byte_rows() -> list[dict[str, int]]:
    rows = []
    for byte in range(constants.BYTE_COUNT):
        signature = api.omega_word_signature([byte])
        if signature.parity != 1:
            raise ValueError(f"Frozen API returned a non-swap byte signature: {byte}")
        rows.append({
            "byte": byte,
            "tau_a": signature.tau_u6,
            "tau_b": signature.tau_v6,
            "q": api.q_word6(byte),
            "family": constants.byte_family(byte),
            "micro_ref": constants.byte_micro_ref(byte),
            "fold": sum(constants.byte_cgm_parities(byte).values()),
        })
    return rows


def gate_signatures() -> list[tuple[str, api.OmegaSignature12]]:
    """Extract gate affine signatures using the production gate API itself."""
    result = []
    for name in constants.GATE_NAMES:
        offset = api.apply_omega_gate((0, 0), name)
        probe = api.apply_omega_gate((1, 0), name)
        delta = (probe.u6 ^ offset.u6, probe.v6 ^ offset.v6)
        if delta not in ((1, 0), (0, 1)):
            raise RuntimeError(f"Gate has an unsupported linear signature: {name}")
        result.append((name, api.OmegaSignature12(
            int(delta == (0, 1)), offset.u6, offset.v6)))
    return result
