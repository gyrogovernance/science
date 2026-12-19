"""CGM Gyroscopic Dynamics 4: dimensionful split of c and h.

Numbers only. The carrier supplies the dimensionless constants; the anchors
C_e, G and v set the dimensional scale; the lepton layer supplies the last
free dimension.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_EXP = Path(__file__).resolve().parent
_REPO = _EXP.parent
for _p in (_EXP, _REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hqvm_gravity_common as gc  # noqa: E402
from gyroscopic.hQVM.constants import GENE_MAC_REST, step_state_by_byte  # noqa: E402
from hqvm_wavefunction_kernel import _enumerate_omega  # noqa: E402

C_SI = 299792458.0
H_SI = 6.62607015e-34
G_SI = 6.67430e-11
E_CHARGE = 1.602176634e-19
EPS0_SI = 8.8541878128e-12
ALPHA_SI = 0.0072973525643
C_E = E_CHARGE**2 / (4.0 * math.pi * EPS0_SI)

M_A = gc.m_a
DELTA_BU = gc.d_BU
DELTA = gc.Delta
G_KERNEL = gc.G_kernel
TAU_G = gc.tau_G_stf
V_GEV = gc.v_EW
V_J = V_GEV * 1e9 * E_CHARGE

E_TAU = math.exp(-TAU_G)
GAMMA_G = G_KERNEL * E_TAU
ALPHA0 = DELTA_BU**4 / M_A


def split_ch(hbarc: float, hbarc5: float) -> tuple[float, float]:
    c_pred = (hbarc5 / hbarc) ** 0.25
    hbar_pred = (hbarc**5 / hbarc5) ** 0.25
    return c_pred, 2.0 * math.pi * hbar_pred


def compute() -> list[str]:
    out: list[str] = []

    def w(s: str = "") -> None:
        out.append(s)

    hbarc5 = G_SI * V_J**2 / GAMMA_G

    w("L. DIMENSIONFUL SPLIT")
    w(f"  alpha0                                = {ALPHA0:.12f}")
    w(f"  gamma_G = G_kernel*exp(-tau_G)         = {GAMMA_G:.12e}")
    w(f"  hbar*c^5 = G*v^2/gamma_G               = {hbarc5:.12e}")

    hbarc_l1 = C_E / ALPHA0
    c_l1, h_l1 = split_ch(hbarc_l1, hbarc5)
    w("  L.1 alpha from the carrier base value")
    w(f"    hbar*c = C_e/alpha0                 = {hbarc_l1:.12e} J m")
    w(f"    c                                   = {c_l1:.6f} m/s   dev {(c_l1 / C_SI - 1) * 1e6:+.4f} ppm")
    w(f"    h                                   = {h_l1:.12e} J s   dev {(h_l1 / H_SI - 1) * 1e6:+.4f} ppm")

    lepton = (
        ("tau", 5, 24, 344, 343.701809, 343.701949),
        ("muon", 8, 28, 540, 540.413825, 540.414045),
        ("electron", 14, 16, 912, 912.009808, 912.010179),
    )

    def tick_to_ratio(n: float) -> float:
        return 2.0 ** (-DELTA * n)

    w("  II. LEPTON LAYER")
    w(f"    {'lepton':8s} {'k':>3s} {'r':>4s} {'base':>5s} {'n_model':>12s} {'n_obs':>12s}")
    for nm, k, r_sh, base, n_mod, n_obs in lepton:
        w(f"    {nm:8s} {k:3d} {r_sh:4d} {base:5d} {n_mod:12.6f} {n_obs:12.6f}")

    r_e_mod = tick_to_ratio(912.009808)
    m_e_meas = 9.1093837139e-31
    me_kg_mod = r_e_mod * V_J / C_SI**2
    w(f"    m_e (model)                         = {me_kg_mod:.12e} kg   dev {(me_kg_mod / m_e_meas - 1) * 1e6:+.4f} ppm")

    w(f"    {'ratio':18s} {'dev':>10s}")
    tick = {x[0]: (x[4], x[5]) for x in lepton}
    for a, b in (("electron", "muon"), ("tau", "muon"), ("tau", "electron")):
        meas = (tick_to_ratio(tick[a][1]) / tick_to_ratio(tick[b][1])) ** 2
        mod = (tick_to_ratio(tick[a][0]) / tick_to_ratio(tick[b][0])) ** 2
        w(f"    ({a}/{b})^2{'':<6s} {(mod / meas - 1) * 1e6:+10.4f} ppm")

    w(f"    {'lepton':8s} {'F_grav/F_em measured':>22s} {'carrier(model)':>16s} {'dev':>10s}"
      f" {'carrier(obs)':>16s} {'dev':>10s}")
    for nm, _k, _r, _b, n_mod, n_obs in lepton:
        r_mod = tick_to_ratio(n_mod)
        r_obs = tick_to_ratio(n_obs)
        m_obs = r_obs * V_J / C_SI**2
        f_meas = G_SI * m_obs**2 / C_E
        f_mod = GAMMA_G * r_mod**2 / ALPHA_SI
        f_obs = GAMMA_G * r_obs**2 / ALPHA_SI
        w(f"    {nm:8s} {f_meas:22.12e} {f_mod:16.12e} {(f_mod / f_meas - 1) * 1e6:+10.4f}"
          f" {f_obs:16.12e} {(f_obs / f_meas - 1) * 1e6:+10.4f}")

    w("T. KERNEL PERIODS")
    states = _enumerate_omega()
    for name, word in (
        ("W2", (0xAA, 0xAB)),
        ("W2p", (0x2A, 0x2B)),
        ("F", (0xAA, 0xAB, 0x2A, 0x2B)),
    ):
        perm = {}
        for s in states:
            x = s
            for b in word:
                x = step_state_by_byte(x, b)
            perm[s] = x
        seen: set[int] = set()
        cyc: dict[int, int] = {}
        for s in perm:
            if s in seen:
                continue
            x, n = s, 0
            while x not in seen:
                seen.add(x)
                n += 1
                x = perm[x]
            cyc[n] = cyc.get(n, 0) + 1
        w(f"  {name:4s} bytes {len(word)}  cycles {dict(sorted(cyc.items()))}")
    periods: dict[int, int] = {}
    for b in range(256):
        s, n = GENE_MAC_REST, 0
        while True:
            s = step_state_by_byte(s, b)
            n += 1
            if s == GENE_MAC_REST:
                break
        periods[n] = periods.get(n, 0) + 1
    w(f"  single-byte rest-return periods {dict(sorted(periods.items()))}")
    return out


def main() -> None:
    text = "\n".join(compute()) + "\n"
    (_EXP / "hqvm_cgm_gyroscopic_dynamics_4_results.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
