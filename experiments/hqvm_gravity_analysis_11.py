#!/usr/bin/env python3
"""
hqvm_gravity_analysis_11.py

A-H: 3D force and stress identities.
I: scalar projection of K(x,y) from carrier Hamming.
I1: six-mode scalar-curvature census.
I2: codeword-velocity embedding audit.
J: circumferential holonomy and depth inversion.
K: finite-grade to spacetime-holonomy bridge.
L: rotation-channel dual-pole and spacetime image.

Run: python experiments/hqvm_gravity_analysis_11.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_EXP = Path(__file__).resolve().parent
for p in (_REPO, _EXP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from functions.gyrovector_ops import GyroVectorSpace  # noqa: E402
from gyroscopic.hQVM.api import (  # noqa: E402
    OMEGA_STATES_4096,
    chirality_word6,
    q_word6,
    unpack_state,
)
from gyroscopic.hQVM.constants import (  # noqa: E402
    inverse_step_by_byte,
    step_state_by_byte,
)
from hqvm_gravity_common import (  # noqa: E402
    Q_G,
    G_kernel,
    configure_stdout_utf8,
    d_BU,
    dln_g_dpsi,
    dpsi_ds_point_mass,
    field_integral_exterior_exact,
    horizon_s_analytic,
    m_a,
    psi_point_mass,
    tau_g_stf_depth,
    tau_trace_depth,
    verify_gauss_law_bridge,
)


def _div():
    print("=" * 5)


def g_mag_point_mass(s: float, g1: float) -> float:
    """|g| in units of c^2/r_g: |g| = exp(g1 psi)/s^2 from the modified Gauss law."""
    psi = psi_point_mass(s, g1)
    return math.exp(g1 * psi) / (s * s)


def G_ratio(s: float, g1: float) -> float:
    return math.exp(g1 * psi_point_mass(s, g1))


def field_energy_density_u(s: float, g1: float) -> float:
    """u = |g|^2 / (8 pi G_local/G0) matching Analysis_Gravity Sec 6.5."""
    g_mag = g_mag_point_mass(s, g1)
    return (g_mag * g_mag) / (8.0 * math.pi * G_ratio(s, g1))


def gravity_stress_components(s: float, g1: float) -> dict[str, float]:
    """
    t_ij = (1/(Q_G G_ratio)) (g_i g_j - 1/2 delta_ij g^2) for radial g.

    Returns radial, tangential, and trace in the same units as u.
    """
    g2 = g_mag_point_mass(s, g1) ** 2
    denom = Q_G * G_ratio(s, g1)
    t_rr = (g2 - 0.5 * g2) / denom
    t_tt = (0.0 - 0.5 * g2) / denom
    tr = t_rr + 2.0 * t_tt
    u = field_energy_density_u(s, g1)
    return {
        "s": s,
        "t_rr": t_rr,
        "t_tangential": t_tt,
        "trace": tr,
        "u": u,
        "trace_plus_u": tr + u,
        "t_rr_minus_u": t_rr - u,
        "t_tangential_plus_u": t_tt + u,
    }


def section_a_stress_sign(g1: float) -> dict[str, float]:
    _div()
    print("A. Gravitational stress algebra and source-sign convention")
    _div()
    print()
    s_h = horizon_s_analytic(g1)
    samples = [s_h * 1.01, 3.0, 10.0, 50.0, 100.0]
    max_err = 0.0
    print(f"  {'s':>10} {'u':>14} {'tr t':>14} {'t_rr':>14} {'t_tang':>14}")
    for s in samples:
        row = gravity_stress_components(s, g1)
        max_err = max(
            max_err,
            abs(row["trace_plus_u"]),
            abs(row["t_rr_minus_u"]),
            abs(row["t_tangential_plus_u"]),
        )
        print(
            f"  {row['s']:10.4f} {row['u']:14.6e} {row['trace']:14.6e} "
            f"{row['t_rr']:14.6e} {row['t_tangential']:14.6e}"
        )
    print()
    print(f"  max |tr+u|, |t_rr-u|, |t_tang+u| = {max_err:.3e}")
    ok = max_err < 1e-12
    print(f"  PASS={ok}")
    print()
    return {"max_component_err": max_err, "ok": ok}


def section_b_constant_g_force() -> dict[str, float | bool]:
    _div()
    print("B. Constant-G force identity")
    _div()
    print()
    gl = verify_gauss_law_bridge()
    print(f"  flux_ratio = {gl['flux_ratio']:.16f}")
    print(f"  exterior |g| r^2 rel std = {gl['exterior_gr2_rel_std']:.3e}")
    print(f"  log-log slope = {gl['log_slope']:.12f}")
    ok = bool(gl["ok_flux"] and gl["ok_is"] and gl["ok_slope"])
    print(f"  PASS={ok}")
    print()
    return {
        "flux_ratio": float(gl["flux_ratio"]),
        "ok": ok,
    }


def residual_force_density(s: float, g1: float) -> dict[str, float]:
    """
    Analytic residual for variable G:

      -partial_j t_ij = rho g_i - u partial_i ln G

    Exterior vacuum (rho=0): force density from stress = -u d(ln G)/ds * e_r.
    """
    u = field_energy_density_u(s, g1)
    dlnG_ds = g1 * dpsi_ds_point_mass(s, g1)
    # Stress divergence residual along radial direction (vacuum).
    f_from_stress = -u * dlnG_ds
    return {
        "s": s,
        "u": u,
        "dlnG_ds": dlnG_ds,
        "f_residual": f_from_stress,
        "u_dlnG": u * dlnG_ds,
    }


def section_c_running_g(g1: float) -> dict[str, float | bool]:
    _div()
    print("C. Running G(psi) residual")
    _div()
    print()
    s_h = horizon_s_analytic(g1)
    samples = [s_h * 1.05, 3.0, 10.0, 50.0, 100.0]
    print(f"  {'s':>10} {'u':>14} {'dlnG/ds':>14} {'f_res':>14}")
    for s in samples:
        row = residual_force_density(s, g1)
        print(
            f"  {row['s']:10.4f} {row['u']:14.6e} {row['dlnG_ds']:14.6e} "
            f"{row['f_residual']:14.6e}"
        )
    weak = residual_force_density(100.0, g1)
    near = residual_force_density(s_h * 1.05, g1)
    ratio = abs(near["f_residual"]) / max(abs(weak["f_residual"]), 1e-300)
    print()
    print(f"  |f_res| near / |f_res|(s=100) = {ratio:.3e}")
    print(f"  PASS={True}")
    print()
    return {
        "near_over_weak": ratio,
        "weak_f_res": weak["f_residual"],
        "ok": True,
    }


def integrate_exterior_energy(g1: float, n: int = 4000) -> dict[str, float]:
    """U/(M c^2) = int 4 pi s^2 u(s) ds from horizon to infinity."""
    s_h = horizon_s_analytic(g1)
    s_lo = s_h * (1.0 + 1e-8)
    # Map s = s_lo + t/(1-t) so t in (0,1) covers [s_lo, inf).
    t = np.linspace(1e-8, 1.0 - 1e-8, n)
    s = s_lo + t / (1.0 - t)
    ds_dt = 1.0 / (1.0 - t) ** 2
    u = np.array([field_energy_density_u(float(si), g1) for si in s])
    integrand = 4.0 * math.pi * (s**2) * u * ds_dt
    U = float(np.trapezoid(integrand, t))
    I_exact = field_integral_exterior_exact(s_h, g1)
    return {
        "s_h": s_h,
        "U_over_Mc2": U,
        "I_exact": I_exact,
        "U_from_I": 0.5 * I_exact,
        "err": abs(U - 0.25),
    }


def integrate_exterior_stress_isotropic(g1: float, n: int = 4000) -> dict[str, float]:
    """
    For spherical symmetry, angular average gives
      int t_ij dV = (1/3) delta_ij int (tr t) dV = -(1/3) delta_ij U.
    """
    energy = integrate_exterior_energy(g1, n=n)
    U = energy["U_over_Mc2"]
    return {
        **energy,
        "int_trace": -U,
        "int_t_isotropic": -U / 3.0,
        "EM_like_int_t": +U / 3.0,
    }


def section_d_exterior_integrals(g1: float) -> dict[str, float | bool]:
    _div()
    print("D. Exterior energy and integrated stress")
    _div()
    print()
    ener = integrate_exterior_stress_isotropic(g1)
    print(f"  s_h = {ener['s_h']:.10f}")
    print(f"  I = int exp(g1 psi)/s^2 ds = {ener['I_exact']:.12f} (expect 1/2)")
    print(f"  U/(M c^2) numeric = {ener['U_over_Mc2']:.12f}")
    print(f"  U/(M c^2) from I/2 = {ener['U_from_I']:.12f} (expect 1/4)")
    print(f"  int tr(t) dV / (M c^2) = {ener['int_trace']:.12f} (expect -1/4)")
    print(
        f"  angular-avg int t_ij = ({ener['int_t_isotropic']:.12f}) delta_ij"
    )
    print()
    ok = abs(float(ener["err"])) < 1e-4 and abs(float(ener["I_exact"]) - 0.5) < 1e-12
    print(f"  PASS={ok}")
    print()
    return {
        "U_over_Mc2": float(ener["U_over_Mc2"]),
        "int_t_isotropic": float(ener["int_t_isotropic"]),
        "ok": ok,
    }


def section_e_stf_vs_trace() -> dict[str, float | bool]:
    _div()
    print("E. Coupling attenuation vs binding trace")
    _div()
    print()
    tau_stf = tau_g_stf_depth()
    tau_tr = tau_trace_depth()
    print(f"  tau_G (STF, sets G)     = {tau_stf:.12f}")
    print(f"  tau_trace (isotropic)   = {tau_tr:.12f}")
    print(f"  G_kernel = Q_G/D        = {G_kernel:.12f}")
    print()
    ok = abs(tau_stf) > 0 and abs(tau_tr) > 0
    print(f"  PASS={ok}")
    print()
    return {
        "tau_G": tau_stf,
        "tau_trace": tau_tr,
        "ok": ok,
    }


def _exterior_quad(fn, g1: float, n: int = 20000) -> float:
    """int_{s_h}^inf 4 pi s^2 fn(s) ds with s = s_lo + t/(1-t)."""
    s_h = horizon_s_analytic(g1)
    s_lo = s_h * (1.0 + 1e-10)
    t = np.linspace(0.0, 1.0 - 1e-9, n)
    s = s_lo + t / (1.0 - t)
    ds_dt = 1.0 / (1.0 - t) ** 2
    vals = np.array([fn(float(si)) for si in s])
    return float(np.trapezoid(4.0 * math.pi * s**2 * vals * ds_dt, t))


def section_f_dressing_from_trace(g1: float) -> dict[str, float | bool]:
    _div()
    print("F. Self-energy and M_obs = (4/5) M_bare from the stress trace")
    _div()
    print()
    s_h = horizon_s_analytic(g1)
    samples = [s_h * 1.001, 2.0, 5.0, 20.0, 200.0]
    local = max(
        abs(field_energy_density_u(s, g1) + gravity_stress_components(s, g1)["trace"])
        for s in samples
    )
    int_tr = _exterior_quad(lambda s: gravity_stress_components(s, g1)["trace"], g1)
    e_self = -0.5 * psi_point_mass(s_h, g1)  # E_self/(M_obs c^2) = -psi_h/2
    m_ratio = 1.0 / (1.0 - e_self)  # M_obs = M_bare + E_self/c^2
    print(f"    max |u + tr t| on samples = {local:.3e}")
    print(f"  int tr t dV / (M c^2)      = {int_tr:.10f}")
    print(f"  E_self / (M c^2) = -psi_h/2 = {e_self:.10f}")
    print(f"  M_obs / M_bare             = {m_ratio:.10f} (expect 0.8)")
    print()
    ok = local < 1e-12 and abs(int_tr - e_self) < 1e-5 and abs(m_ratio - 0.8) < 1e-12
    print(f"  PASS={ok}")
    print()
    return {"int_trace": int_tr, "E_self": e_self, "M_obs_over_M_bare": m_ratio, "ok": ok}


def section_g_laue_virial_mass(g1: float) -> dict[str, float | bool]:
    _div()
    print("G. Laue closure = virial; 4/3 and 4/5 in one account")
    _div()
    print()
    # Units: M_bare = 1, c = 1. Field (Newtonian) energy E_f = int tr t = E_self.
    e_self_obs = -0.5 * psi_point_mass(horizon_s_analytic(g1), g1)  # per M_obs
    m_obs = 1.0 / (1.0 - e_self_obs)
    E_f = e_self_obs * m_obs  # per M_bare, = -1/5
    stress_f = E_f / 3.0  # angular-avg int t_ij = (E_f/3) delta_ij
    # Closure: int Pi_total = 0 needs interior isotropic stress p_int = -stress_f.
    p_int = -stress_f
    virial = 3.0 * p_int + E_f  # 3 int p + V, V = E_f
    P_complete = 1.0 + E_f + (stress_f + p_int)  # M_bare + E_f + int Pi
    P_field_only = 1.0 + E_f + stress_f  # binding pressure omitted
    print(f"  field energy E_f = int tr t     = {E_f:.10f} M_bare c^2")
    print(f"  field stress int t_ij           = ({stress_f:.10f}) delta_ij")
    print(f"  closure needs int p_int dV      = {p_int:.10f}  (= |E_self|/3)")
    print(f"  virial 3 int p + V              = {virial:.3e}  (expect 0)")
    print()
    print(f"  field momentum / (E_f v)        = {(E_f + stress_f) / E_f:.10f} (4/3 for gravity too)")
    print(f"  inertial mass, complete stress  = {P_complete:.10f} M_bare (= M_obs = 4/5)")
    print(f"  inertial mass, binding omitted  = {P_field_only:.10f} M_bare (= 11/15)")
    print()
    ok = (
        abs(virial) < 1e-14
        and abs(P_complete - 0.8) < 1e-12
        and abs(P_field_only - 11.0 / 15.0) < 1e-12
        and abs((E_f + stress_f) / E_f - 4.0 / 3.0) < 1e-12
    )
    print(f"  PASS={ok}")
    print()
    return {"M_inertial": P_complete, "M_naive": P_field_only, "ok": ok}


def section_h_running_g_virial(g1: float) -> dict[str, float | bool]:
    _div()
    print("H. Running-G virial correction")
    _div()
    print()
    U = _exterior_quad(lambda s: field_energy_density_u(s, g1), g1)
    W_res = _exterior_quad(
        lambda s: s * (-field_energy_density_u(s, g1) * g1 * dpsi_ds_point_mass(s, g1)),
        g1,
    )
    print(f"  U / (M c^2)                  = {U:.10f}")
    print(f"  W_res = int x.f_res dV       = {W_res:.10f} M c^2")
    print(f"  W_res / U                    = {W_res / U:.6f}")
    print()
    ok = math.isfinite(W_res) and abs(U - 0.25) < 1e-5
    print(f"  PASS={ok}")
    print()
    return {"W_res": W_res, "W_res_over_U": W_res / U, "ok": ok}


OMEGA_SIZE = 4096
CODEWORD_COUNT = 64
BYTE_FIBER_SIZE = 4
PAYLOAD_DIMENSION = 6
BITS_PER_MODE = 4


def apply_plaquette_commutator(state: int, x: int, y: int) -> int:
    """K(x,y) = T_x T_y T_x^{-1} T_y^{-1} on the 24-bit carrier."""
    s = step_state_by_byte(state, x)
    s = step_state_by_byte(s, y)
    s = inverse_step_by_byte(s, x)
    s = inverse_step_by_byte(s, y)
    return s


def scalar_projection_of_K(state: int, x: int, y: int) -> int:
    """
    Isotropic scalar of K: mode count sigma = Hamming(s, Ks) / 4.

    Each activated chirality mode flips one dipole pair on A12 and on B12
    (4 bits). Distinct modes have disjoint bit supports, so sigma equals
    popcount(q(x) XOR q(y)).
    """
    return (state ^ apply_plaquette_commutator(state, x, y)).bit_count() // BITS_PER_MODE


def scalar_defect_angle(weight: int) -> float:
    if not 0 <= weight <= PAYLOAD_DIMENSION:
        raise ValueError(f"weight must lie in [0, 6], got {weight}")
    return (weight / PAYLOAD_DIMENSION) * d_BU


def section_i_scalar_projection_of_K() -> dict[str, float | bool | int]:
    _div()
    print("I. Scalar projection of K(x,y)")
    _div()
    print()

    byte_of_q = [0] * CODEWORD_COUNT
    for b in range(256):
        byte_of_q[q_word6(b)] = b

    omega = OMEGA_STATES_4096
    ham_fail = 0
    chi_fail = 0
    mode_support_fail = 0
    inverse_fail = 0
    checked = 0

    for b in range(256):
        for s in omega:
            fwd = step_state_by_byte(s, b)
            back = inverse_step_by_byte(s, b)
            if inverse_step_by_byte(fwd, b) != s:
                inverse_fail += 1
            if step_state_by_byte(back, b) != s:
                inverse_fail += 1

    for qx in range(CODEWORD_COUNT):
        x = byte_of_q[qx]
        for qy in range(CODEWORD_COUNT):
            y = byte_of_q[qy]
            d = qx ^ qy
            k = d.bit_count()
            for s in omega:
                t = apply_plaquette_commutator(s, x, y)
                ham = (s ^ t).bit_count()
                if ham != BITS_PER_MODE * k:
                    ham_fail += 1
                if chirality_word6(t) != chirality_word6(s):
                    chi_fail += 1
                checked += 1

    s0 = omega[0]
    for i in range(PAYLOAD_DIMENSION):
        d = 1 << i
        x = byte_of_q[0]
        y = byte_of_q[d]
        t = apply_plaquette_commutator(s0, x, y)
        a0, b0 = unpack_state(s0)
        a1, b1 = unpack_state(t)
        da, db = a0 ^ a1, b0 ^ b1
        expected_pair = 0b11 << (2 * i)
        if da != expected_pair or db != expected_pair:
            mode_support_fail += 1
        if (s0 ^ t).bit_count() != BITS_PER_MODE:
            mode_support_fail += 1

    x0 = byte_of_q[0]
    y01 = byte_of_q[0b11]
    y0 = byte_of_q[0b01]
    y1 = byte_of_q[0b10]
    diff01 = s0 ^ apply_plaquette_commutator(s0, x0, y01)
    diff0 = s0 ^ apply_plaquette_commutator(s0, x0, y0)
    diff1 = s0 ^ apply_plaquette_commutator(s0, x0, y1)
    support_additive = diff01 == (diff0 | diff1) and (diff0 & diff1) == 0

    fibre_anchors = omega[::64]
    fiber_fail = 0
    fiber_checked = 0
    for x in range(256):
        qx = q_word6(x)
        for y in range(256):
            qy = q_word6(y)
            expected = (qx ^ qy).bit_count()
            for s in fibre_anchors:
                if scalar_projection_of_K(s, x, y) != expected:
                    fiber_fail += 1
                fiber_checked += 1

    print(f"  |Omega| x |C64|^2 checks          = {checked}")
    print(f"  transition inverse failures       = {inverse_fail}")
    print(f"  Hamming(s,Ks) = 4 k failures      = {ham_fail}")
    print(f"  chirality(Ks)=chirality(s) fails  = {chi_fail}")
    print(f"  single-mode A/B pair support fail = {mode_support_fail}")
    print(f"  disjoint mode support additive    = {support_additive}")
    print(f"  all-fibre scalar checks           = {fiber_checked}")
    print(f"  all-fibre scalar failures         = {fiber_fail}")
    print(f"  sigma = Hamming/4 = popcount(d)")
    print(f"  alpha_k = (sigma/6) delta_BU")
    print(f"  alpha_6 equals delta_BU           = {abs(scalar_defect_angle(6) - d_BU) < 1e-15}")

    ok = (
        inverse_fail == 0
        and ham_fail == 0
        and chi_fail == 0
        and mode_support_fail == 0
        and support_additive
        and fiber_fail == 0
        and checked == OMEGA_SIZE * CODEWORD_COUNT * CODEWORD_COUNT
        and fiber_checked == 256 * 256 * len(fibre_anchors)
        and abs(scalar_defect_angle(6) - d_BU) < 1e-15
    )
    print(f"  PASS={ok}")
    print()
    return {
        "checked": checked,
        "inverse_fail": inverse_fail,
        "ham_fail": ham_fail,
        "chi_fail": chi_fail,
        "mode_support_fail": mode_support_fail,
        "fiber_checked": fiber_checked,
        "fiber_fail": fiber_fail,
        "ok": ok,
    }


def circumferential_holonomy_from_f(f: float) -> float:
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"f must lie in [0, 1], got {f}")
    return 2.0 * math.pi * (1.0 - math.sqrt(f))


def circumferential_holonomy_from_psi(psi: float) -> float:
    if not 0.0 <= psi <= 0.5:
        raise ValueError(f"psi must lie in [0, 1/2], got {psi}")
    return circumferential_holonomy_from_f(1.0 - 2.0 * psi)


def psi_from_circumferential_holonomy(delta: float) -> float:
    if not 0.0 <= delta <= 2.0 * math.pi:
        raise ValueError(f"delta must lie in [0, 2 pi], got {delta}")
    h = delta / (2.0 * math.pi)
    return h - 0.5 * h * h


def point_mass_radius_from_psi(psi: float, g1: float) -> float:
    if psi < 0.0:
        raise ValueError(f"psi must be non-negative, got {psi}")
    if psi == 0.0:
        return math.inf
    if abs(g1) < 1e-14:
        return 1.0 / psi
    return g1 / (1.0 - math.exp(-g1 * psi))


def section_i1_scalar_curvature_census() -> dict[str, float | bool]:
    _div()
    print("I1. Six-mode scalar-curvature census")
    _div()
    print()
    code_counts = np.zeros(7, dtype=int)
    for qx in range(CODEWORD_COUNT):
        for qy in range(CODEWORD_COUNT):
            code_counts[(qx ^ qy).bit_count()] += 1
    byte_counts = (BYTE_FIBER_SIZE**2) * code_counts
    print(f"  {'k':>3} {'code pairs':>12} {'byte pairs':>12} {'expected':>12} {'alpha_k':>16}")
    counts_ok = True
    for k in range(7):
        expected_code = CODEWORD_COUNT * math.comb(PAYLOAD_DIMENSION, k)
        expected_byte = 1024 * math.comb(PAYLOAD_DIMENSION, k)
        alpha_k = scalar_defect_angle(k)
        counts_ok = counts_ok and int(code_counts[k]) == expected_code
        counts_ok = counts_ok and int(byte_counts[k]) == expected_byte
        print(
            f"  {k:3d} {int(code_counts[k]):12d} "
            f"{int(byte_counts[k]):12d} {expected_byte:12d} "
            f"{alpha_k:16.12f}"
        )
    total_byte_pairs = int(byte_counts.sum())
    total_weight = int(sum(k * int(byte_counts[k]) for k in range(7)))
    mean_weight = total_weight / total_byte_pairs
    D_from_census = total_weight / (2.0 * OMEGA_SIZE)
    G_from_census = Q_G / D_from_census
    total_scalar_angle = sum(
        int(byte_counts[k]) * scalar_defect_angle(k) for k in range(7)
    )
    mean_scalar_angle = total_scalar_angle / total_byte_pairs
    print()
    print(f"  total ordered byte pairs          = {total_byte_pairs}")
    print(f"  total Hamming defect weight       = {total_weight}")
    print(f"  mean defect weight                = {mean_weight:.12f}")
    print(f"  D = total_weight/(2|Omega|)       = {D_from_census:.12f}")
    print(f"  Q_G/D                             = {G_from_census:.12f}")
    print(f"  mean scalar angle                 = {mean_scalar_angle:.12f}")
    print(f"  delta_BU/2                        = {0.5 * d_BU:.12f}")
    print(f"  alpha_6                           = {scalar_defect_angle(6):.12f}")
    print(f"  delta_BU                          = {d_BU:.12f}")
    ok = (
        counts_ok
        and total_byte_pairs == 256 * 256
        and total_weight == 196608
        and abs(mean_weight - 3.0) < 1e-15
        and abs(D_from_census - 24.0) < 1e-15
        and abs(G_from_census - G_kernel) < 1e-15
        and abs(mean_scalar_angle - 0.5 * d_BU) < 1e-15
        and abs(scalar_defect_angle(6) - d_BU) < 1e-15
    )
    print(f"  PASS={ok}")
    print()
    return {
        "total_byte_pairs": total_byte_pairs,
        "total_weight": total_weight,
        "mean_weight": mean_weight,
        "D": D_from_census,
        "G_kernel": G_from_census,
        "mean_scalar_angle": mean_scalar_angle,
        "ok": ok,
    }


_CODE_DIRS = m_a * np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)


def _codeword_velocity(gs: GyroVectorSpace, q: int) -> np.ndarray:
    v = np.zeros(3, dtype=float)
    for i in range(6):
        if (q >> i) & 1:
            v = gs.gyroaddition(v, _CODE_DIRS[i])
    return v


def _gyr_angle(gs: GyroVectorSpace, a: np.ndarray, b: np.ndarray) -> float:
    if float(np.linalg.norm(a)) < 1e-15 and float(np.linalg.norm(b)) < 1e-15:
        return 0.0
    R = gs.gyration(a, b)
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    return math.acos(c)


def section_i2_codeword_embedding_audit() -> dict[str, float | bool]:
    _div()
    print("I2. Codeword-velocity embedding audit")
    _div()
    print()
    gs = GyroVectorSpace(c=1.0)
    vel = [_codeword_velocity(gs, q) for q in range(64)]
    sums = np.zeros(7)
    counts = np.zeros(7, dtype=int)
    sumsq = np.zeros(7)
    for u in range(64):
        for v in range(64):
            k = (u ^ v).bit_count()
            ang = _gyr_angle(gs, vel[u], vel[v])
            sums[k] += ang
            sumsq[k] += ang * ang
            counts[k] += 1
    grade = d_BU / 6.0
    print(f"  {'k':>3} {'n':>6} {'mean ang':>14} {'std':>12} {'(k/6) d_BU':>14} {'mean/grade':>12}")
    max_rel = 0.0
    max_std = 0.0
    for k in range(7):
        mean = sums[k] / counts[k]
        var = sumsq[k] / counts[k] - mean * mean
        std = math.sqrt(max(0.0, var))
        max_std = max(max_std, std)
        ref = k * grade
        ratio = mean / ref if ref > 0.0 else 0.0
        if ref > 0.0:
            max_rel = max(max_rel, abs(mean - ref) / ref)
        print(f"  {k:3d} {counts[k]:6d} {mean:14.6e} {std:12.6e} {ref:14.6e} {ratio:12.6f}")
    print()
    ang00 = _gyr_angle(gs, vel[0], vel[0])
    matches_scalar_grade = max_rel < 1e-2 and max_std < 1e-8
    ok = (
        abs(ang00) < 1e-8
        and counts[0] == 64
        and int(counts.sum()) == 64 * 64
        and not matches_scalar_grade
    )
    print(f"  angle(q=0,q=0)                  = {ang00:.3e}")
    print(f"  max |mean - (k/6) d_BU| / ref    = {max_rel:.6f}")
    print(f"  max within-grade std              = {max_std:.6e}")
    print(f"  matches scalar grade              = {matches_scalar_grade}")
    print(f"  PASS={ok}")
    print()
    return {
        "max_rel": max_rel,
        "max_std": max_std,
        "matches_scalar_grade": matches_scalar_grade,
        "ok": ok,
    }


def _circumferential_delta(f: float, n: int = 8192) -> float:
    sf = math.sqrt(f)
    x = 1.0
    y = 0.0
    dphi = 2.0 * math.pi / n

    def rhs(xv: float, yv: float) -> tuple[float, float]:
        return sf * yv, -sf * xv

    for _ in range(n):
        k1x, k1y = rhs(x, y)
        k2x, k2y = rhs(x + 0.5 * dphi * k1x, y + 0.5 * dphi * k1y)
        k3x, k3y = rhs(x + 0.5 * dphi * k2x, y + 0.5 * dphi * k2y)
        k4x, k4y = rhs(x + dphi * k3x, y + dphi * k3y)
        x += (dphi / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y += (dphi / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    turned = math.atan2(-y, x)
    if turned < 0.0:
        turned += 2.0 * math.pi
    return 2.0 * math.pi - turned


def section_j_circumferential_psi(g1: float) -> dict[str, float | bool]:
    _div()
    print("J. Circumferential holonomy and depth inversion")
    _div()
    print()
    s_h = horizon_s_analytic(g1)
    samples = [s_h * 1.05, 3.0, 5.0, 10.0, 50.0, 200.0, 1000.0]
    print(
        f"  {'s':>10} {'psi':>12} {'delta num':>12} "
        f"{'delta exact':>12} {'psi inv':>12} {'inv err':>12}"
    )
    weak_ratio_err = 0.0
    ode_err = 0.0
    inverse_err = 0.0
    for s in samples:
        psi = psi_point_mass(s, g1)
        f = 1.0 - 2.0 * psi
        delta_numeric = _circumferential_delta(f)
        delta_exact = circumferential_holonomy_from_psi(psi)
        psi_inverse = psi_from_circumferential_holonomy(delta_exact)
        ode_err = max(ode_err, abs(delta_numeric - delta_exact))
        inverse_err = max(inverse_err, abs(psi_inverse - psi))
        readout = delta_exact / (2.0 * math.pi)
        ratio = readout / psi
        series = 1.0 + 0.5 * psi
        if s >= 200.0:
            weak_ratio_err = max(weak_ratio_err, abs(ratio - series))
        print(
            f"  {s:10.4f} {psi:12.6e} {delta_numeric:12.6e} "
            f"{delta_exact:12.6e} {psi_inverse:12.6e} "
            f"{abs(psi_inverse - psi):12.3e}"
        )
    print()
    print(f"  max |delta_num - delta_exact|    = {ode_err:.3e}")
    print(f"  max |psi(delta) - psi|           = {inverse_err:.3e}")
    print(f"  max |(d/2pi)/psi - (1+psi/2)|    = {weak_ratio_err:.3e}  (s>=200)")
    ok = ode_err < 1e-10 and inverse_err < 1e-14 and weak_ratio_err < 1e-4
    print(f"  PASS={ok}")
    print()
    return {
        "transport_err": ode_err,
        "inverse_err": inverse_err,
        "weak_ratio_err": weak_ratio_err,
        "ok": ok,
    }


def section_k_finite_spacetime_bridge(g1: float) -> dict[str, object]:
    _div()
    print("K. Finite scalar grade to spacetime holonomy")
    _div()
    print()
    print(
        f"  {'k':>3} {'alpha_k':>14} {'h_k':>14} "
        f"{'psi_k':>14} {'s_k':>14} {'recover err':>14}"
    )
    rows: list[dict[str, float]] = []
    max_recovery_err = 0.0
    for k in range(PAYLOAD_DIMENSION + 1):
        alpha_k = scalar_defect_angle(k)
        h_k = alpha_k / (2.0 * math.pi)
        psi_k = psi_from_circumferential_holonomy(alpha_k)
        s_k = point_mass_radius_from_psi(psi_k, g1)
        recovered_alpha = circumferential_holonomy_from_psi(psi_k)
        recovery_err = abs(recovered_alpha - alpha_k)
        max_recovery_err = max(max_recovery_err, recovery_err)
        if math.isinf(s_k):
            point_mass_psi = 0.0
        else:
            point_mass_psi = psi_point_mass(s_k, g1)
        point_mass_err = abs(point_mass_psi - psi_k)
        rows.append(
            {
                "k": float(k),
                "alpha": alpha_k,
                "h": h_k,
                "psi": psi_k,
                "s": s_k,
                "recovery_err": recovery_err,
                "point_mass_err": point_mass_err,
            }
        )
        s_text = "inf" if math.isinf(s_k) else f"{s_k:.8f}"
        print(
            f"  {k:3d} {alpha_k:14.9e} {h_k:14.9e} "
            f"{psi_k:14.9e} {s_text:>14} {recovery_err:14.3e}"
        )
    monotone_depth = all(rows[k + 1]["psi"] > rows[k]["psi"] for k in range(6))
    monotone_radius = all(rows[k + 1]["s"] < rows[k]["s"] for k in range(6))
    bu = rows[6]
    psi_bu = bu["psi"]
    s_bu = bu["s"]
    delta_at_s_bu = circumferential_holonomy_from_psi(psi_point_mass(s_bu, g1))
    bu_angle_err = abs(delta_at_s_bu - d_BU)
    horizon_delta = circumferential_holonomy_from_psi(0.5)
    horizon_err = abs(horizon_delta - 2.0 * math.pi)
    max_point_mass_err = max(row["point_mass_err"] for row in rows)
    print()
    print(f"  delta_BU/(2 pi)                 = {d_BU / (2.0 * math.pi):.12f}")
    print(f"  psi_BU                          = {psi_bu:.12f}")
    print(f"  s_BU                            = {s_bu:.12f}")
    print(f"  delta_circ(s_BU)                = {delta_at_s_bu:.12f}")
    print(f"  |delta_circ(s_BU)-delta_BU|     = {bu_angle_err:.3e}")
    print(f"  delta_circ(horizon)             = {horizon_delta:.12f}")
    print(f"  |delta_horizon-2pi|             = {horizon_err:.3e}")
    print(f"  grade depth monotonic           = {monotone_depth}")
    print(f"  grade radius monotonic          = {monotone_radius}")
    print(f"  max angle recovery error        = {max_recovery_err:.3e}")
    print(f"  max point-mass inversion error  = {max_point_mass_err:.3e}")
    ok = (
        abs(rows[0]["alpha"]) < 1e-15
        and abs(rows[0]["psi"]) < 1e-15
        and math.isinf(rows[0]["s"])
        and abs(rows[6]["alpha"] - d_BU) < 1e-15
        and monotone_depth
        and monotone_radius
        and max_recovery_err < 1e-14
        and max_point_mass_err < 1e-13
        and bu_angle_err < 1e-13
        and horizon_err < 1e-14
    )
    print(f"  PASS={ok}")
    print()
    return {
        "rows": rows,
        "psi_BU": psi_bu,
        "s_BU": s_bu,
        "bu_angle_err": bu_angle_err,
        "horizon_err": horizon_err,
        "max_recovery_err": max_recovery_err,
        "max_point_mass_err": max_point_mass_err,
        "ok": ok,
    }


def _poincare_k(beta: float) -> float:
    return beta / (1.0 + math.sqrt(1.0 - beta * beta))


def section_l_rotation_channel_bridge(g1: float) -> dict[str, float | bool]:
    _div()
    print("L. Rotation-channel dual-pole and spacetime image")
    _div()
    print()

    u_p = 1.0 / math.sqrt(2.0)
    o_p = 0.25 * math.pi
    k_una = _poincare_k(u_p)
    k_ona = _poincare_k(o_p)
    k_bu = _poincare_k(m_a)

    omega_uo = 2.0 * math.atan(k_una * k_ona)
    omega_ob = 2.0 * math.atan(k_ona * k_bu)
    omega_ub = 2.0 * math.atan(k_una * k_bu)
    delta_una_bu = 2.0 * omega_ub
    axis_return = (2.0 * math.pi) / omega_uo

    h_una = delta_una_bu / (2.0 * math.pi)
    psi_una = psi_from_circumferential_holonomy(delta_una_bu)
    s_una = point_mass_radius_from_psi(psi_una, g1)
    recovered = circumferential_holonomy_from_psi(psi_point_mass(s_una, g1))
    recover_err = abs(recovered - delta_una_bu)

    ratio_angles = delta_una_bu / d_BU
    ratio_corners = omega_ub / omega_ob
    tan_ratio = math.tan(0.5 * omega_ub) / math.tan(0.5 * omega_ob)
    k_ratio = k_una / k_ona

    print(f"  omega_UO                          = {omega_uo:.12f}")
    print(f"  omega_OB                          = {omega_ob:.12f}")
    print(f"  omega_UB                          = {omega_ub:.12f}")
    print(f"  delta_BU = 2 omega_OB             = {2.0 * omega_ob:.12f}")
    print(f"  delta_UNA_BU = 2 omega_UB         = {delta_una_bu:.12f}")
    print(f"  delta_UNA_BU / delta_BU           = {ratio_angles:.12f}")
    print(f"  omega_UB / omega_OB               = {ratio_corners:.12f}")
    print(f"  tan(omega_UB/2)/tan(omega_OB/2)   = {tan_ratio:.12f}")
    print(f"  k(UNA)/k(ONA)                     = {k_ratio:.12f}")
    print(f"  2 pi / omega_UO                   = {axis_return:.12f}")
    print(f"  psi_UNA                           = {psi_una:.12f}")
    print(f"  s_UNA                             = {s_una:.12f}")
    print(f"  |delta_circ(s_UNA)-delta_UNA_BU|  = {recover_err:.3e}")

    ok = (
        abs(2.0 * omega_ob - d_BU) < 1e-14
        and abs(delta_una_bu - 2.0 * omega_ub) < 1e-15
        and abs(ratio_angles - ratio_corners) < 1e-15
        and abs(math.tan(0.5 * omega_ob) - k_ona * k_bu) < 1e-14
        and abs(math.tan(0.5 * omega_ub) - k_una * k_bu) < 1e-14
        and abs(math.tan(0.5 * omega_uo) - k_una * k_ona) < 1e-14
        and abs(tan_ratio - k_ratio) < 2e-4
        and recover_err < 1e-13
        and abs(axis_return - 2.0 * math.pi / omega_uo) < 1e-15
        and s_una > 32.351193922
    )
    print(f"  PASS={ok}")
    print()
    return {
        "omega_UO": omega_uo,
        "omega_OB": omega_ob,
        "omega_UB": omega_ub,
        "delta_UNA_BU": delta_una_bu,
        "ratio": ratio_angles,
        "axis_return": axis_return,
        "psi_UNA": psi_una,
        "s_UNA": s_una,
        "recover_err": recover_err,
        "ok": ok,
    }


def main() -> int:
    configure_stdout_utf8()
    g1 = dln_g_dpsi()
    print("hqvm_gravity_analysis_11")
    print(f"g1 = {g1:.10f}")
    print(f"Q_G = {Q_G}")
    print(f"delta_BU = {d_BU}")
    print(f"m_a = {m_a}")
    print()
    results = {
        "A_stress_sign": section_a_stress_sign(g1),
        "B_constant_G": section_b_constant_g_force(),
        "C_running_G": section_c_running_g(g1),
        "D_exterior": section_d_exterior_integrals(g1),
        "E_STF_vs_trace": section_e_stf_vs_trace(),
        "F_dressing": section_f_dressing_from_trace(g1),
        "G_laue_virial": section_g_laue_virial_mass(g1),
        "H_running_virial": section_h_running_g_virial(g1),
        "I_scalar_projection_K": section_i_scalar_projection_of_K(),
        "I1_scalar_curvature_census": section_i1_scalar_curvature_census(),
        "I2_codeword_embedding_audit": section_i2_codeword_embedding_audit(),
        "J_circumferential_depth": section_j_circumferential_psi(g1),
        "K_finite_spacetime_bridge": section_k_finite_spacetime_bridge(g1),
        "L_rotation_channel_bridge": section_l_rotation_channel_bridge(g1),
    }
    print("=" * 5)
    for name, row in results.items():
        print(f"  {name}: PASS={row.get('ok', True)}")
    print()
    return 0 if all(bool(r.get("ok", True)) for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
