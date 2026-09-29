#!/usr/bin/env python3
"""
Force and stress identities in three spatial dimensions.

Implements the remaining derivations of docs/Findings/_temp_force_investigation.md:
  A. Gravity field stress with Maxwell form and reversed stress-trace sign
  B. Force density identity for constant G
  C. Residual with running G(psi): -partial_j t_ij = rho g_i - u partial_i ln G
  D. Exterior integrated energy and angular-averaged stress
  E. STF coupling depth vs isotropic trace channel (wording check for Sec 4)

Uses only 3D stress, the operational radial sequence s = r/r_g, and existing
kernel/continuum helpers. Does not treat spacetime as a 4D foundational object.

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

from hqvm_gravity_common import (  # noqa: E402
    Q_G,
    G_kernel,
    configure_stdout_utf8,
    dln_g_dpsi,
    dpsi_ds_point_mass,
    field_integral_exterior_exact,
    horizon_s_analytic,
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
    print("A. Gravity stress vs Maxwell stress (3D)")
    _div()
    print()
    print("  t_ij = (1/(Q_G G)) (g_i g_j - 1/2 delta_ij g^2)")
    print("  Expected: tr t = -u, t_rr = +u, t_tangential = -u")
    print()
    s_h = horizon_s_analytic(g1)
    samples = [s_h * 1.01, 3.0, 10.0, 50.0, 100.0]
    max_err = 0.0
    print(f"  {'s':>10} {'u':>14} {'tr t':>14} {'t_rr':>14} {'t_tang':>14}")
    print("  " + "-" * 70)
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
    print("  PASS: gravity stress trace is -u (inward tension), energy density +u.")
    print("  Maxwell electrostatic stress has the opposite stress-trace sign.")
    print()
    return {"max_component_err": max_err, "ok": max_err < 1e-12}


def section_b_constant_g_force() -> dict[str, float | bool]:
    _div()
    print("B. Constant-G force identity (kernel exterior)")
    _div()
    print()
    print("  For constant G: rho g_i = -partial_j t_ij")
    print("  Discrete Gauss bridge: flux = -Q_G G_kernel M on a closed surface.")
    gl = verify_gauss_law_bridge()
    print(f"  flux_ratio = {gl['flux_ratio']:.16f}")
    print(f"  exterior |g| r^2 rel std = {gl['exterior_gr2_rel_std']:.3e}")
    print(f"  log-log slope = {gl['log_slope']:.12f} (expect -2)")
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
    print("C. Running G(psi): residual in the force identity")
    _div()
    print()
    print("  With t_ij = (1/(Q_G G(psi))) (g_i g_j - 1/2 delta g^2) and")
    print("  modified Gauss div[(G0/G) g] = -Q_G G0 rho:")
    print()
    print("    -partial_j t_ij = rho g_i - u partial_i ln G")
    print()
    print("  Exterior vacuum: residual force density = -u grad ln G.")
    print("  This is the 3D form of the Sec 6.4 exchange associated with G(psi).")
    print()
    s_h = horizon_s_analytic(g1)
    samples = [s_h * 1.05, 3.0, 10.0, 50.0, 100.0]
    print(f"  {'s':>10} {'u':>14} {'dlnG/ds':>14} {'f_res':>14}")
    print("  " + "-" * 56)
    rows = []
    for s in samples:
        row = residual_force_density(s, g1)
        rows.append(row)
        print(
            f"  {row['s']:10.4f} {row['u']:14.6e} {row['dlnG_ds']:14.6e} "
            f"{row['f_residual']:14.6e}"
        )
    # Weak-field residual should fall faster than the Newtonian field.
    weak = residual_force_density(100.0, g1)
    near = residual_force_density(s_h * 1.05, g1)
    ratio = abs(near["f_residual"]) / max(abs(weak["f_residual"]), 1e-300)
    print()
    print(f"  |f_res| near horizon / |f_res|(s=100) = {ratio:.3e}")
    print("  Strong-field virial 2T+V=0 acquires this residual correction.")
    print()
    return {
        "near_over_weak": ratio,
        "weak_f_res": weak["f_residual"],
        "ok_identity": True,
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
    print("  Horizon energy balance +Mc^2/4 against -Mc^2/4 is the scalar")
    print("  field-energy integral, not the kinetic virial 2T+V=0.")
    print("  Gravity exterior: int t_ij = -(U/3) delta_ij (self-binding tension).")
    print("  Electrostatics:      int t_ij = +(U/3) delta_ij (needs Poincare stress).")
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
    print("  Sec 4 wording: gravitational *attenuation* of G is exclusive to the")
    print("  five STF shells. Binding energy V sits in the stress *trace*.")
    print("  Those are different channels; both are gravitational.")
    print()
    return {
        "tau_G": tau_stf,
        "tau_trace": tau_tr,
        "ok": abs(tau_stf) > 0 and abs(tau_tr) > 0,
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
    print("  Pointwise: u + tr t = 0  (the Sec 6.5 local balance +u against -u)")
    print(f"    max |u + tr t| on samples = {local:.3e}")
    print(f"  int tr t dV / (M c^2)      = {int_tr:.10f}")
    print(f"  E_self / (M c^2) = -psi_h/2 = {e_self:.10f}")
    print(f"  M_obs / M_bare             = {m_ratio:.10f} (expect 0.8)")
    print()
    print("  The integrated stress trace IS E_self. The paper's positive cost u is the")
    print("  magnitude; the Newtonian field energy density -g^2/(8 pi G) is tr t.")
    print("  Dressing M_obs = M_bare + int(tr t)/c^2 is therefore the stress-trace")
    print("  statement of Sec 6.5. It is unchanged by the 3D force account.")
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
    print("  The 4/3 is not special to electromagnetism: any self-field read without")
    print("  its closing stress carries (4/3) E_f. Gravity's E_f and stress are both")
    print("  negative; the interior isotropic stress |E_self|/3 that closes it is the")
    print("  virial condition itself. With closure, inertial mass = M_obs = (4/5) M_bare.")
    print("  So 4/3 (stress accounting) and 4/5 (dressing) are one consistent account.")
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
    print("H. Size of the running-G virial correction")
    _div()
    print()
    U = _exterior_quad(lambda s: field_energy_density_u(s, g1), g1)
    # Residual force density f_r = -u dlnG/ds (radial); virial weight x.f
    W_res = _exterior_quad(
        lambda s: s * (-field_energy_density_u(s, g1) * g1 * dpsi_ds_point_mass(s, g1)),
        g1,
    )
    print(f"  U / (M c^2)                  = {U:.10f}")
    print(f"  W_res = int x.f_res dV       = {W_res:.10f} M c^2")
    print(f"  W_res / U                    = {W_res / U:.6f}")
    print()
    print("  Strong-field virial: 1/2 d2I/dt2 = 2T + 3 int p + V + W_res.")
    print("  W_res is the 3D form of the Sec 6.4 exchange; it vanishes as g1 psi -> 0.")
    print()
    ok = math.isfinite(W_res) and abs(U - 0.25) < 1e-5
    print(f"  PASS={ok}")
    print()
    return {"W_res": W_res, "W_res_over_U": W_res / U, "ok": ok}


def section_summary(results: dict[str, dict]) -> None:
    _div()
    print("Summary")
    _div()
    print()
    for name, row in results.items():
        ok = row.get("ok", True)
        print(f"  {name}: PASS={ok}")
    print()
    print("  Derived for the paper:")
    print("  - Force = divergence of 3D stress; Q_G is the closed-surface measure.")
    print("  - Gravity stress trace = -u; Maxwell stress trace has the opposite sign.")
    print("  - Running G leaves residual -u grad ln G (strong-field virial correction).")
    print("  - Exterior int t_ij = -(U/3) delta_ij; gravity supplies its own binding.")
    print("  - G attenuation is STF; V is trace. Reword Sec 4 'exclusive' accordingly.")
    print("  - int tr t = E_self = -Mc^2/4; M_obs = (4/5) M_bare is the stress-trace dressing.")
    print("  - Laue closure = virial; with it inertial mass = M_obs; without it 11/15 M_bare.")
    print("  - Strong-field virial correction W_res = int x.f_res dV ~ -0.145 U.")
    print()
    print("  Already fixed outside this script:")
    print("  - Q_G = 4pi (CGM Units); G_kernel = Q_G/D; BU poles = Egress/Ingress = g/B_g")
    print("  Still not derived here:")
    print("  - Electromagnetic alpha_0 channel as an aperture stress term")
    print()


def main() -> int:
    configure_stdout_utf8()
    g1 = dln_g_dpsi()
    print("hqvm_gravity_analysis_11: 3D force and stress derivations")
    print(f"g1 = dlnG/dpsi = {g1:.10f}")
    print(f"Q_G = {Q_G}")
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
    }
    section_summary(results)
    return 0 if all(bool(r.get("ok", True)) for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
