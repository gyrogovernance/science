"""Gyroscopic Dynamics: calculations for c and h.

Interpretation lives in hqvm_cgm_gyroscopic_dynamics_notes.md.
This file computes and prints numbers only.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_EXP = Path(__file__).resolve().parent
_ROOT = _EXP.parent
for _p in (str(_EXP), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hqvm_gravity_common as gc  # noqa: E402

# --- exact and measured anchors -------------------------------------------
C_SI = 299792458.0                      # exact
H_SI = 6.62607015e-34                   # SI definition, comparison only
HBAR_SI = H_SI / (2.0 * math.pi)
K_B = 1.380649e-23                      # exact
G_SI = 6.67430e-11                      # CODATA, torsion balance
M_SUN_KG = 1.98892e30
AU_M = 1.495978707e11
PC_M = 3.0856775814913673e16
M_PER_MPC = PC_M * 1e6                 # m
G_M_SUN = 1.32712440018e20              # m^3 s^-2
H0_SI = 67.27e3 / (3.0856775814913673e22)   # s^-1, Planck 2023 as in GD 11
T_CMB = 2.7255                          # K
T_CMB_FIXSEN = 2.72548                  # K, Fixsen 2009, ApJ 707 916
T_CMB_SIG = 0.00057                     # K, Fixsen 2009
T_GAL_YR = 2.3e8                        # yr, solar galactic period (GD 11)
RHO0_DISK = 0.1 * M_SUN_KG / PC_M ** 3  # kg m^-3, local midplane density

AU_PER_LY = 63241.077                  # 1 Julian light-year in AU

H_UNIT_SI = 100.0e3 / 3.0856775814913673e22  # s^-1, the 100 km/s/Mpc Hubble unit
H0_2_SI = 67.4e3 / 3.0856775814913673e22     # s^-1, ACT DR6 value
N_E_CARR = 48 ** 2                      # CGM Program 4.4, inflation e-folds

# tightest combined CMB determination: Camphuis et al., Phys. Rev. D 113, 083504
# (2026), Planck + ACT DR6 + SPT-3G D1, LambdaCDM
H0_CMB_KMS = 67.19                      # km/s/Mpc
H0_CMB_SIG = 0.38                       # km/s/Mpc, 1 sigma
N_EFF_STD = 3.044                       # standard neutrino effective count

# radiation thermodynamics, used only for comparisons
A_RAD = math.pi ** 2 * K_B ** 4 / (15.0 * HBAR_SI ** 3 * C_SI ** 3)
T_PLANCK_K = math.sqrt(HBAR_SI * C_SI ** 5 / (G_SI * K_B ** 2))
H_H_PLANCK_2018 = 0.6736                # Planck 2018
H_H_PLANCK_SIG = 0.0054                 # 1 sigma


def t_crit(h0_si: float) -> float:
    """Temperature at which the whole critical density would be radiation."""
    rho_crit = 3.0 * h0_si ** 2 * C_SI ** 2 / (8.0 * math.pi * G_SI)
    return (rho_crit / A_RAD) ** 0.25


def t_crit_id(h0_si: float) -> float:
    """The same temperature through the geometric-mean form."""
    t_gh = HBAR_SI * h0_si / (2.0 * math.pi * K_B)
    return (45.0 / (2.0 * math.pi)) ** 0.25 * math.sqrt(T_PLANCK_K * t_gh)


def h0_from(om_gamma: float) -> float:
    """Hubble rate in s^-1 implied by T_CMB and an assumed photon fraction."""
    return math.sqrt(8.0 * math.pi * G_SI * A_RAD * T_CMB_FIXSEN ** 4
                     / (3.0 * C_SI ** 2 * om_gamma))

# --- carrier constants (shared) -------------------------------------------
TAU_G = gc.tau_G_stf
RHO = gc.rho
DELTA = gc.Delta
F_K4 = gc.f_ordered
Q_G = gc.Q_G
M_A = gc.m_a
G_KERNEL = gc.G_kernel
V_GEV = gc.v_EW

V_J = V_GEV * 1e9 * 1.602176634e-19
E_PLANCK_GEV = 1.22e19                  # GD 2.3


def section(title: str) -> str:
    return f"\n{'=' * 76}\n{title}\n{'=' * 76}\n"


def simpson(f, a: float, b: float, n: int = 20000) -> float:
    """Composite Simpson rule; n is forced even."""
    if n % 2:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n, 2):
        s += 4.0 * f(a + i * h)
    for i in range(2, n, 2):
        s += 2.0 * f(a + i * h)
    return s * h / 3.0


def spectral_peak(f, lo: float, hi: float, tol: float = 1e-13) -> float:
    """Bisect the derivative sign of a unimodal positive f on [lo, hi]."""
    def df(x: float) -> float:
        e = 1e-7
        return (f(x + e) - f(x - e)) / (2.0 * e)

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if df(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def main() -> None:
    out: list[str] = []
    w = out.append

    w("GYROSCOPIC DYNAMICS: c AND h")
    w("=" * 76)
    w("")
    w(f"carrier: Omega = {gc.Omega_size}, H = {gc.H_size}, Q_G = {Q_G:.6f},")
    w(f"         m_a = {M_A:.12f}, rho = {RHO:.12f}, Delta = {DELTA:.12f},")
    w(f"         f_K4 = {F_K4:.12f}, tau_G = {TAU_G:.12f}, G_kernel = {G_KERNEL:.12f}")

    # ------------------------------------------------------------------ c ---
    w(section("A. c: EXCHANGE RATE"))
    w(f"  W2 depth-4 half-word displacement      = {gc.W2_SHELL_DISPLACEMENT}")
    w(f"  one F-word shape traversal             = {gc.F_CYCLE_PATH_TRAVERSE}")
    w(f"  one Z2 holonomy cycle traversal        = {gc.Z2_HOLONOMY_PATH_TRAVERSE}")
    w("  net deposit over a closed route        = Diag(63)")
    w("  c_carrier                              = 1")

    # ------------------------------------------------------- c bracket ----
    w(section("B. c: SOLAR BRACKET"))
    r_hill = (T_GAL_YR ** 2 / 3.0) ** (1.0 / 3.0)
    r_disk = (M_SUN_KG / (2.0 * math.pi * RHO0_DISK)) ** (1.0 / 3.0) / AU_M
    a0_gd = 1.0401e-10
    r_a0 = math.sqrt(G_M_SUN / a0_gd) / AU_M
    w(f"  galactic (Hill) radius                = {r_hill:,.0f} AU")
    w(f"  disk tidal radius                     = {r_disk:,.0f} AU")
    w(f"  acceleration horizon                  = {r_a0:,.0f} AU")
    w("")
    d_inner = 2.000
    d_outer = 59136.0 / 7591.0
    a_inner = d_inner * AU_PER_LY
    a_outer = d_outer * AU_PER_LY
    a_frac = (7392.0 / 7591.0) * AU_PER_LY
    w(f"  equality horizon     {d_inner:.3f} steps = {a_inner:,.0f} AU")
    w(f"  aperture threshold   {d_outer:.9f} steps = {a_outer:,.0f} AU")
    w(f"  cycle fraction       {7392 / 7591:.10f} = {d_outer / 8:.10f}")
    w("")
    w(f"  GD 8/11 threshold                     = {a_outer:,.0f} AU")
    w(f"  3.md threshold                        = {a_frac:,.0f} AU")
    w(f"  ratio                                 = {a_outer / a_frac:.6f}")
    w("")
    w(f"  Oort 2000..200000 contains equality    = {2000 <= a_inner <= 200000}")
    w(f"  Oort 2000..200000 contains threshold   = {2000 <= a_outer <= 200000}")
    w(f"  bracket {r_a0:,.0f}..{r_hill:,.0f} contains equality = "
      f"{r_a0 <= a_inner <= r_hill}")
    w(f"  bracket contains threshold             = {r_a0 <= a_outer <= r_hill}")
    w(f"  zone crosses outer Oort edge           = {a_inner <= 200000 <= a_outer}")
    w(f"  zone crosses Hill radius               = {a_inner <= r_hill <= a_outer}")

    # Section C (action existence argument) and section F (status) are
    # interpretation only; they live in notes 6.3, 15 and 20.

    # ------------------------------------------------- occupation measure ---
    w(section("D. h: OCCUPATION AND HORIZON REFLECTION"))
    z1 = lambda x: 64.0 * (1.0 + x) ** 6
    w(f"  Z_1(1)                                = {z1(1.0):,.0f}")
    w(f"  Z_1(0)                                = {z1(0.0):,.0f}")
    w(f"  entropy k_B ln 4096                   = {math.log(4096.0):.6f} k_B")
    w("  coefficients 64 C(6,k)                = "
      + ", ".join(f"{int(64 * math.comb(6, k))}" for k in range(7)))
    w("")
    w("  x      n_B          n_hc         n_B - 2 n_B(2x)   error")
    for x in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        nb = 1.0 / (math.exp(x) - 1.0)
        nh = 1.0 / (math.exp(x) + 1.0)
        rec = nb - 2.0 / (math.exp(2.0 * x) - 1.0)
        w(f"  {x:4.1f}   {nb:11.7f}   {nh:11.7f}   {rec:16.7f}   {abs(rec - nh):.2e}")
    w("")
    w("  x      u_hc/u_B = tanh(x/2)")
    for x in (0.5, 1.0, 2.0, 3.0, 5.0):
        w(f"  {x:4.1f}   {math.tanh(0.5 * x):.12f}")
    w("")
    def u_b(x: float) -> float:
        return x ** 3 / (math.exp(x) - 1.0) if x > 0.0 else 0.0

    def u_hc(x: float) -> float:
        return x ** 3 / (math.exp(x) + 1.0) if x > 0.0 else 0.0

    i_b = simpson(u_b, 0.0, 60.0)
    i_hc = simpson(u_hc, 0.0, 60.0)
    exact_b = math.pi ** 4 / 15.0
    exact_hc = 7.0 * math.pi ** 4 / 120.0
    w(f"  integral x^3/(e^x - 1)                = {i_b:.12f}   "
      f"pi^4/15   = {exact_b:.12f}")
    w(f"  integral x^3/(e^x + 1)                = {i_hc:.12f}   "
      f"7 pi^4/120 = {exact_hc:.12f}")
    w(f"  ratio shell/interior                  = {i_hc / i_b:.12f}   "
      f"7/8       = {7.0 / 8.0:.12f}")
    w("")
    x_b = spectral_peak(u_b, 0.5, 6.0)
    x_hc = spectral_peak(u_hc, 0.5, 6.0)
    w(f"  x_peak interior                       = {x_b:.12f}")
    w(f"  x_peak shell                          = {x_hc:.12f}")
    w(f"  ratio                                 = {x_hc / x_b:.12f}")
    w("")
    w("  theta = 0 : Z = 1/(1 - lambda), n = 1/(e^x - 1)   periodic")
    w("  theta = pi: Z = 1/(1 + lambda), n = 1/(e^x + 1)   antiperiodic")
    w("")
    w("  lambda    (1-lambda)^-15    (1+lambda)^15    ratio")
    for lam in (0.1, 0.5, 0.9):
        zb = (1.0 - lam) ** -15
        zh = (1.0 + lam) ** 15
        w(f"  {lam:4.1f}   {zb:16.6e}   {zh:16.6e}   {zb / zh:12.6e}")
    w("")
    w(f"  8 pi^5                                = {8.0 * math.pi ** 5:.12f}")
    w(f"  2 Q_G pi^4                            = {2.0 * Q_G * math.pi ** 4:.12f}")
    w(f"  C_2                                   = 15")
    m_gap = 15.0 * V_GEV * DELTA ** 2
    w(f"  m_gap = C_2 v Delta^2                 = {m_gap:.6f} GeV")
    s_min = math.sqrt(2.0 * math.pi) / 8.0
    w(f"  S_min = sqrt(2 pi)/8                  = {s_min:.12f}")
    w(f"  S_min/Delta                           = {s_min / DELTA:.12f}")
    w(f"  6 sqrt(2 pi) = 48 S_min               = {48.0 * s_min:.12f}")
    w(f"  48 Delta                              = {48.0 * DELTA:.12f}")
    w(f"  relative difference S_min/Delta - 15  = {abs(s_min / DELTA - 15.0) / 15.0:.4%}")
    w("")
    w(f"  Q_G*m_a^2                             = {Q_G * M_A ** 2:.12f}")
    w(f"  2*m_a^2                               = {2.0 * M_A ** 2:.12f}")
    w(f"  4*pi*2*m_a^2                          = {4.0 * math.pi * 2.0 * M_A ** 2:.12f}")
    w(f"  pi*m_a^2                              = {math.pi * M_A ** 2:.12f}")
    w(f"  Delta^2*pi*m_a^2 = Delta^2/8          = {DELTA ** 2 * math.pi * M_A ** 2:.12e}")
    w(f"  Delta^2/8                             = {DELTA ** 2 / 8.0:.12e}")
    w("")
    # spectral admixture constraint (FIRAS-scale)
    d2 = DELTA ** 2
    peak_x = spectral_peak(u_b, 0.5, 6.0)
    u_b_peak = u_b(peak_x)

    def mix_deficit(x: float, eps: float) -> float:
        ub = u_b(x)
        if ub == 0.0:
            return 0.0
        return eps * (ub - u_hc(x)) / ub

    def mix_deficit_peak(x: float, eps: float) -> float:
        return eps * (u_b(x) - u_hc(x)) / u_b_peak

    nus_cm = [2.0 + (20.0 - 2.0) * i / 499 for i in range(500)]
    xs_cm = [H_SI * C_SI * (nu * 100.0) / (K_B * T_CMB_FIXSEN) for nu in nus_cm]
    for label, eps in (("Delta^2", d2), ("Delta", DELTA)):
        rel = [mix_deficit(x, eps) for x in xs_cm]
        rel_peak = [mix_deficit_peak(x, eps) for x in xs_cm]
        rms = math.sqrt(sum(v * v for v in rel) / len(rel))
        rms_peak = math.sqrt(sum(v * v for v in rel_peak) / len(rel_peak))
        max_abs = max(abs(v) for v in rel)
        max_peak = max(abs(v) for v in rel_peak)
        w(f"  admixture eps={label:7}  deficit@peak = {mix_deficit(peak_x, eps) * 1e6:10.3f} ppm")
        w(f"    RMS 2-20 cm^-1 (relative)          = {rms * 1e6:10.3f} ppm")
        w(f"    RMS 2-20 cm^-1 (of B peak)         = {rms_peak * 1e6:10.3f} ppm")
        w(f"    max abs 2-20 cm^-1 (relative)      = {max_abs * 1e6:10.3f} ppm")
        w(f"    max abs 2-20 cm^-1 (of B peak)     = {max_peak * 1e6:10.3f} ppm")
    w("")
    # candidate one-face weight: eps = Delta^2 * pi*m_a^2 = Delta^2/8
    eps_face = DELTA ** 2 / 8.0
    x_mix = spectral_peak(
        lambda x: (1.0 - eps_face) * u_b(x) + eps_face * u_hc(x), 0.5, 6.0)
    rel_peak = [mix_deficit_peak(x, eps_face) for x in xs_cm]
    rms_face = math.sqrt(sum(v * v for v in rel_peak) / len(rel_peak))
    w(f"  candidate one-face weight eps = Delta^2/8 = {eps_face:.12e}")
    w(f"    x_peak pure Bose                    = {x_b:.12f}")
    w(f"    x_peak projected mixture            = {x_mix:.12f}")
    w(f"    peak displacement                   = {(x_mix / x_b - 1.0) * 1e6:+.4f} ppm")
    w(f"    integrated energy change            = {-eps_face / 8.0 * 1e6:+.4f} ppm"
      f"   (exact -eps/8)")
    w(f"    RMS 2-20 cm^-1 (of B peak)           = {rms_face * 1e6:10.3f} ppm")
    w(f"    max abs 2-20 cm^-1 (of B peak)       = {max(abs(v) for v in rel_peak) * 1e6:10.3f} ppm")

    # ------------------------------------------------------- temperature ----
    w(section("E. THERMAL SCALE FROM tau_G"))
    t_ew = V_J / K_B
    e_half = math.exp(-TAU_G / 2.0)
    t_a = t_ew * e_half
    t_b = (V_GEV ** 2 / E_PLANCK_GEV) * 1e9 * 1.602176634e-19 / K_B
    w(f"  T_EW = v/k_B                          = {t_ew:.6e} K")
    w(f"  exp(-tau_G/2)                         = {e_half:.6e}")
    w(f"  T_EW exp(-tau_G/2)                    = {t_a:.6f} K")
    w(f"  v^2/(k_B E_P)                         = {t_b:.6f} K")
    w(f"  T_CMB                                 = {T_CMB:.6f} K")
    w(f"  T_CMB/[T_EW exp(-tau_G/2)]            = {T_CMB / t_a:.6f}")
    w(f"  T_CMB/[v^2/(k_B E_P)]                 = {T_CMB / t_b:.6f}")
    t_unr = HBAR_SI * a0_gd / (2.0 * math.pi * C_SI * K_B)
    w(f"  T_Unruh(a0=cH0/2pi)                   = {t_unr:.6e} K")

    # ------------------------------------------------ external CMB anchors --
    w(section("G. CMB RADIATION FRACTION"))
    w(f"  T_CMB                                 = {T_CMB_FIXSEN:.5f} K")
    w(f"  T_CMB uncertainty                     = {T_CMB_SIG:.5f} K")
    w(f"  h (Planck 2018)                       = {H_H_PLANCK_2018:.4f} +/- {H_H_PLANCK_SIG:.4f}")
    w("")
    w(f"  N_e = 48^2                            = {N_E_CARR}")
    w(f"  8 N_e                                 = {8 * N_E_CARR}")
    w("")
    for tag, h0 in (("H0 = 67.27 km/s/Mpc", H0_SI), ("H0 = 67.40 km/s/Mpc", H0_2_SI)):
        w(f"  T_crit {tag:22} = {t_crit(h0):.4f} K")
    w(f"  T_crit identity                       = {t_crit_id(H0_SI):.4f} K")
    w(f"  T_crit direct                         = {t_crit(H0_SI):.4f} K")
    w("")
    om_obs = (T_CMB_FIXSEN / t_crit(H0_SI)) ** 4
    w(f"  Omega_gamma                           = {om_obs:.6e}")
    w(f"  1/Omega_gamma                         = {1.0 / om_obs:.4f}")
    w("")
    om_a = 1.0 / (8 * N_E_CARR)
    om_b = DELTA ** 2 / 8.0
    w(f"  1/(8 N_e)                             = {om_a:.6e}   1/x = {1.0 / om_a:.1f}")
    w(f"  Delta^2/8                             = {om_b:.6e}   1/x = {1.0 / om_b:.1f}")
    w(f"  ratio                                 = {om_b / om_a:.6f}")
    w(f"  (48 Delta)^2                          = {(48.0 * DELTA) ** 2:.6f}")
    w("")
    for label, om in (("1/(8 N_e)", om_a), ("Delta^2/8", om_b),
                      ("observed", om_obs)):
        h0_pred = math.sqrt(8.0 * math.pi * G_SI * A_RAD * T_CMB_FIXSEN ** 4
                            / (3.0 * C_SI ** 2 * om))
        h_pred = h0_pred / H_UNIT_SI
        w(f"  Omega = {label:12}  H0 = {h0_pred:.4e} s^-1   h = {h_pred:.6f}"
          f"   dev vs Planck {(h_pred / H_H_PLANCK_2018 - 1.0) * 1e2:+.3f}%")
    w("")
    oh2 = om_obs * (H0_SI / H_UNIT_SI) ** 2
    n_exact = H_H_PLANCK_2018 ** 2 / oh2
    w(f"  Omega_gamma h^2                       = {oh2:.6e}")
    w(f"  n_exact (h=Planck)                    = {n_exact:.1f}")
    w(f"  8 N_e - n_exact                       = {8 * N_E_CARR - n_exact:+.1f}"
      f"   ({(8 * N_E_CARR / n_exact - 1) * 1e2:+.3f}%)")
    w("")
    w("  n        h           dev vs Planck      x measured band")
    for k in (6, 7, 8, 9, 10):
        h_k = math.sqrt(oh2 * k * N_E_CARR)
        w(f"  n = {k} N_e = {k * N_E_CARR:6d}   h = {h_k:.6f}"
          f"   dev vs Planck {(h_k / H_H_PLANCK_2018 - 1) * 1e2:+7.3f}%"
          f"   {abs(h_k / H_H_PLANCK_2018 - 1) / 0.008019:+7.1f} x measured band")
    w("")
    w(f"  measured H0                           = {H0_CMB_KMS} +/- {H0_CMB_SIG} km/s/Mpc")
    for label, om in (("1/(8 N_e)", om_a), ("Delta^2/8", om_b), ("observed", om_obs)):
        h0_cms = h0_from(om) * M_PER_MPC / 1000.0
        w(f"  {label:14}  H0 = {h0_cms:7.3f} km/s/Mpc"
          f"   dev {(h0_cms - H0_CMB_KMS) / H0_CMB_SIG:+.2f} sigma")
    w("")
    nu_ratio = (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0) * N_EFF_STD
    om_r = om_obs * (1.0 + nu_ratio)
    w(f"  rho_nu/rho_gamma                      = {nu_ratio:.6f}")
    w(f"  Omega_r                               = {om_r:.6e}   1/x = {1.0 / om_r:.1f}")
    w(f"  (1/Omega_gamma)/48^2                  = {1.0 / om_obs / N_E_CARR:.4f}")
    w(f"  (1/Omega_r)/48^2                      = {1.0 / om_r / N_E_CARR:.4f}")

    # --------------------------------------------------------------- H --
    w(section("H. ACTION BRIDGE R"))
    t_year = 365.25 * 24.0 * 3600.0
    v_j = V_GEV * 1e9 * 1.602176634e-19
    x_h = H_SI / (v_j * t_year)
    e_tau = math.exp(-gc.tau_G_stf)
    R = x_h / e_tau
    w(f"  T_year                                = {t_year:.1f} s")
    w(f"  v                                     = {V_GEV} GeV")
    w(f"  h/(v T_year)                          = {x_h:.12e}")
    w(f"  exp(-tau_G)                           = {e_tau:.12e}")
    w(f"  R                                     = {R:.12f}")
    w("")
    planck = (
        ("2018 TT,TE,EE+lowE+lens", 0.6847, 0.0073),
        ("2018 TT,TE,EE+lowE", 0.6797, 0.0131),
        ("2018 +BAO", 0.6889, 0.0056),
        ("2013", 0.6850, 0.0170),
    )
    for name, val, sig in planck:
        w(f"  {name:26} {val:.4f} +/- {sig:.4f}"
          f"   R - value {(R - val) / sig:+.2f} sigma")
    w("")
    Eg = H_SI / t_year
    Eg_gev = Eg / 1.602176634e-10
    v_sup = V_GEV * e_tau
    w(f"  E_gamma(1 ly)                         = {Eg:.6e} J = {Eg_gev:.6e} GeV")
    w(f"  v exp(-tau_G)                         = {v_sup:.6e} GeV")
    w(f"  ratio                                 = {Eg_gev / v_sup:.12f}")
    w("")
    w("  rung                           h/(v T)/exp(-tau_G)")
    for name, days in (("Earth rotation", 1.0), ("Lunar orbit", 27.321661),
                       ("Earth orbit (year)", 365.25),
                       ("Solar galactic orbit", 230e6 * 365.25)):
        T = days * 24.0 * 3600.0
        ratio = (H_SI / (v_j * T)) / e_tau
        w(f"  {name:28}  {ratio:.6g}")
    w("")
    hl = 0.6847 * e_tau * v_j * t_year
    w(f"  h_pred (Omega_L=0.6847)               = {hl:.6e}")
    w(f"  h (SI)                                = {H_SI:.6e}")
    w(f"  deviation                             = {hl / H_SI - 1:+.3e}")

    # --------------------------------------- gravity+alpha consistency ----
    w(section("J. GRAVITY/ALPHA ACTION-SPEED CONSISTENCY"))
    e_si = 1.602176634e-19
    eps0 = 8.8541878128e-12
    alpha_si = e_si ** 2 / (4.0 * math.pi * eps0 * HBAR_SI * C_SI)
    alpha_cgm = alpha_si * (1.0 + 33.7e-9)  # Analysis_Fine_Structure residual
    hc5 = G_SI * V_J ** 2 / (G_KERNEL * math.exp(-TAU_G))
    for name, alpha in (("alpha_SI", alpha_si), ("alpha_CGM(33.7 ppb)", alpha_cgm)):
        hc = e_si ** 2 / (4.0 * math.pi * eps0 * alpha)
        c4 = hc5 / hc
        hbar4 = (hc ** 5) / hc5
        c_pred = c4 ** 0.25
        hbar_pred = hbar4 ** 0.25
        w(f"  {name}")
        w(f"    hbar*c^5 (gravity)                  = {hc5:.12e}")
        w(f"    hbar*c (alpha)                      = {hc:.12e}")
        w(f"    c_pred                              = {c_pred:.9f} m/s"
          f"   dev {(c_pred / C_SI - 1.0) * 1e6:+.4f} ppm")
        w(f"    hbar_pred                           = {hbar_pred:.12e} J s"
          f"   dev {(hbar_pred / HBAR_SI - 1.0) * 1e6:+.4f} ppm")
        w(f"    h_pred                              = {(2.0 * math.pi * hbar_pred):.12e} J s")
    w("")
    w(f"  alpha_SI                              = {alpha_si:.12f}")
    w(f"  alpha_CGM / alpha_SI - 1              = {(alpha_cgm / alpha_si - 1.0) * 1e9:+.3f} ppb")

    # ------------------------------------------------- local closure -----
    w(section("I. LOCAL CLOSURE: SUN, SGR A*, EARTH, CMB"))
    m_sgr = 4.297e6 * M_SUN_KG
    m_sgr_sig = 0.012e6 * M_SUN_KG
    t_sun = 5772.0
    t_sun_sig = 0.8
    r_e_eq = 6.378137e6
    r_e_mean = 6.371e6
    # GM_SUN is used (IAU TDB); M_SgrA* is reported in M_sun units.
    r_s_sun = 2.0 * G_M_SUN / C_SI ** 2
    r_s_sgr = 2.0 * G_M_SUN * (m_sgr / M_SUN_KG) / C_SI ** 2
    r_g = math.sqrt(r_s_sun * r_s_sgr)
    x_net = (1.0 + 2.0 * DELTA) * RHO
    r_e_pred = r_g * (1.0 + 2.0 * DELTA)
    t_cmb_pred = t_sun * math.sqrt(r_s_sun / r_s_sgr) * RHO
    m_sgr_pred = M_SUN_KG * (t_sun / T_CMB_FIXSEN) ** 2 * RHO ** 2
    m_sgr_from_re = M_SUN_KG * (r_e_eq / (r_s_sun * (1.0 + 2.0 * DELTA))) ** 2
    m_sgr_from_rmean = M_SUN_KG * (r_e_mean / (r_s_sun * (1.0 + 2.0 * DELTA))) ** 2
    t_sun_pred = T_CMB_FIXSEN * (r_e_eq / r_s_sun) / x_net
    delta_meas = 1.0 - (T_CMB_FIXSEN / t_sun) * math.sqrt(m_sgr / M_SUN_KG)
    delta_sig = ((m_sgr_sig / (2.0 * m_sgr))
                 * (T_CMB_FIXSEN / t_sun) * math.sqrt(m_sgr / M_SUN_KG))
    x_meas = T_CMB_FIXSEN * r_e_eq / (t_sun * r_s_sun)
    # Mass-free X = 1 + Delta - 2*Delta^2 => Delta = (1 - sqrt(1 - 8*(X-1)))/4
    disc_x = 1.0 - 8.0 * (x_meas - 1.0)
    delta_x = (1.0 - math.sqrt(disc_x)) / 4.0
    sig_x = x_meas * math.sqrt((T_CMB_SIG / T_CMB_FIXSEN) ** 2
                               + (t_sun_sig / t_sun) ** 2)
    sig_delta_x = sig_x / abs(1.0 - 4.0 * DELTA)
    a_sun = K_B * t_sun * r_s_sun / C_SI
    a_cmb = K_B * T_CMB_FIXSEN * r_e_eq / C_SI

    w(f"  r_s(Sun)                              = {r_s_sun:.4f} m")
    w(f"  r_s(SgrA*)                            = {r_s_sgr:.6e} m")
    w(f"  r_g = sqrt(r_s(Sun) r_s(SgrA*))       = {r_g:.4f} m = {r_g / 1e3:.3f} km")
    w("")
    w(f"  R_E = r_g (1 + 2 Delta)               = {r_e_pred:.4f} m = {r_e_pred / 1e3:.3f} km")
    w(f"  R_E equatorial                        = {r_e_eq:.4f} m = {r_e_eq / 1e3:.3f} km"
      f"   dev {(r_e_pred / r_e_eq - 1) * 1e2:+.4f}%")
    w(f"  R_E mean                              = {r_e_mean:.4f} m = {r_e_mean / 1e3:.3f} km"
      f"   dev {(r_e_pred / r_e_mean - 1) * 1e2:+.4f}%")
    w("")
    w(f"  X = (1 + 2 Delta)(1 - Delta)          = {x_net:.12f}")
    w(f"  X measured                            = {x_meas:.12f}"
      f"   dev {(x_meas / x_net - 1) * 1e2:+.4f}%")
    w(f"  1/X measured                          = {1.0 / x_meas:.12f}"
      f"   dev {(x_net / x_meas - 1) * 1e2:+.4f}%")
    w("")
    w(f"  T_CMB = T_sun sqrt(r_s(Sun)/r_s(SgrA*)) (1-Delta)")
    w(f"  T_CMB predicted                       = {t_cmb_pred:.6f} K")
    w(f"  T_CMB observed                        = {T_CMB_FIXSEN:.6f} K"
      f"   dev {(t_cmb_pred / T_CMB_FIXSEN - 1) * 1e2:+.4f}%")
    w("")
    w(f"  M_SgrA* = M_sun (T_sun/T_CMB)^2 (1-Delta)^2")
    w(f"  M_SgrA* predicted                     = {m_sgr_pred / M_SUN_KG:.6e} M_sun")
    w(f"  M_SgrA* GRAVITY 2022                  = {m_sgr / M_SUN_KG:.6e} M_sun"
      f"   dev {(m_sgr_pred / m_sgr - 1) * 1e2:+.4f}%")
    m_sgr_pred_sig = m_sgr_pred * 2.0 * (0.00057 / T_CMB_FIXSEN)
    w(f"  prediction uncertainty from T_CMB     = {m_sgr_pred_sig / M_SUN_KG:.3e} M_sun"
      f" ({m_sgr_pred_sig / m_sgr_pred * 1e2:.3f}%)")
    w("")
    w(f"  T_sun = T_CMB (R_E/r_s(Sun)) / [(1+2 Delta)(1-Delta)]")
    w(f"  T_sun predicted                       = {t_sun_pred:.4f} K")
    w(f"  T_sun effective                       = {t_sun:.4f} K"
      f"   dev {(t_sun_pred / t_sun - 1) * 1e2:+.4f}%")
    w("")
    w(f"  M_SgrA* = M_sun (R_E/(r_s(Sun) (1+2Delta)))^2")
    w(f"  M_SgrA* from R_E                      = {m_sgr_from_re / M_SUN_KG:.6e} M_sun"
      f"   dev {(m_sgr_from_re / m_sgr - 1) * 1e2:+.4f}%")
    w(f"  M_SgrA* from R_E mean                 = {m_sgr_from_rmean / M_SUN_KG:.6e} M_sun"
      f"   dev {(m_sgr_from_rmean / m_sgr - 1) * 1e2:+.4f}%")
    w("")
    w(f"  Delta_meas = 1 - (T_CMB/T_sun) sqrt(M_SgrA*/M_sun)")
    w(f"  Delta_meas                            = {delta_meas:.9f} +/- {delta_sig:.9f}")
    w(f"  Delta carrier                         = {DELTA:.9f}"
      f"   difference {(delta_meas - DELTA) / delta_sig:+.2f} sigma")
    w("")
    w("  Delta from X = T_CMB R_E/(T_sun r_s(Sun)) (mass-free)")
    w(f"  Delta_X                               = {delta_x:.9f} +/- {sig_delta_x:.9f}")
    w(f"  Delta carrier                         = {DELTA:.9f}"
      f"   difference {(delta_x - DELTA) / sig_delta_x:+.2f} sigma")
    w("")
    w("  R_E = r_g (1 + n Delta)")
    for n in range(0, 5):
        r_n = r_g * (1.0 + n * DELTA)
        w(f"    n = {n}   R_E = {r_n / 1e3:9.3f} km"
          f"   dev eq {(r_n / r_e_eq - 1) * 1e2:+7.3f}%"
          f"   dev mean {(r_n / r_e_mean - 1) * 1e2:+7.3f}%")
    w("")
    w("  T_CMB = T_sun sqrt(r_s(Sun)/r_s(SgrA*)) (1-Delta)^m")
    for m in range(0, 3):
        t_m = t_sun * math.sqrt(r_s_sun / r_s_sgr) * RHO ** m
        w(f"    m = {m}   T_CMB = {t_m:8.5f} K"
          f"   dev {(t_m / T_CMB_FIXSEN - 1) * 1e2:+7.3f}%")
    p_fit = math.log(T_CMB_FIXSEN / t_sun) / math.log(M_SUN_KG / m_sgr)
    w(f"  fitted exponent p                     = {p_fit:.5f}   vs 1/2 = 0.50000")
    w("")
    r_g_sig = 0.5 * (m_sgr_sig / m_sgr) * r_g
    t_cmb_sig = 0.5 * (m_sgr_sig / m_sgr) * t_cmb_pred
    w(f"  delta r_g/r_g                         = {0.5 * m_sgr_sig / m_sgr * 1e2:.4f}%")
    w(f"  delta R_E                             = {r_g_sig / 1e3:.3f} km"
      f"   deviation {(r_e_pred - r_e_eq) / r_g_sig:+.2f} sigma")
    w(f"  delta T_CMB                           = {t_cmb_sig:.6f} K"
      f"   deviation {(t_cmb_pred - T_CMB_FIXSEN) / t_cmb_sig:+.2f} sigma")
    w("")
    nu_sun = C_SI / r_s_sun
    nu_e = C_SI / r_e_eq
    w(f"  nu_sun = c/r_s(Sun)                   = {nu_sun:.4e} Hz")
    w(f"  nu_E = c/R_E                          = {nu_e:.4e} Hz")
    w(f"  A_sun = k_B T_sun/nu_sun              = {a_sun:.6e} J s"
      f" = {a_sun / H_SI:.6e} h")
    w(f"  A_cmb = k_B T_CMB/nu_E                = {a_cmb:.6e} J s"
      f" = {a_cmb / H_SI:.6e} h")
    w(f"  A_sun/A_cmb                           = {a_sun / a_cmb:.12f}"
      f"   1/X = {1.0 / x_net:.12f}")

    # --------------------------------------------------------------- K --
    w(section("K. JOINT c/h FROM TWO c-POWERS (no alpha, no e, no eps0)"))
    k_cycle = 2.0 * math.pi / G_KERNEL
    e2tau = math.exp(2.0 * TAU_G)
    w("  K.1 the two relations and their power of c")
    w("    (A) action bridge     h     = R exp(-tau_G) v T_year         c^0")
    w("    (B) gravity closure   hbar c^5 = G v^2 /(G_k exp(-tau_G))    c^5")
    w(f"    2*pi/G_kernel                         = {k_cycle:.12f}"
      f"   F_CYCLE_PATH_TRAVERSE = {gc.F_CYCLE_PATH_TRAVERSE}")
    w("    each relation fixes one combination of (c, h); c^0 with c^5 splits them")
    w("")

    w("  K.2 R from cosmology: both constants predicted, no measured h")
    for name, om, sig in planck:
        c5_k = k_cycle * G_SI * v_j * e2tau / (om * t_year)
        c_k = c5_k ** 0.2
        h_k = om * e_tau * v_j * t_year
        w(f"    {name:24} Om={om:.4f}"
          f"  c={(c_k / C_SI - 1.0) * 1e6:+9.3f} ppm"
          f"  h={(h_k / H_SI - 1.0) * 1e6:+9.3f} ppm")
    om0, om0_sig = planck[0][1], planck[0][2]
    w(f"    sigma(Omega_L)/Omega_L                = {om0_sig / om0 * 1e6:.1f} ppm"
      f"   -> sigma(c)/c = {om0_sig / om0 / 5.0 * 1e6:.1f} ppm"
      f"   sigma(h)/h = {om0_sig / om0 * 1e6:.1f} ppm")
    w("")

    w("  K.3 R from metrology: (B) alone then tests c")
    c5_k = k_cycle * G_SI * v_j * e2tau / (R * t_year)
    c_k3 = c5_k ** 0.2
    h_k3 = R * e_tau * v_j * t_year
    w(f"    c_pred (B only, R = {R:.12f})   = {c_k3:.9f} m/s"
      f"   dev {(c_k3 / C_SI - 1.0) * 1e6:+.4f} ppm")
    w(f"    h_pred (A only)                       = {h_k3:.12e} J s"
      f"   dev {(h_k3 / H_SI - 1.0) * 1e6:+.4f} ppm  (identity in R)")
    w("")

    w("  K.4 the two dimensionless numbers the carrier supplies")
    w(f"    G_k exp(-tau_G) = G v^2/(hbar c^5)    = {G_KERNEL * e_tau:.12e}"
      f"   obs {G_SI * V_J ** 2 / (HBAR_SI * C_SI ** 5):.12e}")
    w(f"    R               = h exp(tau_G)/(v T)  = {R:.12f}"
      f"   Omega_L = {om0:.4f} +- {om0_sig:.4f}")
    w("")

    w("  K.5 sensitivity of the joint solution")
    w(f"    d ln c / d tau_G                      = {2.0 / 5.0:.6f}")
    w(f"    d ln c / d ln R                       = {-1.0 / 5.0:.6f}")
    w(f"    d ln c / d ln T_year                  = {-1.0 / 5.0:.6f}")
    w(f"    d ln h / d ln R                       = {1.0:.6f}")
    w(f"    d ln h / d tau_G                      = {-1.0:.6f}")
    w(f"    d tau_G for 1 ppm in c                = {1e-6 / (2.0 / 5.0):.6e}")

    text = "\n".join(out) + "\n"
    (_EXP / "hqvm_cgm_gyroscopic_dynamics_results.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
