"""Analytic Shakura & Sunyaev (1973) disk prescriptions.

Two prescriptions are used by the original DarkFlare scripts.  Both are kept,
with the same names, so each model can use the one its paper (or the legacy
code) used.

``fkr_outer``
    Gas pressure + Kramers (free-free) opacity, Frank, King & Raine (2002),
    "Accretion Power in Astrophysics", eq. 5.49.  Used by the JRR24/JRR25 code
    (``H_SS``, ``rho_SS``).

``three_zone``
    Inner (radiation pressure, electron scattering), middle (gas pressure,
    electron scattering) and outer (gas pressure, free-free) zones in the
    form of Kato, Fukue & Mineshige (2008), "Black-Hole Accretion Disks",
    with r_s = 2GM/c^2 and Mdot_crit = L_Edd/c^2.  Used by the Tagawa24 and
    McKernan19 code (``Hagn_SS``, ``rhoagn_SS``).  ``legacy=True`` reproduces
    two departures in that code: the factor f is dropped in the middle and
    outer zones, and the inner-zone density scales as m^+1 instead of m^-1.

    To be checked against the book (see audits/disk.md): the inner-zone
    coefficient 5.5e4 cm is a factor 4 below H = 3 kappa_es Mdot / (8 pi c),
    which gives 2.2e5 m mdot f cm for this Mdot_crit.

Kernels take plain cgs floats or arrays and broadcast.
"""

import numpy as np

from ..constants import G_CGS, C_CGS, M_SUN_CGS, YEAR_CGS, SIGMA_SB_CGS

#: Mdot_crit = L_Edd / c^2 per solar mass, as written in the legacy code
#: (2.22e-9 Msun/yr), in g/s.
MDOT_CRIT_PER_MSUN_CGS = 2.22e-9 * M_SUN_CGS / YEAR_CGS


def keplerian_omega_cgs(M, R):
    """Keplerian angular frequency [s^-1] for SMBH mass ``M`` [g] at radius ``R`` [cm]."""
    return np.sqrt(G_CGS * M / R**3)


def fkr_outer_cgs(M, Mdot, R, alpha, R_in, xp=None):
    """FKR eq. 5.49 (gas pressure, Kramers opacity).

    ``M`` [g], ``Mdot`` [g/s], ``R``, ``R_in`` [cm].  Returns ``(H [cm], rho [g/cm^3])``.
    ``xp`` is the array backend (NumPy by default; JAX-traceable).
    """
    sqrt = np.sqrt if xp is None else xp.sqrt
    mdot16 = Mdot / 1e16
    m1 = M / M_SUN_CGS
    r10 = R / 1e10
    f = (1.0 - sqrt(R_in / R)) ** 0.25
    H = 1.7e8 * alpha ** (-1 / 10) * mdot16 ** (3 / 20) * m1 ** (-3 / 8) * r10 ** (9 / 8) * f ** (3 / 5)
    rho = 3.1e-8 * alpha ** (-7 / 10) * mdot16 ** (11 / 20) * m1 ** (5 / 8) * r10 ** (-15 / 8) * f ** (11 / 5)
    return H, rho


def three_zone_cgs(M, Mdot, R, alpha, legacy=False, xp=None):
    """Kato, Fukue & Mineshige three-zone SS73 disk.

    ``M`` [g], ``Mdot`` [g/s], ``R`` [cm].  Returns ``(H [cm], rho [g/cm^3], zone)``
    where ``zone`` is 0 (inner), 1 (middle) or 2 (outer).  ``xp`` is the array
    backend (NumPy by default; JAX-traceable).  Inside 3 r_s (f <= 0) the
    result is NaN.
    """
    if xp is None:
        from ..backend import NUMPY as xp
    m = M / M_SUN_CGS
    mdot = Mdot / (MDOT_CRIT_PER_MSUN_CGS * m)
    r_s = 2.0 * G_CGS * M / C_CGS**2
    r = R / r_s
    f = 1.0 - xp.sqrt(3.0 / r)
    f = xp.where(f > 0, f, np.nan)
    f_out = 1.0 + 0.0 * f if legacy else f
    m_exp_inner_rho = 1.0 if legacy else -1.0

    r_inner = 18.0 * (alpha * m) ** (2 / 21) * mdot ** (16 / 21)
    r_outer = 2.5e3 * mdot ** (2 / 3)

    H_in = 5.5e4 * m * mdot * f
    rho_in = 9e-4 * alpha**-1 * mdot**-2 * m**m_exp_inner_rho * r ** (3 / 2) * f**-2
    H_mid = 2.7e3 * alpha ** (-1 / 10) * m ** (9 / 10) * mdot ** (1 / 5) * r ** (21 / 20) * f_out ** (1 / 5)
    rho_mid = 8.0 * alpha ** (-7 / 10) * mdot ** (2 / 5) * m ** (-7 / 10) * r ** (-33 / 20) * f_out ** (2 / 5)
    H_out = 1.5e3 * alpha ** (-1 / 10) * m ** (9 / 10) * mdot ** (3 / 20) * r ** (9 / 8) * f_out ** (3 / 20)
    rho_out = 47.0 * alpha ** (-7 / 10) * mdot ** (11 / 20) * m ** (-7 / 10) * r ** (-15 / 8) * f_out ** (11 / 20)

    inner, middle = r < r_inner, r < r_outer
    zone = xp.where(inner, 0, xp.where(middle, 1, 2))
    H = xp.where(inner, H_in, xp.where(middle, H_mid, H_out))
    rho = xp.where(inner, rho_in, xp.where(middle, rho_mid, rho_out))
    return H, rho, zone


def ss_teff_cgs(M, Mdot, R, R_in):
    """Local effective temperature [K] of a thin disk, T^4 = 3GMMdot/(8 pi sigma R^3) (1 - sqrt(R_in/R))."""
    return (3.0 * G_CGS * M * Mdot / (8.0 * np.pi * SIGMA_SB_CGS * R**3) * (1.0 - np.sqrt(R_in / R))) ** 0.25
