"""Accretion onto a moving black hole, and the outflow and jet it powers."""

import numpy as np

from ..backend import NUMPY
from ..constants import C_CGS, G_CGS, M_P_CGS, SIGMA_T_CGS


def bhl_rate(m, rho, v, cs=0.0, xp=NUMPY):
    """Bondi-Hoyle-Lyttleton rate 4 pi G^2 m^2 rho / (v^2 + c_s^2)^{3/2} [g/s].

    Edgar (2004); Ma et al. (2024) eq. 2 (c_s = 0); Chen & Dai (2024) eq. 4;
    Rodriguez-Ramirez et al. (2024) eq. 8 and (2025) eq. 9 (times eta)."""
    return 4.0 * np.pi * G_CGS**2 * m**2 * rho / (v**2 + cs**2) ** 1.5


def accretion_radius(m, v, cs=0.0):
    """Hoyle-Lyttleton radius 2 G m / (v^2 + c_s^2) [cm] (the R_HL of the JRR papers).
    Chen & Dai (2024) quote the Bondi radius G m / (v^2 + c_s^2), half of this."""
    return 2.0 * G_CGS * m / (v**2 + cs**2)


def bhl_timescale(m, v):
    """t_BHL = G m / v^3 [s]: time to build up the accretion flow (jet/outflow formation;
    Chen & Dai 2024 §3.1, Ma et al. 2024 eq. 21)."""
    return G_CGS * m / v**3


def wind_power(eta_w, mdot, v_w):
    """Kinetic power of an accretion-powered outflow L_w = eta_w Mdot v_w^2 (Ma et al. 2024 eq. 3)."""
    return eta_w * mdot * v_w**2


def wind_mass_rate(L_w, v_w):
    """Outflow mass rate Mdot_w = 2 L_w / v_w^2 (Ma et al. 2024, after eq. 7)."""
    return 2.0 * L_w / v_w**2


def jet_power(eta_j, mdot):
    """Jet power L_j = eta_j Mdot c^2 (Ma et al. 2024 eq. 12; Chen & Dai 2024 eq. 5 with
    eta_j = f; Rodriguez-Ramirez et al. 2024 eq. 7 with eta_j = 1)."""
    return eta_j * mdot * C_CGS**2


def eddington_luminosity(M):
    """L_Edd = 4 pi G M m_p c / sigma_T [erg/s]."""
    return 4.0 * np.pi * G_CGS * M * M_P_CGS * C_CGS / SIGMA_T_CGS
