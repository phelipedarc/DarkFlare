"""Recoil kicks, inspiral time and the pre-merger cavity."""

import numpy as np

from ..backend import NUMPY
from ..constants import C_CGS, G_CGS, KM_S_CGS

#: Campanelli et al. (2007) mass-ratio kick coefficients (Chen & Dai 2024 eq. 2).
KICK_A_KMS = 1.2e4
KICK_B = -0.93


def mass_ratio_kick(q):
    """Kick from unequal masses only [cm/s] (Campanelli et al. 2007a; Chen & Dai 2024 eq. 2):
    v_m = A q^2 (1 - q) / (1 + q)^5 [1 + B q / (1 + q)^2], q = m2/m1 <= 1."""
    return KICK_A_KMS * KM_S_CGS * q**2 * (1.0 - q) / (1.0 + q) ** 5 * (1.0 + KICK_B * q / (1.0 + q) ** 2)


def inspiral_time(a, m_bin, q=1.0):
    """GW inspiral time of a circular binary of total mass m_bin and mass ratio q <= 1,
    t_GW = (5/256) c^5 a^4 / (G^3 m1 m2 m_bin) [s] (Peters 1964).  For q = 1 this is
    (5/64) c^5 a^4 / (G^3 m_bin^3); Chen & Dai (2024) eq. 1 print 5/128 (audits/chen24.md)."""
    m1 = m_bin / (1.0 + q)
    return 5.0 / 256.0 * C_CGS**5 * a**4 / (G_CGS**3 * m1 * (q * m1) * m_bin)


def hill_radius(R, m, M):
    """Hill radius R (m / 3M)^{1/3} [cm] (Rodriguez-Ramirez et al. 2025 eq. 1)."""
    return R * (m / (3.0 * M)) ** (1.0 / 3.0)


def cavity_radius(R, m, M, v, cs=0.0, xp=NUMPY):
    """min(r_BHL, r_Hill) with r_BHL = G m / (v^2 + c_s^2) (Chen & Dai 2024 §2.2)."""
    return xp.minimum(G_CGS * m / (v**2 + cs**2), hill_radius(R, m, M))


def cavity_crossing_time(r_cav, v, angle=0.0, xp=NUMPY):
    """t = r_cav / (v cos angle) [s] (Chen & Dai 2024 eq. 3, angle = 0;
    Rodriguez-Ramirez et al. 2025 eq. 25, angle = theta_k to the disk plane)."""
    return r_cav / (v * xp.cos(angle))
