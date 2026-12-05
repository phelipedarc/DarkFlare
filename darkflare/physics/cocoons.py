"""Cooling emission of the disk cocoon and the jet cocoon after jet breakout (Chen & Dai 2024 §4.2-4.3).

Both take the cocoon energy E_c and the breakout state from
:func:`darkflare.physics.jets.jet_breakout`, so other papers (e.g. Ma et al.
2024, whose cocoon energy is eq. 15) can pass their own E_c.
"""

import numpy as np

from ..backend import NUMPY
from ..constants import C_CGS
from .radiation import blackbody_temperature, thermal_coupling, radiation_temperature


def disk_cocoon(E_c, V_c, rho, L_j, t_bre, t_h, kappa, cap_kev=100.0, xp=NUMPY):
    """Disk-cocoon cooling emission (Chen & Dai 2024 eqs. 21-25).

    E_cd = E_c/2, m_c = rho V_c, v_c = (2 E_cd/m_c)^{1/2}; photons escape after
    t_diff = (kappa m_c / 4 pi v_c c)^{1/2} (eq. 21) with L = 2 pi c E_c V_c^{1/3}/(kappa m_c)
    (eq. 22) at T = T_bre V_c^{1/3} / r_c (eq. 25), r_c = V_c^{1/3} + v_c t_diff.
    When the cocoon is already transparent at breakout (tau_bre = kappa m_c / 4 pi V_c^{2/3}
    < c/v_c), the paper sets L = L_j/2, duration t_bre + t_h and T = T_bre (``opaque`` False).
    """
    E_cd = 0.5 * E_c
    m_c = rho * V_c
    v_c = xp.sqrt(2.0 * E_cd / m_c)
    t_diff = xp.sqrt(kappa * m_c / (4.0 * np.pi * v_c * C_CGS))
    V13 = V_c ** (1.0 / 3.0)
    r_c = V13 + v_c * t_diff
    T_bb = blackbody_temperature(E_cd, V_c)                                   # eq. 23
    T_bre = radiation_temperature(T_bb, thermal_coupling(T_bb, t_bre, rho), rho, cap_kev, xp)   # eq. 24
    tau_bre = kappa * m_c / (4.0 * np.pi * V13**2)
    opaque = tau_bre > C_CGS / v_c
    L = xp.where(opaque, 2.0 * np.pi * C_CGS * E_c * V13 / (kappa * m_c), 0.5 * L_j)
    dur = xp.where(opaque, t_diff, t_bre + t_h)
    T = xp.where(opaque, T_bre * V13 / r_c, T_bre)
    return {"E": E_cd, "m": m_c, "v": v_c, "V": V_c, "t_diff": dur, "L": L, "T": T, "T_bre": T_bre,
            "tau_bre": tau_bre, "opaque": opaque, "r_diff": r_c}


def jet_cocoon(E_c, Sigma_j, H, d_bre, v_c, rho, L_j, t_bre, t_h, kappa, f_gb=0.1, beta_max=0.7,
               cap_kev=100.0, xp=NUMPY):
    """Jet-cocoon cooling emission (Chen & Dai 2024 eqs. 26-30).

    A fraction f_gb of E_c sits in shocked jet material of terminal velocity beta_cj;
    V_cj = Sigma_j (H - d_bre) (eq. 27); the critical velocity
    beta_cr = kappa f_gb E_c / (V_cj^{2/3} c^2) (eq. 28) separates material still opaque at
    breakout.  beta_cj = min(beta_cr, beta_max); m_cj = f_gb E_c / (beta_cj c)^2 (eq. 26);
    L = 2 pi beta_cj^2 c^3 V_cj^{1/3} / kappa (eq. 29); t_diff = (kappa m_cj / 4 pi beta_cj c^2)^{1/2}
    (eq. 30); T from energy f_gb E_c/2, mass m_cj and volume V_cj as for the disk cocoon.
    When beta_cr < v_c/c the whole jet cocoon is transparent: L = L_j/2, duration
    t_bre + t_h, T = T_bre (``opaque`` False).
    """
    V_cj = Sigma_j * (H - d_bre)
    V13 = V_cj ** (1.0 / 3.0)
    beta_cr = kappa * f_gb * E_c / (V13**2 * C_CGS**2)
    opaque = beta_cr > v_c / C_CGS
    beta = xp.where(opaque, xp.minimum(beta_cr, beta_max), v_c / C_CGS)
    m_cj = f_gb * E_c / (beta * C_CGS) ** 2
    t_diff = xp.sqrt(kappa * m_cj / (4.0 * np.pi * beta * C_CGS**2))
    E_r = 0.5 * f_gb * E_c
    T_bb = blackbody_temperature(E_r, V_cj)
    rho_cj = m_cj / V_cj
    T_bre = radiation_temperature(T_bb, thermal_coupling(T_bb, t_bre, rho_cj), rho_cj, cap_kev, xp)
    r_cj = V13 + beta * C_CGS * t_diff
    L = xp.where(opaque, 2.0 * np.pi * beta**2 * C_CGS**3 * V13 / kappa, 0.5 * L_j)
    dur = xp.where(opaque, t_diff, t_bre + t_h)
    T = xp.where(opaque, T_bre * V13 / r_cj, T_bre)
    return {"E": E_r, "m": m_cj, "v": beta * C_CGS, "V": V_cj, "beta_cr": beta_cr, "t_diff": dur, "L": L,
            "T": T, "T_bre": T_bre, "opaque": opaque, "r_diff": r_cj}
