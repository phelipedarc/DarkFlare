"""Physical constants.

Every constant is defined once, from ``astropy.constants`` (CODATA 2018 / IAU 2015).
Each one exists twice:

* as an ``astropy.units.Quantity`` (e.g. ``C``), for the public, unit-aware API;
* as a plain float in cgs units (e.g. ``C_CGS``), for the numerical kernels,
  which must run fast and be traceable by JAX.

Kernels only ever use the ``*_CGS`` floats.  Because both forms come from the
same astropy value they cannot drift apart.
"""

import astropy.constants as _ac
import astropy.units as u

# --- Quantities -------------------------------------------------------------
C = _ac.c.to(u.cm / u.s)
G = _ac.G.to(u.cm**3 / (u.g * u.s**2))
H_PLANCK = _ac.h.to(u.erg * u.s)
K_B = _ac.k_B.to(u.erg / u.K)
SIGMA_SB = _ac.sigma_sb.to(u.erg / (u.cm**2 * u.s * u.K**4))
A_RAD = (4.0 * _ac.sigma_sb / _ac.c).to(u.erg / (u.cm**3 * u.K**4))
SIGMA_T = _ac.sigma_T.to(u.cm**2)
M_P = _ac.m_p.to(u.g)
M_H = (1.00784 * u.u).to(u.g)           # hydrogen atom
M_SUN = _ac.M_sun.to(u.g)
PC = (1.0 * u.pc).to(u.cm)
MPC = (1.0 * u.Mpc).to(u.cm)
DAY = (1.0 * u.day).to(u.s)
YEAR = (1.0 * u.yr).to(u.s)
KM_S = (1.0 * u.km / u.s).to(u.cm / u.s)
JY = (1.0 * u.Jy).to(u.erg / (u.s * u.cm**2 * u.Hz))
UJY = (1.0 * u.uJy).to(u.erg / (u.s * u.cm**2 * u.Hz))
B_WIEN = _ac.b_wien.to(u.cm * u.K)

# --- cgs floats for the kernels --------------------------------------------
C_CGS = float(C.value)
G_CGS = float(G.value)
H_CGS = float(H_PLANCK.value)
KB_CGS = float(K_B.value)
SIGMA_SB_CGS = float(SIGMA_SB.value)
A_RAD_CGS = float(A_RAD.value)
SIGMA_T_CGS = float(SIGMA_T.value)
M_P_CGS = float(M_P.value)
M_H_CGS = float(M_H.value)
M_SUN_CGS = float(M_SUN.value)
PC_CGS = float(PC.value)
MPC_CGS = float(MPC.value)
DAY_CGS = float(DAY.value)
YEAR_CGS = float(YEAR.value)
KM_S_CGS = float(KM_S.value)
JY_CGS = float(JY.value)
UJY_CGS = float(UJY.value)
B_WIEN_CGS = float(B_WIEN.value)

#: AB zero point, 3631 Jy, in erg s^-1 cm^-2 Hz^-1.
AB_ZERO_CGS = 3631.0 * JY_CGS

#: Thomson electron-scattering opacity kappa_es = sigma_T / (mu_e m_p),
#: mu_e = 2 / (1 + X); X = 0.7 gives 0.34 cm^2 g^-1.
def kappa_es_cgs(X=0.7):
    """Electron-scattering opacity in cm^2 g^-1 for hydrogen mass fraction ``X``."""
    return SIGMA_T_CGS * (1.0 + X) / (2.0 * M_P_CGS)


__all__ = [n for n in dir() if n.isupper() or n == "kappa_es_cgs"]
