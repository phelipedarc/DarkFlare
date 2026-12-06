"""Shock temperatures, thermal coupling and Comptonization.

Nakar & Sari (2010), as used by Chen & Dai (2024) eqs. 16-20 and 23-25.
"""

import numpy as np

from ..backend import NUMPY
from ..constants import A_RAD_CGS, C_CGS, KB_CGS

EV_K = 11604.518                 # K per eV
NDOT_FF = 3.5e36                 # free-free photon production, s^-1 cm^-3 (rho in g cm^-3, T in K)


def shock_temperature(rho, beta, xp=NUMPY):
    """Thermal-equilibrium temperature behind a radiation-dominated shock (gamma = 4/3),
    T = (18 rho beta^2 c^2 / 7 a)^{1/4} (Chen & Dai 2024 eq. 16)."""
    return (18.0 * rho * beta**2 * C_CGS**2 / (7.0 * A_RAD_CGS)) ** 0.25


def blackbody_temperature(E, V):
    """T = (E / a V)^{1/4} for radiation energy E in volume V (Chen & Dai 2024 eq. 23 with E = E_c/2)."""
    return (E / (A_RAD_CGS * V)) ** 0.25


def thermal_coupling(T_bb, t, rho):
    """eta = n_BB(T) / (t ndot_ff(T)), n_BB = a T^4 / 3 k T, ndot_ff = 3.5e36 rho^2 T^{-1/2}
    (Chen & Dai 2024 eqs. 17, 24).  eta < 1: thermal equilibrium."""
    n_bb = A_RAD_CGS * T_bb**4 / (3.0 * KB_CGS * T_bb)
    return n_bb / (t * NDOT_FF * rho**2 * T_bb**-0.5)


def _ln_y_max(T, rho, xp=NUMPY):
    """ln y_max clipped at 0, y_max = 3 (rho/1e-9)^{-1/2} (kT/100 eV)^{9/4}."""
    return xp.maximum(xp.log(3.0 * (rho / 1e-9) ** -0.5 * (T / (100.0 * EV_K)) ** 2.25), 0.0)


def comptonization_factor(T, rho, xp=NUMPY):
    """xi(T) = max{1, (1/2) ln y_max [1.6 + ln y_max]}, y_max = 3 (rho/1e-9)^{-1/2} (kT/100 eV)^{9/4}
    (Chen & Dai 2024 eq. 18)."""
    ln_y = _ln_y_max(T, rho, xp)
    return xp.maximum(1.0, 0.5 * ln_y * (1.6 + ln_y))


def radiation_temperature(T_bb, eta, rho, cap_kev=100.0, xp=NUMPY, n_iter=50):
    """Observed shock temperature (Chen & Dai 2024 eqs. 19-20): T_bb if eta < 1, otherwise the
    Compton-equilibrium T with T xi(T)^2 = T_bb eta^2, capped by pair production at ``cap_kev``.

    g(ln T) = ln T + 2 ln xi(T) - ln(T_bb eta^2) increases monotonically, and since xi(T) <= xi(target)
    for T <= target its root lies in [ln target - 2 ln xi(target), ln target].  Solved by bisection
    in ln T plus one Newton step (derivative by the implicit-function theorem)."""
    target = T_bb * xp.maximum(eta, 1.0) ** 2
    ln_target = xp.log(target)

    def g(lnT):
        return lnT + 2.0 * xp.log(comptonization_factor(xp.exp(lnT), rho, xp)) - ln_target

    def dg(lnT):                               # 1 + 2 dln xi/dln T, >= 1
        ln_y = _ln_y_max(xp.exp(lnT), rho, xp)
        xi_raw = 0.5 * ln_y * (1.6 + ln_y)
        return 1.0 + 2.0 * xp.where(xi_raw > 1.0, 1.125 * (1.6 + 2.0 * ln_y) / xp.maximum(xi_raw, 1.0), 0.0)

    hi = ln_target
    lo = ln_target - 2.0 * xp.log(comptonization_factor(target, rho, xp))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        up = g(mid) > 0
        lo, hi = xp.where(up, lo, mid), xp.where(up, mid, hi)
    lnT = xp.stop_gradient(0.5 * (lo + hi))
    lnT = lnT - g(lnT) / dg(lnT)
    T = xp.where(eta > 1.0, xp.exp(lnT), T_bb)
    return xp.minimum(T, cap_kev * 1e3 * EV_K)
