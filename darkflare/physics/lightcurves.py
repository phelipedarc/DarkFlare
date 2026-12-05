"""Bolometric light-curve shapes, in log form (no underflow, finite JAX gradients)."""

import numpy as np

from ..backend import NUMPY
from ..constants import SIGMA_SB_CGS


def log_arnett(s, L0, t_d0, t_h0, xp=NUMPY):
    """ln L of a freely expanding sphere with initial thermal energy (Arnett 1980;
    Chatzopoulos et al. 2012): L = L0 exp(-(s^2 + 2 t_h0 s) / (2 t_d0 t_h0)), s = time since
    the expansion (or the release) starts, L0 = E_th / t_d0.  Rodriguez-Ramirez et al.
    (2024) eq. 23, (2025) eq. 31."""
    return xp.log(L0) - (s**2 + 2.0 * t_h0 * s) / (2.0 * t_d0 * t_h0)


def log_breakout_cooling(t, t_bo, t_d, E, xp=NUMPY):
    """(ln L, on) of the breakout + cooling light curve (Ma et al. 2024 eq. 19,
    after Chatzopoulos et al. 2012): 0 before t_bo; (E/t_d)(1 - exp(-s/t_d)) for s = t - t_bo
    < t_d; (E/t_d) exp(-s/t_d)(e - 1) afterwards.  Continuous at s = t_d, radiates E in total,
    peak (1 - 1/e) E / t_d at s = t_d."""
    s = t - t_bo
    on = s > 0.0
    s = xp.where(on, s, t_d)
    rise = xp.log(-xp.expm1(-xp.minimum(s, t_d) / t_d))
    decay = -s / t_d + np.log(np.e - 1.0)
    return xp.log(E / t_d) + xp.where(s < t_d, rise, decay), on


def log_effective_temperature(log_L, R, xp=NUMPY):
    """ln T_eff from L = 4 pi R^2 sigma T^4 (Ma et al. 2024 eq. 20; RR24 eq. 24; RR25 eq. 33)."""
    return 0.25 * (log_L - xp.log(4.0 * np.pi * R**2 * SIGMA_SB_CGS))
