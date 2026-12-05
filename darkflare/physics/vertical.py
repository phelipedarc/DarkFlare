"""Gaussian vertical disk structure rho(h) = rho_0 exp(-h^2 / 2 H^2).

Kato et al. (1998); Ma et al. (2024) eq. 1; Rodriguez-Ramirez et al. (2025) eq. 3.
All integrals are closed forms (erf/erfc), so they are exact and differentiable.
"""

import numpy as np

from ..backend import NUMPY

SQRT2 = np.sqrt(2.0)
SQRT_PI_2 = np.sqrt(np.pi / 2.0)


def density(h, rho0, H, xp=NUMPY):
    return rho0 * xp.exp(-0.5 * (h / H) ** 2)


def log_erfc(x, xp=NUMPY):
    """log erfc(x) for x >= 0, accurate for large x (asymptotic series)."""
    big = x > 10.0
    xs = xp.where(big, 10.0, x)
    xb = xp.where(big, x, 11.0)
    small_val = xp.log(xp.erfc(xs))
    big_val = -xb**2 - xp.log(xb * np.sqrt(np.pi)) + xp.log1p(-0.5 / xb**2 + 0.75 / xb**4 - 1.875 / xb**6)
    return xp.where(big, big_val, small_val)


def log_optical_depth_above(h, kappa, rho0, H, xp=NUMPY):
    """ln tau(h), tau(h) = int_h^inf kappa rho dh = kappa rho0 H sqrt(pi/2) erfc(h / sqrt2 H)
    (Ma et al. 2024 eq. 16)."""
    return xp.log(kappa * rho0 * H * SQRT_PI_2) + log_erfc(xp.maximum(h, 0.0) / (SQRT2 * H), xp)


def height_at_optical_depth(tau, kappa, rho0, H, xp=NUMPY, n_iter=60):
    """Height h >= 0 above which the optical depth is ``tau`` (Ma et al. 2024 eq. 17 for
    tau = 1, the photosphere; the breakout height for tau = c/v).  Returns 0 where even the
    mid-plane has optical depth < tau.  Bisection in x = h / sqrt2 H on [0, 40]."""
    target = xp.log(tau) - xp.log(kappa * rho0 * H * SQRT_PI_2)        # ln erfc(x) = target
    lo, hi = 0.0 * target, 40.0 + 0.0 * target
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        above = log_erfc(mid, xp) > target
        lo, hi = xp.where(above, mid, lo), xp.where(above, hi, mid)
    x = 0.5 * (lo + hi)
    return xp.where(target < 0.0, SQRT2 * H * x, 0.0)


def gaussian_moments(a, b, H, xp=NUMPY):
    """int_a^b s^n exp(-s^2/2H^2) ds for n = 0, 1, 2 (Rodriguez-Ramirez et al. 2025 eqs. 14, 18-19)."""
    E = lambda s: H * SQRT_PI_2 * xp.erf(s / (SQRT2 * H))
    g = lambda s: xp.exp(-0.5 * (s / H) ** 2)
    i0 = E(b) - E(a)
    i1 = -H**2 * (g(b) - g(a))
    i2 = H**2 * i0 - H**2 * (b * g(b) - a * g(a))
    return i0, i1, i2


def enclosed_mass(R, rho0, H, xp=NUMPY):
    """M(<R) = int_0^R 4 pi r^2 rho(r) dr with the vertical profile used as a function of
    the distance r from the BH (Ma et al. 2024 eq. 8)."""
    x = R / (SQRT2 * H)
    return 4.0 * np.pi * rho0 * (H**3 * SQRT_PI_2 * xp.erf(x) - H**2 * R * xp.exp(-x**2))


def diffusion_time(R_bo, R_ph, kappa, rho0, H, xp=NUMPY):
    """Photon diffusion time from R_bo out to R_ph,
    t_d = int_{R_bo}^{R_ph} 6 kappa rho (R - R_bo) / c dR (Ginzburg & Balberg 2012;
    Ma et al. 2024 eq. 18), in closed form."""
    from ..constants import C_CGS
    a, b = R_bo, xp.maximum(R_ph, R_bo)
    xa, xb = a / (SQRT2 * H), b / (SQRT2 * H)
    i0 = H * SQRT_PI_2 * (xp.erfc(xa) - xp.erfc(xb))          # int_a^b g
    i1 = H**2 * (xp.exp(-xa**2) - xp.exp(-xb**2))           # int_a^b s g
    return 6.0 * kappa * rho0 * (i1 - a * i0) / C_CGS
