"""Quiescent AGN emission: multicolour thin-disk spectra in a band.

The disk is seen face-on, each annulus emitting a blackbody at its local
effective temperature:

    f_nu(nu_obs) = (1 + z) / D_L^2  * int_{R_in}^{R_out} B_nu(nu_obs (1+z), T(R)) 2 pi R dR .

A flare photosphere of radius R contributes pi R^2 B_nu / D_L^2, the same as a
face-on patch of area pi R^2, so flare and disk fluxes share the viewing
geometry and their ratio does not depend on inclination.

The radial integral uses the trapezoid rule in ln R (``n_r`` points); with the
default 64 points it is accurate to < 0.5 % in LSST bands (see the tests).
"""

import numpy as np

from .backend import NUMPY
from .constants import G_CGS, C_CGS, M_SUN_CGS, M_P_CGS, SIGMA_T_CGS, SIGMA_SB_CGS
from .photometry import planck_nu_cgs

N_R = 64


def eddington_luminosity_cgs(M):
    """L_Edd = 4 pi G M m_p c / sigma_T [erg/s] for ``M`` [g]."""
    return 4.0 * np.pi * G_CGS * M * M_P_CGS * C_CGS / SIGMA_T_CGS


def eddington_rate_cgs(M, efficiency=0.1):
    """Mdot_Edd = L_Edd / (eta c^2) [g/s]."""
    return eddington_luminosity_cgs(M) / (efficiency * C_CGS**2)


def mck19_disk_temperature(r, M, mdot, xp=NUMPY):
    """McKernan et al. (2019) §2.5: T(r) = T_max r^{-3/4}, r = R / (G M / c^2),
    T_max = 6e5 K (M / 1e8 Msun)^{-1/4} mdot^{1/4} (M^{-1/4}: see the mck19 model page in the documentation)."""
    t_max = 6e5 * (M / (1e8 * M_SUN_CGS)) ** -0.25 * mdot**0.25
    return t_max * r**-0.75


def ss_disk_temperature(r, M, mdot, r_in=6.0, efficiency=0.1, xp=NUMPY):
    """Shakura & Sunyaev T_eff(r), T^4 = 3 G M Mdot / (8 pi sigma R^3) (1 - sqrt(r_in / r)),
    with Mdot = mdot * L_Edd / (eta c^2); r in units of G M / c^2."""
    R =r * G_CGS * M / C_CGS**2
    mdot_cgs = mdot * eddington_rate_cgs(M, efficiency)
    f = 1.0 - xp.sqrt(r_in / r)
    pos = f > 0                                   # T = 0 at r_in; keep the gradient finite
    t4 = 3.0 * G_CGS * M * mdot_cgs / (8.0 * np.pi * SIGMA_SB_CGS * R**3) * xp.where(pos, f, 1.0)
    return xp.where(pos, t4**0.25, 0.0)


def thin_disk_fnu_cgs(nu_obs, temperature_of_r, M, r_in, r_out, z, dl, n_r=N_R, xp=NUMPY):
    """Observed f_nu [erg/s/cm^2/Hz] of a face-on thin disk at observed frequencies
    ``nu_obs`` (any shape).

    ``temperature_of_r(r)`` gives T [K] for r = R / (G M / c^2); the disk spans
    ``r_in`` to ``r_out`` (in the same units).
    """
    lnr = xp.linspace(np.log(r_in), np.log(r_out), n_r)
    r = xp.exp(lnr)
    R = r * G_CGS * M / C_CGS**2
    T = temperature_of_r(r)                                            # (n_r,)
    b = planck_nu_cgs(xp.asarray(nu_obs)[..., None] * (1.0 + z), T, xp)   # (..., n_r)
    integrand = b * 2.0 * np.pi * R**2                                 # R dR = R^2 dlnR
    dlnr = lnr[1] - lnr[0]
    radial = dlnr * (xp.sum(integrand, axis=-1) - 0.5 * (integrand[..., 0] + integrand[..., -1]))
    return (1.0 + z) * radial / dl**2


def thin_disk_band_fnu_cgs(bands, temperature_of_r, M, r_in, r_out, z, dl, n_r=N_R, xp=NUMPY):
    """Band-averaged observed f_nu of a face-on thin disk, per distinct band, shape (B,)."""
    fnu = thin_disk_fnu_cgs(bands.nu, temperature_of_r, M, r_in, r_out, z, dl, n_r, xp)
    return xp.sum(bands.weights * fnu, axis=-1)
