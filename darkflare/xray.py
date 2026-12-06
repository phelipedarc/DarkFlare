"""X-ray bands, photoelectric absorption and the AGN X-ray corona.

X-ray bands
-----------
An X-ray band is an energy range [E1, E2] (observer frame).  Its "band flux"
is the unabsorbed (or, with N_H, absorbed) energy flux

    F = int_{nu1}^{nu2} f_nu dnu        [erg s^-1 cm^-2],

the quantity X-ray light curves and upper limits quote.  It is computed with
the same band machinery as the optical filters: the band is sampled on a
log-spaced frequency grid with trapezoid weights such that
sum(weights * f_nu) is the integral.  Instruments are represented by their
nominal energy ranges (no effective area or response): see ``XRAY_BANDS``.
Any range can be requested as ``"xray:E1-E2"`` (keV).

Absorption
----------
Photoelectric absorption by cold gas of solar abundances, cross-section per H
atom from Morrison & McCammon (1983, ApJ 270, 119; the XSPEC ``wabs`` model):
sigma(E) = (c0 + c1 E + c2 E^2) E^-3 1e-24 cm^2, E in keV, 0.03-10 keV
(the last segment is extended above 10 keV, where absorption is negligible
for N_H < 1e24 cm^-2).  Galactic absorption acts at the observed energy, host
absorption at E (1+z).

AGN corona
----------
Quiescent AGN X-rays: L_nu(2 keV) from L_nu(2500 A) with the Lusso & Risaliti
(2016, ApJ 819, 154) relation log L_2keV = 0.642 log L_2500 + 6.965 (cgs,
per Hz), and a power law of photon index Gamma (1.9) with an exponential
cutoff (300 keV), L_nu(E) = L_2keV (E / 2 keV)^{1 - Gamma} exp(-E / E_c),
switched on above 0.1 keV (rest frame).  The soft excess and the far-UV gap
between the disk and the corona are not modelled.
"""

import re

import numpy as np

from .backend import NUMPY
from .constants import H_CGS

KEV_CGS = 1.602176634e-9                     # erg
KEV_TO_HZ = KEV_CGS / H_CGS                  # 2.418e17 Hz per keV
H_EDGE_KEV = 13.6e-3                         # hydrogen ionisation edge

#: Nominal energy ranges [keV] of X-ray instruments and surveys.
XRAY_BANDS = {
    "swift-xrt": (0.3, 10.0),        # Swift X-Ray Telescope
    "ep-wxt": (0.5, 4.0),            # Einstein Probe Wide-field X-ray Telescope
    "ep-fxt": (0.3, 10.0),           # Einstein Probe Follow-up X-ray Telescope
    "erosita": (0.2, 2.3),           # SRG/eROSITA main survey band
    "chandra": (0.5, 7.0),           # Chandra ACIS broad band
    "xmm": (0.2, 12.0),              # XMM-Newton EPIC
    "nicer": (0.2, 12.0),            # NICER XTI
    "nustar": (3.0, 79.0),           # NuSTAR
    "maxi-gsc": (2.0, 30.0),         # MAXI Gas Slit Camera
    "rosat": (0.1, 2.4),             # ROSAT PSPC (All-Sky Survey band)
}

_RANGE = re.compile(r"^xray:([0-9.eE+-]+)-([0-9.eE+-]+)$")
#: Log-spaced points per X-ray band.  A blackbody's Wien tail falls as
#: exp(-h nu / k T); with 512 points over a decade and a half the trapezoid
#: error is ~0.3 % at h nu / kT = 30 (fluxes far below any detection limit
#: beyond that).
N_GRID_XRAY = 512

# Morrison & McCammon (1983), Table 2: upper edge [keV], c0, c1, c2
_MM83 = np.array([
    [0.100, 17.3, 608.1, -2150.0],
    [0.284, 34.6, 267.9, -476.1],
    [0.400, 78.1, 18.8, 4.3],
    [0.532, 71.4, 66.8, -51.4],
    [0.707, 95.5, 145.8, -61.1],
    [0.867, 308.9, -380.6, 294.0],
    [1.303, 120.6, 169.3, -47.7],
    [1.840, 141.3, 146.8, -31.5],
    [2.471, 202.7, 104.7, -17.0],
    [3.210, 342.7, 18.7, 0.0],
    [4.038, 352.2, 18.7, 0.0],
    [7.111, 433.9, -2.4, 0.75],
    [8.331, 629.0, 30.9, 0.0],
    [10.00, 701.2, 25.2, 0.0],
])


def xray_range_kev(name):
    """(E1, E2) in keV if ``name`` is an X-ray band, else None."""
    name = str(name).lower()
    if name in XRAY_BANDS:
        return XRAY_BANDS[name]
    m = _RANGE.match(name)
    if m:
        e1, e2 = float(m.group(1)), float(m.group(2))
        if not 0 < e1 < e2:
            raise ValueError(f"bad X-ray band {name!r}: need 0 < E1 < E2 (keV)")
        return e1, e2
    return None


def xray_band_grid(e1_kev, e2_kev, n=N_GRID_XRAY):
    """Frequencies [Hz] and trapezoid weights [Hz] for int f_nu dnu over [E1, E2]."""
    nu = np.geomspace(e1_kev, e2_kev, n) * KEV_TO_HZ
    d = np.diff(nu)                      # trapezoid weights on the non-uniform grid
    w = np.zeros_like(nu)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return nu, w


def photoabsorption_cross_section_cm2(e_kev, xp=NUMPY):
    """Morrison & McCammon (1983) cross-section per H atom [cm^2] at energy ``e_kev`` [keV]."""
    edges = _MM83[:-1, 0]
    i = xp.searchsorted(xp.asarray(edges), e_kev)
    c0, c1, c2 = (xp.asarray(_MM83[:, k])[i] for k in (1, 2, 3))
    e = xp.maximum(e_kev, 0.03)
    return (c0 + c1 * e + c2 * e**2) * e**-3 * 1e-24


def transmission(nu_obs, nh_galactic, nh_host, z, xp=NUMPY):
    """exp(-tau) for Galactic (observed energy) and host (rest energy) absorption.

    Photoelectric absorption acts above the hydrogen edge (13.6 eV) only, so
    radio to UV frequencies are transmitted (dust extinction is not modelled).
    """
    e = nu_obs / KEV_TO_HZ
    er = e * (1.0 + z)
    tau = xp.where(e >= H_EDGE_KEV, nh_galactic * photoabsorption_cross_section_cm2(e, xp), 0.0) \
        + xp.where(er >= H_EDGE_KEV, nh_host * photoabsorption_cross_section_cm2(er, xp), 0.0)
    return xp.exp(-tau)


# ---------------------------------------------------------------------------
# AGN corona
# ---------------------------------------------------------------------------
LAMBDA_2500_CM = 2500e-8


def lusso_risaliti_l2kev(l2500, xp=NUMPY):
    """L_nu(2 keV) [erg/s/Hz] from L_nu(2500 A) [erg/s/Hz], Lusso & Risaliti (2016)."""
    return 10.0 ** (0.642 * xp.log10(xp.maximum(l2500, 1e-300)) + 6.965)


def corona_lnu_cgs(nu_rest, l2keV, photon_index=1.9, cutoff_kev=300.0, min_kev=0.1, xp=NUMPY):
    """Rest-frame L_nu [erg/s/Hz] of the corona at rest frequencies ``nu_rest``."""
    e = nu_rest / KEV_TO_HZ
    on = e >= min_kev
    e = xp.where(on, e, 1.0)
    return xp.where(on, l2keV * (e / 2.0) ** (1.0 - photon_index) * xp.exp(-e / cutoff_kev), 0.0)
