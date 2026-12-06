"""Blackbody spectra, LSST band fluxes and AB magnitudes.

Band flux convention
--------------------
The band flux density is the photon-counting (AB) mean

    <f_nu> = int f_nu(nu) R(nu) dnu/nu / int R(nu) dnu/nu
           = int f_nu(lambda) R(lambda) dlambda/lambda / int R(lambda) dlambda/lambda,

which is exactly what ``speclite.FilterResponse.get_ab_maggies`` uses, so
``-2.5 log10(<f_nu> / 3631 Jy)`` equals speclite's AB magnitude.  Each band is
stored as a fixed wavelength grid and normalised weights, so a band flux is a
weighted sum.  The same arrays are used by the JAX models.

Observed flux of a spherical blackbody photosphere
--------------------------------------------------
For a photosphere of radius R and temperature T at redshift z,

    L_nu(rest) = 4 pi R^2 * pi B_nu(T),
    f_nu(nu_obs) = (1 + z) L_nu(nu_obs (1 + z)) / (4 pi D_L^2)
                 = (1 + z) pi R^2 B_nu(T, nu_obs (1 + z)) / D_L^2 .
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import astropy.units as u

from .backend import NUMPY
from .constants import AB_ZERO_CGS, C_CGS, H_CGS, KB_CGS, UJY_CGS
from .units import to_value, quantity

#: Bands available by default (speclite ``lsst2023`` throughputs).
LSST_BANDS = ("u", "g", "r", "i", "z", "y")

_N_GRID = 400          # wavelength points in the main band (response > 1e-3 of peak)
_N_TAIL = 400          # extra points across the full non-zero support (red/blue leaks)
_MAIN_FRACTION = 1e-3
_X_MAX = 700.0         # h nu / k T cap, avoids overflow in exp


# ---------------------------------------------------------------------------
# Blackbody kernels (plain floats, cgs)
# ---------------------------------------------------------------------------
def planck_nu_cgs(nu, T, xp=NUMPY):
    """Planck B_nu in erg s^-1 cm^-2 Hz^-1 sr^-1 for ``nu`` [Hz] and ``T`` [K].

    Broadcasts.  T <= 0 gives 0; NaN propagates.
    """
    positive = T > 0
    x = xp.minimum(H_CGS * nu / (KB_CGS * xp.where(positive, T, 1.0)), _X_MAX)
    b = 2.0 * H_CGS * nu**3 / C_CGS**2 / xp.expm1(x)
    return xp.where(positive, b, xp.where(xp.isnan(T), xp.nan, 0.0))


def blackbody_fnu_obs_cgs(nu_obs, T, R, z, dl, xp=NUMPY):
    """Observed f_nu [erg s^-1 cm^-2 Hz^-1] of a spherical blackbody.

    ``nu_obs`` [Hz], ``T`` [K], ``R`` [cm], ``dl`` [cm]; broadcasts.
    """
    return (1.0 + z) * np.pi * R**2 * planck_nu_cgs(nu_obs * (1.0 + z), T, xp) / dl**2


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Band:
    """A filter sampled on a fixed grid.

    Attributes
    ----------
    name : str          e.g. ``"lsst2023-g"``
    wavelength_cm : (M,) observer-frame wavelengths in cm
    nu_hz : (M,)        corresponding frequencies in Hz
    weights : (M,)      AB weights, sum to 1; <f_nu> = sum(weights * f_nu)
    """

    name: str
    wavelength_cm: np.ndarray
    nu_hz: np.ndarray
    weights: np.ndarray
    kind: str = "photometric"      # or "xray": weights in Hz, sum(weights * f_nu) = energy flux

    @property
    def effective_wavelength(self):
        """Photon-weighted mean wavelength as a Quantity in Angstrom.

        Not defined for X-ray bands (their weights integrate f_nu dnu); use
        ``nu_hz[[0, -1]]`` for the band edges instead.
        """
        if self.kind == "xray":
            raise ValueError(f"effective_wavelength is not defined for X-ray band {self.name!r}")
        return quantity(np.sum(self.weights * self.wavelength_cm) * 1e8, u.AA)


def _speclite_name(name):
    name = str(name)
    if "-" in name:
        return name
    if name in LSST_BANDS:
        return f"lsst2023-{name}"
    raise KeyError(f"unknown band {name!r}; use one of {LSST_BANDS} or a speclite name")


@lru_cache(maxsize=None)
def get_band(name, n_grid=_N_GRID):
    """Load a band once.

    ``name`` is an LSST letter (``"g"``), a speclite name (``"galex-nuv"``,
    ``"sdss2010-g"``, ...) or an X-ray band (``"swift-xrt"``, ``"xray:0.5-2"``;
    see :mod:`darkflare.xray`).
    """
    import speclite.filters
    from .xray import xray_range_kev, xray_band_grid

    erange = xray_range_kev(name)
    if erange is not None:
        nu, w = xray_band_grid(*erange)
        return Band(str(name).lower(), C_CGS / nu, nu, w, kind="xray")
    full = _speclite_name(name)
    filt = speclite.filters.load_filter(full)
    lam = np.asarray(filt.wavelength, dtype=float)              # Angstrom
    resp = np.asarray(filt.response, dtype=float)

    def support(threshold):
        keep = np.nonzero(resp > threshold)[0]
        return lam[max(keep[0] - 1, 0)], lam[min(keep[-1] + 1, lam.size - 1)]

    # dense sampling of the main band plus coarse sampling of the leaks
    main = np.linspace(*support(_MAIN_FRACTION * resp.max()), n_grid)
    tails = np.linspace(*support(0.0), _N_TAIL)
    grid = np.unique(np.concatenate([main, tails]))
    r = np.interp(grid, lam, resp)
    # trapezoid weights for int R(lambda) / lambda dlambda
    dlam = np.gradient(grid)
    dlam[0] *= 0.5
    dlam[-1] *= 0.5
    w = r / grid * dlam
    w = w / w.sum()
    lam_cm = grid * 1e-8
    return Band(full, lam_cm, C_CGS / lam_cm, w)


@dataclass(frozen=True)
class BandSet:
    """The bands of a set of photometric points.

    ``nu`` and ``weights`` have shape (B, M), one row per distinct band (rows
    padded to a common length with zero-weight points); ``index`` (N,) maps
    each point to its row.  ``names`` (B,) are the speclite names.
    """

    names: tuple
    nu: np.ndarray
    weights: np.ndarray
    index: np.ndarray
    kinds: tuple = ()

    @property
    def is_xray(self):
        """(B,) bool: X-ray rows (weights give energy flux, erg/s/cm^2)."""
        return np.array([k == "xray" for k in self.kinds], bool)

    @property
    def kind(self):
        """``"photometric"``, ``"xray"`` or ``"mixed"`` over all rows."""
        kinds = set(self.kinds) or {"photometric"}
        return kinds.pop() if len(kinds) == 1 else "mixed"

    @property
    def point_nu(self):
        return self.nu[self.index]

    @property
    def point_weights(self):
        return self.weights[self.index]


def stack_bands(band_labels, n_grid=_N_GRID):
    """:class:`BandSet` for a sequence of N band labels (long-format photometry)."""
    labels = np.asarray(band_labels).reshape(-1)
    uniq, inverse = np.unique(labels, return_inverse=True)
    bands = [get_band(str(b), n_grid) for b in uniq]
    m = max(b.nu_hz.size for b in bands)
    nu = np.stack([np.pad(b.nu_hz, (0, m - b.nu_hz.size), mode="edge") for b in bands])
    w = np.stack([np.pad(b.weights, (0, m - b.weights.size)) for b in bands])
    return BandSet(tuple(b.name for b in bands), nu, w, inverse.astype(int), tuple(b.kind for b in bands))


def absorbed_bands(bands, nh_galactic, nh_host, z, xp=NUMPY):
    """``bands`` with X-ray weights multiplied by the photoelectric transmission
    (:func:`darkflare.xray.transmission`); optical/UV rows are unchanged."""
    from dataclasses import replace
    from .xray import transmission
    tr = transmission(bands.nu, nh_galactic, nh_host, z, xp)
    w = xp.where(xp.asarray(bands.is_xray)[:, None], bands.weights * tr, bands.weights)
    return replace(bands, weights=w)


def blackbody_band_fnu_cgs(bands, T, R, z, dl, xp=NUMPY):
    """Band-averaged observed f_nu [erg/s/cm^2/Hz] of a blackbody, per point.

    ``bands``: :class:`BandSet` for N points; ``T`` [K], ``R`` [cm]: shape (N,).
    """
    nu, w = bands.point_nu, bands.point_weights
    return xp.sum(w * blackbody_fnu_obs_cgs(nu, T[:, None], R[:, None], z, dl, xp), axis=-1)


def sed_band_fnu_cgs(bands, fnu_of_nu, xp=NUMPY):
    """Band-averaged f_nu per distinct band for a time-independent SED.

    ``fnu_of_nu(nu)`` gives observed f_nu [erg/s/cm^2/Hz] for an array of
    observed frequencies of shape (B, M).  Returns shape (B,); index with
    ``bands.index`` for per-point values.
    """
    return xp.sum(bands.weights * fnu_of_nu(bands.nu), axis=-1)


# ---------------------------------------------------------------------------
# Public, unit-aware helpers
# ---------------------------------------------------------------------------
def blackbody_band_flux(temperature, radius, band, redshift, luminosity_distance):
    """Band flux of a spherical blackbody photosphere.

    Optical/UV bands give the band flux density in µJy; X-ray bands give the
    band energy flux in erg/s/cm^2 (unabsorbed).  Mixing the two in one call
    raises ``ValueError``.

    Parameters
    ----------
    temperature, radius : Quantity, shape (N,) or scalar
    band : str or sequence of str (one label per point)
    redshift : Quantity (dimensionless) or float
    luminosity_distance : Quantity (length)
    """
    T = np.atleast_1d(to_value(temperature, u.K, "temperature"))
    R = np.atleast_1d(to_value(radius, u.cm, "radius"))
    z = to_value(redshift, u.dimensionless_unscaled, "redshift")
    dl = to_value(luminosity_distance, u.cm, "luminosity_distance")
    T, R = np.broadcast_arrays(T, R)
    labels = np.broadcast_to(np.asarray(band), T.shape)
    bands = stack_bands(labels)
    kind = bands.kind
    if kind == "mixed":
        raise ValueError("optical/UV and X-ray bands return different quantities (flux density vs "
                         "band energy flux); evaluate them separately")
    f = blackbody_band_fnu_cgs(bands, T, R, z, dl)
    if kind == "xray":
        return quantity(f, u.erg / u.s / u.cm**2)
    return quantity(f / UJY_CGS, u.uJy)


def flux_to_abmag(flux):
    """Flux density Quantity -> AB magnitude Quantity (``u.ABmag``).

    Zero or negative flux gives ``+inf`` mag.
    """
    f = to_value(flux, u.erg / (u.s * u.cm**2 * u.Hz), "flux")
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(f > 0, -2.5 * np.log10(np.where(f > 0, f, 1.0) / AB_ZERO_CGS), np.inf)
    return u.Magnitude(m, u.ABmag)


def abmag_to_flux(mag):
    """AB magnitude (``u.ABmag`` Quantity or float) -> flux density in µJy."""
    m = mag.to_value(u.ABmag) if isinstance(mag, u.Quantity) else np.asarray(mag, float)
    return quantity(AB_ZERO_CGS * 10.0 ** (-0.4 * m) / UJY_CGS, u.uJy)
