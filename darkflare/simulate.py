"""Simulated photometry: LSST-like cadence, Gaussian noise and detectability.

The noise model is deliberately simple.  Each point has
``sigma = F_lim / 5``, where ``F_lim`` is the 5-sigma limiting flux of a
single visit: the AB flux at the depth ``m5`` for optical/UV bands, or a
given flux limit in erg s^-1 cm^-2 for X-ray bands.  No sky, seeing, airmass
or host-galaxy terms are modelled.
"""

import numpy as np
import astropy.units as u
from astropy.table import Table

from .models.base import XRAY_UNIT
from .photometry import abmag_to_flux
from .units import to_value
from .xray import xray_range_kev

#: Single-visit 5-sigma point-source depths (AB mag), LSST design values
#: (Ivezic et al. 2019, ApJ 873, 111, Table 2).
LSST_M5 = {"u": 23.9, "g": 25.0, "r": 24.7, "i": 24.0, "z": 23.3, "y": 22.1}

_SAME_NIGHT = 0.02          # day (~30 min) between two filters on one night


def lsst_cadence(duration, start=0 * u.day, bands="ugrizy", revisit=3 * u.day, season=180 * u.day,
                 gap=185 * u.day, seed=None, *, weights=None):
    """Synthetic Wide-Fast-Deep-like sampling of one field.

    Observing nights are separated by ``revisit`` times a random factor in
    [0.5, 1.5).  Each night observes one or two distinct filters drawn from
    ``bands`` (with optional ``weights``), the second ~30 min after the first.
    The field is observable for ``season`` and then hidden for ``gap``,
    starting with a season at ``start``; ``gap=0`` removes the seasonal gaps.

    Parameters
    ----------
    duration, start, revisit, season, gap : Quantity (time)
        Times are observer-frame, measured like the model times (since the
        GW trigger).  ``start`` is also the beginning of the first season.
    bands : str or sequence of str
        A string of LSST letters (``"ugrizy"``), one band name, or a list of
        band labels.
    weights : sequence or dict, optional
        Relative probability of each band (default equal).
    seed : int or numpy Generator, optional
        Same seed, same cadence.

    Returns
    -------
    time : Quantity [day], band : ndarray of str
        Sorted by time.
    """
    rng = np.random.default_rng(seed)
    t0 = to_value(start, u.day, "start")
    t1 = t0 + to_value(duration, u.day, "duration")
    dt = to_value(revisit, u.day, "revisit")
    on, off = to_value(season, u.day, "season"), to_value(gap, u.day, "gap")
    if dt <= 0 or on <= 0 or off < 0:
        raise ValueError("revisit and season must be positive and gap non-negative")
    bands = [bands] if isinstance(bands, str) and not set(bands) <= set("ugrizy") else list(bands)
    if weights is None:
        p = np.ones(len(bands))
    elif isinstance(weights, dict):
        p = np.array([weights.get(b, 0.0) for b in bands], float)
    else:
        p = np.asarray(weights, float)
    if p.shape != (len(bands),) or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("weights must be non-negative, one per band, not all zero")
    p = p / p.sum()

    times, labels = [], []
    t = t0 + rng.uniform(0.0, dt)
    while t < t1:
        if (t - t0) % (on + off) < on:
            n = min(rng.integers(1, 3), np.count_nonzero(p))
            for k, b in enumerate(rng.choice(len(bands), size=n, replace=False, p=p)):
                times.append(t + k * _SAME_NIGHT)
                labels.append(bands[b])
        t += dt * rng.uniform(0.5, 1.5)
    times, labels = np.asarray(times, float), np.asarray(labels, dtype=str)
    keep = times < t1
    order = np.argsort(times[keep], kind="stable")
    return times[keep][order] * u.day, labels[keep][order]


def _is_xray(labels):
    kinds = {xray_range_kev(b) is not None for b in np.unique(labels)}
    if len(kinds) > 1:
        raise ValueError("optical/UV and X-ray bands cannot be mixed in one call")
    return kinds.pop() if kinds else False


def limiting_flux(band, m5=None):
    """5-sigma single-visit limiting flux per point.

    Optical/UV: the AB flux at ``m5`` in µJy.  ``m5`` is a dict band -> AB mag
    (merged over :data:`LSST_M5`) or one value for all bands.
    X-ray: ``m5`` must give the limit as a Quantity in erg s^-1 cm^-2
    (dict or single value); the result is in erg s^-1 cm^-2.
    """
    labels = np.atleast_1d(np.asarray(band, dtype=str))
    xray = _is_xray(labels)
    default = {} if xray else LSST_M5
    if m5 is None:
        depth = default
    elif isinstance(m5, dict):
        depth = {**default, **m5}
    else:
        depth = {b: m5 for b in map(str, np.unique(labels))}
    out = np.empty(labels.shape)
    for b in map(str, np.unique(labels)):
        value = depth.get(b)
        if value is None:
            what = "a flux limit (erg/s/cm^2)" if xray else "an m5 depth (AB mag)"
            raise KeyError(f"no depth for band {b!r}; pass m5={{{b!r}: ...}} with {what}")
        if xray:
            if not (isinstance(value, u.Quantity) and value.unit.is_equivalent(XRAY_UNIT)):
                raise ValueError(f"X-ray band {b!r} needs m5 as a flux limit Quantity in erg/s/cm^2")
            out[labels == b] = value.to_value(XRAY_UNIT)
        else:
            mag = value.to_value(u.ABmag) if isinstance(value, u.Quantity) else float(value)
            out[labels == b] = abmag_to_flux(mag).to_value(u.uJy)
    return out * (XRAY_UNIT if xray else u.uJy)


def simulate_photometry(model, time, band, kind="difference", m5=None, seed=None, legacy=False, **params):
    """Noisy photometry of a model at given times and bands.

    ``kind="difference"`` draws the flare flux alone, as measured by forced
    photometry on difference images.  ``kind="total"`` draws AGN + flare (a
    total-flux light curve); the noise still comes from ``m5`` only, so the
    AGN photon noise is not included.

    Noise is Gaussian with ``sigma = F_lim / 5`` (:func:`limiting_flux`).
    Optical/UV fluxes are in µJy.  X-ray bands need ``m5`` as flux limits in
    erg s^-1 cm^-2 and give fluxes in that unit (magnitudes are NaN).

    Parameters
    ----------
    model : darkflare Model
    time : Quantity (time); band : str or sequence of str
        For example the output of :func:`lsst_cadence`.
    kind : ``"difference"`` or ``"total"``
    m5 : dict or value, optional
        Depths, see :func:`limiting_flux`.  Default :data:`LSST_M5`.
    seed : int or numpy Generator, optional
    legacy, **params : passed to ``model.evaluate`` (parameters, ``redshift``,
        ``luminosity_distance``, ``cosmology``, ...).

    Returns
    -------
    astropy.table.Table
        Columns time, band, flux, flux_err, snr, mag, mag_err (NaN where
        flux <= 0), detected (snr >= 5), true_flux; ``meta`` holds the model
        name, parameters, kind and depths.
    """
    if kind not in ("difference", "total"):
        raise ValueError(f"kind must be 'difference' or 'total', not {kind!r}")
    t = np.atleast_1d(to_value(time, u.day, "time")) * u.day
    if t.size == 0:
        raise ValueError("no observations")
    labels = np.broadcast_to(np.asarray(band, dtype=str), t.shape)
    sigma = limiting_flux(labels, m5) / 5.0
    lc = model.evaluate(t, labels, legacy=legacy, **params)
    true = lc.flare_flux if kind == "difference" else lc.flare_flux + lc.agn_flux
    unit = sigma.unit
    true, err = true.to_value(unit), sigma.to_value(unit)
    flux = true + err * np.random.default_rng(seed).standard_normal(true.shape)
    snr = flux / err
    mag = np.full(flux.shape, np.nan)
    mag_err = np.full(flux.shape, np.nan)
    if unit == u.uJy:
        pos = flux > 0
        mag[pos] = -2.5 * np.log10(flux[pos] / 3631e6)
        mag_err[pos] = 2.5 / np.log(10) / snr[pos]
    table = Table(
        [lc.time, labels, flux * unit, err * unit, snr, mag * u.mag, mag_err * u.mag, snr >= 5.0, true * unit],
        names=("time", "band", "flux", "flux_err", "snr", "mag", "mag_err", "detected", "true_flux"))
    table.meta.update(model=model.name, params=dict(params), kind=kind, legacy=legacy,
                      m5=m5 if m5 is not None else dict(LSST_M5))
    return table


def detectability(model, time, band, m5=None, n_sigma=5, require_visible=True, n_points=2, legacy=False,
                  **params):
    """True if the noiseless flare is detectable in the given sampling.

    A point counts when its flare flux exceeds ``n_sigma * sigma``
    (``sigma = F_lim / 5``, :func:`limiting_flux`) and, if ``require_visible``,
    the model flags the flare as visible against the AGN.  The flare is
    detectable when at least ``n_points`` points count.  An empty sampling is
    not detectable.
    """
    t = np.atleast_1d(to_value(time, u.day, "time")) * u.day
    if t.size == 0:
        return False
    labels = np.broadcast_to(np.asarray(band, dtype=str), t.shape)
    sigma = limiting_flux(labels, m5) / 5.0
    lc = model.evaluate(t, labels, legacy=legacy, **params)
    good = lc.flare_flux.to_value(sigma.unit) > n_sigma * sigma.value
    if require_visible:
        good &= lc.visible
    return bool(np.count_nonzero(good) >= n_points)


__all__ = ["LSST_M5", "lsst_cadence", "limiting_flux", "simulate_photometry", "detectability"]
