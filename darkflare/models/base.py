"""Common interface for all light-curve models.

A model describes the flare as a photosphere (temperature T and radius R) as
a function of rest-frame time since the merger, plus, optionally, the
quiescent AGN flux in each band.  From that the base class computes

* ``flare_flux``    band flux density of the flare alone (excess over the AGN);
* ``agn_flux``      band flux density of the quiescent AGN;
* ``visible``       whether the flare is detectable against the AGN;
* ``observed_flux`` ``flare_flux`` where visible, else 0.

Units
-----
Public inputs and outputs are ``astropy.units.Quantity``.  Each model
implements its physics in ``*_cgs`` kernels that receive plain floats in cgs
(see :attr:`Parameter.kernel_unit`).  The conversion happens only here.

For inference, :meth:`Model.compile` checks units once and returns a function
of a plain parameter vector (each entry in :attr:`Parameter.unit`) that
returns flux densities in µJy.  Sampling is left to the calling package.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import astropy.units as u

from ..backend import NUMPY, jax_backend
from ..constants import C_CGS, DAY_CGS, SIGMA_SB_CGS, UJY_CGS
from ..cosmology import luminosity_distance_cgs, distance_table
from ..photometry import blackbody_fnu_obs_cgs, stack_bands, absorbed_bands, flux_to_abmag
from ..units import to_value, quantity, UnitError
from ..xray import LAMBDA_2500_CM, corona_lnu_cgs, lusso_risaliti_l2kev, transmission

#: Flux units of photometric (optical/UV, flux density) and X-ray (band energy flux) points.
PHOTOMETRIC_UNIT = u.uJy
XRAY_UNIT = u.erg / u.s / u.cm**2
_XRAY_CGS = 1.0                      # erg/s/cm^2 per kernel unit


def _output(bands):
    """(unit, scale) of the returned fluxes for a BandSet; mixed sets are refused."""
    kind = bands.kind
    if kind == "mixed":
        raise ValueError("optical/UV and X-ray bands return different quantities (flux density vs "
                         "band energy flux); evaluate or compile them separately")
    return (XRAY_UNIT, _XRAY_CGS) if kind == "xray" else (PHOTOMETRIC_UNIT, UJY_CGS)


def _nh(value, name):
    return 0.0 if value is None else to_value(value, u.cm**-2, name)


def _wrap(jitted):
    """Plain function around a jitted one, so it can carry attributes."""
    def flux(theta):
        return jitted(theta)
    flux.jitted = jitted
    return flux

# ---------------------------------------------------------------------------
# Parameters and priors (plain data: no sampler dependency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prior:
    """A prior range, as plain data for the inference package.

    ``kind`` is ``"uniform"``, ``"loguniform"`` or ``"fixed"``;
    ``low``/``high`` are Quantities in the parameter's unit.
    """

    kind: str
    low: Optional[u.Quantity] = None
    high: Optional[u.Quantity] = None
    note: str = ""

    def __post_init__(self):
        if self.kind not in ("uniform", "loguniform", "fixed"):
            raise ValueError(f"unknown prior kind {self.kind!r}")


def uniform(low, high, note=""):
    return Prior("uniform", low, high, note)


def loguniform(low, high, note=""):
    return Prior("loguniform", low, high, note)


def fixed(value, note=""):
    return Prior("fixed", value, value, note)


#: Note of the priors taken from the S231206cc follow-up (Darc et al.), table of
#: MCK19, JRR-I (jrr24) and TGW24 parameter ranges.
S231206CC = "S231206cc follow-up (Darc et al.)"


def _kernel_unit(unit):
    cgs = u.Unit(unit).cgs
    return u.CompositeUnit(1.0, cgs.bases, cgs.powers)


@dataclass(frozen=True)
class Parameter:
    """One model parameter.

    Attributes
    ----------
    name : str
    unit : astropy unit
        Unit for defaults, priors and the compiled parameter vector.
    default : Quantity or None
        Value used when the caller does not give one.  ``None`` = required.
    prior : Prior or None
    description, latex, reference : str
    kernel_unit : astropy unit
        cgs unit the kernel receives (derived from ``unit``; angles in rad).
    """

    name: str
    unit: u.UnitBase
    default: Optional[u.Quantity] = None
    prior: Optional[Prior] = None
    description: str = ""
    latex: str = ""
    reference: str = ""
    kernel_unit: u.UnitBase = field(default=None)

    def __post_init__(self):
        object.__setattr__(self, "unit", u.Unit(self.unit))
        if self.kernel_unit is None:
            object.__setattr__(self, "kernel_unit", _kernel_unit(self.unit))
        if self.default is not None:
            to_value(self.default, self.unit, self.name)

    @property
    def scale_to_kernel(self):
        """Factor converting a value in ``unit`` to ``kernel_unit``."""
        return float((1.0 * self.unit).to_value(self.kernel_unit))


#: Redshift of the host; appended to every model's parameters.
REDSHIFT = Parameter(
    "redshift", u.dimensionless_unscaled, None, uniform(0.0 * u.one, 1.0 * u.one),
    "Host redshift; sets time dilation and, unless luminosity_distance is given, D_L",
    "z")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class LightCurve:
    """Model output at the requested (time, band) points.  All Quantities.

    Fluxes are flux densities (µJy) for optical/UV bands and band energy
    fluxes (erg s^-1 cm^-2) for X-ray bands.
    """

    time: u.Quantity
    band: np.ndarray
    temperature: u.Quantity
    radius: u.Quantity
    luminosity: u.Quantity
    flare_flux: u.Quantity
    agn_flux: u.Quantity
    visible: np.ndarray
    observed_flux: u.Quantity
    legacy: bool = False

    def magnitude(self, which="observed_flux"):
        """AB magnitude of ``flare_flux``, ``agn_flux``, ``observed_flux`` or the total.

        ``which="total"`` gives the AGN + flare magnitude.  Zero flux is +inf.
        Optical/UV bands only.
        """
        if self.flare_flux.unit.is_equivalent(XRAY_UNIT):
            raise ValueError("AB magnitudes are defined for optical/UV bands, not X-ray band fluxes")
        if which == "total":
            return flux_to_abmag(self.agn_flux + self.flare_flux)
        return flux_to_abmag(getattr(self, which))


@dataclass
class Spectrum:
    """Flare and AGN spectra at observer-frame times and frequencies.

    ``flare_fnu`` has shape (N_time, N_freq), ``agn_fnu`` shape (N_freq,);
    both in erg s^-1 cm^-2 Hz^-1, observed frame, after any absorption.
    """

    time: u.Quantity
    frequency: u.Quantity
    temperature: u.Quantity
    radius: u.Quantity
    flare_fnu: u.Quantity
    agn_fnu: u.Quantity
    luminosity_distance: u.Quantity
    redshift: float

    @property
    def energy(self):
        return self.frequency.to(u.keV, equivalencies=u.spectral())

    @property
    def wavelength(self):
        return self.frequency.to(u.AA, equivalencies=u.spectral())

    def nu_fnu(self, which="flare"):
        """nu F_nu [erg s^-1 cm^-2] of ``"flare"``, ``"agn"`` or ``"total"``."""
        f = {"flare": self.flare_fnu, "agn": self.agn_fnu,
             "total": self.flare_fnu + self.agn_fnu}[which]
        return (self.frequency * f).to(XRAY_UNIT)

    def nu_lnu(self, which="flare"):
        """Apparent nu L_nu = 4 pi D_L^2 nu F_nu [erg/s] (as plotted in the papers)."""
        return (4 * np.pi * self.luminosity_distance**2 * self.nu_fnu(which)).to(u.erg / u.s)


# ---------------------------------------------------------------------------
# Model base class and registry
# ---------------------------------------------------------------------------

_REGISTRY = {}


def register_model(cls):
    """Class decorator adding a model to the registry under ``cls.name``."""
    if not getattr(cls, "name", None):
        raise ValueError("a registered model needs a non-empty class attribute 'name'")
    _REGISTRY[cls.name] = cls
    return cls


def get_model(name, **options):
    """Instantiate a registered model by name, e.g. ``get_model("mck19")``."""
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; available: {sorted(_REGISTRY)}") from None
    return cls(**options)


def available_models(family=None):
    """Registered model names, optionally only one ``family`` (``"optical"`` or ``"xray"``)."""
    return sorted(n for n, c in _REGISTRY.items() if family is None or c.family == family)


class Model(ABC):
    """Base class.  Subclasses set ``name``, ``reference``, ``parameters`` and
    implement :meth:`photosphere_cgs`; they may override :meth:`agn_band_fnu_cgs`,
    :meth:`flare_band_fnu_cgs` and :meth:`visible_cgs`."""

    name: str = ""
    reference: str = ""
    parameters: tuple = ()

    #: ``"optical"`` (thermal photosphere models; optical, UV and X-ray from
    #: the same spectrum) or ``"xray"`` (models whose X-ray emission is its own
    #: component, ``darkflare.models.xray``).
    family: str = "optical"

    #: Flare must exceed this multiple of the AGN band flux to be visible.
    visibility_ratio: float = 1.0

    #: False for models whose ``legacy=True`` path cannot run under JAX.
    supports_jax: bool = True

    #: Quiescent AGN X-ray corona (darkflare.xray): alpha_ox from Lusso &
    #: Risaliti (2016), photon index, exponential cutoff and lowest rest energy.
    agn_corona: bool = True
    xray_photon_index: float = 1.9
    xray_cutoff_kev: float = 300.0
    xray_min_kev: float = 0.1

    # -- physics hooks (cgs floats; ``xp`` is the array backend) -------------
    @abstractmethod
    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        """Photosphere at rest-frame times ``t_rest`` [s].

        ``p`` maps parameter names to cgs floats.  Returns ``(T [K], R [cm])``
        arrays shaped like ``t_rest``; R = 0 means no emission.
        """

    def photosphere_components_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        """List of (T, R) photospheres whose emission adds up (e.g. outflow + cocoon).
        Default: the single :meth:`photosphere_cgs`."""
        return [self.photosphere_cgs(t_rest, p, legacy, xp)]

    @staticmethod
    def _dominant(components, xp):
        """(T, R) of the component with the largest R^2 T^4 at each point."""
        T, R = components[0]
        for Tk, Rk in components[1:]:
            larger = Rk**2 * Tk**4 > R**2 * T**4
            T, R = xp.where(larger, Tk, T), xp.where(larger, Rk, R)
        return T, R

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        """Quiescent AGN f_nu [erg/s/cm^2/Hz] at observed frequencies (any shape),
        without the X-ray corona.  Default 0."""
        return 0.0 * nu_obs

    def agn_spectrum_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        """AGN f_nu including the X-ray corona (``agn_corona``), at any observed frequencies."""
        f = self.agn_fnu_cgs(nu_obs, p, z, dl, xp)
        if not self.agn_corona:
            return f
        nu2500 = C_CGS / LAMBDA_2500_CM / (1.0 + z)
        l2500 = 4.0 * np.pi * dl**2 * self.agn_fnu_cgs(nu2500, p, z, dl, xp) / (1.0 + z)
        lnu = corona_lnu_cgs(nu_obs * (1.0 + z), lusso_risaliti_l2kev(l2500, xp), self.xray_photon_index,
                             self.xray_cutoff_kev, self.xray_min_kev, xp)
        return f + (1.0 + z) * lnu / (4.0 * np.pi * dl**2)

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=NUMPY):
        """Quiescent AGN band flux per distinct band, shape (B,): flux density
        [erg/s/cm^2/Hz] for optical/UV rows, energy flux [erg/s/cm^2] for X-ray rows."""
        return xp.sum(bands.weights * self.agn_spectrum_fnu_cgs(bands.nu, p, z, dl, xp), axis=-1)

    def flare_fnu_cgs(self, nu_obs, t_rest, T, R, p, z, dl, xp=NUMPY):
        """Flare f_nu [erg/s/cm^2/Hz] at observed frequencies; broadcasts.  Default:
        blackbody photosphere.  Models with non-thermal components override this."""
        return blackbody_fnu_obs_cgs(nu_obs, T, R, z, dl, xp)

    def flare_band_fnu_cgs(self, bands, t_rest, T, R, p, z, dl, agn, legacy=False, xp=NUMPY):
        """Flare band flux per point (same units as :meth:`agn_band_fnu_cgs`).

        ``agn`` is the per-point AGN flux (some legacy prescriptions need it).
        """
        nu, w = bands.point_nu, bands.point_weights
        f = self.flare_fnu_cgs(nu, t_rest[:, None], T[:, None], R[:, None], p, z, dl, xp)
        return xp.sum(w * f, axis=-1)

    def visible_cgs(self, flare, agn, t_rest, bands, p, legacy=False, xp=NUMPY):
        """Boolean mask: flare detectable against the AGN (per point)."""
        return (flare > 0) & (flare > self.visibility_ratio * agn)

    # -- parameters ------------------------------------------------------------
    @property
    def all_parameters(self):
        return tuple(self.parameters) + (REDSHIFT,)

    @property
    def parameter_names(self):
        return tuple(p.name for p in self.all_parameters)

    def defaults(self):
        return {p.name: p.default for p in self.all_parameters if p.default is not None}

    def parameter_table(self):
        """Parameters as an astropy Table: name, unit, default, prior kind and range, description."""
        from astropy.table import Table

        def value(q, par):
            return np.nan if q is None else to_value(q, par.unit, par.name)

        pars = self.all_parameters
        table = Table({"name": [p.name for p in pars],
                       "unit": [p.unit.to_string() for p in pars],
                       "default": [value(p.default, p) for p in pars],
                       "prior": [p.prior.kind if p.prior else "" for p in pars],
                       "low": [value(p.prior.low if p.prior else None, p) for p in pars],
                       "high": [value(p.prior.high if p.prior else None, p) for p in pars],
                       "description": [p.description for p in pars]})
        for column in ("default", "low", "high"):
            table[column].format = ".4g"
        return table

    def _params_cgs(self, params):
        unknown = set(params) - set(self.parameter_names) - {"luminosity_distance"}
        if unknown:
            raise TypeError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                            f"expected {self.parameter_names}")
        out = {}
        for par in self.all_parameters:
            value = params.get(par.name, par.default)
            if value is None:
                raise TypeError(f"{self.name}: parameter {par.name!r} is required")
            out[par.name] = to_value(value, par.kernel_unit, par.name)
        return out

    # -- evaluation ----------------------------------------------------------
    def _evaluate_cgs(self, t_obs_s, bands, p, dl, legacy, xp=NUMPY):
        z = p["redshift"]
        t_rest = t_obs_s / (1.0 + z)
        comps = [(xp.broadcast_to(T, t_rest.shape), xp.broadcast_to(R, t_rest.shape))
                 for T, R in self.photosphere_components_cgs(t_rest, p, legacy, xp)]
        agn = self.agn_band_fnu_cgs(bands, p, z, dl, legacy, xp)[bands.index]
        flare = sum(self.flare_band_fnu_cgs(bands, t_rest, T, R, p, z, dl, agn, legacy, xp) for T, R in comps)
        T, R = self._dominant(comps, xp)
        visible = self.visible_cgs(flare, agn, t_rest, bands, p, legacy, xp)
        return T, R, flare, agn, visible

    def _distance_cgs(self, p, params, cosmology):
        if "luminosity_distance" in params:
            return to_value(params["luminosity_distance"], u.cm, "luminosity_distance")
        return float(luminosity_distance_cgs(p["redshift"], cosmology))

    @staticmethod
    def _check_xray(bands, legacy):
        if legacy and bands.kind != "photometric":
            raise ValueError("legacy=True reproduces the original optical code only; X-ray bands "
                             "need the paper version")

    def evaluate(self, time, band, legacy=False, cosmology=None, nh_galactic=None, nh_host=None, **params):
        """Light curve at observer-frame ``time`` since the GW trigger.

        Parameters
        ----------
        time : Quantity (time), shape (N,)
        band : str or sequence of N band labels: optical/UV filters (``"g"``,
            ``"galex-nuv"``, any speclite name) or X-ray bands (``"swift-xrt"``,
            ``"xray:0.5-2"``; see :mod:`darkflare.xray`), not both in one call.
            Optical/UV fluxes are in µJy, X-ray band fluxes in erg s^-1 cm^-2.
        legacy : bool
            Reproduce the original DarkFlare scripts instead of the paper (optical only).
        cosmology : astropy cosmology, optional (default Planck18)
        nh_galactic, nh_host : Quantity (cm^-2), optional
            Photoelectric absorption of X-ray bands (Morrison & McCammon 1983);
            Galactic at the observed energy, host at the rest energy.  Default none.
        **params : Quantities for the model parameters and ``redshift``;
            optionally ``luminosity_distance`` to override D_L(z).
        """
        t = np.atleast_1d(to_value(time, u.s, "time"))
        band = np.broadcast_to(np.asarray(band), t.shape)
        p = self._params_cgs(params)
        dl = self._distance_cgs(p, params, cosmology)
        bands = stack_bands(band)
        unit, scale = _output(bands)
        self._check_xray(bands, legacy)
        ng, nhh = _nh(nh_galactic, "nh_galactic"), _nh(nh_host, "nh_host")
        if ng or nhh:
            bands = absorbed_bands(bands, ng, nhh, p["redshift"])
        T, R, flare, agn, visible = self._evaluate_cgs(t, bands, p, dl, legacy)
        T, R, flare, agn = (np.asarray(a, float) for a in (T, R, flare, agn))
        lum = 4.0 * np.pi * R**2 * SIGMA_SB_CGS * T**4
        return LightCurve(
            time=quantity(t / DAY_CGS, u.day), band=band,
            temperature=quantity(T, u.K), radius=quantity(R, u.cm),
            luminosity=quantity(lum, u.erg / u.s),
            flare_flux=quantity(flare / scale, unit), agn_flux=quantity(agn / scale, unit),
            visible=np.asarray(visible, bool),
            observed_flux=quantity(np.where(visible, flare, 0.0) / scale, unit),
            legacy=legacy)

    def spectrum(self, time, spectral_axis, cosmology=None, nh_galactic=None, nh_host=None, **params):
        """Flare and AGN spectra at observer-frame times, from radio to hard X-rays.

        ``spectral_axis`` is a Quantity of frequencies, wavelengths or photon
        energies (observer frame).  Returns a :class:`Spectrum` with f_nu of the
        flare (N_time, N_freq) and of the quiescent AGN, including its X-ray
        corona, optionally absorbed (``nh_galactic``, ``nh_host``).  Paper
        version only.
        """
        t = np.atleast_1d(to_value(time, u.s, "time"))
        nu = np.atleast_1d(spectral_axis.to_value(u.Hz, equivalencies=u.spectral())) \
            if isinstance(spectral_axis, u.Quantity) else None
        if nu is None:
            raise UnitError("spectral_axis must be a Quantity (frequency, wavelength or energy)")
        p = self._params_cgs(params)
        z = p["redshift"]
        dl = self._distance_cgs(p, params, cosmology)
        t_rest = t / (1.0 + z)
        comps = [(np.broadcast_to(np.asarray(Tk, float), t.shape), np.broadcast_to(np.asarray(Rk, float), t.shape))
                 for Tk, Rk in self.photosphere_components_cgs(t_rest, p, False)]
        flare = sum(np.asarray(self.flare_fnu_cgs(nu[None, :], t_rest[:, None], Tk[:, None], Rk[:, None], p, z, dl),
                               float) for Tk, Rk in comps)
        T, R = self._dominant(comps, np)
        agn = np.asarray(self.agn_spectrum_fnu_cgs(nu, p, z, dl), float)
        ng, nhh = _nh(nh_galactic, "nh_galactic"), _nh(nh_host, "nh_host")
        if ng or nhh:
            tr = np.asarray(transmission(nu, ng, nhh, z))
            flare, agn = flare * tr, agn * tr
        fnu = u.erg / u.s / u.cm**2 / u.Hz
        return Spectrum(time=quantity(t / DAY_CGS, u.day), frequency=quantity(nu, u.Hz),
                        temperature=quantity(T, u.K), radius=quantity(R, u.cm),
                        flare_fnu=quantity(np.broadcast_to(flare, (t.size, nu.size)), fnu),
                        agn_fnu=quantity(agn, fnu), luminosity_distance=quantity(dl, u.cm), redshift=float(z))

    def temperature(self, time, legacy=False, **params):
        """Photosphere temperature at observer-frame ``time`` (Quantity in K)."""
        t = np.atleast_1d(to_value(time, u.s, "time"))
        p = self._params_cgs(params)
        T, _ = self.photosphere_cgs(t / (1.0 + p["redshift"]), p, legacy)
        return quantity(np.broadcast_to(np.asarray(T, float), t.shape), u.K)

    def compile(self, time, band, legacy=False, cosmology=None, output="observed_flux",
                luminosity_distance=None, backend="numpy", nh_galactic=None, nh_host=None):
        """Fast function of a parameter vector for an external sampler.

        Returns ``f(theta) -> flux`` (one value per point) in ``f.output_unit``:
        µJy for optical/UV bands, erg s^-1 cm^-2 for X-ray bands (one kind per
        compiled function).  ``theta[i]`` is parameter ``f.parameter_names[i]``
        in unit ``f.parameter_units[i]``; ``f.theta(**params)`` builds it from
        Quantities, with defaults for the rest.  ``output`` is ``"observed_flux"``,
        ``"flare_flux"``, ``"agn_flux"`` or ``"total"`` (AGN + flare).
        ``nh_galactic``/``nh_host`` absorb X-ray bands (fixed values).

        ``backend="jax"`` returns a jitted JAX function (float64), which can be
        differentiated with ``jax.grad`` or vectorised with ``jax.vmap``.
        """
        if output not in ("observed_flux", "flare_flux", "agn_flux", "total"):
            raise ValueError(f"unknown output {output!r}")
        if backend == "jax":
            if legacy:
                raise ValueError("legacy=True is only available with backend='numpy'")
            if not self.supports_jax:
                raise ValueError(f"model {self.name!r} has no JAX implementation")
            xp = jax_backend()
        elif backend == "numpy":
            xp = NUMPY
        else:
            raise ValueError(f"unknown backend {backend!r}")
        t = np.atleast_1d(to_value(time, u.s, "time"))
        band = np.broadcast_to(np.asarray(band), t.shape).copy()
        bands = stack_bands(band)
        unit, out_scale = _output(bands)
        self._check_xray(bands, legacy)
        ng, nhh = _nh(nh_galactic, "nh_galactic"), _nh(nh_host, "nh_host")
        dl_fixed = (None if luminosity_distance is None
                    else to_value(luminosity_distance, u.cm, "luminosity_distance"))
        log_z, log_dl = distance_table(cosmology)
        pars = self.all_parameters
        names = tuple(p.name for p in pars)
        scales = np.array([p.scale_to_kernel for p in pars])
        t_x = xp.asarray(t)

        def flux(theta):
            theta = xp.asarray(theta, dtype=float)
            if theta.shape != (len(names),):
                raise ValueError(f"theta must have shape ({len(names)},) for {names}")
            values = theta * scales
            p = {n: values[i] for i, n in enumerate(names)}
            if dl_fixed is not None:
                dl = dl_fixed
            else:
                dl = 10.0 ** xp.interp(xp.log10(p["redshift"]), log_z, log_dl)
            b = absorbed_bands(bands, ng, nhh, p["redshift"], xp) if (ng or nhh) else bands
            T, R, flare, agn, visible = self._evaluate_cgs(t_x, b, p, dl, legacy, xp)
            if output == "flare_flux":
                out = flare
            elif output == "agn_flux":
                out = agn
            elif output == "total":
                out = agn + flare
            else:
                out = xp.where(visible, flare, 0.0)
            return out / out_scale

        if backend == "jax":
            import jax
            flux = jax.jit(flux)
        def theta(**values):
            """Parameter vector for ``f`` from Quantities; defaults for the rest."""
            unknown = set(values) - set(names)
            if unknown:
                raise TypeError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; expected {names}")
            out = []
            for par in pars:
                value = values.get(par.name, par.default)
                if value is None:
                    raise TypeError(f"{self.name}: parameter {par.name!r} is required")
                out.append(to_value(value, par.unit, par.name))
            return np.array(out, float)

        flux_fn = flux if backend == "numpy" else _wrap(flux)
        flux_fn.theta = theta
        flux_fn.parameter_names = names
        flux_fn.parameter_units = tuple(p.unit for p in pars)
        flux_fn.output_unit = unit
        flux_fn.model = self
        return flux_fn

    def __repr__(self):
        return f"<{type(self).__name__} {self.name!r}: {', '.join(self.parameter_names)}>"


__all__ = ["Prior", "uniform", "loguniform", "Parameter", "REDSHIFT", "LightCurve", "Spectrum", "Model",
           "PHOTOMETRIC_UNIT", "XRAY_UNIT",
           "register_model", "get_model", "available_models", "UnitError"]
