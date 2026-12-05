"""Local disk properties for the models: from a pagn table or free parameters."""

import numpy as np
import astropy.units as u

from ..backend import NUMPY
from ..constants import G_CGS, C_CGS, M_SUN_CGS, kappa_es_cgs
from ..disk.tables import DiskTable
from ..disk.shakura_sunyaev import three_zone_cgs, fkr_outer_cgs
from .base import Parameter, loguniform

DEFAULT_TABLE = "disk_sirko_goodman03_alpha0.01.npz"
#: Eddington accretion rate L_Edd / (0.1 c^2) per solar mass [g/s], as in the
#: original DarkFlare code (audits/disk.md, D5).
MDOT_EDD_PER_MSUN_CGS = 1.39e18
_TABLES = {}


def load_table(name=DEFAULT_TABLE):
    if name not in _TABLES:
        _TABLES[name] = DiskTable.load(name)
    return _TABLES[name]


ASPECT_RATIO = Parameter(
    "aspect_ratio", u.dimensionless_unscaled, 0.01 * u.one, loguniform(1e-3 * u.one, 0.1 * u.one),
    "Disk aspect ratio H/a at the merger radius", "H/a")
DENSITY = Parameter(
    "density", u.g / u.cm**3, 1e-10 * u.g / u.cm**3,
    loguniform(1e-13 * u.g / u.cm**3, 1e-8 * u.g / u.cm**3),
    "Disk mid-plane gas density at the merger radius", r"\rho")
OPTICAL_DEPTH = Parameter(
    "optical_depth", u.dimensionless_unscaled, 100 * u.one, loguniform(1 * u.one, 1e5 * u.one),
    "Optical depth from the mid-plane to the disk surface", r"\tau")


class LocalDisk:
    """Disk state (H, rho, c_s, tau) at the merger radius.

    ``mode="sg03"``: Sirko & Goodman (2003) disk interpolated from the pagn
    table, as a function of SMBH mass, Eddington ratio and radius.  tau is
    pagn's kappa rho H with its Rosseland opacity.

    ``mode="free"``: H/a and rho are model parameters; c_s = H Omega_K
    (hydrostatic) and tau = kappa rho H with ``opacity`` (default electron
    scattering for X = 0.7), unless ``free_tau=True``, which makes tau a
    parameter of its own (``optical_depth``).

    ``mode="ss"``: three-zone Shakura & Sunyaev (1973) disk in the form of
    Kato, Fukue & Mineshige (2008) (``disk.shakura_sunyaev.three_zone_cgs``),
    viscosity ``alpha`` (0.1), accretion rate eddington_ratio x L_Edd/(0.1 c^2);
    c_s = H Omega_K and tau = kappa rho H.  ``legacy_ss=True`` reproduces the
    departures of the original DarkFlare code (audits/disk.md).

    ``mode="fkr"``: gas-pressure / Kramers-opacity zone of a Shakura & Sunyaev
    disk at all radii (Frank, King & Raine 2002, eq. 5.49), R_in = 6 G M/c^2,
    same accretion rate and c_s, tau as ``"ss"``.  This is the disk of the
    Rodriguez-Ramirez et al. code.

    Models need parameters ``smbh_mass`` [g], ``radius_rg`` and, except for
    ``free``, ``eddington_ratio``.
    """

    def __init__(self, mode="sg03", table=DEFAULT_TABLE, opacity=None, free_tau=False, alpha=0.1):
        if mode not in ("sg03", "free", "ss", "fkr"):
            raise ValueError(f"disk mode must be 'sg03', 'ss', 'fkr' or 'free', not {mode!r}")
        self.mode = mode
        self.free_tau = bool(free_tau)
        self.alpha = float(alpha)
        self.table = load_table(table) if mode == "sg03" else None
        self.opacity = kappa_es_cgs(0.7) if opacity is None else float(
            opacity.to_value(u.cm**2 / u.g) if isinstance(opacity, u.Quantity) else opacity)

    @property
    def parameters(self):
        if self.mode != "free":
            return ()
        return (ASPECT_RATIO, DENSITY) + ((OPTICAL_DEPTH,) if self.free_tau else ())

    def state_cgs(self, p, xp=NUMPY, legacy_ss=False):
        M, r = p["smbh_mass"], p["radius_rg"]
        R = r * G_CGS * M / C_CGS**2
        if self.mode == "ss" or legacy_ss:
            Mdot = p["eddington_ratio"] * MDOT_EDD_PER_MSUN_CGS * (M / M_SUN_CGS)
            H, rho, _ = three_zone_cgs(M, Mdot, R, self.alpha, legacy=legacy_ss, xp=xp)
            cs = H * xp.sqrt(G_CGS * M / R**3)
            tau = self.opacity * rho * H
        elif self.mode == "fkr":
            Mdot = p["eddington_ratio"] * MDOT_EDD_PER_MSUN_CGS * (M / M_SUN_CGS)
            R_in = 6.0 * G_CGS * M / C_CGS**2
            H, rho = fkr_outer_cgs(M, Mdot, R, self.alpha, R_in, xp)
            cs = H * xp.sqrt(G_CGS * M / R**3)
            tau = self.opacity * rho * H
        elif self.mode == "free":
            H = p["aspect_ratio"] * R
            rho = p["density"]
            cs = H * xp.sqrt(G_CGS * M / R**3)
            tau = p["optical_depth"] if self.free_tau else self.opacity * rho * H
        else:
            lm = xp.log10(M / M_SUN_CGS)
            ll = xp.log10(p["eddington_ratio"])
            lr = xp.log10(r)
            look = lambda name: self.table.lookup_cgs(name, lm, ll, lr, xp)
            H, rho, cs, tau = look("H"), look("rho"), look("cs"), look("tau")
        return {"R": R, "H": H, "rho": rho, "cs": cs, "tau": tau}
