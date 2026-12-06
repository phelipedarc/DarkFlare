"""Graham et al. (2020): kicked BBH remnant, ram-pressure shock then Bondi tail.

Intrinsic (source-frame) luminosity:

* ram-pressure phase, 0 <= t < t_ram (eqs. 1-3):
  t_ram = G M_BBH / v_k^3, bound gas M_b = rho (4/3) pi R_bound^3 with
  R_bound = G M_BBH / v_k^2, energy E_b = M_b v_k^2 / 2, released as
  L = (2 E_b / t_ram) sin^2(pi t / 2 t_ram);
* Bondi-Hoyle-Lyttleton phase, t_ram <= t < t_stop (eqs. 4-7):
  L_BHL = eta Mdot_BHL c^2, Mdot_BHL = 4 pi G^2 M_BBH^2 rho / (v_k + c_s)^3,
  ending when the remnant leaves the disk, t_end = H / (v_k sin theta),
  or decelerates, t_dec = M_BBH / Mdot_BHL: t_stop = min(t_end, t_dec).

Observed luminosity: the intrinsic one convolved with a Maxwell-Boltzmann
distribution of mean t_diff = 2 tau H / c (eq. 8; tau is the optical depth to
the mid-plane).  The convolution is exact: the Bondi phase is a top hat and
the ram phase is piecewise linear (16 segments).

Temperature: constant ("constant-temperature shock"); the paper does not give
its value, so by default it is a free parameter.  ``temperature="shock"``
instead ties it to the shocked bound gas, T_b = m_H v_k^2 / (3 k_B) from
E_b = (3/2) N k_B T_b (1.6e6 K at 200 km/s, which puts the optical flare in the
Rayleigh-Jeans tail; see the graham20 model page in the documentation).

Notes: eq. 5's normalisation drops c_s; eq. 7 is written
with sin(theta/60 deg) but means sin 60 deg / sin theta; eq. 8's normalisation
equals 2 tau H / c.  This implementation uses the defining equations.

The quiescent AGN is a face-on Shakura-Sunyaev disk (6 to 1e4 r_g) at the same
Eddington ratio; the paper does not model it.  The flare counts as visible
above ``visibility_ratio`` (default 25 %, the paper's selection threshold) of
the AGN band flux.
"""

import numpy as np
import astropy.units as u

from ..agn import ss_disk_temperature, thin_disk_fnu_cgs
from ..backend import NUMPY
from ..constants import C_CGS, G_CGS, KB_CGS, M_H_CGS, SIGMA_SB_CGS
from ._disk import LocalDisk
from .base import Model, Parameter, Prior, register_model, uniform, loguniform
from .mck19 import SMBH_MASS, EDDINGTON

REFERENCE = "Graham et al. 2020, PRL 124, 251102"

BBH_MASS = Parameter("binary_mass", u.Msun, 100 * u.Msun, uniform(10 * u.Msun, 200 * u.Msun),
                     "Mass of the merged BBH remnant", r"M_\mathrm{BBH}", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 700 * u.one, loguniform(1e2 * u.one, 1e5 * u.one),
                   "Merger radius in units of G M_SMBH / c^2", r"a/r_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 200 * u.km / u.s,
                 loguniform(50 * u.km / u.s, 2000 * u.km / u.s), "GW recoil kick velocity",
                 r"v_k", REFERENCE)
ANGLE = Parameter("kick_angle", u.deg, 60 * u.deg, uniform(0 * u.deg, 90 * u.deg),
                  "Kick angle to the disk mid-plane (90 deg = vertical)", r"\theta", REFERENCE)
EFFICIENCY = Parameter("radiative_efficiency", u.dimensionless_unscaled, 0.1 * u.one,
                       Prior("fixed", 0.1 * u.one, 0.1 * u.one), "Radiative efficiency of the Bondi tail",
                       r"\eta", REFERENCE)

TEMPERATURE = Parameter("temperature", u.K, 2e4 * u.K, loguniform(3e3 * u.K, 1e6 * u.K),
                        "Constant flare temperature (not with temperature='shock')", r"T", REFERENCE)

_N_RAM = 16


_SQ2PI = np.sqrt(2.0 / np.pi)


def _mb_cdf_diff(x1, x2, a, xp):
    """P(x1) - P(x2) for the Maxwell-Boltzmann CDF P with scale a, x1 >= x2.

    Uses the survival function in the tail, where P(x1) and P(x2) are both
    close to 1, to avoid cancellation.
    """
    y1, y2 = xp.clip(x1, 0.0, None) / a, xp.clip(x2, 0.0, None) / a
    cdf = lambda y: xp.erf(y / np.sqrt(2.0)) - _SQ2PI * y * xp.exp(-0.5 * y**2)
    sf = lambda y: xp.erfc(y / np.sqrt(2.0)) + _SQ2PI * y * xp.exp(-0.5 * y**2)
    return xp.where(y2 > 1.5, sf(y2) - sf(y1), cdf(y1) - cdf(y2))


def _mb_mean_diff(x1, x2, a, xp):
    """M(x1) - M(x2), M(x) = int_0^x s p(s) ds, x1 >= x2 (tail-safe, as above)."""
    U1, U2 = 0.5 * (xp.clip(x1, 0.0, None) / a) ** 2, 0.5 * (xp.clip(x2, 0.0, None) / a) ** 2
    tail = lambda U: (1.0 + U) * xp.exp(-U)                    # 1 - M(x) / mean
    head = lambda U: -xp.expm1(-U) - U * xp.exp(-U)             # M(x) / mean
    mean = 2.0 * a * _SQ2PI
    return mean * xp.where(U2 > 1.125, tail(U2) - tail(U1), head(U1) - head(U2))


def graham20_luminosity_cgs(t, L_ram_peak, t_ram, L_bhl, t_stop, t_diff, xp=NUMPY):
    """Observed (diffusion-smeared) luminosity [erg/s] at source-frame times ``t`` [s]."""
    a = xp.maximum(t_diff, 1e-6) * np.sqrt(np.pi / 8.0)        # mean of MB = 2a sqrt(2/pi)
    t = t[..., None]
    # Bondi-Hoyle-Lyttleton top hat on [t_ram, t_stop)
    bhl = L_bhl * xp.where(t_stop > t_ram, _mb_cdf_diff(t - t_ram, t - t_stop, a, xp), 0.0)[..., 0]
    # ram phase: piecewise-linear sin^2 on [0, t_ram), convolved exactly:
    # int (alpha + beta u) p(t - u) du = (alpha + beta t) dP - beta dM
    u = t_ram * xp.linspace(0.0, 1.0, _N_RAM + 1)
    f = L_ram_peak * xp.sin(0.5 * np.pi * u / t_ram) ** 2
    u0, u1, f0, f1 = u[:-1], u[1:], f[:-1], f[1:]
    beta = (f1 - f0) / (u1 - u0)
    alpha = f0 - beta * u0
    ram = (alpha + beta * t) * _mb_cdf_diff(t - u0, t - u1, a, xp) \
        - beta * _mb_mean_diff(t - u0, t - u1, a, xp)
    return bhl + xp.sum(ram, axis=-1)


@register_model
class Graham2020(Model):
    """Ram-pressure shock + Bondi tail with photon diffusion (Graham et al. 2020).

    Options
    -------
    disk : ``"sg03"`` (default) or ``"free"`` (``aspect_ratio``, ``density``
        and ``optical_depth`` parameters, c_s = H Omega_K; the paper fits tau
        independently of rho and H).
    r_in, r_disk : AGN disk radii [r_g] for the quiescent emission (6, 1e4).
    visibility_ratio : flare/AGN band-flux threshold (0.25).
    temperature : ``"free"`` (default; ``temperature`` parameter, as in the
        paper's fit) or ``"shock"`` (T_b = m_H v_k^2 / 3 k_B, no parameter).
        The luminosity does not depend on it.
    """

    name = "graham20"
    reference = REFERENCE

    def __init__(self, disk="sg03", r_in=6.0, r_disk=1e4, visibility_ratio=0.25, opacity=None,
                 temperature="free"):
        if temperature not in ("shock", "free"):
            raise ValueError("temperature must be 'shock' or 'free'")
        self.disk = LocalDisk(disk, opacity=opacity, free_tau=True)
        self.r_in, self.r_disk = float(r_in), float(r_disk)
        self.visibility_ratio = float(visibility_ratio)
        self.temperature_mode = temperature
        self.parameters = (SMBH_MASS, BBH_MASS, RADIUS, KICK, ANGLE, EDDINGTON, EFFICIENCY) \
            + ((TEMPERATURE,) if temperature == "free" else ()) + self.disk.parameters

    def timescales_cgs(self, p, xp=NUMPY):
        """Source-frame quantities: dict of t_ram, t_end, t_dec, t_stop, t_diff [s],
        E_b [erg], L_bhl [erg/s], T [K] and the disk state."""
        Mb, v = p["binary_mass"], p["kick_velocity"]
        d = self.disk.state_cgs(p, xp)
        GM = G_CGS * Mb
        t_ram = GM / v**3
        R_bound = GM / v**2
        E_b = 0.5 * d["rho"] * (4.0 / 3.0) * np.pi * R_bound**3 * v**2
        mdot = 4.0 * np.pi * GM**2 * d["rho"] / (v + d["cs"]) ** 3
        L_bhl = p["radiative_efficiency"] * mdot * C_CGS**2
        t_end = d["H"] / (v * xp.maximum(xp.sin(p["kick_angle"]), 1e-12))
        t_dec = Mb / mdot
        return {"t_ram": t_ram, "t_end": t_end, "t_dec": t_dec, "t_stop": xp.minimum(t_end, t_dec),
                "t_diff": 2.0 * d["tau"] * d["H"] / C_CGS, "E_b": E_b, "L_bhl": L_bhl,
                "T": (p["temperature"] if self.temperature_mode == "free"
                      else M_H_CGS * v**2 / (3.0 * KB_CGS)), **d}

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        if legacy:
            raise ValueError("graham20 has no legacy implementation (no original code)")
        s = self.timescales_cgs(p, xp)
        L = graham20_luminosity_cgs(t_rest, 2.0 * s["E_b"] / s["t_ram"], s["t_ram"], s["L_bhl"],
                                    s["t_stop"], s["t_diff"], xp)
        T = s["T"]
        R = xp.safe_sqrt(L / (4.0 * np.pi * SIGMA_SB_CGS * T**4))
        return T + 0.0 * t_rest, R

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        M = p["smbh_mass"]
        temp = lambda r: ss_disk_temperature(r, M, p["eddington_ratio"], self.r_in, xp=xp)
        return thin_disk_fnu_cgs(nu_obs, temp, M, self.r_in, self.r_disk, z, dl, xp=xp)
