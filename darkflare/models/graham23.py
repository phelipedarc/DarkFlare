"""Graham et al. (2023): Bondi accretion of a kicked BBH remnant until it leaves the disk.

Source-frame luminosity (§2.3, eqs. 2-4, App. C):

* no emission before t_ram = G M_BBH / v_k^3 (the bound-gas shock is dropped,
  §2.2);
* L_BHL = eta Mdot_BHL c^2, Mdot_BHL = 4 pi G^2 M_BBH^2 rho / v_rel^3,
  v_rel = v_k + c_s, rising linearly from t_ram to 2 t_ram and constant after;
* the remnant reaches the tau = 1 surface of a Gaussian atmosphere at
  t_exit = H sqrt(2 ln tau_mp) / v_k (vertical kick, theta = 90 deg, as in
  the paper);
* after t_exit the paper gives no form; the luminosity reached at t_exit
  decays as exp(-(t - t_exit) / t_e), the template of the paper's flare
  search (eq. 13), with t_e a free source-frame ``decay_time``.

So L(t) = L_BHL * clip((min(t, t_exit) - t_ram) / t_ram, 0, 1)
              * exp(-max(t - t_exit, 0) / t_e).

The temperature is a free constant (the paper gives none); the photosphere
radius follows from L = 4 pi R^2 sigma T^4.  The quiescent AGN is a face-on
Shakura-Sunyaev disk (6 to 1e4 r_g); the flare counts as visible above
``visibility_ratio`` (default 10 %, the paper's amplitude cut, §4.2) of the
AGN band flux.  There is no original code, hence no legacy mode.
"""

import numpy as np
import astropy.units as u

from ..agn import ss_disk_temperature, thin_disk_fnu_cgs
from ..backend import NUMPY
from ..constants import C_CGS, G_CGS, SIGMA_SB_CGS
from ._disk import LocalDisk
from .base import Model, Parameter, register_model, uniform, loguniform
from .mck19 import SMBH_MASS, EDDINGTON

REFERENCE = "Graham et al. 2023, ApJ 942, 99"

BBH_MASS = Parameter("binary_mass", u.Msun, 100 * u.Msun, uniform(10 * u.Msun, 200 * u.Msun),
                     "Mass of the merged BBH remnant", r"M_\mathrm{BBH}", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 1e3 * u.one, loguniform(1e2 * u.one, 1e5 * u.one),
                   "Merger radius in units of G M_SMBH / c^2", r"a/r_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 200 * u.km / u.s,
                 loguniform(10 * u.km / u.s, 2000 * u.km / u.s), "GW recoil kick velocity (vertical)",
                 r"v_k", REFERENCE)
EFFICIENCY = Parameter("radiative_efficiency", u.dimensionless_unscaled, 0.1 * u.one,
                       loguniform(0.01 * u.one, 0.3 * u.one),
                       "Radiative efficiency of the Bondi accretion (paper: 0.01-0.3)", r"\eta", REFERENCE)
DECAY = Parameter("decay_time", u.day, 50 * u.day, loguniform(1 * u.day, 1000 * u.day),
                  "Source-frame e-folding time after the remnant exits the disk", r"t_e", REFERENCE)
TEMPERATURE = Parameter("temperature", u.K, 2e4 * u.K, loguniform(3e3 * u.K, 1e6 * u.K),
                        "Constant flare temperature", r"T", REFERENCE)


def graham23_luminosity_cgs(t, L_bhl, t_ram, t_exit, t_decay, xp=NUMPY):
    """Source-frame luminosity [erg/s] at source-frame times ``t`` [s]."""
    ramp = xp.clip((xp.minimum(t, t_exit) - t_ram) / t_ram, 0.0, 1.0)
    return L_bhl * ramp * xp.exp(-xp.clip(t - t_exit, 0.0, None) / t_decay)


@register_model
class Graham2023(Model):
    """Bondi accretion until exit from the disk (Graham et al. 2023).

    Options
    -------
    disk : ``"sg03"`` (default), ``"ss"``, ``"fkr"`` or ``"free"`` (``aspect_ratio``,
        ``density`` and ``optical_depth`` parameters, c_s = H Omega_K).
    r_in, r_disk : AGN disk radii [r_g] for the quiescent emission (6, 1e4).
    visibility_ratio : flare/AGN band-flux threshold (0.10).
    opacity : Quantity, opacity of the ``"ss"`` and ``"fkr"`` disks (default electron scattering).
    """

    name = "graham23"
    reference = REFERENCE

    def __init__(self, disk="sg03", r_in=6.0, r_disk=1e4, visibility_ratio=0.10, opacity=None):
        self.disk = LocalDisk(disk, opacity=opacity, free_tau=True)
        self.r_in, self.r_disk = float(r_in), float(r_disk)
        self.visibility_ratio = float(visibility_ratio)
        self.parameters = (SMBH_MASS, BBH_MASS, RADIUS, KICK, EDDINGTON, EFFICIENCY, DECAY,
                           TEMPERATURE) + self.disk.parameters

    def timescales_cgs(self, p, xp=NUMPY):
        """Source-frame t_ram, t_exit [s], L_bhl [erg/s] and the disk state."""
        Mb, v = p["binary_mass"], p["kick_velocity"]
        d = self.disk.state_cgs(p, xp)
        GM = G_CGS * Mb
        mdot = 4.0 * np.pi * GM**2 * d["rho"] / (v + d["cs"]) ** 3
        t_exit = d["H"] * xp.safe_sqrt(2.0 * xp.log(xp.maximum(d["tau"], 1.0))) / v
        return {"t_ram": GM / v**3, "t_exit": t_exit,
                "L_bhl": p["radiative_efficiency"] * mdot * C_CGS**2, **d}

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        if legacy:
            raise ValueError("graham23 has no legacy implementation (no original code)")
        s = self.timescales_cgs(p, xp)
        L = graham23_luminosity_cgs(t_rest, s["L_bhl"], s["t_ram"], s["t_exit"], p["decay_time"], xp)
        T = p["temperature"]
        R = xp.safe_sqrt(L / (4.0 * np.pi * SIGMA_SB_CGS * T**4))
        return T + 0.0 * t_rest, R

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        M = p["smbh_mass"]
        temp = lambda r: ss_disk_temperature(r, M, p["eddington_ratio"], self.r_in, xp=xp)
        return thin_disk_fnu_cgs(nu_obs, temp, M, self.r_in, self.r_disk, z, dl, xp=xp)
