"""Chen & Dai (2024): jet of a kicked BBH merger remnant in an AGN disk (X-ray family).

The kicked remnant accretes disk gas (Bondi-Hoyle-Lyttleton, with c_s; eq. 4)
and, after t_BHL = r_BHL / v_k (§3.1), launches a jet of power L_j = f Mdot c^2
(eq. 5) perpendicular to the disk.  The jet head crosses the (uniform) disk
half-thickness H and breaks out when it is d_bre = 1/(kappa rho beta_h) below
the surface (eqs. 6-11).  Three thermal components follow (§4):

* ``jet_breakout``: L = Sigma_j rho beta_h^3 c^3 for t_h = 1/(kappa rho beta_h^2 c),
  at the shock temperature with Comptonization, capped at 100 keV (eqs. 14-20);
* ``disk_cocoon``: half the cocoon energy E_c = L_j t_bre (1 - beta_h) in disk gas,
  released after adiabatic expansion (eqs. 21-25);
* ``jet_cocoon``: a fraction f_gb of E_c in shocked jet material of velocity
  beta_cj <= 0.7 (eqs. 26-30).

The paper gives each component's peak luminosity, duration, temperature and
delay (eq. 31) but no time profile.  Here each is released with the shape of
Ma et al. (2024) eq. 19 starting at t_BHL + t_bre, rise time = the component's
duration, total energy = L x duration, at constant temperature (blackbody of
radius set by L and T).  The components add up.  All physics is in
:mod:`darkflare.physics`.
"""

import numpy as np
import astropy.units as u

from ...agn import ss_disk_temperature, thin_disk_fnu_cgs
from ...backend import NUMPY
from ...constants import C_CGS, G_CGS, SIGMA_SB_CGS
from ...physics import accretion, cocoons, jets, kicks, lightcurves, radiation
from .._disk import LocalDisk
from ..base import Model, Parameter, register_model, loguniform

REFERENCE = "Chen & Dai 2024, ApJ 961, 206"
COMPONENTS = ("jet_breakout", "disk_cocoon", "jet_cocoon")

SMBH_MASS = Parameter("smbh_mass", u.Msun, 1e8 * u.Msun, loguniform(1e6 * u.Msun, 1e9 * u.Msun),
                      "M, SMBH mass (disk, AGN; §2)", r"M", REFERENCE)
EDDINGTON = Parameter("eddington_ratio", u.dimensionless_unscaled, 0.1 * u.one, loguniform(0.01 * u.one, 1 * u.one),
                      "Mdot / Mdot_Edd of the SMBH (disk, AGN; §2)", r"\dot M/\dot M_\mathrm{Edd}", REFERENCE)
BH_MASS = Parameter("binary_mass", u.Msun, 100 * u.Msun, loguniform(10 * u.Msun, 300 * u.Msun),
                    "m_bin, merger remnant mass: accretion rate (eq. 4), t_BHL (§3.1)", r"m_\mathrm{bin}", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 700 * u.one, loguniform(1e2 * u.one, 1e5 * u.one),
                   "R / R_g, merger radius in the disk (§5.1: 700 R_g migration trap)", r"R/R_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 10**2.5 * u.km / u.s, loguniform(100 * u.km / u.s, 1000 * u.km / u.s),
                 "v_k, recoil kick (in the disk plane): accretion rate (eq. 4), t_BHL (§3.1)", r"v_k", REFERENCE)
JET_EFF = Parameter("jet_efficiency", u.dimensionless_unscaled, 0.1 * u.one, loguniform(0.01 * u.one, 1 * u.one),
                    "f, jet power over Mdot_BHL c^2 (eq. 5)", r"f", REFERENCE)
THETA0 = Parameter("jet_opening_angle", u.rad, 0.17 * u.rad, loguniform(0.05 * u.rad, 0.5 * u.rad),
                   "theta_0, initial jet opening angle (eqs. 9-10)", r"\theta_0", REFERENCE)
F_GB = Parameter("jet_cocoon_fraction", u.dimensionless_unscaled, 0.1 * u.one, loguniform(0.01 * u.one, 0.5 * u.one),
                 "f_Gamma-beta, fraction of the cocoon energy in the emitting jet-cocoon material (eqs. 26-30)",
                 r"f_{\Gamma\beta}", REFERENCE)

KAPPA = 0.34              # cm^2/g (§3.2, Appendix)
BETA_CJ_MAX = 0.7         # §4.3
T_CAP_KEV = 100.0         # pair-production cap (eq. 19)


def component_photosphere(t_rest, start, duration, L, T, ok, xp):
    """(T, R) of a component released with Ma et al. (2024) eq. 19, energy L x duration,
    at constant temperature T (R from L = 4 pi R^2 sigma T^4)."""
    log_L, on = lightcurves.log_breakout_cooling(t_rest, start, duration, L * duration, xp)
    on = on & ok & (T > 0)
    log_R = 0.5 * (log_L - xp.log(4.0 * np.pi * SIGMA_SB_CGS * xp.where(on, T, 1.0) ** 4))
    return xp.where(on, T, 0.0), xp.where(on, xp.exp(xp.where(on, log_R, 0.0)), 0.0)


@register_model
class ChenDai2024(Model):
    """Jet breakout and cocoon cooling emission from a kicked BBH remnant (Chen & Dai 2024).

    Options
    -------
    components : any of ``"jet_breakout"``, ``"disk_cocoon"``, ``"jet_cocoon"`` (all by default);
        their light curves add up.
    disk : ``"sg03"`` (default; the paper uses SG with alpha = 0.1, the table alpha = 0.01),
        ``"ss"``, ``"fkr"`` or ``"free"``.
    alpha : viscosity of the ``"ss"``/``"fkr"`` disks (0.1, the paper's).
    cavity : add the cavity-crossing time r_cav / v_k (eq. 3), r_cav = min(r_BHL, r_Hill) with the
        pre-merger r_BHL = G m / c_s^2 (binary at rest in the gas), so r_cav = r_Hill at the
        paper's radii; False by default, as in the paper's results.
    r_in, r_disk : AGN disk radii [R_g] (6, 1e4); visibility_ratio : 1.0 (outshine the AGN).
    """

    name = "chen24"
    reference = REFERENCE
    family = "xray"

    def __init__(self, components=COMPONENTS, disk="sg03", alpha=0.1, cavity=False, r_in=6.0, r_disk=1e4,
                 visibility_ratio=1.0):
        components = (components,) if isinstance(components, str) else tuple(components)
        bad = set(components) - set(COMPONENTS)
        if bad or not components:
            raise ValueError(f"components must be a non-empty subset of {COMPONENTS}")
        self.components = components
        self.disk = LocalDisk(disk, alpha=alpha)
        self.cavity = bool(cavity)
        self.r_in, self.r_disk = float(r_in), float(r_disk)
        self.visibility_ratio = float(visibility_ratio)
        self.parameters = (SMBH_MASS, EDDINGTON, BH_MASS, RADIUS, KICK, JET_EFF, THETA0) \
            + ((F_GB,) if "jet_cocoon" in components else ()) + self.disk.parameters

    # -- physics ----------------------------------------------------------------
    def jet(self, p, xp=NUMPY):
        """Disk state, jet breakout and the three components (dict of cgs floats)."""
        d = self.disk.state_cgs(p, xp)
        m, v, rho, H, cs = p["binary_mass"], p["kick_velocity"], d["rho"], d["H"], d["cs"]
        mdot = accretion.bhl_rate(m, rho, v, cs, xp)                                    # eq. 4
        L_j = accretion.jet_power(p["jet_efficiency"], mdot)                            # eq. 5
        jb = jets.jet_breakout(L_j, rho, H, p["jet_opening_angle"], KAPPA, A=1.0, xp=xp)
        t_bhl = G_CGS * m / (v**2 + cs**2) / v                                          # §3.1
        t_kick = kicks.cavity_crossing_time(kicks.cavity_radius(d["R"], m, p["smbh_mass"], cs, 0.0, xp), v, 0.0, xp) \
            if self.cavity else 0.0
        T_bb = radiation.shock_temperature(rho, jb["beta_h"], xp)                       # eq. 16
        eta = radiation.thermal_coupling(T_bb, jb["t_h"], rho)                          # eq. 17
        head = {"L": jb["L_h"], "t_diff": jb["t_h"], "T": radiation.radiation_temperature(T_bb, eta, rho, T_CAP_KEV, xp),
                "T_bb": T_bb, "eta": eta}
        dc = cocoons.disk_cocoon(jb["E_c"], jb["V_c"], rho, L_j, jb["t_bre"], jb["t_h"], KAPPA, T_CAP_KEV, xp)
        out = {**d, **jb, "mdot": mdot, "L_jet": L_j, "t_bhl": t_bhl, "t_kick": t_kick,
               "start": t_kick + t_bhl + jb["t_bre"], "jet_breakout": head, "disk_cocoon": dc}
        if "jet_cocoon" in self.components:
            out["jet_cocoon"] = cocoons.jet_cocoon(jb["E_c"], jb["Sigma_j"], H, jb["d_bre"], dc["v"], rho, L_j,
                                                   jb["t_bre"], jb["t_h"], KAPPA, p["jet_cocoon_fraction"],
                                                   BETA_CJ_MAX, T_CAP_KEV, xp)
        for k in self.components:      # eq. 31: the component peaks at t_kick + t_BHL + t_bre + t_diff
            out[k]["delay"] = out["start"] + out[k]["t_diff"]
        return out

    def photosphere_components_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        if legacy:
            raise ValueError("chen24 has no legacy implementation")
        s = self.jet(p, xp)
        return [component_photosphere(t_rest, s["start"], s[k]["t_diff"], s[k]["L"], s[k]["T"], s["ok"], xp)
                for k in self.components]

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        return self._dominant(self.photosphere_components_cgs(t_rest, p, legacy, xp), xp)

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        M = p["smbh_mass"]
        temp = lambda r: ss_disk_temperature(r, M, p["eddington_ratio"], self.r_in, xp=xp)
        return thin_disk_fnu_cgs(nu_obs, temp, M, self.r_in, self.r_disk, z, dl, xp=xp)
