"""Ma, Wang, Wu & Wang (2024): outflow, jet head, jet cocoon and disk cocoon of a kicked BBH remnant.

arXiv:2409.18567.  The remnant accretes disk gas at the BHL rate (eq. 2) and,
after t_BHL = G M_bh / v_k^3 (eq. 21), powers an isotropic outflow (eq. 3)
and/or a jet (eq. 12).  Each of four components breaks out of the Gaussian
disk (eq. 1) and releases its thermal energy E_th with the light curve of
eq. 19 (rise over t_d,bo, then exponential decay); the chosen components add up.

* ``outflow``: thin-shell forward/reverse shock (eqs. 4-9) until the optical
  depth above the shock is c/v_s (§3); E_th = int L_th dt (eqs. 10-11);
  t_d,bo from R_bo to the photosphere R_ph (eqs. 16-18); T_eff at R_ph (eq. 20).
* ``jet_head``: head propagation and breakout as in Chen & Dai (2024) (uniform
  mid-plane density, beta_h of Bromberg et al. 2011, the paper's eq. 13);
  breakout radius where the Gaussian disk has optical depth 1/beta_h;
  E_th = L_h t_d,bo (eq. 14); T_eff at R_ph.
* ``disk_cocoon`` / ``jet_cocoon``: cocoon energy int L_j (1 - beta_h) dt (eq. 15,
  half per cocoon), expansion and adiabatic losses of Chen & Dai (2024)
  eqs. 21-30; released from jet breakout over the cocoon diffusion time with
  E_th = L t_diff; T_eff at the expanding cocoon radius V^{1/3} + v t.

All physics is in :mod:`darkflare.physics`.  The quiescent AGN is a face-on
Shakura-Sunyaev disk (6-1e4 R_g) plus the X-ray corona.
"""

import numpy as np
import astropy.units as u

from ..agn import ss_disk_temperature, thin_disk_fnu_cgs
from ..backend import NUMPY
from ..constants import C_CGS, SIGMA_SB_CGS
from ..physics import accretion, cocoons, jets, lightcurves, shells, vertical
from ._disk import LocalDisk
from .base import Model, Parameter, register_model, loguniform

REFERENCE = "Ma, Wang, Wu & Wang 2024, arXiv:2409.18567"
COMPONENTS = ("outflow", "jet_head", "jet_cocoon", "disk_cocoon")
JET_COMPONENTS = ("jet_head", "jet_cocoon", "disk_cocoon")

SMBH_MASS = Parameter("smbh_mass", u.Msun, 1e8 * u.Msun, loguniform(1e6 * u.Msun, 1e9 * u.Msun),
                      "M_SMBH: disk state and AGN baseline (Table 1: 1e8)", r"M_\mathrm{SMBH}", REFERENCE)
EDDINGTON = Parameter("eddington_ratio", u.dimensionless_unscaled, 0.1 * u.one, loguniform(0.01 * u.one, 1 * u.one),
                      "SMBH accretion rate in Eddington units: disk state (eq. 1) and AGN baseline "
                      "(the paper's Cantiello et al. 2021 disk is not specified)", r"\dot m", REFERENCE)
BH_MASS = Parameter("binary_mass", u.Msun, 150 * u.Msun, loguniform(10 * u.Msun, 300 * u.Msun),
                    "M_bh, remnant mass: BHL rate (eq. 2), t_BHL (eq. 21), gravity on the shell (eq. 9)",
                    r"M_\mathrm{bh}", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 752 * u.one, loguniform(1e2 * u.one, 1e5 * u.one),
                   "r / R_g, merger radius (= 2 f_r, f_r in Schwarzschild radii; Table 1: f_r = 376)",
                   r"r/R_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 300 * u.km / u.s, loguniform(30 * u.km / u.s, 1000 * u.km / u.s),
                 "v_k, recoil kick: BHL rate (eq. 2), t_BHL (eq. 21)", r"v_k", REFERENCE)
WIND_V = Parameter("wind_velocity", u.km / u.s, 1e5 * u.km / u.s, loguniform(3e3 * u.km / u.s, 1e5 * u.km / u.s),
                   "v_w, outflow velocity (eqs. 3, 5-6; Table 1: 1e10 cm/s)", r"v_w", REFERENCE)
WIND_EFF = Parameter("wind_efficiency", u.dimensionless_unscaled, 0.63 * u.one, loguniform(0.1 * u.one, 10 * u.one),
                     "eta_w, outflow kinetic power L_w = eta_w Mdot_BHL v_w^2 (eq. 3; Table 1: 0.63)",
                     r"\eta_w", REFERENCE)
JET_EFF = Parameter("jet_efficiency", u.dimensionless_unscaled, 16 * u.one, loguniform(0.1 * u.one, 100 * u.one),
                    "eta_j, jet power L_j = eta_j Mdot_BHL c^2 (eq. 12; Table 1 disk cocoon: 16)", r"\eta_j", REFERENCE)
THETA0 = Parameter("jet_opening_angle", u.rad, 0.2 * u.rad, loguniform(0.05 * u.rad, 0.5 * u.rad),
                   "theta_0, jet opening angle (eq. 13 via Bromberg et al. 2011; not given in the paper)",
                   r"\theta_0", REFERENCE)
F_GB = Parameter("jet_cocoon_fraction", u.dimensionless_unscaled, 0.1 * u.one, loguniform(0.01 * u.one, 0.5 * u.one),
                 "f_Gamma-beta, cocoon energy fraction in the jet-cocoon material (Chen & Dai 2024 eqs. 26-30)",
                 r"f_{\Gamma\beta}", REFERENCE)

KAPPA = 0.4               # cm^2/g, electron scattering (§3)
BETA_CJ_MAX = 0.7


def _release(t_rest, start, t_d, E, ok, xp):
    """ln L and mask of eq. 19 for energy E released from ``start`` over t_d."""
    t_d = xp.maximum(t_d, 1e-3)
    log_L, on = lightcurves.log_breakout_cooling(t_rest, start, t_d, xp.maximum(E, 1e-300), xp)
    return log_L, on & ok


def _photosphere(log_L, on, R, xp):
    log_T = lightcurves.log_effective_temperature(log_L, R, xp)
    on = on & (log_T > 0.0)                         # below 1 K the flux is nil (finite JAX gradients)
    return xp.where(on, xp.exp(xp.where(on, log_T, 0.0)), 0.0), xp.where(on, R, 0.0)


@register_model
class Ma2024(Model):
    """Outflow, jet head and cocoon breakout emission of a kicked BBH remnant (Ma et al. 2024).

    Options
    -------
    components : any of ``"outflow"``, ``"jet_head"``, ``"jet_cocoon"``, ``"disk_cocoon"``
        (default ``("outflow",)``); their light curves add up.
    disk : ``"sg03"`` (default), ``"ss"``, ``"fkr"`` or ``"free"``.
    alpha : viscosity of the ``"ss"``/``"fkr"`` disks (0.1).
    n_steps : RK4 steps of the thin-shell integration (700).
    r_in, r_disk : AGN disk radii [R_g] (6, 1e4); visibility_ratio : 0.10.
    """

    name = "ma24"
    reference = REFERENCE

    def __init__(self, components=("outflow",), disk="sg03", alpha=0.1, n_steps=700, r_in=6.0, r_disk=1e4,
                 visibility_ratio=0.10):
        components = (components,) if isinstance(components, str) else tuple(components)
        bad = set(components) - set(COMPONENTS)
        if bad or not components:
            raise ValueError(f"components must be a non-empty subset of {COMPONENTS}")
        self.components = components
        self.disk = LocalDisk(disk, alpha=alpha)
        self.n_steps = int(n_steps)
        self.r_in, self.r_disk = float(r_in), float(r_disk)
        self.visibility_ratio = float(visibility_ratio)
        pars = [SMBH_MASS, EDDINGTON, BH_MASS, RADIUS, KICK]
        if "outflow" in components:
            pars += [WIND_V, WIND_EFF]
        if set(components) & set(JET_COMPONENTS):
            pars += [JET_EFF, THETA0]
        if "jet_cocoon" in components:
            pars += [F_GB]
        self.parameters = tuple(pars) + self.disk.parameters

    # -- physics ----------------------------------------------------------------
    def breakouts(self, p, xp=NUMPY):
        """Disk state and, per component, start time, release time t_d, energy E_th, ok (cgs)."""
        d = self.disk.state_cgs(p, xp)
        m, v, rho, H, cs = p["binary_mass"], p["kick_velocity"], d["rho"], d["H"], d["cs"]
        mdot = accretion.bhl_rate(m, rho, v, 0.0, xp)                                   # eq. 2
        t_bhl = accretion.bhl_timescale(m, v)                                           # eq. 21
        R_ph = vertical.height_at_optical_depth(1.0, KAPPA, rho, H, xp)                 # eq. 17
        out = {**d, "mdot": mdot, "t_bhl": t_bhl, "R_ph": R_ph}
        if "outflow" in self.components:
            L_w = accretion.wind_power(p["wind_efficiency"], mdot, p["wind_velocity"])  # eq. 3
            sh = shells.thin_shell_breakout(L_w, p["wind_velocity"], m, rho, H, cs, KAPPA, xp, self.n_steps)
            t_d = vertical.diffusion_time(sh["R_bo"], R_ph, KAPPA, rho, H, xp)          # eq. 18
            out["outflow"] = {"start": t_bhl + sh["t_bo"], "t_d": t_d, "E": sh["E_th"], "R": R_ph,
                              "ok": sh["ok"] & (R_ph > sh["R_bo"]), "L_w": L_w, **{k: sh[k] for k in
                              ("t_bo", "R_bo", "v_bo")}}
        if set(self.components) & set(JET_COMPONENTS):
            L_j = accretion.jet_power(p["jet_efficiency"], mdot)                        # eq. 12
            th0 = p["jet_opening_angle"]
            jb = jets.jet_breakout(L_j, rho, H, th0, KAPPA, A=1.0, xp=xp)
            start = t_bhl + jb["t_bre"]
            out.update(L_jet=L_j, jet=jb)
            if "jet_head" in self.components:
                R_bo = vertical.height_at_optical_depth(1.0 / jb["beta_h"], KAPPA, rho, H, xp)
                t_d = xp.maximum(vertical.diffusion_time(R_bo, R_ph, KAPPA, rho, H, xp), jb["t_h"])
                out["jet_head"] = {"start": start, "t_d": t_d, "E": jb["L_h"] * t_d, "R": R_ph,
                                   "ok": jb["ok"], "R_bo": R_bo, "L_h": jb["L_h"]}
            if set(self.components) & {"disk_cocoon", "jet_cocoon"}:
                E_c = jets.cocoon_energy_integral(L_j, rho, th0, jb["t_bre"], 1.0, 1.0, xp)   # 2 x eq. 15
                dc = cocoons.disk_cocoon(E_c, jb["V_c"], rho, L_j, jb["t_bre"], jb["t_h"], KAPPA, xp=xp)
                out["E_c"] = E_c
                if "disk_cocoon" in self.components:
                    out["disk_cocoon"] = {"start": start, "t_d": dc["t_diff"], "E": dc["L"] * dc["t_diff"],
                                          "ok": jb["ok"], "R0": dc["V"] ** (1 / 3), "v": dc["v"], **{
                                              k: dc[k] for k in ("L", "T", "opaque")}}
                if "jet_cocoon" in self.components:
                    jc = cocoons.jet_cocoon(E_c, jb["Sigma_j"], H, jb["d_bre"], dc["v"], rho, L_j, jb["t_bre"],
                                            jb["t_h"], KAPPA, p["jet_cocoon_fraction"], BETA_CJ_MAX, xp=xp)
                    out["jet_cocoon"] = {"start": start, "t_d": jc["t_diff"], "E": jc["L"] * jc["t_diff"],
                                         "ok": jb["ok"], "R0": jc["V"] ** (1 / 3), "v": jc["v"], **{
                                             k: jc[k] for k in ("L", "T", "opaque", "beta_cr")}}
        return out

    def photosphere_components_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        if legacy:
            raise ValueError("ma24 has no legacy implementation (no original code)")
        b = self.breakouts(p, xp)
        comps = []
        for k in self.components:
            c = b[k]
            log_L, on = _release(t_rest, c["start"], c["t_d"], c["E"], c["ok"], xp)
            if k in ("outflow", "jet_head"):
                R = c["R"] + 0.0 * t_rest                       # disk photosphere (eq. 20)
            else:                                               # expanding cocoon radius
                R = c["R0"] + c["v"] * xp.maximum(t_rest - c["start"], 0.0)
            comps.append(_photosphere(log_L, on, R, xp))
        return comps

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        return self._dominant(self.photosphere_components_cgs(t_rest, p, legacy, xp), xp)

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        M = p["smbh_mass"]
        temp = lambda r: ss_disk_temperature(r, M, p["eddington_ratio"], self.r_in, xp=xp)
        return thin_disk_fnu_cgs(nu_obs, temp, M, self.r_in, self.r_disk, z, dl, xp=xp)
