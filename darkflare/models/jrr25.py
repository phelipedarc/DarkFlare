"""Rodriguez-Ramirez, Nemmen & Bom (2025): disk eruptions driven by a kicked BBH remnant's wind.

The BBH merges inside a cavity (radius r_cav = a (M / 3 M_S)^{1/3}, eq. 1) at
the mid-plane of the AGN disk.  The kicked remnant (angle theta_k to the disk
*plane*) crosses the cavity, enters the disk, accretes at a fraction eta_in of
the Bondi-Hoyle-Lyttleton rate and drives a wide-angle wind of power
eta_w Mdot_in c^2 (eqs. 8-9).  The wind expels disk gas above ("upper") and
below ("lower") the remnant's path; each ejection expands and cools like a
small supernova envelope.  Equation numbers refer to arXiv:2407.09945v2.

Source-frame chain:

* Gaussian vertical density rho(s) = rho_c exp(-s^2 / 2 h_d^2) (eq. 3);
* heights s_m = tan(theta_k) r_cav (disk entry), s_m,w = s_m + sin(theta_k) R_HL
  (wind ignition, R_HL = 2 G M / v_k^2), s_M,w = h_d (quenching), s_M = 2 h_d
  (eqs. 5-6, 16-20); valid if R_HL < h_d and s_m,w < h_d (eq. 37);
* energy per ejection E_0 = eta_w eta_in 2 pi (G M c)^2 / (sin theta_k v_k
  (c_s^2 + v_k^2)^{3/2}) int_{s_m,w}^{h_d} rho ds (eqs. 13-14);
* volumes and masses (eqs. 16-20) from the wedge areas with
  k = tan(theta_w) / tan(theta_k): integrals of quadratics times the Gaussian,
  done in closed form (erf);
* start of the expansion t_0 = r_cav/(v_k cos theta_k) + R_HL/v_k + t_bo with the
  Weaver et al. (1977) breakout time t_bo = v_k [250/77 eta_w eta_in (G M c)^2]^{-1/3}
  x (s_M - s_m,w)^{5/3} (upper) or (rho_c/rho(s_m,w))^{1/3} (s_M + s_m,w)^{5/3}
  (lower) (eqs. 25-26);
* expanding sphere: R_0 = (3 V_0 / 4 pi)^{1/3}, u_0 = (E_0/M_0)^{1/2},
  T_0 = (E_0 / 2 a V_0)^{1/4}, t_d,0 = kappa M_0/(b c R_0), t_h,0 = R_0/u_0,
  t_ph = (kappa M_0 / b c u_0)^{1/2}, b = 4 pi^3/9 (eqs. 23, 27-30);
* light curve (eqs. 31-33): L = (E_0/2 t_d,0) exp(-s^2/(2 t_d,0 t_h,0) - s/t_d,0),
  R = R_0 + u_0 (t' - t_0), T_eff from L = 4 pi R^2 sigma T^4.

``onset="emergence"`` (default) takes s = t' - t_0 (Arnett 1980 cooling from the
start of the expansion, as chosen for ``jrr24``); ``onset="t_max"`` is the paper
(eq. 31): nothing before t_0 + t_ph, then s = t' - t_0 - t_ph.

The disk is Sirko & Goodman (2003) (pagn table), cut at the paper's outer edge
a_max = 1e4 (M_S / 1e8 Msun)^{-1/2} R_g (eq. A1).  The AGN is the Ho (2008)
template of eqs. 39-40 (as ``jrr24``); visible above 25 % of it (r_th, §III).

``legacy=True`` reproduces ``models/JRR25/JRR_II_model_functions_darc.py``
(``CalcFluxes_SGcalc`` + ``FluxtoMag``; audits/jrr25.md).
"""

import warnings
from functools import lru_cache

import numpy as np
import astropy.units as u

from ..backend import NUMPY
from ..constants import A_RAD_CGS, C_CGS, DAY_CGS, G_CGS, M_SUN_CGS, SIGMA_SB_CGS, SIGMA_T_CGS
from ..physics import lightcurves, shells, vertical
from ._disk import LocalDisk
from .base import Model, Parameter, register_model, uniform, loguniform
from .jrr24 import (ho08_fnu_cgs, legacy_ho08_nulnu, B_ARNETT, M_U_CGS, X_H, _LEG,
                    _LEGACY_BB)

REFERENCE = "Rodriguez-Ramirez, Nemmen & Bom 2025, arXiv:2407.09945v2"

SMBH_MASS = Parameter("smbh_mass", u.Msun, 1e6 * u.Msun, loguniform(1e6 * u.Msun, 1e8 * u.Msun),
                      "M_S, SMBH mass: sets R_g, the cavity (eq. 1), the disk, the AGN level (eq. 40) "
                      "and the disk edge (eq. A1)", r"M_\mathrm{S}", REFERENCE)
EDDINGTON = Parameter("eddington_ratio", u.dimensionless_unscaled, 0.025 * u.one,
                      loguniform(0.01 * u.one, 0.1 * u.one),
                      "mdot_S = Mdot_S / Mdot_Edd, SMBH accretion rate: sets the SG03 disk (h_d, rho_c, c_s; "
                      "eq. 3, App. A) and the AGN level (eq. 40); paper 0.005-0.1, table starts at 0.01",
                      r"\dot m_\mathrm{S}", REFERENCE)
BH_MASS = Parameter("binary_mass", u.Msun, 20 * u.Msun, loguniform(10 * u.Msun, 150 * u.Msun),
                    "M_bullet, remnant mass: cavity radius (eq. 1), R_HL (eq. 4), inflow rate (eq. 9), "
                    "energy E_0 (eq. 13)", r"M_\bullet", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 9e3 * u.one, loguniform(5e2 * u.one, 5e4 * u.one),
                   "a / R_g, merger radius: disk state at a and cavity radius (eq. 1); no flare beyond "
                   "a_max (eq. A1)", r"a/R_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 300 * u.km / u.s,
                 loguniform(100 * u.km / u.s, 400 * u.km / u.s),
                 "v_k, GW recoil kick: R_HL (eq. 4), inflow rate (eq. 9), energy E_0 (eq. 13), "
                 "delays t_cav, t_HL, t_bo (eqs. 25-26)", r"v_k", REFERENCE)
KICK_ANGLE = Parameter("kick_angle", u.deg, 10 * u.deg, uniform(5 * u.deg, 15 * u.deg),
                       "theta_k, kick angle to the disk plane: heights s_m, s_m,w (eq. 5), path length in "
                       "E_0 (eq. 13), wedge areas (eq. 20), t_cav (eq. 25)", r"\theta_k", REFERENCE)
WIND_ANGLE = Parameter("wind_opening_angle", u.deg, 45 * u.deg, uniform(15 * u.deg, 75 * u.deg),
                       "theta_w, half-opening angle of the bipolar BH wind: wedge areas, so ejecta volume and "
                       "mass (eqs. 16-20); paper uses 45 deg only", r"\theta_w", REFERENCE)
ETA_IN = Parameter("inflow_efficiency", u.dimensionless_unscaled, 0.1 * u.one, loguniform(0.05 * u.one, 0.5 * u.one),
                   "eta_in, inflow rate onto the remnant in units of the BHL rate (eq. 9): scales E_0 "
                   "(eq. 13) and the wind breakout time t_bo (eq. 26)", r"\eta_\mathrm{in}", REFERENCE)
ETA_W = Parameter("wind_efficiency", u.dimensionless_unscaled, 0.05 * u.one, loguniform(0.01 * u.one, 0.1 * u.one),
                  "eta_w, wind kinetic power L_w = eta_w Mdot_in c^2 (eq. 8): scales E_0 (eq. 13) and "
                  "the wind breakout time t_bo (eq. 26)", r"\eta_\mathrm{w}", REFERENCE)

KAPPA = SIGMA_T_CGS * (1.0 + X_H) / (2.0 * M_U_CGS)      # as jrr24 (X = 0.85, the code's value)
_LEGACY_WINDOW_DAYS = 450.0


def a_max_rg(M):
    """Outer edge of the SG03 disk, eq. A1: 1e4 (M / 1e8 Msun)^{-1/2} R_g."""
    return 1e4 * (M / (1e8 * M_SUN_CGS)) ** -0.5


def _gauss_moments(a, b, h, xp):
    """int_a^b s^n exp(-s^2/2h^2) ds for n = 0, 1, 2: :func:`darkflare.physics.vertical.gaussian_moments`."""
    return vertical.gaussian_moments(a, b, h, xp)


def _poly_integrals(c0, c1, c2, a, b, h, xp):
    """(int p ds, int p exp(-s^2/2h^2) ds) over [a, b] for p = c0 + c1 s + c2 s^2."""
    vol = c0 * (b - a) + c1 * (b**2 - a**2) / 2.0 + c2 * (b**3 - a**3) / 3.0
    i0, i1, i2 = _gauss_moments(a, b, h, xp)
    return vol, c0 * i0 + c1 * i1 + c2 * i2


def ejecta_cgs(M_s, m, R, h, rho_c, cs, v, theta_k, theta_w, eta_in, eta_w, upper=True, xp=NUMPY):
    """Source-frame ejection quantities (eqs. 1-30) as a dict of cgs floats.

    ``ok`` is condition 37 (R_HL < h_d and s_m,w < h_d); elsewhere the numbers
    are finite but meaningless.
    """
    r_cav = R * (m / (3.0 * M_s)) ** (1.0 / 3.0)                                # eq. 1
    R_hl = 2.0 * G_CGS * m / v**2
    ck, sk, tk = xp.cos(theta_k), xp.sin(theta_k), xp.tan(theta_k)
    s_m = tk * r_cav
    s_mw = s_m + sk * R_hl                                                      # eq. 5
    s_Mw, s_M = h, 2.0 * h                                                      # eq. 6, §II A
    ok = (R_hl < h) & (s_mw < h)                                                # eq. 37
    s_m = xp.where(ok, s_m, 0.0)
    s_mw = xp.where(ok, s_mw, 0.5 * h)

    # energy per ejection (eqs. 13-14)
    sigma_e = rho_c * _gauss_moments(s_mw, s_Mw, h, xp)[0]
    GMc2 = (G_CGS * m * C_CGS) ** 2
    E0 = eta_w * eta_in * 2.0 * np.pi * GMc2 / (sk * v * (cs**2 + v**2) ** 1.5) * sigma_e

    # volumes and masses (eqs. 16-20)
    k = xp.tan(theta_w) / tk
    D = s_Mw - s_m
    if upper:
        v1, m1 = _poly_integrals(k * s_m**2, -2.0 * k * s_m, k, s_m, s_Mw, h, xp)          # A+_triangle
        v2, m2 = _poly_integrals(-k * D * (s_Mw + s_m), 2.0 * k * D, 0.0, s_Mw, s_M, h, xp)  # A+
    else:
        v1, m1 = _poly_integrals(k * D * (s_m + s_Mw), -2.0 * k * D, 0.0, -s_M, s_m, h, xp)  # A-
        v2, m2 = _poly_integrals(k * s_Mw**2, -2.0 * k * s_Mw, k, s_m, s_Mw, h, xp)        # A-_triangle
    V0, M0 = v1 + v2, rho_c * (m1 + m2)

    # timeline (eqs. 25-26)
    t_cav = r_cav / (v * ck)
    t_hl = R_hl / v
    # Weaver bubble with wind power L_w = eta_w eta_in 4 pi (G M c)^2 rho(s_m,w) / v^3 (c_s dropped,
    # as eq. 26) expanding into rho_ext = rho(s_m,w) (upper) or rho_c (lower)
    rho_mw = rho_c * xp.exp(-0.5 * (s_mw / h) ** 2)
    L_w = eta_w * eta_in * 4.0 * np.pi * GMc2 * rho_mw / v**3
    if upper:
        t_bo = shells.weaver_time(s_M - s_mw, L_w, rho_mw)
    else:
        t_bo = shells.weaver_time(s_M + s_mw, L_w, rho_c)

    u0 = xp.sqrt(E0 / M0)                                                       # eq. 27
    R0 = (3.0 * V0 / (4.0 * np.pi)) ** (1.0 / 3.0)                              # eq. 23
    T0 = (E0 / (2.0 * A_RAD_CGS * V0)) ** 0.25                                  # eq. 28
    t_d0 = KAPPA * M0 / (B_ARNETT * C_CGS * R0)
    t_h0 = R0 / u0
    return {"ok": ok, "r_cav": r_cav, "R_hl": R_hl, "s_m": s_m, "s_mw": s_mw, "E0": E0, "M0": M0,
            "V0": V0, "R0": R0, "u0": u0, "T0": T0, "t_cav": t_cav, "t_hl": t_hl, "t_bo": t_bo,
            "t0": t_cav + t_hl + t_bo, "t_d0": t_d0, "t_h0": t_h0,
            "t_ph": xp.sqrt(KAPPA * M0 / (B_ARNETT * C_CGS * u0)),             # eq. 30
            "L0": 0.5 * E0 / t_d0}                                              # eq. 32


# ---------------------------------------------------------------------------
# legacy (models/JRR25/JRR_II_model_functions_darc.py), NumPy only
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _legacy_sg03_disk(mass_msun, mdot):
    """``SG03_disc_h5``: a pagn solve with R_max = 1e4 (1e8 Msun / M)^{1/2} R_g, N = 1e4."""
    from ..disk.build_tables import solve_sirko_goodman
    import pagn.constants as ct
    sol = solve_sirko_goodman(mass_msun, mdot, rmax_rg=1e4 * (1e8 / mass_msun) ** 0.5, n_points=1e4)
    rg_cm = ct.G * mass_msun * ct.MSun / ct.c**2 * 1e2
    return sol["r"] * rg_cm, sol["H"], sol["rho"]


def _riemann(f, a, b):
    """The code's left Riemann sums: np.arange(a, b, (b - a)/1e2)."""
    zz = np.arange(a, b, (b - a) / 1e2)
    return np.sum(np.diff(zz) * f(zz[:-1]))


def _legacy_ejecta(p, upper):
    c, G, Msun = _LEG["c"], _LEG["G"], _LEG["Msun"]
    M_s = p["smbh_mass"] / M_SUN_CGS * Msun
    m = p["binary_mass"] / M_SUN_CGS * Msun
    v, th_k, th_w = p["kick_velocity"], p["kick_angle"], p["wind_opening_angle"]
    eta_w, eta_a = p["wind_efficiency"], p["inflow_efficiency"]
    try:
        R_arr, H_arr, rho_arr = _legacy_sg03_disk(float(p["smbh_mass"] / M_SUN_CGS), float(p["eddington_ratio"]))
    except ImportError:
        warnings.warn("pagn is not installed: the legacy jrr25 disk uses the SG03 table instead")
        from ._disk import load_table
        t = load_table()
        lm, ll = np.log10(p["smbh_mass"] / M_SUN_CGS), np.log10(p["eddington_ratio"])
        lr = np.linspace(1, 6, 2001)
        R_arr = 10**lr * G_CGS * p["smbh_mass"] / C_CGS**2
        H_arr, rho_arr = (t.lookup_cgs(n, lm, ll, lr) for n in ("H", "rho"))
    Rg = G * M_s / c**2
    aa = p["radius_rg"] * Rg
    idx = np.nonzero((R_arr[:-1] < aa) & (aa <= R_arr[1:]))[0]
    if idx.size == 0:
        return {"ok": False}
    i = idx[0]
    H = np.sqrt(H_arr[i] * H_arr[i + 1])
    rho0 = np.sqrt(rho_arr[i] * rho_arr[i + 1])
    RHL = 2 * G * m / v**2
    r_cav = aa * (m / M_s) ** (1 / 3) / 3 ** (1 / 3)
    if not (RHL < H and np.tan(th_k) * r_cav / H + np.sin(th_k) * RHL / H < 1.0):
        return {"ok": False}

    rho = lambda z: rho0 * np.exp(-z**2 / 2 / H**2)
    kfac = np.tan(th_w) / np.tan(th_k)
    z_m = np.tan(th_k) * r_cav
    z_mw = z_m + np.sin(th_k) * RHL
    z_Mw, z_M = H, 2 * H
    A_up = lambda z: kfac * (z_Mw - z_m) * (2 * z - z_Mw - z_m)
    A_up_A = lambda z: kfac * (z - z_m) ** 2
    A_dn_A = lambda z: kfac * (z_Mw - z) ** 2
    A_dn = lambda z: kfac * (z_Mw - z_m) * (z_Mw + z_m - 2 * z)
    E0 = eta_w * eta_a * 2.0 * np.pi * (G * m * c) ** 2 / (np.sin(th_k) * v**4) * _riemann(rho, z_mw, z_Mw)
    if upper:
        M0 = _riemann(lambda z: A_up_A(z) * rho(z), z_m, z_Mw) + _riemann(lambda z: A_up(z) * rho(z), z_Mw, z_M)
        V0 = _riemann(A_up_A, z_m, z_Mw) + _riemann(A_up, z_Mw, z_M)
    else:
        M0 = _riemann(lambda z: A_dn(z) * rho(z), -z_M, z_m) + _riemann(lambda z: A_dn_A(z) * rho(z), z_m, z_Mw)
        V0 = _riemann(A_dn, -z_M, z_m) + _riemann(A_dn_A, z_m, z_Mw)
    R0 = (3 / 4 / np.pi * V0) ** (1 / 3)
    CC = v * (250 / 77 * eta_w * eta_a * (G * m * c) ** 2) ** (-1 / 3)
    t_bo = CC * (z_M - z_mw) ** (5 / 3) if upper else CC * (rho0 / rho(z_mw)) ** (1 / 3) * (z_M + z_mw) ** (5 / 3)
    V0s = 4 * np.pi / 3 * R0**3
    T0 = (0.5 * E0 / V0s / _LEG["arad"]) ** 0.25
    u0 = np.sqrt(E0 / M0)
    kk = _LEG["sigmaT"] / (2 / (1 + X_H)) / _LEG["mp"]
    t_max = np.sqrt(M0 * kk / (_LEGACY_BB * c * u0))
    t_h, t_0 = R0 / u0, kk * M0 / (_LEGACY_BB * c * R0)
    return {"ok": True, "H": H, "rho": rho0, "t0": r_cav / np.cos(th_k) / v + RHL / v + t_bo,
            "M0": M0, "E0": E0, "R0": R0, "u0": u0, "T0": T0, "t_max": t_max, "t_g": np.sqrt(2 * t_0 * t_h),
            "L0": 4 * np.pi * _LEGACY_BB * _LEG["arad"] * c / 3 * T0**4 * R0**4 / (kk * M0)}


@register_model
class RodriguezRamirez2025(Model):
    """Disk eruptions driven by the wind of a kicked BBH remnant (Rodriguez-Ramirez et al. 2025).

    Options
    -------
    eruption : ``"upper"`` (default; the ejection on the side the remnant exits)
        or ``"lower"``.  Which one faces the observer is not known a priori.
    disk : ``"sg03"`` (default, the paper's), ``"ss"``, ``"fkr"`` or ``"free"``.
    alpha : viscosity of the ``"ss"`` and ``"fkr"`` disks (0.01, as SG03).
    outer_edge : no flare beyond a_max = 1e4 (M_S/1e8 Msun)^{-1/2} R_g (eq. A1; True).
    onset : ``"emergence"`` (default) or ``"t_max"`` (the paper's eq. 31).
    visibility_ratio : flare/AGN band-flux threshold (0.25, the paper's r_th).
    """

    name = "jrr25"
    reference = REFERENCE

    def __init__(self, eruption="upper", disk="sg03", alpha=0.01, outer_edge=True, onset="emergence",
                 visibility_ratio=0.25):
        if eruption not in ("upper", "lower"):
            raise ValueError("eruption must be 'upper' or 'lower'")
        if onset not in ("emergence", "t_max"):
            raise ValueError("onset must be 'emergence' or 't_max'")
        self.eruption, self.onset = eruption, onset
        self.disk = LocalDisk(disk, alpha=alpha)
        self.outer_edge = bool(outer_edge)
        self.visibility_ratio = float(visibility_ratio)
        self.parameters = (SMBH_MASS, EDDINGTON, BH_MASS, RADIUS, KICK, KICK_ANGLE, WIND_ANGLE, ETA_IN,
                           ETA_W) + self.disk.parameters

    @property
    def upper(self):
        return self.eruption == "upper"

    # -- physics ----------------------------------------------------------------
    def ejecta(self, p, legacy=False, xp=NUMPY):
        """Disk state and ejection quantities (dict of cgs floats) for parameters ``p``."""
        if legacy:
            return _legacy_ejecta(p, self.upper)
        d = self.disk.state_cgs(p, xp)
        e = ejecta_cgs(p["smbh_mass"], p["binary_mass"], d["R"], d["H"], d["rho"], d["cs"],
                       p["kick_velocity"], p["kick_angle"], p["wind_opening_angle"],
                       p["inflow_efficiency"], p["wind_efficiency"], self.upper, xp)
        if self.outer_edge:
            e["ok"] = e["ok"] & (p["radius_rg"] <= a_max_rg(p["smbh_mass"]))
        return {**d, **e}

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        e = self.ejecta(p, legacy, xp)
        if legacy:
            return self._legacy_photosphere(t_rest, e)
        te = t_rest - e["t0"]
        s = te - e["t_ph"] if self.onset == "t_max" else te
        on = e["ok"] & (s >= 0.0)
        s = xp.where(on, s, 0.0)
        ok = e["ok"]
        log_L = lightcurves.log_arnett(s, xp.where(ok, e["L0"], 1.0), e["t_d0"], e["t_h0"], xp)
        R = xp.where(ok, e["R0"] + e["u0"] * xp.where(on, te, 0.0), 1.0)
        log_T = 0.25 * (log_L - xp.log(4.0 * np.pi * R**2 * SIGMA_SB_CGS))                 # eq. 33
        on = on & (log_T > 0.0)            # below 1 K the flux is nil; keeps JAX gradients finite
        T = xp.exp(xp.where(on, log_T, 0.0))
        return xp.where(on, T, 0.0), xp.where(on, R, 0.0)

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=NUMPY):
        if legacy:      # template read at the rest frequency, multiplied log, step function
            nu_rest = bands.nu * (1.0 + z)
            fnu = legacy_ho08_nulnu(nu_rest, p) / bands.nu / (4 * np.pi * dl**2)
            return np.sum(bands.weights * fnu, axis=-1)
        return super().agn_band_fnu_cgs(bands, p, z, dl, legacy, xp)

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        return ho08_fnu_cgs(nu_obs, p["smbh_mass"], p["eddington_ratio"], z, dl, xp)

    # -- legacy ----------------------------------------------------------------------
    @staticmethod
    def _legacy_photosphere(t_rest, e):
        """Flare sampled from t_max to t_max + 2.5 t_g after t_0 (shifted Arnett)."""
        zero = np.zeros_like(t_rest)
        if not e["ok"]:
            return zero, zero
        tc = t_rest - e["t0"]
        s = tc - e["t_max"]
        on = (s >= -1e-9 * e["t_max"]) & (s < 2.5 * e["t_g"] * (1 - 1e-9))
        L = e["L0"] * np.exp(-(s**2 / e["t_g"] ** 2 + 2 * e["R0"] / e["u0"] * s / e["t_g"] ** 2))
        R = e["R0"] + e["u0"] * tc
        T = (L / (4 * np.pi * R**2 * _LEG["sigmaSB"])) ** 0.25
        return np.where(on, T, 0.0), np.where(on, R, 0.0)

    def _evaluate_cgs(self, t_obs_s, bands, p, dl, legacy, xp=NUMPY):
        if not legacy:
            return super()._evaluate_cgs(t_obs_s, bands, p, dl, legacy, xp)
        z = p["redshift"]
        T, R, flare, agn, _ = super()._evaluate_cgs(t_obs_s, bands, p, dl, True, xp)
        e = _legacy_ejecta(p, self.upper)
        # no flux-ratio cut; the whole flare is dropped if its AGN-only point at
        # 0.99 t_max comes after 450 days
        in_window = e["ok"] and (e["t0"] + 0.99 * e["t_max"]) * (1 + z) / DAY_CGS <= _LEGACY_WINDOW_DAYS
        return T, R, flare, agn, (R > 0) & in_window
