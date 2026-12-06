"""Rodriguez-Ramirez et al. (2024): the emerging jet cocoon of a kicked BBH remnant.

A BBH merges above the AGN disk; the kicked remnant falls into the disk,
accretes (Bondi-Hoyle-Lyttleton), launches jets roughly parallel to the disk
plane, and one jet cocoon emerges on the observer's side.  The emerging
cocoon is treated as a freely expanding, radiation-dominated sphere that
cools by photon diffusion (Arnett 1980).

Source-frame chain (eq. numbers of the paper):

* entry and jet formation (eqs. 1-3): t_ent = (z0 - h_d)/(v_k cos theta_k),
  t_j = f_beta R_HL / v_k, R_HL = 2 G M / v_k^2, f_beta = 2; a cocoon forms
  only if h_d > f_beta R_HL (eq. 4);
* jet power (eqs. 7-8): L_j = Mdot c^2, Mdot = f_acc 4 pi rho (G M)^2 /
  (c_s^2 + v_k^2)^{3/2}, f_acc = 0.1;
* cocoon growth (eqs. 11-14, Bromberg et al. 2011, collimated jet): with
  B = A (L_j / (rho theta0^4 c^5))^{2/5}, A = 0.7,
  z_H = 5 c B^{5/4} (x^3/3 - x + arctan x), x = (t^{2/5} / B^{1/2})^{1/2},
  r_c = (5/6) c theta0 B^{1/2} t^{3/5};
* breakout time t_c (eq. 10): r_c cos theta_k + z_H sin theta_k
  + v_k t cos theta_k = 2 h_d - f_beta R_HL cos theta_k (the left side of
  eq. 10 simplified), solved by bisection plus a Newton step;
* cocoon mass, volume and energy (eqs. 5-6, 9): M_0 = rho pi r_c^2 z_H,
  E_0 = L_j (2 h_d/(v_k cos theta_k) - f_beta R_HL/v_k);
* expanding sphere (eqs. 16-22): R_0 = (3 V_0 / 4 pi)^{1/3}, u_0 =
  (2 E_k / M_0)^{1/2}, a T_0^4 V_0 = E_th, E_k = E_th = E_0/2,
  kappa = sigma_T (1+X)/(2 m_u), X = 0.85, b = 4 pi^3 / 9;
* light curve (eq. 23 with t_d,0 = kappa M_0/(b c R_0), t_h,0 = R_0/u_0):
  L = (E_th / t_d,0) exp(-s^2/(2 t_d,0 t_h,0) - s/t_d,0), R = R_0 + u_0 t_e,
  T_eff from L = 4 pi R^2 sigma T^4 (eq. 24), where t_e is the time since
  the cocoon emerges, t_emerge = t_ent + t_j + t_c.

``onset="emergence"`` (default) takes s = t_e: the unshifted Arnett (1980)
cooling sphere, peaking when the cocoon emerges.  ``onset="t_max"`` is the
paper as printed (§3.3, eq. 23): nothing before t_max = (kappa M_0 /
(b c u_0))^{1/2} (eq. 22), then s = t_e - t_max, so the flare jumps to its
peak at t_max.

The quiescent AGN is the Ho (2008) average quasar SED (L/L_Edd = 0.1-1),
scaled so that nu L_nu(4400 A) = f_n of eq. 28 with f_c = 3.  The flare
counts as visible above ``visibility_ratio`` (default 0.5, the paper's
|Delta m| ~ 0.5 mag criterion, §4) of the AGN band flux.

``legacy=True`` reproduces ``models/JRR24/S231206cc_JUAN_onecocoon_model.py``.
"""

from pathlib import Path

import numpy as np
import astropy.units as u

from ..agn import eddington_luminosity_cgs
from ..backend import NUMPY
from ..constants import A_RAD_CGS, C_CGS, DAY_CGS, G_CGS, M_SUN_CGS, SIGMA_SB_CGS, SIGMA_T_CGS
from ..disk.shakura_sunyaev import fkr_outer_cgs
from ..physics import accretion, jets, lightcurves
from ._disk import LocalDisk, MDOT_EDD_PER_MSUN_CGS
from .base import S231206CC, Model, Parameter, fixed, register_model, uniform, loguniform

REFERENCE = "Rodriguez-Ramirez et al. 2024, MNRAS 527, 6076"

SMBH_MASS = Parameter("smbh_mass", u.Msun, 5e6 * u.Msun, loguniform(1e6 * u.Msun, 1e9 * u.Msun, S231206CC),
                      "Supermassive black hole mass (paper: 5e6-5e7)", r"M_\mathrm{s}", REFERENCE)
EDDINGTON = Parameter("eddington_ratio", u.dimensionless_unscaled, 0.05 * u.one, fixed(0.05 * u.one, S231206CC),
                      "SMBH accretion rate in units of 1.39e18 (M_s/Msun) g/s", r"\dot m", REFERENCE)
BH_MASS = Parameter("binary_mass", u.Msun, 100 * u.Msun, loguniform(20 * u.Msun, 160 * u.Msun, S231206CC),
                    "Mass of the merger remnant M_bullet", r"M_\bullet", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 5e3 * u.one, loguniform(300 * u.one, 6e4 * u.one, S231206CC),
                   "Merger radius a in units of G M_s / c^2", r"a/R_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 800 * u.km / u.s,
                 loguniform(100 * u.km / u.s, 1000 * u.km / u.s, S231206CC), "GW recoil kick velocity", r"v_k",
                 REFERENCE)
HEIGHT = Parameter("merger_height", u.dimensionless_unscaled, 5 * u.one, loguniform(1 * u.one, 100 * u.one),
                   "Height of the merger above the mid-plane, z0 / h_d", r"z_0/h_d", REFERENCE)
KICK_ANGLE = Parameter("kick_angle", u.deg, 8 * u.deg, uniform(1 * u.deg, 12 * u.deg, S231206CC),
                       "Angle between the kick and the disk normal", r"\theta_k", REFERENCE)
THETA0 = Parameter("jet_opening_angle", u.deg, 12 * u.deg, fixed(12 * u.deg, S231206CC),
                   "Opening angle of the jet at its base", r"\theta_0", REFERENCE)

F_BETA = 2.0                     # jet formation time in units of R_HL / v_k (§2, Kaaz et al. 2023)
F_ACC = 0.1                      # accretion rate in units of the BHL rate (eq. 8)
A_BROMBERG = 0.7                 # Bromberg et al. (2011), uniform medium (eq. 14)
ALPHA_K = 0.5                    # kinetic fraction of E_0 (eq. 16)
X_H = 0.85                       # hydrogen mass fraction (§2.2)
M_U_CGS = float((1.0 * u.u).to_value(u.g))
KAPPA = SIGMA_T_CGS * (1.0 + X_H) / (2.0 * M_U_CGS)      # sigma_T / (mu_e m_u), 0.373 cm^2/g
B_ARNETT = 4.0 * np.pi**3 / 9.0
F_C_AGN = 3.0                    # bolometric correction in eq. 28
LAMBDA_REF_CM = 4400e-8
N_BISECT = 64

_HO_SED = np.genfromtxt(Path(__file__).resolve().parents[1] / "data" / "ho2008_sed_lledd_0.1-1.csv",
                        delimiter=",")
HO_LOG_NU, HO_LOG_NULNU = _HO_SED[:, 0].copy(), _HO_SED[:, 1].copy()

# original code: rounded constants (models/JRR24/constants.py) and fixed choices
_LEG = dict(c=2.9999e10, G=6.672e-8, Msun=2e33, sigmaT=6.65e-25, mp=1.6726e-24, arad=7.5657e-15,
            sigmaSB=5.67e-5, day=86400.0)
_LEGACY_ALPHA, _LEGACY_ZZ0, _LEGACY_BB, _LEGACY_WINDOW_DAYS = 0.3, 5.0, 13.8, 400.0


def _cocoon_height_cgs(t, B, xp):
    """z_H = c int_0^t beta_H dt (eqs. 11-12): :func:`darkflare.physics.jets.head_height`."""
    return jets.head_height(t, B, xp)


def _cocoon_radius_cgs(t, B, theta0):
    """r_c = c int_0^t beta_c dt (eqs. 11, 13): :func:`darkflare.physics.jets.cocoon_radius`."""
    return jets.cocoon_radius(t, B, theta0)


def cocoon_cgs(m, v, theta_k, theta0, z0_over_h, H, rho, cs, xp=NUMPY):
    """Source-frame cocoon and expanding-sphere quantities (eqs. 1-23) as a dict of cgs floats.

    ``ok`` is the cocoon condition h_d > f_beta R_HL (eq. 4); elsewhere the
    numbers are finite but meaningless.
    """
    ck, sk = xp.cos(theta_k), xp.sin(theta_k)
    R_hl = 2.0 * G_CGS * m / v**2                                          # eq. 3
    ok = H > F_BETA * R_hl                                                 # eq. 4
    t_ent = xp.maximum(z0_over_h - 1.0, 0.0) * H / (v * ck)                # eq. 1
    t_j = F_BETA * R_hl / v                                                # eq. 2
    mdot = F_ACC * accretion.bhl_rate(m, rho, v, cs, xp)                  # eq. 8
    L_j = accretion.jet_power(1.0, mdot)                                   # eq. 7
    B = A_BROMBERG * (L_j / (rho * theta0**4 * C_CGS**5)) ** 0.4          # eq. 14, units s^{4/5}

    # eq. 10: the cocoon top reaches the far disk surface
    target = xp.where(ok, 2.0 * H - F_BETA * R_hl * ck, H)

    def excess(t):
        return (_cocoon_radius_cgs(t, B, theta0) * ck + _cocoon_height_cgs(t, B, xp) * sk
                + v * ck * t - target)

    lo = xp.log(1e-3 + 0.0 * target)
    hi = xp.log(target / (v * ck))                     # excess(hi) >= 0
    for _ in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        above = excess(xp.exp(mid)) > 0
        lo, hi = xp.where(above, lo, mid), xp.where(above, mid, hi)
    t_c = xp.stop_gradient(xp.exp(0.5 * (lo + hi)))
    for _ in range(2):                                 # Newton: implicit-function derivative
        beta_c = theta0 / 2.0 * B**0.5 * t_c**-0.4
        beta_h = 1.0 / (1.0 + t_c**0.4 / B**0.5)
        t_c = t_c - excess(t_c) / (C_CGS * (beta_c * ck + beta_h * sk) + v * ck)

    r_c = _cocoon_radius_cgs(t_c, B, theta0)
    z_h = _cocoon_height_cgs(t_c, B, xp)
    V0 = np.pi * r_c**2 * z_h
    M0 = rho * V0                                                          # eq. 9
    t_bh = xp.where(ok, 2.0 * H / (v * ck) - t_j, 2.0 * H / (v * ck))     # eq. 6 (> 0 when ok)
    E0 = L_j * t_bh                                                        # eq. 5
    E_th = (1.0 - ALPHA_K) * E0                                            # eqs. 16-17
    u0 = xp.sqrt(2.0 * ALPHA_K * E0 / M0)                                  # eq. 20
    R0 = (3.0 * V0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    T0 = (E_th / (A_RAD_CGS * V0)) ** 0.25                                 # eqs. 18-19
    t_d0 = KAPPA * M0 / (B_ARNETT * C_CGS * R0)                            # eq. 21
    t_h0 = R0 / u0
    return {"ok": ok, "R_hl": R_hl, "t_ent": t_ent, "t_j": t_j, "t_c": t_c,
            "t_emerge": t_ent + t_j + t_c, "mdot": mdot, "L_jet": L_j, "B": B,
            "L_tilde_c": B * t_c**-0.8, "r_c": r_c, "z_h": z_h, "M0": M0, "V0": V0, "E0": E0,
            "E_th": E_th, "u0": u0, "R0": R0, "T0": T0, "t_d0": t_d0, "t_h0": t_h0,
            "t_max": xp.sqrt(KAPPA * M0 / (B_ARNETT * C_CGS * u0)),       # eq. 22
            "L0": E_th / t_d0}


def ho08_log_nulnu(log_nu_rest, M, mdot, xp=NUMPY):
    """log10 nu L_nu [erg/s] of the AGN at rest-frame log10 nu (eq. 28, Ho 2008 template).

    nu L_nu(4400 A) = f_n = 1e44 erg/s (M/1e8 Msun) (Mdot c^2/L_Edd) (10/f_c),
    Mdot = mdot 1.39e18 (M/Msun) g/s, f_c = 3.
    """
    edd = mdot * MDOT_EDD_PER_MSUN_CGS * (M / M_SUN_CGS) * C_CGS**2 / eddington_luminosity_cgs(M)
    f_n = 1e44 * (M / (1e8 * M_SUN_CGS)) * edd * (10.0 / F_C_AGN)
    ref = np.interp(np.log10(C_CGS / LAMBDA_REF_CM), HO_LOG_NU, HO_LOG_NULNU)
    return xp.interp(log_nu_rest, HO_LOG_NU, HO_LOG_NULNU) + xp.log10(f_n) - ref


# ---------------------------------------------------------------------------
# legacy (models/JRR24/S231206cc_JUAN_onecocoon_model.py), NumPy only
# ---------------------------------------------------------------------------
def _legacy_cocoon(p):
    """``calcCloud0`` and the set-up in ``CalcFluxes_juanpublished``, rounded constants included."""
    c, G, Msun = _LEG["c"], _LEG["G"], _LEG["Msun"]
    Ms = p["smbh_mass"] / M_SUN_CGS * Msun
    m = p["binary_mass"] / M_SUN_CGS * Msun
    v = p["kick_velocity"]
    th_k, th_0 = p["kick_angle"], p["jet_opening_angle"]
    Rg = G * Ms / c**2
    dotM = p["eddington_ratio"] * 1.39e18 * (Ms / Msun)
    H, rho = fkr_outer_cgs(p["smbh_mass"], dotM, p["radius_rg"] * Rg, _LEGACY_ALPHA, 6 * Rg)   # m1 in Msun
    RHL = 2 * G * m / v**2
    tHL = RHL / v
    ok = H > F_BETA * RHL
    Lj = F_ACC * 4 * np.pi * rho * (G * m) ** 2 / v**3 * c**2             # no c_s
    B = A_BROMBERG * (Lj / (rho * th_0**4 * c**5)) ** 0.4

    def zH(t):
        return c * ((5 / 3) * B**0.5 * t**0.6 - 5 * B * t**0.2 + 5 * B**1.25 * np.arctan(t**0.2 / B**0.25))

    def rc(t):
        return c * th_0 / 2 * B**0.5 * (5 / 3) * t**0.6

    At = np.arange(0.0, 1.2, 0.0005) * (2 * H / (c * th_0 * B**0.5)) ** (5 / 3)
    FAt = 2 * H - (rc(At) / np.cos(th_k) + np.sin(th_k) * (zH(At) - np.tan(th_k) * rc(At))
                   + np.cos(th_k) * v * At + np.cos(th_k) * F_BETA * RHL)
    cross = np.nonzero(FAt[:-1] * FAt[1:] < 0)[0]
    if not ok or cross.size == 0:
        return {"ok": False}
    i = cross[0]
    t_jin = 0.5 * (At[i] + At[i + 1])
    Vc = np.pi * rc(t_jin) ** 2 * zH(t_jin)
    M0 = rho * Vc
    E0 = Lj * (2 * H / (v * np.cos(th_k)) - F_BETA * RHL / v)
    R0 = (3 / 4 / np.pi * Vc) ** (1 / 3)
    V0 = 4 * np.pi / 3 * R0**3
    T0 = ((1 - ALPHA_K) * E0 / V0 / _LEG["arad"]) ** 0.25
    v0 = np.sqrt(2 * ALPHA_K * E0 / M0)
    kk = _LEG["sigmaT"] / (2 / (1 + X_H)) / _LEG["mp"]
    t_max = np.sqrt(M0 * kk / (_LEGACY_BB * c * v0))
    t_h, t_0 = R0 / v0, kk * M0 / (_LEGACY_BB * c * R0)
    t_ent = (_LEGACY_ZZ0 * H - H) / (v * np.cos(th_k))
    return {"ok": True, "H": H, "rho": rho, "t_emerge": t_ent + F_BETA * tHL + t_jin, "t_c": t_jin,
            "M0": M0, "E0": E0, "R0": R0, "T0": T0, "u0": v0, "t_max": t_max, "t_g": np.sqrt(2 * t_0 * t_h),
            "L0": 4 * np.pi * _LEGACY_BB * _LEG["arad"] * c / 3 * T0**4 * R0**4 / (kk * M0)}


def ho08_fnu_cgs(nu_obs, M, mdot, z, dl, xp=NUMPY):
    """Observed f_nu [erg/s/cm^2/Hz] of the eq. 28 AGN at observed frequencies (any shape):
    f_nu = (1+z) L_nu(nu (1+z)) / (4 pi D_L^2).  Zero outside the template
    (rest 10^9.4-10^15.6 Hz, i.e. radio to 750 A); the X-ray corona is added by the base class."""
    nu_rest = xp.asarray(nu_obs) * (1.0 + z)
    lnu = xp.log10(nu_rest)
    inside = (lnu >= HO_LOG_NU[0]) & (lnu <= HO_LOG_NU[-1])
    log_nulnu = ho08_log_nulnu(xp.where(inside, lnu, HO_LOG_NU[0]), M, mdot, xp)
    return xp.where(inside, (1.0 + z) * 10.0**log_nulnu / nu_rest / (4.0 * np.pi * dl**2), 0.0)


def ho08_band_fnu_cgs(bands, M, mdot, z, dl, xp=NUMPY):
    """Band-averaged :func:`ho08_fnu_cgs`, per distinct band."""
    return xp.sum(bands.weights * ho08_fnu_cgs(bands.nu, M, mdot, z, dl, xp), axis=-1)


def legacy_ho08_nulnu(nu, p):
    """``nuLnu_AGN_emp`` of the original JRR code: log nu L_nu multiplied (not shifted) to
    the eq. 28 level, evaluated at ``nu`` as the geometric mean of the bracketing points."""
    c = _LEG["c"]
    i_ref = np.abs(HO_LOG_NU - np.log10(c / (4400e-8))).argmin()
    M8 = p["smbh_mass"] / (1e8 * M_SUN_CGS)
    lum_base = np.log10(1e44 * M8 * (p["eddington_ratio"] / 0.1) * (F_C_AGN / 10) ** -1)
    y = HO_LOG_NULNU * (lum_base / HO_LOG_NULNU[i_ref])
    j = np.clip(np.searchsorted(10**HO_LOG_NU, nu, side="left") - 1, 0, HO_LOG_NU.size - 2)
    return 10 ** (0.5 * (y[j] + y[j + 1]))


def _legacy_agn_fnu(nu_obs, p, dl_comoving):
    """JRR24 code: template read at the observed frequency, comoving distance."""
    return legacy_ho08_nulnu(nu_obs, p) / nu_obs / (4 * np.pi * dl_comoving**2)


@register_model
class RodriguezRamirez2024(Model):
    """Emerging jet cocoon of a kicked BBH remnant (Rodriguez-Ramirez et al. 2024).

    Options
    -------
    disk : ``"sg03"`` (default), ``"fkr"`` (gas-pressure/Kramers Shakura-Sunyaev
        zone with viscosity ``alpha``, the paper's code), ``"ss"`` (three-zone)
        or ``"free"`` (``aspect_ratio`` and ``density`` parameters).
    alpha : viscosity of the ``"fkr"`` and ``"ss"`` disks (0.3, as in the paper's code).
    onset : ``"emergence"`` (default; Arnett cooling from the moment the
        cocoon emerges) or ``"t_max"`` (the paper's eq. 23: flare appears at t_max).
    visibility_ratio : flare/AGN band-flux threshold (0.5, the paper's §4 criterion).
    """

    name = "jrr24"
    reference = REFERENCE

    def __init__(self, disk="sg03", alpha=0.3, onset="emergence", visibility_ratio=0.5):
        if onset not in ("emergence", "t_max"):
            raise ValueError("onset must be 'emergence' or 't_max'")
        self.disk = LocalDisk(disk, alpha=alpha)
        self.onset = onset
        self.visibility_ratio = float(visibility_ratio)
        self.parameters = (SMBH_MASS, EDDINGTON, BH_MASS, RADIUS, KICK, HEIGHT, KICK_ANGLE, THETA0) \
            + self.disk.parameters

    # -- physics ----------------------------------------------------------------
    def cocoon(self, p, legacy=False, xp=NUMPY):
        """Disk state and cocoon quantities (dict of cgs floats) for parameters ``p``."""
        if legacy:
            return _legacy_cocoon(p)
        d = self.disk.state_cgs(p, xp)
        s = cocoon_cgs(p["binary_mass"], p["kick_velocity"], p["kick_angle"], p["jet_opening_angle"],
                       p["merger_height"], d["H"], d["rho"], d["cs"], xp)
        return {**d, **s}

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        c = self.cocoon(p, legacy, xp)
        if legacy:
            return self._legacy_photosphere(t_rest, c)
        te = t_rest - c["t_emerge"]
        s = te - c["t_max"] if self.onset == "t_max" else te
        on = c["ok"] & (s >= 0.0)
        s = xp.where(on, s, 0.0)
        log_L = lightcurves.log_arnett(s, c["L0"], c["t_d0"], c["t_h0"], xp)                   # eq. 23
        R = c["R0"] + c["u0"] * xp.where(on, te, 0.0)
        log_T = 0.25 * (log_L - xp.log(4.0 * np.pi * R**2 * SIGMA_SB_CGS))                      # eq. 24
        on = on & (log_T > 0.0)            # below 1 K the flux is nil; keeps JAX gradients finite
        T = xp.exp(xp.where(on, log_T, 0.0))
        return xp.where(on, T, 0.0), xp.where(on, R, 0.0)

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=NUMPY):
        if legacy:
            return np.sum(bands.weights * _legacy_agn_fnu(bands.nu, p, dl), axis=-1)
        return super().agn_band_fnu_cgs(bands, p, z, dl, legacy, xp)

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        return ho08_fnu_cgs(nu_obs, p["smbh_mass"], p["eddington_ratio"], z, dl, xp)

    # -- legacy ----------------------------------------------------------------------
    @staticmethod
    def _legacy_photosphere(t_rest, c):
        """Flare sampled from t_max to t_max + 2.3 t_g after emergence (shifted Arnett)."""
        zero = np.zeros_like(t_rest)
        if not c["ok"]:
            return zero, zero
        tc = t_rest - c["t_emerge"]
        s = tc - c["t_max"]
        on = (s >= -1e-9 * c["t_max"]) & (s < 2.3 * c["t_g"] * (1 - 1e-9))
        L = c["L0"] * np.exp(-(s**2 / c["t_g"] ** 2 + 2 * c["R0"] / c["u0"] * s / c["t_g"] ** 2))
        R = c["R0"] + c["u0"] * tc
        T = (L / (4 * np.pi * R**2 * _LEG["sigmaSB"])) ** 0.25
        return np.where(on, T, 0.0), np.where(on, R, 0.0)

    def _evaluate_cgs(self, t_obs_s, bands, p, dl, legacy, xp=NUMPY):
        if not legacy:
            return super()._evaluate_cgs(t_obs_s, bands, p, dl, legacy, xp)
        z = p["redshift"]
        # the original code uses the comoving distance as D_L; z0/h_d is fixed at 5
        p = {**p, "merger_height": _LEGACY_ZZ0}
        T, R, flare, agn, _ = super()._evaluate_cgs(t_obs_s, bands, p, dl / (1.0 + z), True, xp)
        c = _legacy_cocoon(p)
        # no flux-ratio cut; the whole flare is dropped if it starts after 400 days
        # (the original code tests the time of its AGN-only point at 0.5 t_max)
        in_window = c["ok"] and (c["t_emerge"] + 0.5 * c["t_max"]) * (1 + z) / DAY_CGS <= _LEGACY_WINDOW_DAYS
        visible = (R > 0) & in_window
        return T, R, flare, agn, visible
