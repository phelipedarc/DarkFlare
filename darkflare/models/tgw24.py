"""Tagawa et al. (2024): breakout and shock-cooling emission of a jet cocoon.

At merger the remnant's jet is reoriented and drills through the AGN disk; the
shocked gas (cocoon) breaks out and expands.  The paper solves its equations
inversely (from the observed flare to the disk); this module runs them
forward, from the disk at the merger radius to the light curve.

Source-frame chain (eq. numbers of the paper):

* capture rate (eq. 1) mdot = f_c r_h rho r_Hill H Omega, r_h = min(r_Hill, H)
  (using the paper's r_w (c_s^2 + v_sh^2)^{1/2} ~ r_Hill H Omega);
* jet power (eq. 2) L_j = f_jet/BHL * mdot/f_c * c^2, f_jet/BHL = f_c f_acc eta_j;
* jet head (eqs. 3-4): beta_h^5 = L_j / (rho t_break^2 theta0^4 c^5) with
  t_break = (3/5) H f_corr / (beta_FS c), beta_FS = (7/6) beta_h, solved in
  closed form; cocoon beta_c = beta_h theta0, v_ej = beta_c c;
* cocoon (eqs. 5-11): m_BO = 2 pi H^3 f_corr^3 theta0^2 rho,
  e_BO = m_BO v_ej^2 / 2, t_diff = (kappa m_BO / 4 pi c v_ej)^{1/2},
  R_diff = v_ej t_diff, R_BO = (m_BO / 4 pi rho)^{1/3},
  L_SC = e_BO R_BO / (t_diff R_diff);
* temperatures (eqs. 15-16, 25): T_BB = (L_SC tau_ej / 4 pi R_diff^2 c a)^{1/4}
  with tau_ej = c/v_ej; T_BB,0 = (7 rho beta_c^2 c^2 / 2a)^{1/4};
* evolution (eqs. 23-24), t' = t - t_break:
  plateau L_0 = e_BO/t_dyn, T_BB,0 until t_pl = 1/(beta_c^2 c kappa rho);
  planar L ~ t'^{-4/3}, T ~ t'^{-(2/3)(9n+5)/(17n+9)} until t_sph = R_BO/v_ej;
  spherical L, T power laws until t_diff, with n and n_T fixed by continuity
  at t_diff (§2.4); then L = L_SC exp(-(t'^2/t_diff^2 - 1)/2) and
  T = T_BB (t'/t_diff)^{-1/2} (eq. 24 as printed is singular at t_diff; this
  form is continuous and follows Fig. 3b).

The formulas continue after the ejecta become optically thin
(t' = t_diff / sqrt(beta_c)), where the paper's model formally ends.  The
photosphere radius follows from L = 4 pi R^2 sigma T^4.  The quiescent AGN is a
face-on Shakura-Sunyaev disk (6 to 1e4 r_g); the flare counts as visible above
``visibility_ratio`` (default 10 %, the Graham et al. 2023 amplitude cut) of
the AGN band flux.

``legacy=True`` reproduces ``models/tagawa24/TGW24_Model.py``.
"""

import numpy as np
import astropy.units as u

from ..agn import ss_disk_temperature, thin_disk_fnu_cgs
from ..backend import NUMPY
from ..constants import A_RAD_CGS, C_CGS, DAY_CGS, G_CGS, M_SUN_CGS, PC_CGS, SIGMA_SB_CGS, YEAR_CGS
from ..photometry import blackbody_band_fnu_cgs, blackbody_fnu_obs_cgs, stack_bands
from ._disk import LocalDisk
from .base import S231206CC, Model, Parameter, Prior, fixed, register_model, uniform, loguniform
from .mck19 import EDDINGTON

REFERENCE = "Tagawa et al. 2024, arXiv:2310.18392"

SMBH_MASS = Parameter("smbh_mass", u.Msun, 1e8 * u.Msun, loguniform(1e6 * u.Msun, 1e9 * u.Msun, S231206CC),
                      "Supermassive black hole mass", r"M_\mathrm{SMBH}", REFERENCE)
BH_MASS = Parameter("binary_mass", u.Msun, 100 * u.Msun, uniform(20 * u.Msun, 160 * u.Msun, S231206CC),
                    "Mass of the merger remnant m_BH", r"m_\mathrm{BH}", REFERENCE)
#: The S231206cc prior on the merger radius is log-uniform in parsecs, 1e-3 to 1 pc,
#: which is not a box in R/r_g; the box below is its envelope over the SMBH-mass
#: prior (1e-3 pc at 1e9 Msun to 1 pc at 1e6 Msun).  Samplers that want the
#: paper's prior draw R from ``RADIUS_PC_PRIOR`` and convert with the SMBH mass.
RADIUS_PC_PRIOR = loguniform(1e-3 * u.pc, 1 * u.pc, S231206CC)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 5e3 * u.one,
                   loguniform(20 * u.one, 2.1e7 * u.one, S231206CC + "; envelope of 1e-3 to 1 pc"),
                   "Merger radius in units of G M_SMBH / c^2", r"R_\mathrm{BH}/r_g", REFERENCE)
JET_FACTOR = Parameter("jet_bhl_factor", u.dimensionless_unscaled, 30 * u.one,
                       loguniform(1 * u.one, 300 * u.one),
                       "f_jet/BHL = f_c f_acc eta_j, jet power over the capture rate times c^2",
                       r"f_\mathrm{jet/BHL}", REFERENCE)
F_CORR = Parameter("delay_correction", u.dimensionless_unscaled, 3 * u.one,
                   uniform(1 * u.one, 1 / np.radians(12.0) * u.one, "1 to 1/theta0 at theta0 = 12 deg"),
                   "f_corr, path-length correction for jet inclination and cavity (1 to 1/theta0)",
                   r"f_\mathrm{corr}", REFERENCE)
THETA0 = Parameter("jet_opening_angle", u.rad, np.radians(12.0) * u.rad, fixed(np.radians(12.0) * u.rad, S231206CC),
                   "Opening angle of the injected jet", r"\theta_0", REFERENCE)

KAPPA_EJ = 0.4          # cm^2/g, Thomson opacity of the ejecta (§2.2.1)
#: Time windows of the one cocoon light curve (not separate emitters): the breakout
#: plateau and planar phase (t' < max(t_pl, t_sph); soft X-ray/EUV) and the spherical
#: and shock-cooling phases after it (optical/UV).
COMPONENTS = ("breakout", "shock_cooling")
F_C = 10.0              # capture-rate normalisation (Tanigawa & Watanabe 2002)

# original code: n, n_T hard-coded; f_jet/BHL = f_c f_acc eta_j = 10 * 0.5 * 0.49
_LEGACY_N, _LEGACY_NT, _LEGACY_FJET, _LEGACY_FCORR = -0.038, -0.338, 2.45, 3.0
_LEGACY_Z_WINDOW_DAYS = 400.0


def _safe_log_ratio(a, b, xp):
    return xp.log(xp.maximum(a, 1e-300) / xp.maximum(b, 1e-300))


def cocoon_cgs(M, m, R, H, rho, fjet, fcorr, theta0, xp=NUMPY, kappa=KAPPA_EJ, capture="general"):
    """Source-frame cocoon quantities (eqs. 1-16, 25) as a dict of cgs floats."""
    Omega = xp.sqrt(G_CGS * M / R**3)
    r_hill = R * (m / (3.0 * M)) ** (1.0 / 3.0)
    if capture == "general":
        mdot_geo = xp.minimum(r_hill, H) * rho * r_hill * H * Omega          # eq. 1 / f_c
    else:   # eq. 1, normalised second line (assumes r_Hill < H), divided by f_c
        mdot_geo = 3e-4 * M_SUN_CGS / YEAR_CGS / F_C * (H / (0.003 * PC_CGS)) * (R / PC_CGS) ** 0.5 \
            * (rho / 4e-17) * (m / (10 * M_SUN_CGS)) ** (2 / 3) * (M / (1e6 * M_SUN_CGS)) ** (-1 / 6)
    L_j = fjet * mdot_geo * C_CGS**2                                        # eq. 2
    path = (3.0 / 5.0) * (6.0 / 7.0) * H * fcorr / C_CGS                    # t_break * beta_h
    beta_h = (L_j / (rho * theta0**4 * C_CGS**5 * path**2)) ** (1.0 / 3.0)  # eqs. 3-4
    v = beta_h * theta0 * C_CGS
    m_bo = 2.0 * np.pi * H**3 * fcorr**3 * theta0**2 * rho                  # eq. 6
    e_bo = 0.5 * m_bo * v**2                                                # eq. 5
    t_diff = xp.sqrt(kappa * m_bo / (4.0 * np.pi * C_CGS * v))              # eq. 9
    R_diff = v * t_diff
    R_bo = (m_bo / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    L_sc = e_bo * R_bo / (t_diff * R_diff)                                  # eq. 11
    T_bb = (L_sc * (C_CGS / v) / (4.0 * np.pi * R_diff**2 * C_CGS * A_RAD_CGS)) ** 0.25   # eqs. 15-16
    T_bb0 = (7.0 * rho * v**2 / (2.0 * A_RAD_CGS)) ** 0.25                 # eq. 25
    return {"mdot_bhl": F_C * mdot_geo, "L_jet": L_j, "beta_h": beta_h, "beta_c": v / C_CGS,
            "v_ej": v, "t_break": path / beta_h, "m_bo": m_bo, "e_bo": e_bo, "t_diff": t_diff,
            "R_diff": R_diff, "R_bo": R_bo, "L_sc": L_sc, "T_bb": T_bb, "T_bb0": T_bb0,
            "t_pl": 1.0 / ((v / C_CGS) ** 2 * C_CGS * kappa * rho), "t_sph": R_bo / v,
            "t_dyn": H / v, "L_0": e_bo * v / H, "t_thin": t_diff / xp.sqrt(v / C_CGS),
            "r_hill": r_hill}


def evolution_cgs(tp, s, xp=NUMPY):
    """L(t') [erg/s] and T(t') [K] of eqs. 23-24 with n, n_T from continuity at t_diff."""
    t1 = s["t_pl"]
    t2 = xp.maximum(s["t_sph"], t1)
    t3 = xp.maximum(s["t_diff"], t2)
    L0, T0 = s["L_0"], s["T_bb0"]
    L2 = L0 * (t2 / t1) ** (-4.0 / 3.0)
    span = _safe_log_ratio(t3, t2, xp)
    has_sph = span > 1e-12
    span_safe = xp.where(has_sph, span, 1.0)
    k = xp.where(has_sph, _safe_log_ratio(s["L_sc"], L2, xp) / span_safe, 0.0)
    # n from k = -(2.28 n - 2) / (3 (1.19 n + 1)); clipped where no physical n exists
    n = xp.clip((2.0 - 3.0 * k) / xp.maximum(2.28 + 3.57 * k, 1e-6), -0.5, 5.0)
    a_T = -(2.0 / 3.0) * (9.0 * n + 5.0) / (17.0 * n + 9.0)
    T2 = T0 * (t2 / t1) ** a_T
    n_T = xp.where(has_sph, _safe_log_ratio(s["T_bb"], T2, xp) / span_safe, 0.0)

    t = xp.maximum(tp, 1e-30)
    L = xp.where(t < t1, L0,
        xp.where(t < t2, L0 * (t / t1) ** (-4.0 / 3.0),
        xp.where(t < t3, L2 * (t / t2) ** k,
                 s["L_sc"] * xp.exp(-0.5 * (t**2 - t3**2) / s["t_diff"] ** 2))))
    T = xp.where(t < t1, T0,
        xp.where(t < t2, T0 * (t / t1) ** a_T,
        xp.where(t < t3, T2 * (t / t2) ** n_T,
                 s["T_bb"] * (t / t3) ** -0.5)))
    on = tp >= 0.0
    return xp.where(on, L, 0.0), xp.where(on, T, 0.0), {"n": n, "n_T": n_T, "k": k}


@register_model
class Tagawa2024(Model):
    """Jet-cocoon breakout and shock-cooling emission (Tagawa et al. 2024).

    Options
    -------
    disk : ``"sg03"`` (default), ``"ss"`` (three-zone Shakura-Sunyaev,
        alpha = ``alpha``, the paper's choice) or ``"free"`` (``aspect_ratio``
        and ``density`` parameters).
    alpha : viscosity of the ``"ss"`` disk (0.1).
    r_in, r_disk : AGN disk radii [r_g] for the quiescent emission (6, 1e4).
    visibility_ratio : flare/AGN band-flux threshold (0.10).
    capture : ``"general"`` (eq. 1 with r_h = min(r_Hill, H), default) or
        ``"normalised"`` (eq. 1's second line, as in the original code).
    components : any of ``"breakout"`` and ``"shock_cooling"`` (both by default).  They are
        time windows of the same light curve, split at the end of the planar phase
        (t' = max(t_pl, t_sph)); together they give the full curve.  ``legacy=True``
        needs both (the legacy curve has no breakout phase).
    """

    name = "tgw24"
    radius_pc_prior = RADIUS_PC_PRIOR
    reference = REFERENCE

    def __init__(self, disk="sg03", alpha=0.1, r_in=6.0, r_disk=1e4, visibility_ratio=0.10,
                 capture="general", components=COMPONENTS):
        if capture not in ("general", "normalised"):
            raise ValueError("capture must be 'general' or 'normalised'")
        components = (components,) if isinstance(components, str) else tuple(components)
        if set(components) - set(COMPONENTS) or not components:
            raise ValueError(f"components must be a non-empty subset of {COMPONENTS}")
        self.components = components
        self.disk = LocalDisk(disk, alpha=alpha)
        self.r_in, self.r_disk = float(r_in), float(r_disk)
        self.visibility_ratio = float(visibility_ratio)
        self.capture = capture
        self.parameters = (SMBH_MASS, BH_MASS, RADIUS, EDDINGTON, JET_FACTOR, F_CORR, THETA0) \
            + self.disk.parameters

    # -- physics ----------------------------------------------------------------
    def cocoon(self, p, legacy=False, xp=NUMPY):
        """Disk state and cocoon quantities (dict of cgs floats) for parameters ``p``."""
        d = self.disk.state_cgs(p, xp, legacy_ss=legacy)
        if legacy:
            s = cocoon_cgs(p["smbh_mass"], p["binary_mass"], d["R"], d["H"], d["rho"], _LEGACY_FJET,
                           _LEGACY_FCORR, p["jet_opening_angle"], xp, capture="normalised")
        else:
            s = cocoon_cgs(p["smbh_mass"], p["binary_mass"], d["R"], d["H"], d["rho"], p["jet_bhl_factor"],
                           p["delay_correction"], p["jet_opening_angle"], xp, capture=self.capture)
        return {**d, **s}

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        s = self.cocoon(p, legacy, xp)
        if legacy and len(self.components) < len(COMPONENTS):
            raise ValueError("legacy=True has no breakout phase; use components=COMPONENTS")
        if legacy:
            T, R = self._legacy_photosphere(t_rest * (1.0 + p["redshift"]), s, xp)
        else:
            L, T, _ = evolution_cgs(t_rest - s["t_break"], s, xp)
            R = xp.safe_sqrt(L / (4.0 * np.pi * SIGMA_SB_CGS * xp.where(T > 0, T, 1.0) ** 4))
        if len(self.components) == len(COMPONENTS):
            return T, R
        early = t_rest - s["t_break"] < xp.maximum(s["t_pl"], s["t_sph"])
        on = early if self.components == ("breakout",) else ~early
        return xp.where(on, T, 0.0), xp.where(on, R, 0.0)

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=NUMPY):
        M = p["smbh_mass"]
        if legacy:
            r_s = 2.0 * G_CGS * M / C_CGS**2
            R = p["radius_rg"] * G_CGS * M / C_CGS**2
            T = 6e5 * (M / (1e8 * M_SUN_CGS)) ** 0.25 * p["eddington_ratio"] ** 0.25 * (R / r_s) ** -0.75
            return xp.sum(bands.weights * blackbody_fnu_obs_cgs(bands.nu, T, R / np.sqrt(np.pi), z, dl, xp),
                          axis=-1)
        return super().agn_band_fnu_cgs(bands, p, z, dl, legacy, xp)

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        M = p["smbh_mass"]
        temp = lambda r: ss_disk_temperature(r, M, p["eddington_ratio"], self.r_in, xp=xp)
        return thin_disk_fnu_cgs(nu_obs, temp, M, self.r_in, self.r_disk, z, dl, xp=xp)

    # -- legacy (models/tagawa24/TGW24_Model.py) ------------------------------------
    @staticmethod
    def _legacy_luminosity(tp, s, xp):
        n = _LEGACY_N
        L0, t_pl, t_sph, t_diff = s["L_0"], s["t_pl"], s["t_sph"], s["t_diff"]
        k = -(2.28 * n - 2.0) / (3.0 * (1.19 * n + 1.0))
        sph = L0 * (t_sph / t_pl) ** (-4.0 / 3.0) * (tp / t_sph) ** k
        sc = L0 * (s["t_dyn"] / t_diff) * (s["R_bo"] / s["R_diff"]) * xp.exp(-0.5 * (tp**2 / t_diff**2 - 1.0))
        return xp.where(tp < t_diff, sph, sc)

    def _legacy_photosphere(self, tp, s, xp):
        """Only t' > t_sph is output; T_eff at fixed R_diff; flux without the factor pi."""
        L = self._legacy_luminosity(tp, s, xp)
        on = tp > s["t_sph"]
        T = (L / (4.0 * np.pi * s["R_diff"] ** 2 * SIGMA_SB_CGS)) ** 0.25
        return xp.where(on, T, 0.0), xp.where(on, s["R_diff"] / np.sqrt(np.pi), 0.0)

    def _evaluate_cgs(self, t_obs_s, bands, p, dl, legacy, xp=NUMPY):
        T, R, flare, agn, visible = super()._evaluate_cgs(t_obs_s, bands, p, dl, legacy, xp)
        if legacy:
            # the original code masks every band with the g-band comparison
            z = p["redshift"]
            g = stack_bands(["g"] * int(np.size(t_obs_s)))
            flare_g = blackbody_band_fnu_cgs(g, T, R, z, dl, xp)
            agn_g = self.agn_band_fnu_cgs(g, p, z, dl, True, xp)[g.index]
            visible = (R > 0) & (flare_g > agn_g) & (t_obs_s < _LEGACY_Z_WINDOW_DAYS * DAY_CGS)
        return T, R, flare, agn, visible
