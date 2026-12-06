"""McKernan et al. (2019): ram-pressure stripping of a kicked Hill sphere.

Paper version (default)
-----------------------
A binary of mass M_b merges at a = r r_g (r_g = G M_SMBH / c^2) and is kicked
with v_kick.  Its Hill sphere, radius R_H = a (q/3)^{1/3} with q = M_b/M_SMBH,
is stripped by ram pressure and shock-heated to

    T_0 = 1e5 K (v_kick / 100 km/s)^2                       (§2.1, §2.3)

The hotspot is a blackbody of radius R_H (§2.5).  The paper gives only the
emergence time t_UV and the duration O(R_H/v_kick) ~ 5 t_UV, so the light
curve is

    L(t) = 4 pi R_H^2 sigma T_0^4 * s(t),
    s = sin^2(pi t / 2 t_UV)              for 0 <= t < t_UV,  t_UV = R_H / (5 v_kick)
    s = exp(-(t - t_UV) / t_dur)          for t >= t_UV,      t_dur = R_H / v_kick.

If R_H < H and tau >= 1 the hotspot is buried (§2.2, §2.4).  Photons travel
a path L = d^2 / l to the surface, l = 1/(kappa rho(z ~ H)) = e H / tau with
an exponential atmosphere, so they emerge between t_1 = t(H - R_H) and
t_2 = t(H), t(d) = max(d^2 tau / (e H c), d / c) (no faster than light).
They emerge at

    T_eff = ((3/8) tau + 1/(4 tau))^{-1/4} T_0,   tau = kappa Sigma / 2,

the profile starts at t_1, its decay time is max(t_dur, t_2 - t_1), and the
radiated energy equals that of the unobscured flare.

The quiescent AGN is the thin disk of §2.5, T(r) = T_max r^{-3/4},
T_max = 6e5 K (M/1e8 Msun)^{-1/4} mdot^{1/4}, from r_in = 6 to r_disk = 1e4 r_g,
seen face-on like the hotspot.  The flare is visible when it exceeds
``visibility_ratio`` (default 5 %, the threshold of the paper's Figs. 1-2)
of the AGN flux in that band.

Legacy version (``legacy=True``)
--------------------------------
Reproduces ``models/MCK19/grid_generator_MCK19.py``:
T = 1e5 K (v/100 km/s), emitting radius R_bound (Graham et al. 2020 eq. 1),
delay t_ram = 20 d (M_b/100)(v/200)^-3, sin^2 rise and exponential decay
interpolated in magnitude between the AGN and the peak, flux without the
factor pi, single-temperature AGN sphere, and the original visibility cuts.
"""

import numpy as np
import astropy.units as u

from ..agn import mck19_disk_temperature, thin_disk_fnu_cgs
from ..backend import NUMPY
from ..constants import C_CGS, DAY_CGS, G_CGS, KM_S_CGS, M_SUN_CGS, SIGMA_SB_CGS
from ..photometry import blackbody_band_fnu_cgs, blackbody_fnu_obs_cgs
from ._disk import LocalDisk
from .base import S231206CC, Model, Parameter, fixed, register_model, uniform, loguniform

REFERENCE = "McKernan et al. 2019, ApJL 884, L50"

SMBH_MASS = Parameter("smbh_mass", u.Msun, 1e8 * u.Msun, loguniform(1e5 * u.Msun, 1e9 * u.Msun, S231206CC),
                      "Supermassive black hole mass", r"M_\mathrm{SMBH}", REFERENCE)
BINARY_MASS = Parameter("binary_mass", u.Msun, 65 * u.Msun, uniform(20 * u.Msun, 160 * u.Msun, S231206CC),
                        "Binary mass M_b (sets the Hill radius)", r"M_b", REFERENCE)
RADIUS = Parameter("radius_rg", u.dimensionless_unscaled, 1e3 * u.one, loguniform(1e3 * u.one, 1e4 * u.one, S231206CC),
                   "Merger radius in units of G M_SMBH / c^2", r"a/r_g", REFERENCE)
KICK = Parameter("kick_velocity", u.km / u.s, 100 * u.km / u.s,
                 loguniform(100 * u.km / u.s, 800 * u.km / u.s, S231206CC), "GW recoil kick velocity",
                 r"v_\mathrm{kick}", REFERENCE)
EDDINGTON = Parameter("eddington_ratio", u.dimensionless_unscaled, 0.05 * u.one, fixed(0.05 * u.one, S231206CC),
                      "SMBH accretion rate in Eddington units (AGN disk and SG03 disk)",
                      r"\dot m", REFERENCE)


def hill_radius_cgs(M, Mb, r):
    """R_H = a (q/3)^{1/3} [cm], a = r G M / c^2."""
    return r * G_CGS * M / C_CGS**2 * (Mb / (3.0 * M)) ** (1.0 / 3.0)


def _rise_decay(t, t_rise, t_decay, xp):
    """sin^2 rise over [0, t_rise), exponential decay after; 0 for t < 0."""
    rise = xp.sin(0.5 * np.pi * xp.clip(t, 0.0, None) / t_rise) ** 2
    decay = xp.exp(-xp.clip(t - t_rise, 0.0, None) / t_decay)
    return xp.where(t < 0.0, 0.0, xp.where(t < t_rise, rise, decay))


@register_model
class McKernan2019(Model):
    """Kicked Hill-sphere hotspot (McKernan et al. 2019).

    Options
    -------
    disk : ``"sg03"`` (default; pagn Sirko & Goodman table) or ``"free"``
        (``aspect_ratio`` and ``density`` become parameters).  The disk only
        matters for R_H < H.
    r_in, r_disk : inner and outer radius of the AGN disk [r_g] (6, 1e4).
    visibility_ratio : flare/AGN band-flux threshold (0.05).
    opacity : Quantity, opacity for ``disk="free"`` (electron scattering).
    """

    name = "mck19"
    reference = REFERENCE

    def __init__(self, disk="sg03", r_in=6.0, r_disk=1e4, visibility_ratio=0.05, opacity=None):
        self.disk = LocalDisk(disk, opacity=opacity)
        self.r_in, self.r_disk = float(r_in), float(r_disk)
        self.visibility_ratio = float(visibility_ratio)
        self.parameters = (SMBH_MASS, BINARY_MASS, RADIUS, KICK, EDDINGTON) + self.disk.parameters

    # -- paper ------------------------------------------------------------------
    def photosphere_cgs(self, t_rest, p, legacy=False, xp=NUMPY):
        if legacy:
            return self._legacy_photosphere(t_rest, p, xp)
        M, Mb, v = p["smbh_mass"], p["binary_mass"], p["kick_velocity"]
        R_H = hill_radius_cgs(M, Mb, p["radius_rg"])
        T0 = 1e5 * (v / (100.0 * KM_S_CGS)) ** 2
        t_uv, t_dur = R_H / (5.0 * v), R_H / v

        d = self.disk.state_cgs(p, xp)
        H, tau = d["H"], d["tau"]
        buried = (R_H < H) & (tau >= 1.0)                    # tau < 1: optically thin, not buried
        travel = tau / (np.e * H * C_CGS)
        t_out = lambda dist: xp.maximum(dist**2 * travel, dist / C_CGS)   # diffusion, light floor
        t1 = t_out(xp.clip(H - R_H, 0.0, None))
        t2 = t_out(H)
        T_eff = ((3.0 / 8.0) * tau + 1.0 / (4.0 * tau)) ** -0.25 * T0

        t_start = xp.where(buried, t1, 0.0)
        t_decay = xp.where(buried, xp.maximum(t_dur, t2 - t1), t_dur)
        T = xp.where(buried, T_eff, T0)
        L0 = 4.0 * np.pi * R_H**2 * SIGMA_SB_CGS * T0**4
        L_peak = L0 * (0.5 * t_uv + t_dur) / (0.5 * t_uv + t_decay)     # same radiated energy
        R_peak = xp.sqrt(L_peak / (4.0 * np.pi * SIGMA_SB_CGS * T**4))
        s = _rise_decay(t_rest - t_start, t_uv, t_decay, xp)
        return T + 0.0 * t_rest, R_peak * xp.safe_sqrt(s)

    def agn_fnu_cgs(self, nu_obs, p, z, dl, xp=NUMPY):
        M = p["smbh_mass"]
        temp = lambda r: mck19_disk_temperature(r, M, p["eddington_ratio"], xp)
        return thin_disk_fnu_cgs(nu_obs, temp, M, self.r_in, self.r_disk, z, dl, xp=xp)

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=NUMPY):
        if legacy:
            return self._legacy_agn(bands, p, z, dl, xp)
        return super().agn_band_fnu_cgs(bands, p, z, dl, legacy, xp)

    # -- legacy (models/MCK19/grid_generator_MCK19.py) ------------------------------
    @staticmethod
    def _legacy_times(p):
        M, Mb, v = p["smbh_mass"], p["binary_mass"], p["kick_velocity"]
        t_ram = 20.0 * DAY_CGS * (Mb / (100 * M_SUN_CGS)) * (v / (200 * KM_S_CGS)) ** -3
        t_dur = hill_radius_cgs(M, Mb, p["radius_rg"]) / v
        return t_ram, t_dur

    @staticmethod
    def _legacy_radius(p):
        M, Mb, r, v = p["smbh_mass"], p["binary_mass"], p["radius_rg"], p["kick_velocity"]
        q = Mb / M
        return hill_radius_cgs(M, Mb, r) * 0.34 * (q / 1e-6) ** (2 / 3) * (r / 1e3) ** -1 \
            * (v / (200 * KM_S_CGS)) ** -2

    def _legacy_photosphere(self, t_rest, p, xp):
        T = 1e5 * (p["kick_velocity"] / (100 * KM_S_CGS))
        t_ram, t_dur = self._legacy_times(p)
        on = (t_rest >= 0) & (t_rest < t_ram + 3 * t_dur)
        return T + 0.0 * t_rest, xp.where(on, self._legacy_radius(p), 0.0)

    def _legacy_agn(self, bands, p, z, dl, xp):
        M, r = p["smbh_mass"], p["radius_rg"]
        T = 6e5 * (M / (1e8 * M_SUN_CGS)) ** 0.25 * 0.05**0.25 * r**-0.75
        R_eff = r * G_CGS * M / C_CGS**2 / np.sqrt(np.pi)     # 4 pi R^2 B / 4 pi D^2: no pi
        return xp.sum(bands.weights * blackbody_fnu_obs_cgs(bands.nu, T, R_eff, z, dl, xp), axis=-1)

    def flare_band_fnu_cgs(self, bands, t_rest, T, R, p, z, dl, agn, legacy=False, xp=NUMPY):
        if not legacy:
            return super().flare_band_fnu_cgs(bands, t_rest, T, R, p, z, dl, agn, legacy, xp)
        # peak flux without the factor pi, then interpolation in magnitude
        T_pk = 1e5 * (p["kick_velocity"] / (100 * KM_S_CGS))
        R_eff = self._legacy_radius(p) / np.sqrt(np.pi)
        peak = xp.sum(bands.weights * blackbody_fnu_obs_cgs(bands.nu, T_pk, R_eff, z, dl, xp),
                      axis=-1)[bands.index]
        t_ram, t_dur = self._legacy_times(p)
        s = _rise_decay(t_rest, t_ram, t_dur, xp)
        s = xp.where(t_rest < t_ram + 3 * t_dur, s, 0.0)
        # m(t) = m_agn - (m_agn - m_peak) s   =>   F_total = F_agn (F_peak / F_agn)^s
        return agn * ((peak / agn) ** s - 1.0)

    def visible_cgs(self, flare, agn, t_rest, bands, p, legacy=False, xp=NUMPY):
        if not legacy:
            return super().visible_cgs(flare, agn, t_rest, bands, p, legacy, xp)
        # The legacy flare flux is positive exactly when the peak outshines the
        # AGN in that band (the code then drops the whole band otherwise).
        z = p["redshift"]
        t_ram, t_dur = self._legacy_times(p)
        in_window = (t_rest >= 0) & (t_rest < t_ram + 3 * t_dur) & (t_rest * (1 + z) < 400 * DAY_CGS)
        return in_window & (flare > 0) & (t_ram * (1 + z) <= 400 * DAY_CGS)
