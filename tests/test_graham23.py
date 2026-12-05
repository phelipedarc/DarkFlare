import numpy as np
import pytest
import astropy.units as u

from darkflare import get_model
from darkflare.constants import C_CGS, DAY_CGS, G_CGS, KM_S_CGS, M_SUN_CGS, SIGMA_SB_CGS

FREE = dict(smbh_mass=1e8 * u.Msun, binary_mass=100 * u.Msun, radius_rg=1e3,
            kick_velocity=200 * u.km / u.s, eddington_ratio=0.1, radiative_efficiency=0.1,
            decay_time=40 * u.day, temperature=1e4 * u.K, aspect_ratio=0.01,
            density=1e-10 * u.g / u.cm**3, optical_depth=1e4, redshift=1e-4)


def _luminosity(m, t_rest_s, **pars):
    p = m._params_cgs(pars)
    T, R = m.photosphere_cgs(np.asarray(t_rest_s, float), p)
    return 4 * np.pi * R**2 * SIGMA_SB_CGS * T**4, m.timescales_cgs(p)


def test_graham23_equations_match_paper():
    m = get_model("graham23", disk="free")
    s = m.timescales_cgs(m._params_cgs({**FREE, "aspect_ratio": 1e-9}))   # c_s -> 0
    assert s["t_ram"] / DAY_CGS == pytest.approx(19.2, rel=0.01)              # eq. 1
    assert s["L_bhl"] == pytest.approx(2.5e45, rel=0.02)                      # eq. 3, v_rel = 200 km/s
    s = m.timescales_cgs(m._params_cgs(FREE))
    H = 0.01 * 1e3 * G_CGS * 1e8 * M_SUN_CGS / C_CGS**2
    assert s["t_exit"] == pytest.approx(H * np.sqrt(2 * np.log(1e4)) / (200 * KM_S_CGS), rel=1e-12)


def test_graham23_minimum_kick_of_table3():
    """Eq. 5 with §4.3's a = 100 r_g, c_s = 10 km/s: J1249+3449 (10^8.6 Msun), 200 d -> ~5 km/s."""
    m = get_model("graham23", disk="free")
    v_orb = C_CGS / np.sqrt(100.0)
    pars = {**FREE, "smbh_mass": 10**8.6 * u.Msun, "radius_rg": 100,
            "aspect_ratio": 10 * KM_S_CGS / v_orb, "kick_velocity": 5 * u.km / u.s}
    s = m.timescales_cgs(m._params_cgs(pars))
    assert s["t_exit"] / DAY_CGS == pytest.approx(200, rel=0.05)


def test_graham23_light_curve_shape():
    m = get_model("graham23", disk="free")
    _, s = _luminosity(m, [0.0], **FREE)
    t_ram, t_exit, L = s["t_ram"], s["t_exit"], s["L_bhl"]
    assert t_exit > 2 * t_ram
    t_e = 40 * DAY_CGS
    t = np.array([0.5 * t_ram, 1.5 * t_ram, 0.5 * (2 * t_ram + t_exit), t_exit, t_exit + t_e])
    lum, _ = _luminosity(m, t, **FREE)
    assert lum[0] == 0
    assert lum[1] == pytest.approx(0.5 * L, rel=1e-12)                       # linear rise
    assert lum[2] == pytest.approx(L, rel=1e-12)                             # plateau
    assert lum[3] == pytest.approx(L, rel=1e-12)                             # peak at t_exit
    assert lum[4] == pytest.approx(L / np.e, rel=1e-12)                      # exponential decay
    # radiated energy: L (t_exit - 1.5 t_ram + t_e)
    tt = np.linspace(0, t_exit + 40 * t_e, 2_000_001)
    lum, _ = _luminosity(m, tt, **FREE)
    assert np.trapezoid(lum, tt) == pytest.approx(L * (t_exit - 1.5 * t_ram + t_e), rel=1e-4)


def test_graham23_no_flare_if_remnant_exits_before_t_ram():
    m = get_model("graham23", disk="free")
    pars = {**FREE, "kick_velocity": 50 * u.km / u.s, "aspect_ratio": 1e-4}   # t_ram 1.2 yr
    lum, s = _luminosity(m, np.linspace(0, 3e3, 301) * DAY_CGS, **pars)
    assert s["t_exit"] < s["t_ram"]
    assert np.all(lum == 0)


def test_graham23_sg03_and_visibility():
    m = get_model("graham23")
    assert m.visibility_ratio == pytest.approx(0.10)
    lc = m.evaluate([1, 100, 200] * u.day, "g", redshift=0.438, smbh_mass=10**8.6 * u.Msun)
    assert lc.flare_flux[0].value == 0
    assert np.all(np.isfinite(lc.flare_flux.value)) and lc.agn_flux[0].value > 0


def test_graham23_has_no_legacy():
    with pytest.raises(ValueError):
        get_model("graham23").evaluate([10] * u.day, "g", legacy=True, redshift=0.1)
