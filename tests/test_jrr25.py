from pathlib import Path

import numpy as np
import pytest
import astropy.units as u
from scipy.integrate import quad

from darkflare import get_model
from darkflare.backend import NUMPY
from darkflare.constants import DAY_CGS
from darkflare.models.jrr25 import _gauss_moments, _legacy_ejecta, a_max_rg

LEGACY = Path(__file__).resolve().parent / "data" / "legacy" / "jrr25.npz"
Z_1600 = 0.2995903565512615          # Planck18 redshift of D_L = 1600 Mpc (Figs. 4-5)


def _legacy_pars(d, case):
    g = lambda k: float(d[f"{case}__{k}"])
    return dict(smbh_mass=g("M_SMBH") * u.Msun, binary_mass=g("M_BBH") * u.Msun, redshift=g("z"),
                luminosity_distance=g("dl_mpc") * u.Mpc, radius_rg=g("fa"), kick_velocity=g("vk") * u.km / u.s,
                kick_angle=g("th_k") * u.deg, wind_opening_angle=g("th_w") * u.deg, eddington_ratio=0.05,
                wind_efficiency=0.05, inflow_efficiency=0.1)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["case0", "case1", "case2", "case3"])
@pytest.mark.parametrize("band", "gri")
def test_jrr25_legacy_reproduces_original_code(case, band):
    pytest.importorskip("pagn")
    d = np.load(LEGACY)
    m = get_model("jrr25", eruption="upper" if float(d[f"{case}__sense"]) > 0 else "lower")
    pars = _legacy_pars(d, case)
    t = d[f"{case}__time_day"]
    lc = m.evaluate(t * u.day, f"sdss2010-{band}", legacy=True, **pars)
    ref = d[f"{case}__appmag_{band}"]
    sel = np.isfinite(ref)
    if case in ("case1", "case3"):           # outside the 450-day window / fails condition 37
        assert not lc.visible.any() and not sel.any()
        return
    assert lc.visible.sum() == 15
    ours = np.where(lc.visible, lc.magnitude("total").value, lc.magnitude("agn_flux").value)
    assert np.max(np.abs(ours[sel] - ref[sel])) < 1e-3


@pytest.mark.slow
def test_jrr25_legacy_photosphere_matches_recorded_values():
    pytest.importorskip("pagn")
    d = np.load(LEGACY)
    m = get_model("jrr25")
    pars = _legacy_pars(d, "case0")
    pars.pop("luminosity_distance")
    p = m._params_cgs(pars)
    T, R = m.photosphere_cgs(d["case0__time_day"] * DAY_CGS / (1 + p["redshift"]), p, legacy=True)
    on = R > 0
    assert np.allclose(T[on], d["case0__flare_Teff_K"], rtol=1e-12)
    assert np.allclose(R[on], d["case0__flare_R_cm"], rtol=1e-12)


@pytest.mark.parametrize("Ms, a, v, delay", [(1e6, 9000, 300, 16.3), (1e6, 9000, 400, 11.5),
                                             (1e6, 18000, 300, 30.3), (1e6, 18000, 400, 22.7),
                                             (1e7, 3000, 200, 42.6), (1e7, 3000, 250, 32.5),
                                             (1e7, 6000, 200, 77.4), (1e7, 6000, 250, 62.5)])
def test_jrr25_reproduces_fig4_fig5_delays(Ms, a, v, delay):
    """First SED (maximum bolometric luminosity) of the upper eruption, eq. 35."""
    m = get_model("jrr25", onset="t_max")
    e = m.ejecta(m._params_cgs(dict(smbh_mass=Ms * u.Msun, radius_rg=a, kick_velocity=v * u.km / u.s,
                                    redshift=Z_1600)))
    assert bool(e["ok"])
    assert (1 + Z_1600) * (e["t0"] + e["t_ph"]) / DAY_CGS == pytest.approx(delay, rel=0.015)


@pytest.mark.slow
def test_jrr25_paper_chain_matches_legacy_chain():
    """Same parameters: differences are the disk table vs pagn, c_s, Riemann sums and constants."""
    pytest.importorskip("pagn")
    m = get_model("jrr25")
    p = m._params_cgs(dict(smbh_mass=1e7 * u.Msun, radius_rg=6000, kick_velocity=200 * u.km / u.s, redshift=0.3))
    ours, leg = m.ejecta(p), _legacy_ejecta(p, True)
    for k, rel in (("H", 0.02), ("rho", 0.03), ("E0", 0.05), ("M0", 0.05), ("R0", 0.02), ("t0", 0.01)):
        assert ours[k] == pytest.approx(leg[k], rel=rel), k


def test_jrr25_closed_form_integrals():
    h, a, b = 2.0, -0.7, 3.1
    for n, val in enumerate(_gauss_moments(a, b, h, NUMPY)):
        assert val == pytest.approx(quad(lambda s: s**n * np.exp(-0.5 * (s / h) ** 2), a, b)[0], rel=1e-12)
    m = get_model("jrr25")
    p = m._params_cgs({"redshift": 0.1})
    e = m.ejecta(p)
    h, s_m = e["H"], e["s_m"]
    k = np.tan(p["wind_opening_angle"]) / np.tan(p["kick_angle"])
    rho = lambda s: e["rho"] * np.exp(-0.5 * (s / h) ** 2)
    M_up = quad(lambda s: k * (s - s_m) ** 2 * rho(s), s_m, h)[0] \
        + quad(lambda s: k * (h - s_m) * (2 * s - h - s_m) * rho(s), h, 2 * h)[0]          # eqs. 18, 20
    assert e["M0"] == pytest.approx(M_up, rel=1e-9)
    lower = get_model("jrr25", eruption="lower").ejecta(p)
    assert lower["M0"] > e["M0"] and lower["t0"] > e["t0"]           # §III B: lower flares are later


@pytest.mark.parametrize("onset", ["emergence", "t_max"])
def test_jrr25_light_curve_shape_and_energy(onset):
    m = get_model("jrr25", onset=onset)
    p = m._params_cgs({"redshift": 0.1})
    e = m.ejecta(p)
    start = e["t0"] + (e["t_ph"] if onset == "t_max" else 0.0)
    t = start + np.linspace(-1, 30, 31001) * DAY_CGS
    T, R = m.photosphere_cgs(t, p)
    L = 4 * np.pi * R**2 * 5.670374419e-5 * T**4
    assert np.all(L[t < start - 1.0] == 0)
    late = (t > start + 1.0) & (R > 0)
    assert L[late][0] == pytest.approx(e["L0"], rel=1e-3)
    assert np.all(np.diff(L[late]) <= 0)
    assert np.trapezoid(L[late], t[late]) < 0.5 * e["E0"]                # at most the thermal energy


def test_jrr25_validity_conditions_and_outer_edge():
    m = get_model("jrr25")
    t = np.linspace(0, 400, 50) * u.day
    slow = m.evaluate(t, "g", redshift=0.04, kick_velocity=200 * u.km / u.s)       # R_HL > h_d (eq. 37)
    assert np.all(slow.flare_flux == 0)
    M = 1e8
    assert a_max_rg(M * 1.98840987e33) == pytest.approx(1e4)
    beyond = m.evaluate(t, "g", redshift=0.04, smbh_mass=M * u.Msun, radius_rg=2e4)  # eq. A1
    assert np.all(beyond.flare_flux == 0)


def test_jrr25_defaults_and_options():
    m = get_model("jrr25")
    assert m.visibility_ratio == 0.25
    lc = m.evaluate(np.linspace(0, 40, 801) * u.day, "g", redshift=0.04)
    assert lc.visible.any()
    with pytest.raises(ValueError):
        get_model("jrr25", eruption="both")
