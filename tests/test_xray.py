import numpy as np
import pytest
import astropy.units as u
from scipy.integrate import quad

from darkflare import get_model, available_models
from darkflare.photometry import stack_bands, planck_nu_cgs
from darkflare.xray import (KEV_TO_HZ, XRAY_BANDS, photoabsorption_cross_section_cm2, transmission,
                            xray_range_kev)

OPTICAL_MODELS = ["mck19", "graham20", "graham23", "tgw24", "jrr24", "jrr25"]


def test_band_names_and_ranges():
    assert xray_range_kev("swift-xrt") == (0.3, 10.0)
    assert xray_range_kev("EP-WXT") == (0.5, 4.0)
    assert xray_range_kev("erosita") == (0.2, 2.3)
    assert xray_range_kev("xray:0.5-2") == (0.5, 2.0)
    assert xray_range_kev("g") is None
    with pytest.raises(ValueError):
        xray_range_kev("xray:2-0.5")
    b = stack_bands(list(XRAY_BANDS))
    assert b.kind == "xray" and b.is_xray.all()
    assert stack_bands(["g", "galex-nuv"]).kind == "photometric"
    assert stack_bands(["g", "swift-xrt"]).kind == "mixed"


def test_band_energy_flux_is_the_integral():
    T, R, z, dl = 3e6, 1e12, 0.1, 1e27
    fnu = lambda nu: (1 + z) * np.pi * R**2 * planck_nu_cgs(nu * (1 + z), T) / dl**2
    for name in ("swift-xrt", "erosita", "xray:0.5-2"):
        b = stack_bands([name])
        e1, e2 = xray_range_kev(name)
        exact = quad(fnu, e1 * KEV_TO_HZ, e2 * KEV_TO_HZ, limit=200)[0]
        assert np.sum(b.weights[0] * fnu(b.nu[0])) == pytest.approx(exact, rel=1e-3)


def test_morrison_mccammon_absorption():
    # sigma(1 keV) = 2.42e-22 cm^2 per H atom (MM83); steep fall with energy
    assert photoabsorption_cross_section_cm2(np.array(1.0)) == pytest.approx(2.422e-22, rel=1e-3)
    s = photoabsorption_cross_section_cm2(np.array([0.3, 1.0, 3.0, 10.0]))
    assert np.all(np.diff(s) < 0)
    nu = np.array([1.0]) * KEV_TO_HZ
    assert transmission(nu, 0.0, 0.0, 0.5) == pytest.approx(1.0)
    # host absorption acts at the rest energy E (1 + z)
    assert transmission(nu, 0.0, 1e21, 1.0) == pytest.approx(np.exp(-1e21 * photoabsorption_cross_section_cm2(np.array(2.0))))
    # no photoelectric absorption below the hydrogen edge (optical, UV); the host edge is at the rest energy
    assert transmission(np.array([5e14, 2e15]), 1e22, 1e22, 0.0) == pytest.approx([1.0, 1.0])
    assert transmission(np.array([2.0e15]), 0.0, 1e22, 1.0)[0] < 1e-3     # 8.3 eV observed, 16.5 eV rest


@pytest.mark.parametrize("name", OPTICAL_MODELS)
def test_agn_corona_alpha_ox(name):
    """L_2keV from Lusso & Risaliti (2016): alpha_ox within 0.1 of Just et al. (2007); no
    corona contribution in optical bands."""
    z = 0.1
    m = get_model(name)
    nu = u.Quantity([(2500 * u.AA).to(u.Hz, equivalencies=u.spectral()),
                     (2 * u.keV).to(u.Hz, equivalencies=u.spectral())]) / (1 + z)
    sp = m.spectrum([1] * u.day, nu, redshift=z)
    lnu = (4 * np.pi * sp.luminosity_distance**2 * sp.agn_fnu / (1 + z)).to_value(u.erg / u.s / u.Hz)
    alpha_ox = 0.3838 * np.log10(lnu[1] / lnu[0])
    assert alpha_ox == pytest.approx(-0.140 * np.log10(lnu[0]) + 2.705, abs=0.1)
    m_off = get_model(name)
    m_off.agn_corona = False
    a = m.evaluate([1] * u.day, "g", redshift=z).agn_flux
    b = m_off.evaluate([1] * u.day, "g", redshift=z).agn_flux
    assert a == b


@pytest.mark.parametrize("name", OPTICAL_MODELS)
def test_spectrum_matches_band_fluxes(name):
    m = get_model(name)
    t = np.array([5.0, 20.0, 40.0]) * u.day
    e = np.geomspace(0.3, 10, 20000) * u.keV
    sp = m.spectrum(t, e, redshift=0.05)
    assert sp.flare_fnu.shape == (3, e.size) and sp.agn_fnu.shape == (e.size,)
    nu = sp.frequency.to_value(u.Hz)
    lc = m.evaluate(t, "swift-xrt", redshift=0.05)
    for attr in ("flare_fnu", "agn_fnu"):
        integral = np.trapezoid(getattr(sp, attr).value, nu, axis=-1)
        band = getattr(lc, attr.replace("_fnu", "_flux")).to_value(u.erg / u.s / u.cm**2)
        integral, band = np.broadcast_arrays(integral, band)
        bright = band > 1e-30                 # deep Wien tails are far below any detection limit
        assert np.allclose(integral[bright], band[bright], rtol=1e-2)
    assert sp.nu_fnu("total").unit == u.erg / u.s / u.cm**2


def test_errors_and_units():
    m = get_model("tgw24")
    lc = m.evaluate([1, 2] * u.day, "swift-xrt", redshift=0.1)
    assert lc.flare_flux.unit == u.erg / u.s / u.cm**2
    with pytest.raises(ValueError):
        lc.magnitude()
    with pytest.raises(ValueError):
        m.evaluate([1, 2] * u.day, ["g", "swift-xrt"], redshift=0.1)
    with pytest.raises(ValueError):
        m.evaluate([1] * u.day, "swift-xrt", legacy=True, redshift=0.1)
    with pytest.raises(ValueError):
        m.compile([1, 2] * u.day, ["g", "swift-xrt"])
    assert m.compile([1] * u.day, "g").output_unit == u.uJy
    assert available_models("xray") == ["chen24"] and "tgw24" in available_models("optical")


def test_absorption_reduces_xray_but_not_optical():
    m = get_model("jrr25")
    t = np.linspace(10, 20, 30) * u.day
    free = m.evaluate(t, "erosita", redshift=0.04)
    absd = m.evaluate(t, "erosita", redshift=0.04, nh_galactic=3e20 * u.cm**-2, nh_host=1e21 * u.cm**-2)
    assert np.all(absd.agn_flux < free.agn_flux)
    g1 = m.evaluate(t, "g", redshift=0.04)
    g2 = m.evaluate(t, "g", redshift=0.04, nh_galactic=1e22 * u.cm**-2)
    assert np.array_equal(g1.flare_flux, g2.flare_flux)


@pytest.mark.parametrize("name", ["tgw24", "jrr25", "mck19"])
def test_xray_jax_matches_numpy(name):
    jax = pytest.importorskip("jax")
    m = get_model(name)
    t = np.linspace(0.1, 60, 40) * u.day
    kw = dict(output="flare_flux", nh_galactic=3e20 * u.cm**-2, nh_host=1e21 * u.cm**-2)
    f_np = m.compile(t, "swift-xrt", **kw)
    f_jx = m.compile(t, "swift-xrt", backend="jax", **kw)
    theta = np.array([p.default.to_value(p.unit) if p.default is not None else 0.05 for p in m.all_parameters])
    a, b = f_np(theta), np.asarray(f_jx(theta))
    big = np.abs(a) > 1e-12 * np.abs(a).max() if np.any(a) else a != 0
    assert np.allclose(a[big], b[big], rtol=1e-9)
    grad = jax.grad(lambda th: f_jx.jitted(th).sum())(theta)
    assert np.all(np.isfinite(np.asarray(grad)))


def test_radiation_temperature_solves_eq20():
    """T xi(T)^2 = T_bb eta^2 (Chen & Dai 2024 eq. 20) against brentq, including the
    ln y_max ~ 1-2.7 region where the old fixed-point iteration 2-cycled."""
    from scipy.optimize import brentq
    from darkflare.physics.radiation import comptonization_factor, radiation_temperature

    def exact(Tbb, eta, rho):
        if eta <= 1:
            return Tbb
        ln_t = np.log(Tbb * eta**2)
        f = lambda lt: lt + 2 * np.log(comptonization_factor(np.exp(lt), rho)) - ln_t
        return np.exp(brentq(f, 0.0, ln_t, xtol=1e-14, rtol=1e-15))

    rho, Tbb, eta = (a.ravel() for a in np.meshgrid(np.geomspace(1e-16, 1e-6, 11), np.geomspace(1e4, 3e7, 12),
                                                    np.geomspace(0.5, 1e8, 13)))
    ref = np.array([exact(*a) for a in zip(Tbb, eta, rho)])
    T = radiation_temperature(Tbb, eta, rho, cap_kev=1e12)
    assert np.allclose(T, ref, rtol=1e-6, atol=0)
    # audit cases (old code: 0.854 keV and 1.63e6 K)
    for Tbb0, eta0, rho0 in ((9.427e6, 2.629, 5.62e-9), (4.67e4, 9.52, 3.57e-8)):
        assert radiation_temperature(Tbb0, eta0, rho0) == pytest.approx(exact(Tbb0, eta0, rho0), rel=1e-9)
    assert radiation_temperature(Tbb0, eta0, rho0, n_iter=49) == pytest.approx(
        radiation_temperature(Tbb0, eta0, rho0, n_iter=50), rel=1e-12)


def test_radiation_temperature_jax_gradient():
    jax = pytest.importorskip("jax")
    from darkflare.backend import jax_backend
    from darkflare.physics.radiation import radiation_temperature
    xp = jax_backend()
    x0 = np.log(np.array([9.427e6, 2.629, 5.62e-9]))
    f = jax.jit(lambda x: xp.log(radiation_temperature(*xp.exp(x), xp=xp)))
    assert float(f(x0)) == pytest.approx(np.log(radiation_temperature(*np.exp(x0))), rel=1e-12)
    g = np.asarray(jax.grad(f)(x0))
    h = 1e-6
    fd = [(np.log(radiation_temperature(*np.exp(x0 + h * e))) - np.log(radiation_temperature(*np.exp(x0 - h * e))))
          / (2 * h) for e in np.eye(3)]
    assert np.allclose(g, fd, rtol=1e-5, atol=1e-8)
