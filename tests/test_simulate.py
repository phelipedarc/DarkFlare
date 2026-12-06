import numpy as np
import pytest
import astropy.units as u

from darkflare.models import Model, Parameter, register_model, get_model
from darkflare.simulate import LSST_M5, lsst_cadence, limiting_flux, simulate_photometry, detectability


@register_model
class ConstantFlare(Model):
    """Constant flare and AGN band fluxes, set directly by the parameters."""

    name = "_constant"
    reference = "test only"
    agn_corona = False
    parameters = (
        Parameter("flare", u.uJy, 10 * u.uJy),
        Parameter("agn", u.uJy, 1 * u.uJy),
    )

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=np):
        return 1e4 + 0.0 * t_rest, 1e14 + 0.0 * t_rest

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=np):
        return xp.full(bands.nu.shape[0], p["agn"])

    def flare_band_fnu_cgs(self, bands, t_rest, T, R, p, z, dl, agn, legacy=False, xp=np):
        return p["flare"] + 0.0 * t_rest


MODEL = get_model("_constant")
Z = {"redshift": 0.1}


def test_limiting_flux():
    f = limiting_flux(["r", "g", "r"])
    expected = 3631e6 * 10 ** (-0.4 * np.array([24.7, 25.0, 24.7]))
    assert f.unit == u.uJy
    np.testing.assert_allclose(f.value, expected, rtol=1e-6)
    np.testing.assert_allclose(limiting_flux("g", m5=22.5).value, 3631e6 * 10 ** -9, rtol=1e-6)
    np.testing.assert_allclose(limiting_flux("g", m5={"g": 22.5 * u.ABmag}).value, 3631e6 * 10 ** -9, rtol=1e-6)
    np.testing.assert_allclose(limiting_flux("u", m5={"g": 22.5}).value, 3631e6 * 10 ** (-0.4 * LSST_M5["u"]))
    with pytest.raises(KeyError):
        limiting_flux("galex-nuv")
    with pytest.raises(KeyError):
        limiting_flux("swift-xrt")
    with pytest.raises(ValueError):
        limiting_flux("swift-xrt", m5=20.0)
    lim = limiting_flux("swift-xrt", m5=1e-13 * u.erg / u.s / u.cm**2)
    assert lim.unit.is_equivalent(u.erg / u.s / u.cm**2) and lim.value[0] == pytest.approx(1e-13)
    with pytest.raises(ValueError):
        limiting_flux(["g", "swift-xrt"])
    with pytest.raises(KeyError, match="'lsst2023-g'"):
        limiting_flux(np.array(["lsst2023-g"]))
    assert limiting_flux([]).size == 0


def test_cadence_deterministic_and_seasonal():
    t, b = lsst_cadence(3 * u.yr, seed=1)
    t2, b2 = lsst_cadence(3 * u.yr, seed=1)
    assert t.unit == u.day
    np.testing.assert_array_equal(t.value, t2.value)
    np.testing.assert_array_equal(b, b2)
    assert not np.array_equal(t.value, lsst_cadence(3 * u.yr, seed=2)[0].value)
    assert np.all(np.diff(t.value) >= 0)
    assert t.value.min() >= 0 and t.value.max() < (3 * u.yr).to_value(u.day)
    assert set(b) <= set("ugrizy")
    phase = t.value % 365.0
    assert np.all(phase < 180.0 + 0.05)              # nothing in the seasonal gap
    nights = np.unique(np.floor(t.value[phase < 180.0] / 0.5))
    assert 3 * 180 / 3 * 0.8 < nights.size < 3 * 180 / 3 * 1.2


def test_cadence_options():
    t, b = lsst_cadence(100 * u.day, start=10 * u.day, bands=["g", "r"], gap=0 * u.day,
                        weights={"r": 1.0}, seed=0)
    assert set(b) == {"r"}
    assert t.value.min() >= 10 and t.value.max() < 110
    with pytest.raises(ValueError):
        lsst_cadence(10 * u.day, bands="gr", weights=[1.0])
    assert set(lsst_cadence(100 * u.day, bands="galex-nuv", gap=0 * u.day, seed=0)[1]) == {"galex-nuv"}
    t1, _ = lsst_cadence(100 * u.day, 0 * u.day, "ugrizy", 3 * u.day, 180 * u.day, 185 * u.day, 7)
    np.testing.assert_array_equal(t1.value, lsst_cadence(100 * u.day, seed=7)[0].value)


def test_noise_statistics_and_seed():
    n = 20000
    t = np.linspace(1, 100, n) * u.day
    tab = simulate_photometry(MODEL, t, "g", seed=3, **Z)
    sigma = limiting_flux("g").value[0] / 5
    np.testing.assert_allclose(tab["true_flux"], 10.0)
    np.testing.assert_allclose(tab["flux_err"], sigma)
    resid = (tab["flux"] - tab["true_flux"]) / sigma
    assert abs(resid.mean()) < 4 / np.sqrt(n)
    assert abs(resid.std() - 1) < 0.03
    np.testing.assert_allclose(tab["snr"], tab["flux"] / tab["flux_err"])
    np.testing.assert_array_equal(tab["detected"], tab["snr"] >= 5)
    assert tab["flux"].unit == u.uJy and tab["time"].unit == u.day
    assert tab.meta["model"] == "_constant" and tab.meta["kind"] == "difference"
    again = simulate_photometry(MODEL, t, "g", seed=3, **Z)
    np.testing.assert_array_equal(tab["flux"], again["flux"])


def test_magnitudes_and_total():
    t = np.linspace(1, 10, 2000) * u.day
    tab = simulate_photometry(MODEL, t, "u", kind="total", seed=0, flare=0.1 * u.uJy, agn=0.2 * u.uJy, **Z)
    np.testing.assert_allclose(tab["true_flux"], 0.3)
    neg = tab["flux"] <= 0
    assert neg.any() and np.all(np.isnan(tab["mag"][neg])) and np.all(np.isnan(tab["mag_err"][neg]))
    pos = ~neg
    np.testing.assert_allclose(tab["mag"][pos], -2.5 * np.log10(tab["flux"][pos] / 3631e6))
    np.testing.assert_allclose(tab["mag_err"][pos], 1.0857362 / tab["snr"][pos], rtol=1e-6)
    with pytest.raises(ValueError):
        simulate_photometry(MODEL, t, "u", kind="other", **Z)


def test_xray_needs_flux_limit():
    t = [1.0, 2.0] * u.day
    with pytest.raises(KeyError):
        simulate_photometry(MODEL, t, "swift-xrt", **Z)
    lim = 1e-13 * u.erg / u.s / u.cm**2
    tab = simulate_photometry(MODEL, t, "swift-xrt", m5={"swift-xrt": lim}, seed=0, **Z)
    assert tab["flux"].unit.is_equivalent(lim.unit)
    np.testing.assert_allclose(tab["flux_err"], 2e-14)
    assert np.all(np.isnan(tab["mag"]))


def test_detectability():
    t = [5.0, 10.0, 15.0] * u.day
    sigma = limiting_flux("g").value[0] / 5          # ~0.07 uJy
    bright = 10 * sigma * u.uJy
    assert detectability(MODEL, t, "g", flare=bright, agn=0 * u.uJy, **Z)
    assert not detectability(MODEL, t, "g", flare=bright, agn=0 * u.uJy, n_sigma=20, **Z)
    assert not detectability(MODEL, t, "g", m5=18.0, flare=bright, agn=0 * u.uJy, **Z)
    assert not detectability(MODEL, t[:1], "g", flare=bright, agn=0 * u.uJy, **Z)
    assert detectability(MODEL, t[:1], "g", n_points=1, flare=bright, agn=0 * u.uJy, **Z)
    # brighter AGN: the flare is above the noise but not visible against the AGN
    assert not detectability(MODEL, t, "g", flare=bright, agn=2 * bright, **Z)
    assert detectability(MODEL, t, "g", require_visible=False, flare=bright, agn=2 * bright, **Z)


def test_empty_sampling():
    t, b = lsst_cadence(1 * u.day, seed=0)
    assert t.size == 0
    assert not detectability(MODEL, t, b, **Z)
    with pytest.raises(ValueError, match="no observations"):
        simulate_photometry(MODEL, t, b, **Z)
