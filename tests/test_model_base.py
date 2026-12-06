import numpy as np
import pytest
import astropy.units as u

from darkflare.models import Model, Parameter, uniform, loguniform, get_model, register_model
from darkflare.units import UnitError


@register_model
class ToyFlare(Model):
    """Constant-temperature sphere expanding at constant speed after a delay."""

    name = "_toy"
    reference = "test only"
    parameters = (
        Parameter("temperature", u.K, 1e4 * u.K, loguniform(3e3 * u.K, 1e5 * u.K)),
        Parameter("velocity", u.km / u.s, 1e3 * u.km / u.s, uniform(1e2 * u.km / u.s, 1e4 * u.km / u.s)),
        Parameter("delay", u.day, 5 * u.day, uniform(0 * u.day, 50 * u.day)),
        Parameter("smbh_mass", u.Msun, 1e8 * u.Msun),
    )

    def photosphere_cgs(self, t_rest, p, legacy=False, xp=np):
        dt = xp.clip(t_rest - p["delay"], 0, None)
        return p["temperature"] + 0.0 * t_rest, p["velocity"] * dt

    def agn_band_fnu_cgs(self, bands, p, z, dl, legacy=False, xp=np):
        return xp.full(bands.nu.shape[0], 1e-29)       # 1 µJy-ish constant AGN


T_OBS = np.array([1.0, 6.0, 20.0, 60.0]) * u.day
BANDS = ["g", "r", "i", "g"]


def test_registry_and_parameters():
    m = get_model("_toy")
    assert m.parameter_names == ("temperature", "velocity", "delay", "smbh_mass", "redshift")
    with pytest.raises(KeyError):
        get_model("no-such-model")


def test_evaluate_outputs_have_units_and_masking():
    lc = get_model("_toy").evaluate(T_OBS, BANDS, redshift=0.1)
    assert lc.temperature.unit == u.K and lc.radius.unit == u.cm
    assert lc.flare_flux.unit == u.uJy and lc.luminosity.unit == u.erg / u.s
    # before the delay: no emission, not visible, observed flux exactly 0
    assert lc.radius[0] == 0 and not lc.visible[0] and lc.observed_flux[0] == 0
    assert np.all(lc.observed_flux[lc.visible] == lc.flare_flux[lc.visible])
    assert np.all(lc.observed_flux[~lc.visible] == 0)


def test_equivalent_units_give_identical_results():
    m = get_model("_toy")
    a = m.evaluate(T_OBS, BANDS, redshift=0.1, velocity=2e3 * u.km / u.s, smbh_mass=1e8 * u.Msun)
    b = m.evaluate(T_OBS.to(u.s), BANDS, redshift=0.1 * u.one, velocity=(2e3 * u.km / u.s).to(u.au / u.yr),
                   smbh_mass=(1e8 * u.Msun).to(u.kg))
    assert np.allclose(a.flare_flux.value, b.flare_flux.value, rtol=1e-12)


def test_unit_errors():
    m = get_model("_toy")
    with pytest.raises(UnitError):
        m.evaluate(T_OBS, BANDS, redshift=0.1, velocity=2e3)
    with pytest.raises(UnitError):
        m.evaluate([1, 2, 3, 4], BANDS, redshift=0.1)
    with pytest.raises(TypeError):
        m.evaluate(T_OBS, BANDS, redshift=0.1, not_a_parameter=1)
    with pytest.raises(TypeError):
        m.evaluate(T_OBS, BANDS)                 # redshift is required


def test_compile_matches_evaluate():
    m = get_model("_toy")
    params = dict(temperature=2e4 * u.K, velocity=3e3 * u.km / u.s, delay=2 * u.day,
                  smbh_mass=1e7 * u.Msun, redshift=0.2)
    lc = m.evaluate(T_OBS, BANDS, **params)
    f = m.compile(T_OBS, BANDS)
    theta = [params[n].to_value(un) if hasattr(params[n], "unit") else params[n]
             for n, un in zip(f.parameter_names, f.parameter_units)]
    assert np.allclose(f(theta), lc.observed_flux.to_value(u.uJy), rtol=1e-6)
    g = m.compile(T_OBS, BANDS, output="total")
    assert np.allclose(g(theta), (lc.flare_flux + lc.agn_flux).to_value(u.uJy), rtol=1e-6)


def test_theta_builds_the_compiled_parameter_vector():
    m = get_model("_toy")
    f = m.compile(T_OBS, BANDS)
    theta = f.theta(velocity=(3e3 * u.km / u.s).to(u.m / u.s), delay=48 * u.hour, redshift=0.2)
    assert np.allclose(theta, [1e4, 3e3, 2.0, 1e8, 0.2])           # defaults in each parameter's unit
    lc = m.evaluate(T_OBS, BANDS, velocity=3e3 * u.km / u.s, delay=2 * u.day, redshift=0.2)
    assert np.allclose(f(theta), lc.observed_flux.to_value(u.uJy), rtol=1e-6)
    with pytest.raises(TypeError):
        f.theta(not_a_parameter=1, redshift=0.2)
    with pytest.raises(TypeError):
        f.theta()                                                   # redshift is required
    with pytest.raises(UnitError):
        f.theta(velocity=3e3, redshift=0.2)


def test_parameter_table():
    t = get_model("_toy").parameter_table()
    assert list(t["name"]) == list(get_model("_toy").parameter_names)
    row = t[list(t["name"]).index("velocity")]
    assert row["unit"] == "km / s" and row["default"] == 1e3 and row["prior"] == "uniform"
    assert (row["low"], row["high"]) == (1e2, 1e4)
    assert np.isnan(t["default"][-1]) and t["prior"][-1] == "uniform"   # redshift: required


def test_luminosity_distance_override():
    m = get_model("_toy")
    a = m.evaluate(T_OBS, BANDS, redshift=0.1, luminosity_distance=460 * u.Mpc)
    b = m.evaluate(T_OBS, BANDS, redshift=0.1, luminosity_distance=920 * u.Mpc)
    ok = a.flare_flux > 0
    assert np.allclose(a.flare_flux[ok] / b.flare_flux[ok], 4.0)
