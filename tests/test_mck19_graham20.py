from pathlib import Path

import numpy as np
import pytest
import astropy.units as u

from darkflare import get_model
from darkflare.constants import DAY_CGS, KM_S_CGS, M_SUN_CGS, SIGMA_SB_CGS, YEAR_CGS
from darkflare.models.mck19 import hill_radius_cgs

LEGACY = Path(__file__).resolve().parent / "data" / "legacy" / "mck19.npz"


# --------------------------------------------------------------------------- mck19
@pytest.mark.parametrize("case", ["case0", "case1"])
@pytest.mark.parametrize("band", "gri")
def test_mck19_legacy_reproduces_original_code(case, band):
    d = np.load(LEGACY)
    z, D = float(d["meta__z"]), float(d["meta__dl_mpc"])
    ref = d[f"{case}__absmag_{band}"] + 5 * (np.log10(D * 1e6) - 1)
    t = d[f"{case}__time_day"]
    lc = get_model("mck19").evaluate(
        t * u.day, band, legacy=True, redshift=z, luminosity_distance=D * u.Mpc,
        smbh_mass=float(d[f"{case}__M_smbh"]) * u.Msun, binary_mass=float(d[f"{case}__M_bh"]) * u.Msun,
        radius_rg=float(d[f"{case}__r_bh"]), kick_velocity=float(d[f"{case}__v_kick"]) * u.km / u.s)
    ours = lc.magnitude("total").value
    # where the legacy curve is dominated by its 270-1600 K AGN sphere (38-103 mag)
    # the deep Wien tail is integrated differently; compare strictly elsewhere
    bright = (t > 0) & (ref < 40)
    assert bright.sum() > 100
    assert np.max(np.abs(ours[bright] - ref[bright])) < 2e-3
    assert np.max(np.abs(ours - ref)) < 2e-2
    assert lc.temperature[0].value == pytest.approx(float(d[f"{case}__T_flare_K"]))
    assert lc.radius.max().value == pytest.approx(float(d[f"{case}__r_hotspot_cm"]), rel=1e-12)


@pytest.mark.parametrize("M, expected", [(1e6, (-2.0, 0.0)), (1e9, (-2.0, 0.0))])
def test_mck19_reproduces_paper_figures(M, expected):
    """Figs. 1-2: log(g-band hotspot / AGN) for M_b = 65, v = 100 km/s, mdot = 0.1, R_H > H."""
    m = get_model("mck19", disk="free")
    ratios = []
    for log_a in (2.7, 3.75):
        t_uv = hill_radius_cgs(M * M_SUN_CGS, 65 * M_SUN_CGS, 10**log_a) / (5 * 100 * KM_S_CGS)
        lc = m.evaluate([t_uv * 1.001] * u.s, "g", smbh_mass=M * u.Msun, binary_mass=65 * u.Msun,
                        radius_rg=10**log_a, kick_velocity=100 * u.km / u.s, eddington_ratio=0.1,
                        aspect_ratio=1e-6, redshift=1e-3)
        ratios.append(np.log10((lc.flare_flux / lc.agn_flux).value[0]))
    assert ratios[0] == pytest.approx(expected[0], abs=0.15)
    assert ratios[1] == pytest.approx(expected[1], abs=0.15)


def test_mck19_temperature_and_timescales():
    m = get_model("mck19", disk="free")
    pars = dict(smbh_mass=1e8 * u.Msun, binary_mass=65 * u.Msun, radius_rg=1e3,
                kick_velocity=200 * u.km / u.s, aspect_ratio=1e-6, redshift=0.0001)
    T = m.temperature([1.0] * u.day, **pars)
    assert T[0].value == pytest.approx(4e5)                       # 1e5 K (v/100)^2
    R_H = hill_radius_cgs(1e8 * M_SUN_CGS, 65 * M_SUN_CGS, 1e3)
    assert R_H / (1.477e13) == pytest.approx(1e3 * (65e-8 / 3) ** (1 / 3), rel=1e-3)


def _radiated_energy(model, **pars):
    """Bolometric energy from the photosphere kernel (source frame)."""
    p = model._params_cgs(pars)
    t = np.concatenate([np.linspace(0, 2, 200001), np.linspace(2, 40, 200001)[1:]]) * YEAR_CGS
    T, R = model.photosphere_cgs(t, p)
    return np.trapezoid(4 * np.pi * R**2 * SIGMA_SB_CGS * T**4, t)


def test_mck19_buried_hotspot_conserves_energy():
    m = get_model("mck19", disk="free")
    common = dict(smbh_mass=1e8 * u.Msun, binary_mass=65 * u.Msun, radius_rg=1e3,
                  kick_velocity=100 * u.km / u.s, density=1e-10 * u.g / u.cm**3, redshift=1e-4)
    open_ = _radiated_energy(m, aspect_ratio=1e-6, **common)
    buried = _radiated_energy(m, aspect_ratio=0.02, **common)       # H = 20 r_g > R_H ~ 8.7 r_g
    assert buried == pytest.approx(open_, rel=2e-3)
    lc = m.evaluate([1, 400] * u.day, "g", aspect_ratio=0.02, **common)
    assert lc.temperature[0] < 0.5 * 1e5 * u.K                     # emerges at T_eff < T_0
    assert lc.radius[0] == 0                                       # not yet out at 1 day


def test_mck19_buried_emergence_is_causal():
    m = get_model("mck19", disk="free")
    M, Mb, r = 1e8 * M_SUN_CGS, 65 * M_SUN_CGS, 1e3
    H = 0.05 * r * 1.477e13 * (M / (1e8 * M_SUN_CGS))
    R_H = hill_radius_cgs(M, Mb, r)
    t_light = (H - R_H) / 2.998e10
    for tau in (0.5, 2.0):
        p = m._params_cgs(dict(smbh_mass=1e8 * u.Msun, binary_mass=65 * u.Msun, radius_rg=r,
                               kick_velocity=100 * u.km / u.s, aspect_ratio=0.05, redshift=0.01,
                               density=tau / (m.disk.opacity * H) * u.g / u.cm**3))
        T, R = m.photosphere_cgs(np.array([1.0, 0.99 * t_light, 1.01 * t_light]), p)
        if tau < 1:                                    # optically thin: unburied
            assert T[0] == pytest.approx(1e5) and np.all(R > 0)
        else:                                          # diffusion time < light time
            assert R[0] == 0 and R[1] == 0 and R[2] > 0


def test_mck19_units_equivalence():
    m = get_model("mck19")
    t = [10, 50, 100] * u.day
    a = m.evaluate(t, "g", redshift=0.1, smbh_mass=1e7 * u.Msun, kick_velocity=300 * u.km / u.s)
    b = m.evaluate(t.to(u.s), "g", redshift=0.1, smbh_mass=(1e7 * u.Msun).to(u.kg),
                   kick_velocity=(300 * u.km / u.s).to(u.m / u.s))
    assert np.allclose(a.flare_flux.value, b.flare_flux.value, rtol=1e-12)


# --------------------------------------------------------------------------- graham20
PAPER = dict(smbh_mass=1e8 * u.Msun, binary_mass=100 * u.Msun, radius_rg=700,
             kick_velocity=200 * u.km / u.s, kick_angle=60 * u.deg, eddington_ratio=0.1,
             aspect_ratio=0.01, density=1e-10 * u.g / u.cm**3, optical_depth=100, redshift=0.438)


def test_graham20_timescales_match_paper():
    m = get_model("graham20", disk="free", temperature="shock")
    s = m.timescales_cgs(m._params_cgs(PAPER))
    assert s["t_ram"] / DAY_CGS == pytest.approx(20, rel=0.05)      # eq. 3
    assert s["t_end"] / DAY_CGS == pytest.approx(67, rel=0.05)      # eq. 7
    assert s["t_diff"] / DAY_CGS == pytest.approx(8, rel=0.01)      # eq. 8, tau = 100
    assert s["E_b"] == pytest.approx(3e45, rel=0.05)                # eq. 2
    assert s["T"] == pytest.approx(1.6e6, rel=0.02)                 # T_b = m_H v^2 / 3k
    # eq. 5 normalisation (v_rel = v_k) and eq. 6
    s0 = m.timescales_cgs(m._params_cgs({**PAPER, "aspect_ratio": 1e-9}))
    assert s0["L_bhl"] == pytest.approx(2.5e45, rel=0.02)
    assert s0["t_dec"] / YEAR_CGS == pytest.approx(224, rel=0.03)


def test_graham20_diffusion_conserves_energy():
    m = get_model("graham20", disk="free")
    for tau in (1.0, 100.0, 3000.0):
        pars = {**PAPER, "optical_depth": tau, "redshift": 1e-4}
        s = m.timescales_cgs(m._params_cgs(pars))
        expected = s["E_b"] + s["L_bhl"] * (s["t_stop"] - s["t_ram"])
        assert _radiated_energy(m, **pars) == pytest.approx(expected, rel=1e-3)


def test_graham20_small_tau_recovers_intrinsic_curve():
    m = get_model("graham20", disk="free")
    pars = {**PAPER, "optical_depth": 1e-3, "redshift": 1e-4}
    s = m.timescales_cgs(m._params_cgs(pars))
    lc = m.evaluate([10, 40, 80] * u.day, "g", **pars)
    assert lc.luminosity[0].value < 1e41                            # ram phase only
    assert lc.luminosity[1].value == pytest.approx(s["L_bhl"], rel=1e-3)
    assert lc.luminosity[2].value < 1e-6 * s["L_bhl"]               # remnant has left the disk


def test_graham20_temperature_modes():
    m = get_model("graham20", disk="free")                      # free by default
    assert "temperature" in m.parameter_names
    T = m.temperature([50] * u.day, temperature=7e3 * u.K, **PAPER)
    assert T[0].value == pytest.approx(7e3)
    shock = get_model("graham20", disk="free", temperature="shock")
    assert "temperature" not in shock.parameter_names
    assert shock.temperature([50] * u.day, **PAPER)[0].value == pytest.approx(1.6e6, rel=0.02)
    # the luminosity does not depend on the temperature choice
    a = m.evaluate([60] * u.day, "g", temperature=7e3 * u.K, **PAPER).luminosity
    b = shock.evaluate([60] * u.day, "g", **PAPER).luminosity
    assert a[0].value == pytest.approx(b[0].value, rel=1e-12)


def test_graham20_has_no_legacy():
    with pytest.raises(ValueError):
        get_model("graham20").evaluate([10] * u.day, "g", legacy=True, redshift=0.1)


# --------------------------------------------------------------------------- JAX
@pytest.mark.parametrize("name, disk, extra", [
    ("mck19", "sg03", {}), ("mck19", "free", {"aspect_ratio": 0.01, "density": 1e-10}),
    ("graham20", "sg03", {}), ("graham20", "free", {"aspect_ratio": 0.01, "density": 1e-10,
                                                     "optical_depth": 300}),
    ("graham23", "sg03", {"radius_rg": 300, "kick_velocity": 500}),
    ("graham23", "free", {"aspect_ratio": 0.002, "density": 1e-10, "optical_depth": 1e3}),
    ("tgw24", "sg03", {"radius_rg": 2e3}), ("tgw24", "ss", {"radius_rg": 2e3}),
    ("tgw24", "free", {"aspect_ratio": 0.004, "density": 1e-11, "radius_rg": 2e3}),
    ("jrr24", "sg03", {}), ("jrr24", "fkr", {"radius_rg": 8e3, "kick_velocity": 600}),
    ("jrr24", "free", {"aspect_ratio": 0.005, "density": 3e-9}),
    ("jrr25", "sg03", {"radius_rg": 9e3}), ("jrr25", "ss", {"radius_rg": 2e4, "kick_velocity": 200}),
    ("jrr25", "free", {"aspect_ratio": 0.005, "density": 3e-9})])
@pytest.mark.parametrize("output", ["flare_flux", "agn_flux", "observed_flux"])
def test_jax_matches_numpy(name, disk, extra, output):
    jax = pytest.importorskip("jax")
    m = get_model(name, disk=disk)
    t = np.tile(np.linspace(-5, 300, 60), 3) * u.day
    band = np.repeat(["g", "r", "i"], 60)
    theta = np.array([extra.get(p.name, p.default.to_value(p.unit) if p.default is not None else 0.1)
                      for p in m.all_parameters], float)
    f_np = m.compile(t, band, output=output)
    f_jx = m.compile(t, band, output=output, backend="jax")
    a, b = f_np(theta), np.asarray(f_jx(theta))
    assert np.array_equal(np.abs(a) > 1e-200, np.abs(b) > 1e-200)   # JAX flushes denormals to 0
    big = np.abs(a) > 1e-12 * np.abs(a).max() if np.any(a) else a != 0
    assert np.allclose(a[big], b[big], rtol=1e-9)
    grad = jax.grad(lambda th: f_jx.jitted(th).sum())(theta)
    assert np.all(np.isfinite(np.asarray(grad)))
