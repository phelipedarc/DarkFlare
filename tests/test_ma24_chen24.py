import numpy as np
import pytest
import astropy.units as u

from darkflare import get_model, available_models
from darkflare.constants import C_CGS, DAY_CGS, G_CGS, SIGMA_SB_CGS

ALL_MA = ("outflow", "jet_head", "jet_cocoon", "disk_cocoon")


# --------------------------------------------------------------------------- ma24
def test_ma24_outflow_breakout_and_energy():
    m = get_model("ma24")
    p = m._params_cgs({"redshift": 0.1})
    b = m.breakouts(p)["outflow"]
    assert bool(b["ok"]) and b["R_bo"] < b["R"]                    # breakout below the photosphere
    t = b["start"] + np.linspace(-1, 400, 400001) * DAY_CGS
    T, R = m.photosphere_cgs(t, p)
    L = 4 * np.pi * R**2 * SIGMA_SB_CGS * T**4
    assert np.all(L[t < b["start"]] == 0)
    assert np.trapezoid(L, t) == pytest.approx(b["E"], rel=1e-3)   # eq. 19 radiates E_th
    assert t[np.argmax(L)] == pytest.approx(b["start"] + b["t_d"], rel=1e-3)
    assert np.allclose(R[L > 0], b["R"])                           # eq. 20: T_eff at R_ph


def test_ma24_components_add_up_and_parameters():
    t = np.linspace(1, 60, 60) * u.day
    kw = dict(redshift=0.2)
    total = get_model("ma24", components=ALL_MA).evaluate(t, "g", **kw).flare_flux
    parts = sum(get_model("ma24", components=(c,)).evaluate(t, "g", **kw).flare_flux for c in ALL_MA)
    assert np.allclose(total, parts, rtol=1e-10)
    assert "wind_velocity" in get_model("ma24").parameter_names
    assert "jet_efficiency" not in get_model("ma24").parameter_names
    assert "jet_cocoon_fraction" in get_model("ma24", components="jet_cocoon").parameter_names
    with pytest.raises(ValueError):
        get_model("ma24", components="breakout")


def test_ma24_cocoon_radius_expands():
    m = get_model("ma24", components="disk_cocoon")
    p = m._params_cgs({"redshift": 0.1})
    c = m.breakouts(p)["disk_cocoon"]
    t = c["start"] + np.array([0.5, 1.0, 2.0]) * c["t_d"]
    _, R = m.photosphere_cgs(t, p)
    assert np.allclose(R, c["R0"] + c["v"] * (t - c["start"]))


# --------------------------------------------------------------------------- chen24
@pytest.mark.parametrize("M, R, v, delay_days", [(1e8, 700, 10**2.5, 5), (1e8, 1e4, 100, 154), (1e7, 1e4, 10**2.5, 5)])
def test_chen24_delays_of_section_5(M, R, v, delay_days):
    """§5.1: delays ~5, 154 and 5 d, dominated by t_BHL (eq. 31)."""
    m = get_model("chen24")
    s = m.jet(m._params_cgs(dict(smbh_mass=M * u.Msun, radius_rg=R, kick_velocity=v * u.km / u.s, redshift=0.1)))
    assert bool(s["ok"])
    assert s["start"] / DAY_CGS == pytest.approx(delay_days, rel=0.1)
    # components in the paper's bands: hard X-ray breakout, EUV disk cocoon, soft X-ray jet cocoon
    kev = 1.0 / 1.1604518e7
    assert s["jet_breakout"]["T"] * kev > 10
    assert 1e4 < s["disk_cocoon"]["T"] < 3e5
    assert s["jet_cocoon"]["T"] > s["disk_cocoon"]["T"]


def test_chen24_family_components_and_cavity():
    assert available_models("xray") == ["chen24"] and "ma24" in available_models("optical")
    t = np.linspace(4.5, 6.5, 200) * u.day
    tot = get_model("chen24").evaluate(t, "swift-xrt", redshift=0.05).flare_flux
    parts = sum(get_model("chen24", components=(c,)).evaluate(t, "swift-xrt", redshift=0.05).flare_flux
                for c in ("jet_breakout", "disk_cocoon", "jet_cocoon"))
    assert np.allclose(tot, parts, rtol=1e-10)
    m0, m1 = get_model("chen24"), get_model("chen24", cavity=True)
    p = m0._params_cgs({"redshift": 0.1})
    assert m1.jet(p)["start"] > m0.jet(p)["start"]


@pytest.mark.parametrize("M, R, vk, paper_days", [(1e8, 700, 10**2.5, 31), (1e8, 1e4, 1e2, 1314), (1e7, 1e4, 10**2.5, 80)])
def test_chen24_cavity_delay_matches_paper(M, R, vk, paper_days):
    """§5.1 delays with the cavity: r_cav = r_Hill of the pre-merger binary (within the disk-table offset)."""
    m = get_model("chen24", cavity=True)
    p = m._params_cgs({"redshift": 0.1, "smbh_mass": M * u.Msun, "radius_rg": R, "kick_velocity": vk * u.km / u.s})
    s = m.jet(p)
    r_hill = p["radius_rg"] * G_CGS * p["smbh_mass"] / C_CGS**2 * (p["binary_mass"] / (3 * p["smbh_mass"])) ** (1 / 3)
    assert np.isclose(s["t_kick"], r_hill / p["kick_velocity"], rtol=1e-12)
    delay = (s["start"] + s["jet_breakout"]["t_diff"]) / 86400.0
    assert abs(delay / paper_days - 1) < 0.1


@pytest.mark.parametrize("name, kw", [("ma24", {}), ("ma24", {"components": ALL_MA}), ("chen24", {})])
@pytest.mark.parametrize("band", ["g", "swift-xrt"])
def test_jax_matches_numpy(name, kw, band):
    jax = pytest.importorskip("jax")
    m = get_model(name, **kw)
    t = np.linspace(0.5, 120 if name == "ma24" else 10, 60) * u.day
    theta = np.array([p.default.to_value(p.unit) if p.default is not None else 0.3 for p in m.all_parameters])
    f_np = m.compile(t, band, output="flare_flux")
    f_jx = m.compile(t, band, output="flare_flux", backend="jax")
    a, b = f_np(theta), np.asarray(f_jx(theta))
    big = a > 1e-12 * a.max() if a.max() > 0 else a != 0
    assert np.allclose(a[big], b[big], rtol=1e-8)
    grad = jax.grad(lambda th: f_jx.jitted(th).sum())(theta)
    assert np.all(np.isfinite(np.asarray(grad)))


def _prior_draws(m, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        th = []
        for p in m.all_parameters:
            lo, hi = p.prior.low.to_value(p.unit), p.prior.high.to_value(p.unit)
            th.append(rng.uniform(max(lo, 0.01), hi) if p.prior.kind == "uniform"
                      else np.exp(rng.uniform(np.log(lo), np.log(hi))))
        out.append(th)
    return np.array(out)


def test_ma24_outflow_start_past_breakout_still_flares():
    """v_w = 3000 km/s: the v_w/10 Weaver state lies at 3 H, past breakout; the shell now starts inside the disk."""
    m = get_model("ma24")
    p = m._params_cgs({"redshift": 0.1, "wind_velocity": 3000 * u.km / u.s})
    out = m.breakouts(p)
    b = out["outflow"]
    assert bool(b["ok"]) and 2.5 < b["R_bo"] / out["H"] < 3.5
    assert b["t_bo"] / DAY_CGS == pytest.approx(22.7, rel=0.05)
    t = np.linspace(1, 200, 400) * u.day
    assert m.evaluate(t, "g", redshift=0.1, wind_velocity=3000 * u.km / u.s).flare_flux.max() > 0


def test_ma24_outflow_prior_draws_finite_grad():
    """Random prior draws: breakout below c, NumPy = JAX, and finite jax.grad (no runaway after breakout)."""
    jax = pytest.importorskip("jax")
    from darkflare.constants import C_CGS
    m = get_model("ma24")
    t = np.logspace(-2, 4, 120) * u.day
    f_np = m.compile(t, "g", output="flare_flux")
    f_jx = m.compile(t, "g", output="flare_flux", backend="jax")
    grad = jax.jit(jax.grad(lambda th: f_jx.jitted(th).sum()))
    scales = np.array([p.scale_to_kernel for p in m.all_parameters])
    names = [p.name for p in m.all_parameters]
    n_ok = 0
    for th in _prior_draws(m, 50, seed=3):
        b = m.breakouts(dict(zip(names, th * scales)))["outflow"]
        assert np.isfinite(b["R_bo"]) and np.isfinite(b["E"]) and 0 < b["v_bo"] < C_CGS
        n_ok += bool(b["ok"])
        a, c = f_np(th), np.asarray(f_jx(th))
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(c))
        big = a > 1e-12 * a.max() if a.max() > 0 else a != 0
        assert np.allclose(a[big], c[big], rtol=1e-8)
        assert np.all(np.isfinite(np.asarray(grad(th))))
    assert n_ok > 35
