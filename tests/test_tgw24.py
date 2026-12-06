from pathlib import Path

import numpy as np
import pytest
import astropy.units as u

from darkflare import get_model
from darkflare.constants import C_CGS, DAY_CGS, G_CGS, M_SUN_CGS, PC_CGS
from darkflare.disk.shakura_sunyaev import three_zone_cgs
from darkflare.models._disk import MDOT_EDD_PER_MSUN_CGS
from darkflare.models.tgw24 import evolution_cgs

LEGACY = Path(__file__).resolve().parent / "data" / "legacy" / "tgw24.npz"


def _rg(M_msun, R_pc):
    return R_pc * PC_CGS / (G_CGS * M_msun * M_SUN_CGS / C_CGS**2)


# Table 1 + Table 2 of the paper, pair 1 (J1249+3449 / GW190403): shock-cooling inputs
PAIR1 = dict(redshift=1e-4, luminosity_distance=3 * u.Gpc, smbh_mass=10**8.6 * u.Msun,
             binary_mass=111 * u.Msun, radius_rg=_rg(10**8.6, 0.1), eddington_ratio=0.06,
             jet_bhl_factor=40, delay_correction=3, jet_opening_angle=0.2 * u.rad,
             aspect_ratio=0.004, density=1e-11 * u.g / u.cm**3)


@pytest.mark.parametrize("case", ["case0", "case1"])
@pytest.mark.parametrize("band, key", [("g", "appmag_g"), ("r", "appmag_r"), ("u", "appmag_labelled_i_is_u")])
def test_tgw24_legacy_reproduces_original_code(case, band, key):
    d = np.load(LEGACY)
    pars = dict(redshift=float(d["meta__z"]), luminosity_distance=float(d["meta__dl_mpc"]) * u.Mpc,
                smbh_mass=float(d[f"{case}__M_smbh"]) * u.Msun, binary_mass=float(d[f"{case}__m_bh"]) * u.Msun,
                radius_rg=_rg(float(d[f"{case}__M_smbh"]), float(d[f"{case}__R_bh"])),
                eddington_ratio=float(d[f"{case}__Mdot_smbh"]),
                jet_opening_angle=float(d[f"{case}__theta0"]) * u.rad)
    m = get_model("tgw24")
    s = m.cocoon(m._params_cgs(pars), legacy=True)
    for name, ref in (("H", "H_cm"), ("rho", "rho_cgs"), ("v_ej", "v_ej_cm_s"), ("t_pl", "t_pl_s"),
                      ("t_sph", "t_sph_s"), ("t_diff", "t_diff_s"), ("t_break", "t_break_s")):
        assert s[name] == pytest.approx(float(d[f"{case}__{ref}"]), rel=1e-12)
    t = d[f"{case}__time_day"]
    lc = m.evaluate(t * u.day, band, legacy=True, **pars)
    ours = np.where(lc.visible, lc.magnitude("flare_flux").value, np.nan)
    ref = d[f"{case}__{key}"]
    assert np.array_equal(np.isfinite(ours), np.isfinite(ref))          # same visibility mask
    bright = np.isfinite(ref) & (ref < 40)
    assert bright.sum() > 100
    assert np.max(np.abs(ours[bright] - ref[bright])) < 2e-3


def test_tgw24_forward_chain_reproduces_table2_pair1():
    m = get_model("tgw24", disk="free")
    s = m.cocoon(m._params_cgs(PAIR1))
    assert s["beta_c"] == pytest.approx(0.2, rel=0.15)                  # Table 2: 0.2
    assert s["L_jet"] == pytest.approx(1e48, rel=0.3)                   # Table 2: 1e48 erg/s
    assert s["T_bb"] == pytest.approx(1.4e4, rel=0.05)                  # Table 2: 1.4e4 K
    assert s["t_break"] / DAY_CGS == pytest.approx(0.9, rel=0.1)        # Table 2: 0.9 d
    assert s["t_diff"] / DAY_CGS == pytest.approx(45.3, rel=0.35)       # Table 1 duration (inputs rounded)


def test_tgw24_fig3_pair1():
    """Fig. 3a-c, pair 1: plateau ~1e49 erg/s at 6e5 K for ~2e2 s; g-band peak ~18 mag near t_diff."""
    m = get_model("tgw24", disk="free")
    s = m.cocoon(m._params_cgs(PAIR1))
    assert s["L_0"] == pytest.approx(8e48, rel=0.3)
    assert s["T_bb0"] == pytest.approx(6e5, rel=0.1)
    assert 100 < s["t_pl"] < 500 and 5e4 < s["t_sph"] < 5e5
    _, _, extra = evolution_cgs(np.array([1.0]), s)
    assert float(extra["n"]) == pytest.approx(-0.038, abs=0.01)          # the value hard-coded in the original code
    t = np.linspace(1, 300, 300) * u.day
    mag = m.evaluate(t, "g", **PAIR1).magnitude("flare_flux").value
    # the figure is pi (1.24 mag) fainter, like eq. 17
    assert mag.min() + 2.5 * np.log10(np.pi) == pytest.approx(17.9, abs=0.3)
    assert t[mag.argmin()].value == pytest.approx(s["t_diff"] / DAY_CGS, rel=0.15)


def test_tgw24_light_curve_is_continuous_and_follows_eq23():
    m = get_model("tgw24", disk="free")
    s = m.cocoon(m._params_cgs(PAIR1))
    for name in ("t_pl", "t_sph", "t_diff"):
        L, T, _ = evolution_cgs(s[name] * np.array([1 - 1e-9, 1 + 1e-9]), s)
        assert L[1] == pytest.approx(L[0], rel=1e-6) and T[1] == pytest.approx(T[0], rel=1e-6)
    x = np.array([1.0, 1.5, 2.5])
    L, T, _ = evolution_cgs(x * s["t_diff"], s)
    assert np.allclose(L, s["L_sc"] * np.exp(-0.5 * (x**2 - 1)), rtol=1e-12)
    assert np.allclose(T, s["T_bb"] * x**-0.5, rtol=1e-12)
    L, T, _ = evolution_cgs(np.array([0.5 * s["t_pl"]]), s)
    assert L[0] == pytest.approx(s["L_0"]) and T[0] == pytest.approx(s["T_bb0"])
    # nothing before the breakout, t = t_break after the merger
    lc = m.evaluate([0.5 * s["t_break"]] * u.s, "g", **{**PAIR1, "redshift": 1e-8})
    assert lc.luminosity[0].value == 0


def test_tgw24_disk_modes():
    pars = dict(redshift=0.3, smbh_mass=1e8 * u.Msun, radius_rg=3e3, eddington_ratio=0.1)
    ss = get_model("tgw24", disk="ss")
    p = ss._params_cgs(pars)
    d = ss.disk.state_cgs(p)
    M = 1e8 * M_SUN_CGS
    H, rho, zone = three_zone_cgs(M, 0.1 * MDOT_EDD_PER_MSUN_CGS * 1e8, 3e3 * G_CGS * M / C_CGS**2, 0.1)
    assert d["H"] == pytest.approx(H) and d["rho"] == pytest.approx(rho) and zone in (1, 2)
    for disk in ("sg03", "ss"):
        lc = get_model("tgw24", disk=disk).evaluate([20, 60, 120] * u.day, "g", **pars)
        assert np.all(np.isfinite(lc.flare_flux.value)) and lc.flare_flux.max().value > 0


def test_tgw24_breakout_and_shock_cooling_windows_add_up():
    """The two components are disjoint time windows of the same curve: X-ray early, optical late."""
    full, bo, sc = (get_model("tgw24", components=c) for c in (("breakout", "shock_cooling"), "breakout", "shock_cooling"))
    for band, t in (("swift-xrt", np.geomspace(0.25, 0.4, 400)), ("g", np.geomspace(0.3, 200, 400))):
        f = [m.evaluate(t * u.day, band, redshift=0.2).flare_flux.value for m in (full, bo, sc)]
        assert np.allclose(f[0], f[1] + f[2], rtol=1e-12, atol=0)
        assert np.all((f[1] == 0) | (f[2] == 0))
    tx, tg = np.geomspace(0.25, 0.4, 400) * u.day, np.geomspace(1, 200, 400) * u.day
    assert bo.evaluate(tx, "swift-xrt", redshift=0.2).flare_flux.max() > 1e3 * sc.evaluate(tx, "swift-xrt", redshift=0.2).flare_flux.max()
    assert sc.evaluate(tg, "g", redshift=0.2).flare_flux.max() > 10 * bo.evaluate(tg, "g", redshift=0.2).flare_flux.max()
    with pytest.raises(ValueError):
        get_model("tgw24", components="jet_head")
    with pytest.raises(ValueError):                 # the legacy curve has no breakout phase
        sc.evaluate(tg, "g", redshift=0.2, legacy=True)
