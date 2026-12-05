from pathlib import Path

import numpy as np
import pytest
import astropy.units as u
from scipy.integrate import quad

from darkflare import get_model
from darkflare.constants import C_CGS, DAY_CGS
from darkflare.photometry import planck_nu_cgs
from darkflare.models.jrr24 import (_cocoon_height_cgs, _legacy_agn_fnu, _legacy_cocoon, ho08_log_nulnu,
                                    LAMBDA_REF_CM, KAPPA)

LEGACY = Path(__file__).resolve().parent / "data" / "legacy" / "jrr24.npz"

# Fig. 4 of the paper: remnant of 100 Msun, 800 km/s, a = 5000 R_g, z0 = 5 h_d, z = 0.438
FIG4 = dict(binary_mass=100 * u.Msun, radius_rg=5000, kick_velocity=800 * u.km / u.s, redshift=0.438)


def _legacy_pars(d, case):
    g = lambda k: float(d[f"{case}__{k}"])
    return dict(smbh_mass=g("M_SMBHs0") * u.Msun, binary_mass=g("M_BBHs0") * u.Msun, redshift=g("zrs0"),
                radius_rg=g("fas0"), kick_velocity=g("vks0") * u.km / u.s, kick_angle=g("th_k_deg") * u.deg,
                jet_opening_angle=g("th_0_deg") * u.deg, eddington_ratio=0.05)


@pytest.mark.parametrize("case", ["case0", "case1"])
@pytest.mark.parametrize("band", "gri")
def test_jrr24_legacy_reproduces_original_code(case, band):
    d = np.load(LEGACY)
    pars = _legacy_pars(d, case)
    m = get_model("jrr24")
    t = d[f"{case}__time_day"]
    lc = m.evaluate(t * u.day, f"lsst2016-{band}", legacy=True, **pars)
    ref = d[f"{case}__appmag_{band}"]
    if case == "case0":                      # flare starts after the 400-day window: all padding
        assert not lc.visible.any() and np.all(ref == 30.01)
        return
    # the original code writes AGN + flare where the flare is sampled, the AGN alone around it
    assert lc.visible.sum() == 20
    ours = np.where(lc.visible, lc.magnitude("total").value, lc.magnitude("agn_flux").value)
    sel = ref < 30
    assert np.max(np.abs(ours[sel] - ref[sel])) < 1e-3


def test_jrr24_legacy_photosphere_matches_recorded_values():
    d = np.load(LEGACY)
    m = get_model("jrr24")
    p = {**m._params_cgs(_legacy_pars(d, "case1")), "merger_height": 5.0}
    t = d["case1__time_day"] * DAY_CGS / (1 + p["redshift"])
    T, R = m.photosphere_cgs(t, p, legacy=True)
    on = R > 0
    assert np.allclose(T[on], d["case1__flare_Teff_K"], rtol=1e-12)
    assert np.allclose(R[on], d["case1__flare_R_cm"], rtol=1e-12)


def test_jrr24_paper_chain_matches_legacy_chain_on_the_same_disk():
    """Same disk (FKR, alpha = 0.3): differences are only rounded constants, c_s and m_u vs m_p."""
    m = get_model("jrr24", disk="fkr")
    p = m._params_cgs(dict(smbh_mass=3e7 * u.Msun, eddington_ratio=0.03, binary_mass=150 * u.Msun,
                           radius_rg=5000, kick_velocity=1000 * u.km / u.s, redshift=0.438))
    ours, leg = m.cocoon(p), _legacy_cocoon({**p, "merger_height": 5.0})
    for k in ("t_c", "M0", "E0", "R0", "T0", "u0", "t_max", "t_emerge"):
        assert ours[k] == pytest.approx(leg[k], rel=0.02), k


@pytest.mark.parametrize("Ms, mdot, delay", [(6e6, 0.03, 16.9), (3e7, 0.03, 75.9), (6e6, 0.1, 20.7),
                                             (3e7, 0.1, 100.7)])
def test_jrr24_reproduces_fig4_delays(Ms, mdot, delay):
    """Delay of the first SED (at t_max), eq. 29, with the paper code's disk."""
    m = get_model("jrr24", disk="fkr", onset="t_max")
    c = m.cocoon(m._params_cgs(dict(smbh_mass=Ms * u.Msun, eddington_ratio=mdot, **FIG4)))
    assert (1.438 * (c["t_emerge"] + c["t_max"]) / DAY_CGS) == pytest.approx(delay, rel=0.05)


def test_jrr24_fig2_components():
    """Fig. 2 (150 Msun, 3e7 Msun, 0.03, a = 5000 R_g, z0 = 5 h_d) at v_k = 1000 km/s."""
    m = get_model("jrr24", disk="fkr")
    c = m.cocoon(m._params_cgs(dict(smbh_mass=3e7 * u.Msun, eddington_ratio=0.03, binary_mass=150 * u.Msun,
                                    radius_rg=5000, kick_velocity=1000 * u.km / u.s, redshift=0.438)))
    days = {k: 1.438 * c[k] / DAY_CGS for k in ("t_ent", "t_j", "t_c", "t_max")}
    assert 30 < days["t_ent"] < 60 and 0.7 < days["t_j"] < 2 and 3 < days["t_c"] < 7 and 8 < days["t_max"] < 20
    assert c["L_tilde_c"] < 1                               # collimated-jet regime (§2.1)


def test_jrr24_cocoon_geometry():
    m = get_model("jrr24")
    p = m._params_cgs({"redshift": 0.1})
    c = m.cocoon(p)
    # z_H in closed form equals c int beta_H dt (eqs. 11-12)
    beta_h = lambda t: 1.0 / (1.0 + (c["B"] * t**-0.8) ** -0.5)
    numeric = C_CGS * quad(beta_h, 0, c["t_c"], limit=200)[0]
    assert float(_cocoon_height_cgs(c["t_c"], c["B"], np)) == pytest.approx(numeric, rel=1e-8)
    # eq. 10 holds at t_c
    ck, sk = np.cos(p["kick_angle"]), np.sin(p["kick_angle"])
    lhs = 2 * c["H"] - 2 * c["R_hl"] * ck
    rhs = c["r_c"] / ck + sk * (c["z_h"] - np.tan(p["kick_angle"]) * c["r_c"]) + c["t_c"] * p["kick_velocity"] * ck
    assert rhs == pytest.approx(lhs, rel=1e-10)
    assert c["M0"] == pytest.approx(c["rho"] * c["V0"]) and c["E_th"] == pytest.approx(c["E0"] / 2)


@pytest.mark.parametrize("onset", ["emergence", "t_max"])
def test_jrr24_light_curve_shape_and_energy(onset):
    m = get_model("jrr24", onset=onset)
    p = m._params_cgs({"redshift": 0.1})
    c = m.cocoon(p)
    start = c["t_emerge"] + (c["t_max"] if onset == "t_max" else 0.0)
    t = start + np.linspace(-1, 60, 6101) * DAY_CGS
    T, R = m.photosphere_cgs(t, p)
    L = 4 * np.pi * R**2 * 5.670374419e-5 * T**4
    late = t > start + 1.0                                  # 1 s past the onset (rounding at the edge)
    assert np.all(L[t < start - 1.0] == 0)
    after = L[late]
    assert after[0] == pytest.approx(c["L0"], rel=1e-3)      # first sample is 0.01 d after onset
    assert np.all(np.diff(after) <= 0)                      # monotonic decline (no heating)
    assert np.trapezoid(after, t[late]) < c["E_th"]         # radiates at most the thermal energy
    alive = R[late] > 0                                     # (switched off once T < 1 K)
    assert alive.sum() > 100 and np.all(np.diff(R[late][alive]) > 0)   # free expansion


def test_jrr24_needs_a_thick_enough_disk():
    """Eq. 4: no cocoon when h_d < f_beta R_HL (slow kicks)."""
    m = get_model("jrr24")
    lc = m.evaluate(np.linspace(0, 400, 50) * u.day, "g", redshift=0.1, kick_velocity=200 * u.km / u.s)
    assert np.all(lc.flare_flux == 0) and not lc.visible.any()


def test_jrr24_agn_normalisation_eq28():
    M, mdot = 1e7 * 1.98840987e33, 0.05
    log_nu = np.log10(C_CGS / LAMBDA_REF_CM)
    f_n = 1e44 * 0.1 * (mdot * 1.39e18 * 1e7 * C_CGS**2 / (1.2572e38 * 1e7)) * (10 / 3)
    assert 10 ** float(ho08_log_nulnu(log_nu, M, mdot)) == pytest.approx(f_n, rel=2e-3)


def test_jrr24_fig6_excess():
    """Fig. 6 top-left: M_s = 5e6, mdot = 0.05, a = 5000 R_g, v_k = 750 km/s, 100 Msun, g (464 nm),
    at t_max: r_nu ~ -0.1 to 0.  Using the paper code's AGN evaluation (observed frequency)."""
    m = get_model("jrr24", disk="fkr", onset="t_max")
    p = m._params_cgs(dict(smbh_mass=5e6 * u.Msun, eddington_ratio=0.05, binary_mass=100 * u.Msun,
                           radius_rg=5000, kick_velocity=750 * u.km / u.s, redshift=0.438))
    c = m.cocoon(p)
    T, R = m.photosphere_cgs(np.array([c["t_emerge"] + c["t_max"] * (1 + 1e-9)]), p)
    nu = C_CGS / 464e-7
    flare = 1.438 * np.pi * R[0] ** 2 * planck_nu_cgs(nu * 1.438, T[0])
    ratio = flare / _legacy_agn_fnu(np.array([nu]), p, 1.0)[0]
    assert 0.7 < ratio < 1.1


def test_jrr24_defaults_give_a_visible_flare_and_options():
    m = get_model("jrr24")
    assert m.visibility_ratio == 0.5
    lc = m.evaluate(np.linspace(0, 60, 601) * u.day, "g", redshift=0.3)
    assert lc.visible.any()
    with pytest.raises(ValueError):
        get_model("jrr24", onset="peak")
    assert KAPPA == pytest.approx(0.3706, rel=1e-3)          # sigma_T (1+X) / (2 m_u), X = 0.85
