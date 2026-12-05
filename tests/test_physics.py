"""Core physics (darkflare.physics): closed forms against quadrature and the papers' normalisations."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from darkflare.backend import NUMPY as xp
from darkflare.constants import C_CGS, DAY_CGS, G_CGS, M_SUN_CGS, KM_S_CGS
from darkflare.physics import accretion, kicks, vertical, shells, jets, radiation, lightcurves


def test_accretion_normalisations():
    # Ma et al. (2024) eq. 2: 2.2e26 g/s for 100 Msun, 1e-10 g/cm^3, 1e7 cm/s
    assert accretion.bhl_rate(100 * M_SUN_CGS, 1e-10, 1e7) == pytest.approx(2.2e26, rel=0.01)
    # eq. 3: 1e45 erg/s for eta_w = 0.1, 1e26 g/s, 1e10 cm/s; eq. 12: ~1e46 for eta_j = 0.1
    assert accretion.wind_power(0.1, 1e26, 1e10) == pytest.approx(1e45)
    assert accretion.jet_power(0.1, 1e26) == pytest.approx(9e45, rel=0.01)
    assert accretion.wind_mass_rate(1e45, 1e10) == pytest.approx(2e25)
    # Chen & Dai (2024) eq. 4: the rate is 1.6e6 Mdot_Edd with Mdot_Edd = L_Edd / (0.1 c^2)
    edd = accretion.eddington_luminosity(100 * M_SUN_CGS) / (0.1 * C_CGS**2)
    assert accretion.bhl_rate(100 * M_SUN_CGS, 1e-10, 1e7) / edd == pytest.approx(1.6e6, rel=0.05)
    assert accretion.bhl_timescale(100 * M_SUN_CGS, 10**2.5 * KM_S_CGS) / DAY_CGS == pytest.approx(4.9, rel=0.02)


def test_kicks():
    q = np.linspace(0.01, 1, 2000)
    v = kicks.mass_ratio_kick(q) / KM_S_CGS
    assert v[-1] == pytest.approx(0.0, abs=1e-9) and 170 < v.max() < 180     # Campanelli: max ~175 km/s
    m = 100 * M_SUN_CGS
    a = 1e11
    assert kicks.inspiral_time(a, m) == pytest.approx(5 / 64 * C_CGS**5 * a**4 / (G_CGS**3 * m**3))
    assert kicks.hill_radius(1.0, 3.0, 1.0) == pytest.approx(1.0)


@pytest.mark.parametrize("h", [0.0, 0.5, 2.0, 5.0])
def test_gaussian_disk_integrals(h):
    rho0, H, kappa = 1e-9, 1.0, 1e9          # dimensionless test units
    tau = quad(lambda s: kappa * rho0 * np.exp(-0.5 * s**2), h, np.inf)[0]
    assert np.exp(vertical.log_optical_depth_above(h, kappa, rho0, H)) == pytest.approx(tau, rel=1e-8)
    assert vertical.height_at_optical_depth(tau, kappa, rho0, H) == pytest.approx(h, abs=1e-8)
    M = quad(lambda r: 4 * np.pi * r**2 * rho0 * np.exp(-0.5 * r**2), 0, h)[0]
    assert vertical.enclosed_mass(h, rho0, H) == pytest.approx(M, rel=1e-6, abs=1e-20)
    b = h + 1.3
    td = quad(lambda r: 6 * kappa * rho0 * np.exp(-0.5 * r**2) * (r - h) / C_CGS, h, b)[0]
    assert vertical.diffusion_time(h, b, kappa, rho0, H) == pytest.approx(td, rel=1e-8)
    assert vertical.height_at_optical_depth(1e30, kappa, rho0, H) == 0.0     # thinner than asked


def test_log_erfc_continuity():
    x = np.linspace(9.9, 10.1, 5)
    from scipy.special import erfc
    assert np.allclose(vertical.log_erfc(x), np.log(erfc(x)), rtol=1e-8)
    assert np.isfinite(vertical.log_erfc(np.array(30.0)))


def test_weaver_inverse():
    L, rho, t = 1e45, 1e-9, 1e5
    R = shells.weaver_radius(L, rho, t)
    assert shells.WEAVER_COEFF == pytest.approx(0.763, rel=1e-3)        # (125 / 154 pi)^{1/5}
    assert shells.weaver_time(R, L, rho) == pytest.approx(t)


def test_reverse_shock_equilibrium():
    v_s, v_w = 1e8, 1e10
    x = shells.reverse_shock_ratio(v_s, v_w)
    assert (4 / 3) * v_s / x**2 - v_w / 3 == pytest.approx(x * v_s, rel=1e-8)   # eq. 6 with v_rs = x v_s


@pytest.mark.slow
def test_thin_shell_matches_full_reverse_shock_equation():
    """The equilibrium reverse shock reproduces the stiff eq. 6 of Ma et al. (2024) to < 1 %."""
    rho0, H, cs, kappa = 6.87e-9, 4.9e13, 2e6, 0.4
    m, vw = 150 * M_SUN_CGS, 1e10
    Lw = accretion.wind_power(0.63, accretion.bhl_rate(m, rho0, 3e7), vw)
    mw = 2 * Lw / vw**2
    eq = shells.thin_shell_breakout(Lw, vw, m, rho0, H, cs, kappa)
    t0 = (0.6 * shells.WEAVER_COEFF * (Lw / rho0) ** 0.2 / (0.1 * vw)) ** 2.5
    R0 = shells.weaver_radius(Lw, rho0, t0)
    v0 = 0.6 * R0 / t0

    def f(t, y):
        R, v, E, Rrs, Eth = y
        rho = vertical.density(R, rho0, H)
        Ms = vertical.enclosed_mass(R, rho0, H)
        P = E / (2 * np.pi * (R**3 - Rrs**3))
        dv = (4 * np.pi * R**2 * (P - rho * cs**2) - G_CGS * (m + 0.5 * Ms) * Ms / R**2
              - v * 4 * np.pi * R**2 * rho * v) / Ms
        v2 = (R / Rrs) ** 2 * v
        vrs = 4 / 3 * v2 - vw / 3
        dE = 0.5 * mw * (1 - vrs / vw) * (vw**2 - v2**2) - 4 * np.pi * R**2 * P * v
        return [v, dv, dE, vrs, 4.5 * np.pi * R**2 * rho * v**3]

    def bo(t, y):
        return float(vertical.log_optical_depth_above(y[0], kappa, rho0, H) - np.log(C_CGS / y[1]))
    bo.terminal, bo.direction = True, -1
    y0 = [R0, v0, 5 / 11 * Lw * t0, shells.reverse_shock_ratio(v0, vw) * R0, 4.5 * np.pi * R0**2 * rho0 * v0**3 * t0]
    sol = solve_ivp(f, (t0, 1e9), y0, method="Radau", rtol=1e-7, atol=[1, 1, 1e30, 1, 1e30], events=bo)
    assert float(eq["ok"])
    assert float(eq["t_bo"]) == pytest.approx(sol.t_events[0][0], rel=0.01)
    assert float(eq["E_th"]) == pytest.approx(sol.y_events[0][0][4], rel=0.01)


def test_jet_breakout_and_temperatures():
    L_j, rho, H, th0, kappa = 1e46, 1e-9, 1e13, 0.17, 0.34
    jb = jets.jet_breakout(L_j, rho, H, th0, kappa)
    assert jb["ok"]
    # eq. 11: the head is d_bre below the surface at breakout
    assert jb["beta_h"] * C_CGS * jb["t_bre"] + jb["d_bre"] == pytest.approx(H, rel=1e-8)
    assert jb["beta_h"] == pytest.approx(jets.head_velocity(jets.collimation_parameter(L_j, rho, jb["t_bre"], th0)))
    assert jb["L_h"] == pytest.approx(jb["Sigma_j"] * rho * jb["beta_h"] ** 3 * C_CGS**3)            # eq. 14
    # Ma et al. (2024) eq. 14 normalisation: 2.7e45 erg/s for Sigma = 1e24, rho = 1e-10, beta = 1
    assert 1e24 * 1e-10 * C_CGS**3 == pytest.approx(2.7e45, rel=0.01)
    # the cocoon energy integral (Ma eq. 15) is below Chen & Dai's eq. 12, L t (1 - beta_h(t)),
    # because 1 - beta_h grows with time
    E = jets.cocoon_energy_integral(L_j, rho, th0, jb["t_bre"])
    assert 0.5 * jb["E_c"] < E < jb["E_c"] < L_j * jb["t_bre"]
    # Comptonized temperature solves T xi(T)^2 = T_bb eta^2 (eq. 20) below the cap
    T_bb, eta, rho2 = 1e6, 30.0, 1e-9
    T = radiation.radiation_temperature(T_bb, eta, rho2, cap_kev=1e6)
    assert T * radiation.comptonization_factor(T, rho2) ** 2 == pytest.approx(T_bb * eta**2, rel=1e-6)
    assert radiation.radiation_temperature(1e6, 0.5, rho2) == pytest.approx(1e6)               # eta < 1
    assert radiation.radiation_temperature(1e6, 1e6, rho2) == pytest.approx(100e3 * radiation.EV_K)


def test_breakout_cooling_light_curve():
    t_bo, t_d, E = 10.0, 3.0, 5.0
    t = np.linspace(0, 200, 200001)
    log_L, on = lightcurves.log_breakout_cooling(t, t_bo, t_d, E, xp)
    L = np.where(on, np.exp(log_L), 0.0)
    assert np.all(L[t <= t_bo] == 0)
    assert np.trapezoid(L, t) == pytest.approx(E, rel=1e-4)                     # radiates E
    assert L.max() == pytest.approx((1 - 1 / np.e) * E / t_d, rel=1e-4)        # peak at t_bo + t_d
    assert t[np.argmax(L)] == pytest.approx(t_bo + t_d, abs=1e-3)
