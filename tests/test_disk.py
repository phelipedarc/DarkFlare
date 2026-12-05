import numpy as np
import pytest
import astropy.units as u

from darkflare.constants import G_CGS, C_CGS, M_SUN_CGS
from darkflare.disk import DiskTable, gravitational_radius
from darkflare.disk.shakura_sunyaev import fkr_outer_cgs, three_zone_cgs, ss_teff_cgs
from darkflare.disk.tables import trilinear_cgs


def test_fkr_outer_reference_point():
    # FKR eq. 5.49 at its own normalisation: m1 = 1, Mdot = 1e16 g/s, R = 1e10 cm, alpha = 1, f = 1
    H, rho = fkr_outer_cgs(M_SUN_CGS, 1e16, 1e10, 1.0, 0.0)
    assert H == pytest.approx(1.7e8) and rho == pytest.approx(3.1e-8)


def test_three_zone_legacy_switch():
    M = 1e8 * M_SUN_CGS
    Mdot = 0.1 * 1.39e18 * 1e8
    r_s = 2 * G_CGS * M / C_CGS**2
    R = np.array([10.0, 300.0, 1e5]) * r_s
    H, rho, zone = three_zone_cgs(M, Mdot, R, 0.1)
    Hl, rhol, zl = three_zone_cgs(M, Mdot, R, 0.1, legacy=True)
    assert list(zone) == list(zl)
    # outer zone: only f differs, and f -> 1 far out
    assert H[2] == pytest.approx(Hl[2], rel=1e-2)
    # inner zone: m^-1 vs m^+1 density, a factor m^2 apart
    if zone[0] == 0:
        assert rhol[0] / rho[0] == pytest.approx(1e16, rel=1e-9)


def test_ss_teff_scaling():
    M, Mdot = 1e8 * M_SUN_CGS, 1e26
    T1 = ss_teff_cgs(M, Mdot, 1e16, 0.0)
    T2 = ss_teff_cgs(M, Mdot, 1e17, 0.0)
    assert T1 / T2 == pytest.approx(10 ** 0.75)


def test_trilinear_exact_for_linear_function():
    x, y, zz = np.linspace(0, 1, 5), np.linspace(-1, 1, 4), np.linspace(2, 3, 6)
    X, Y, Z = np.meshgrid(x, y, zz, indexing="ij")
    vals = 2 * X - 3 * Y + 0.5 * Z
    axes = tuple((a[0], a[1] - a[0], a.size) for a in (x, y, zz))
    q = np.array([[0.13, 0.3, 2.71], [1.0, 1.0, 3.0], [0.0, -1.0, 2.0]])
    out = trilinear_cgs(vals, axes, q[:, 0], q[:, 1], q[:, 2])
    assert np.allclose(out, 2 * q[:, 0] - 3 * q[:, 1] + 0.5 * q[:, 2])
    assert np.isnan(trilinear_cgs(vals, axes, 1.5, 0.0, 2.5))


def test_gravitational_radius_units():
    rg = gravitational_radius(1e8 * u.Msun)
    assert rg.unit == u.cm and rg.value == pytest.approx(1.4767e13, rel=1e-4)


@pytest.fixture(scope="module")
def sg03_table():
    try:
        return DiskTable.load("disk_sirko_goodman03_alpha0.01.npz")
    except FileNotFoundError:
        pytest.skip("default SG03 table not built")


def test_sg03_table_lookup_units(sg03_table):
    state = sg03_table(1e8 * u.Msun, 0.05, 1e3)
    assert state.scale_height.unit == u.cm and state.density.unit == u.g / u.cm**3
    assert 1e-13 < state.density.value < 1e-6
    assert 1e-4 < (state.scale_height / (1e3 * gravitational_radius(1e8 * u.Msun))).decompose() < 0.3
    assert np.isnan(sg03_table(1e8 * u.Msun, 0.05, 1e8).density.value)   # outside the table


@pytest.mark.slow
@pytest.mark.parametrize("lm, ll", [(7.63, np.log10(0.07)), (8.9, np.log10(0.3)), (6.4, -1.9)])
def test_sg03_table_against_direct_solve(sg03_table, lm, ll):
    """Off-node accuracy.  Errors concentrate near sharp regime changes, so
    the test bounds the median and 95th percentile and only prints the max."""
    pytest.importorskip("pagn")
    from darkflare.disk.build_tables import solve_sirko_goodman
    sol = solve_sirko_goodman(10**lm, 10**ll)
    r = np.geomspace(30, 1e5, 300)
    for name in ("H", "rho", "cs", "T"):
        direct = 10 ** np.interp(np.log10(r), np.log10(sol["r"]), np.log10(sol[name]))
        err = np.abs(np.log10(sg03_table.lookup_cgs(name, lm, ll, np.log10(r)) / direct))
        print(f"{name}: median {np.median(err):.4f}  p95 {np.percentile(err, 95):.4f}  max {err.max():.3f} dex")
        assert np.median(err) < 0.01, name
        assert np.percentile(err, 95) < 0.05, name
