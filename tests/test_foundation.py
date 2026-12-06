import numpy as np
import pytest
import astropy.units as u
import astropy.constants as ac
from astropy.cosmology import Planck18, WMAP9

from darkflare import constants as dc
from darkflare.cosmology import luminosity_distance, luminosity_distance_cgs
from darkflare.photometry import (get_band, blackbody_band_flux, flux_to_abmag, abmag_to_flux,
                                  planck_nu_cgs, LSST_BANDS)
from darkflare.units import to_value, UnitError


# --- constants ---------------------------------------------------------------
def test_constants_match_astropy():
    assert dc.C_CGS == pytest.approx(ac.c.cgs.value, rel=1e-15)
    assert dc.A_RAD_CGS == pytest.approx(7.5657e-15, rel=1e-4)
    assert dc.kappa_es_cgs(0.7) == pytest.approx(0.338, rel=2e-3)
    assert dc.AB_ZERO_CGS == pytest.approx(3631e-23, rel=1e-12)


# --- units -------------------------------------------------------------------
def test_to_value_rejects_bare_numbers_and_wrong_units():
    with pytest.raises(UnitError):
        to_value(1e8, u.g, "mass")
    with pytest.raises(UnitError):
        to_value(1 * u.km, u.g, "mass")
    assert to_value(1 * u.Msun, u.g) == pytest.approx(dc.M_SUN_CGS)
    assert to_value(0.3, u.dimensionless_unscaled) == 0.3


# --- cosmology -----------------------------------------------------------------
@pytest.mark.parametrize("cosmo", [Planck18, WMAP9])
def test_distance_table_accuracy(cosmo):
    z = np.array([1e-3, 0.0137, 0.11, 0.2825, 0.5, 1.0, 2.7, 9.0])
    exact = cosmo.luminosity_distance(z).to_value(u.cm)
    fast = luminosity_distance_cgs(z, cosmo)
    assert np.max(np.abs(fast / exact - 1)) < 1e-6
    assert luminosity_distance(0.5, cosmo).unit == u.Mpc


# --- photometry ----------------------------------------------------------------
def test_planck_limits():
    nu = np.array([1e14, 1e15])
    assert np.all(planck_nu_cgs(nu, 0.0) == 0.0)
    assert np.all(np.isfinite(planck_nu_cgs(nu, 10.0)))      # deep Wien tail, no overflow
    # Rayleigh-Jeans limit
    T, nu0 = 1e6, 1e10
    rj = 2 * nu0**2 * dc.KB_CGS * T / dc.C_CGS**2
    assert planck_nu_cgs(nu0, T) == pytest.approx(rj, rel=1e-6)


def _speclite_bb_mag(band, T, R, z, dl):
    import speclite.filters
    filt = speclite.filters.load_filter(get_band(band).name)
    lam = np.linspace(2500, 12500, 40001)                     # observer frame, Angstrom
    nu = dc.C_CGS / (lam * 1e-8)
    fnu = (1 + z) * np.pi * R**2 * planck_nu_cgs(nu * (1 + z), T) / dl**2
    flam = fnu * dc.C_CGS / (lam * 1e-8) ** 2 * 1e-8         # erg/s/cm2/A
    return filt.get_ab_magnitude(flam * u.erg / (u.s * u.cm**2 * u.AA), lam * u.AA)


@pytest.mark.parametrize("band", LSST_BANDS)
@pytest.mark.parametrize("T", [3e3, 1e4, 3e4, 1e5])
@pytest.mark.parametrize("z", [0.01, 0.3, 1.0])
def test_band_flux_matches_speclite(band, T, z):
    R, dl = 1e15, luminosity_distance_cgs(z)
    ref = _speclite_bb_mag(band, T, R, z, dl)
    f = blackbody_band_flux(T * u.K, R * u.cm, band, z, dl * u.cm)
    ours = flux_to_abmag(f).value[0]
    # 1e-3 mag where it matters; the u-band red leak of a 3000 K source at
    # ~41 mag is allowed 2e-3
    assert abs(ours - ref) < (1e-3 if ref < 30 else 2e-3)


def test_band_flux_units_and_vectorisation():
    T = [1e4, 2e4] * u.K
    a = blackbody_band_flux(T, 1e15 * u.cm, ["g", "r"], 0.1, 460 * u.Mpc)
    b = blackbody_band_flux(T, (1e15 * u.cm).to(u.au), ["lsst2023-g", "lsst2023-r"], 0.1,
                            (460 * u.Mpc).to(u.lyr))
    assert a.unit == u.uJy and a.shape == (2,)
    assert np.allclose(a.value, b.value, rtol=1e-12)
    with pytest.raises(UnitError):
        blackbody_band_flux(1e4, 1e15 * u.cm, "g", 0.1, 460 * u.Mpc)


def test_abmag_round_trip():
    f = [1.0, 36.31, 3631e6] * u.uJy
    m = flux_to_abmag(f)
    assert m.unit == u.ABmag
    assert np.allclose(m.value, [23.9, 20.0, 0.0], atol=1e-3)
    assert np.allclose(abmag_to_flux(m).value, f.value, rtol=1e-12)
    assert np.isinf(flux_to_abmag(0 * u.uJy).value)


def test_band_flux_xray_is_energy_flux():
    from scipy.integrate import quad
    from darkflare.xray import xray_range_kev
    T, R, z, dl = 1e7, 1e13, 0.1, 1e27
    h, k, c = ac.h.cgs.value, ac.k_B.cgs.value, ac.c.cgs.value
    e1, e2 = xray_range_kev("swift-xrt")

    def fnu(nu):                         # observed f_nu [erg/s/cm^2/Hz]
        nr = nu * (1 + z)
        return (1 + z) * np.pi * R**2 * 2 * h * nr**3 / c**2 / np.expm1(h * nr / (k * T)) / dl**2

    keV_hz = (1 * u.keV).to_value(u.Hz, equivalencies=u.spectral())
    ref = quad(fnu, e1 * keV_hz, e2 * keV_hz, epsabs=0, epsrel=1e-10, limit=500)[0]
    f = blackbody_band_flux(T * u.K, R * u.cm, "swift-xrt", z, dl * u.cm)
    assert f.unit == u.erg / u.s / u.cm**2
    assert np.isclose(f.value[0], ref, rtol=1e-4)
    with pytest.raises(ValueError, match="X-ray"):
        blackbody_band_flux([T, T] * u.K, R * u.cm, ["g", "swift-xrt"], z, dl * u.cm)
    with pytest.raises(ValueError, match="X-ray"):
        get_band("swift-xrt").effective_wavelength
    assert 4000 < get_band("g").effective_wavelength.to_value(u.AA) < 5500
