"""Luminosity distance.

``luminosity_distance`` is the unit-aware call.  For the fast path the distance
is read from a table of D_L(z) built once per cosmology, so a sampler can vary
the redshift without calling astropy's integrator each time.  The table spans
z = 1e-4 to 10 and is interpolated in log-log space; its error is below 1e-7
relative (checked in the tests).
"""

import numpy as np
import astropy.units as u
from astropy.cosmology import Planck18

from .constants import MPC_CGS
from .units import to_value

DEFAULT_COSMOLOGY = Planck18

_Z_MIN, _Z_MAX, _N_Z = 1e-4, 10.0, 4000


def luminosity_distance(z, cosmology=None):
    """Luminosity distance for redshift ``z`` as a Quantity in Mpc."""
    cosmology = DEFAULT_COSMOLOGY if cosmology is None else cosmology
    z = to_value(z, u.dimensionless_unscaled, "redshift")
    return cosmology.luminosity_distance(z).to(u.Mpc)


_TABLES = {}   # id(cosmology) -> (cosmology, table); cosmologies are not hashable


def distance_table(cosmology=None):
    """Return ``(log10 z, log10 D_L[cm])`` arrays for the fast interpolation."""
    cosmology = DEFAULT_COSMOLOGY if cosmology is None else cosmology
    hit = _TABLES.get(id(cosmology))
    if hit is None or hit[0] is not cosmology:
        z = np.geomspace(_Z_MIN, _Z_MAX, _N_Z)
        dl = cosmology.luminosity_distance(z).to_value(u.Mpc) * MPC_CGS
        hit = _TABLES[id(cosmology)] = (cosmology, (np.log10(z), np.log10(dl)))
    return hit[1]


def luminosity_distance_cgs(z, cosmology=None):
    """D_L in cm for float or array ``z`` (fast, interpolated)."""
    lz, ld = distance_table(cosmology)
    z = np.asarray(z, dtype=float)
    if np.any((z < _Z_MIN) | (z > _Z_MAX)):
        raise ValueError(f"redshift outside the tabulated range [{_Z_MIN}, {_Z_MAX}]")
    return 10.0 ** np.interp(np.log10(z), lz, ld)
