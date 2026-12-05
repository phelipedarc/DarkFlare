"""Pre-tabulated disk solutions (e.g. from ``pagn``) and fast interpolation.

A :class:`DiskTable` stores disk properties on a regular grid of

    log10(M_smbh / Msun), log10(Eddington ratio), log10(R / R_g),  R_g = G M / c^2,

as log10 of cgs values, and interpolates them trilinearly.  Radii where a
solution does not exist (inside the inner edge or outside the outer edge) are
NaN, so a lookup there returns NaN.  The interpolation uses only array
arithmetic, so the JAX models reuse the same arrays.

Building a table needs ``pagn`` (see :mod:`darkflare.disk.build_tables`);
reading one does not.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import astropy.units as u

from ..backend import NUMPY
from ..constants import G_CGS, C_CGS
from ..units import to_value, quantity
from .state import DiskState

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

#: Table fields: name -> (unit of the stored log10 value, DiskState attribute)
FIELDS = {
    "H": (u.cm, "scale_height"),
    "rho": (u.g / u.cm**3, "density"),
    "cs": (u.cm / u.s, "sound_speed"),
    "T": (u.K, "midplane_temperature"),
    "Teff": (u.K, "effective_temperature"),
    "tau": (u.dimensionless_unscaled, "optical_depth"),
}


def _axis_index(x, x0, dx, n, xp=NUMPY):
    """Fractional index on a uniform axis; NaN outside [x0, x0 + (n-1) dx]."""
    s = (x - x0) / dx
    return xp.where((s >= 0) & (s <= n - 1), s, xp.nan)


def trilinear_cgs(values, axes, x, y, z, xp=NUMPY):
    """Trilinear interpolation on a uniform grid.

    ``values`` (nx, ny, nz); ``axes`` = ((x0, dx, nx), (y0, dy, ny), (z0, dz, nz));
    ``x, y, z`` broadcastable arrays.  Points outside the grid give NaN.
    """
    idx = [_axis_index(v, *a, xp=xp) for v, a in zip((x, y, z), axes)]
    lo, frac = [], []
    for s, (_, _, n) in zip(idx, axes):
        s0 = xp.clip(xp.floor(xp.nan_to_num(s)), 0, n - 2).astype(int)
        lo.append(s0)
        frac.append(s - s0)
    i, j, k = lo
    fx, fy, fz = frac
    out = 0.0
    for di in (0, 1):
        wx = fx if di else 1.0 - fx
        for dj in (0, 1):
            wy = fy if dj else 1.0 - fy
            for dk in (0, 1):
                wz = fz if dk else 1.0 - fz
                out = out + wx * wy * wz * values[i + di, j + dj, k + dk]
    return out


@dataclass
class DiskTable:
    """Disk solutions on a (log M, log lambda_Edd, log R/R_g) grid."""

    log10_mass: np.ndarray       # (nM,)  Msun
    log10_ledd: np.ndarray       # (nL,)
    log10_r: np.ndarray          # (nR,)  R / R_g
    log10_values: dict           # name -> (nM, nL, nR), log10 of cgs values
    meta: dict = field(default_factory=dict)

    # -- construction / IO -------------------------------------------------
    def __post_init__(self):
        for name, ax in (("log10_mass", self.log10_mass), ("log10_ledd", self.log10_ledd),
                         ("log10_r", self.log10_r)):
            ax = np.asarray(ax, float)
            if ax.size < 2 or not np.allclose(np.diff(ax), ax[1] - ax[0], rtol=1e-6, atol=1e-9):
                raise ValueError(f"{name} must be a uniform grid with at least 2 points")
            setattr(self, name, ax)

    @property
    def axes(self):
        return tuple((a[0], a[1] - a[0], a.size) for a in (self.log10_mass, self.log10_ledd, self.log10_r))

    def save(self, path):
        path = Path(path)
        # log10 values in float32: 1e-7 relative precision, half the size
        arrays = {f"value_{k}": np.asarray(v, np.float32) for k, v in self.log10_values.items()}
        np.savez_compressed(
            path, log10_mass=self.log10_mass, log10_ledd=self.log10_ledd, log10_r=self.log10_r,
            meta_keys=np.array(list(self.meta.keys()), dtype=str),
            meta_values=np.array([str(v) for v in self.meta.values()], dtype=str), **arrays)
        return path

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists() and not path.is_absolute():
            path = DATA_DIR / path
        with np.load(path) as d:
            values = {k[len("value_"):]: d[k].astype(float) for k in d.files if k.startswith("value_")}
            meta = dict(zip(d["meta_keys"].tolist(), d["meta_values"].tolist()))
            return cls(d["log10_mass"], d["log10_ledd"], d["log10_r"], values, meta)

    # -- lookup --------------------------------------------------------------
    def lookup_cgs(self, name, log10_mass, log10_ledd, log10_r, xp=NUMPY):
        """Interpolated cgs value of field ``name`` (NaN outside the table)."""
        values = xp.asarray(self.log10_values[name])     # under jit: a constant of the trace
        return 10.0 ** trilinear_cgs(values, self.axes, log10_mass, log10_ledd, log10_r, xp)

    def __call__(self, smbh_mass, eddington_ratio, radius_rg):
        """Disk state at ``radius_rg`` (R in units of R_g = G M / c^2).

        ``smbh_mass``: Quantity (mass); ``eddington_ratio``, ``radius_rg``: dimensionless.
        """
        lm = np.log10(to_value(smbh_mass, u.Msun, "smbh_mass"))
        ll = np.log10(to_value(eddington_ratio, u.dimensionless_unscaled, "eddington_ratio"))
        lr = np.log10(to_value(radius_rg, u.dimensionless_unscaled, "radius_rg"))
        kwargs = {}
        for name, (unit, attr) in FIELDS.items():
            if name in self.log10_values:
                kwargs[attr] = quantity(self.lookup_cgs(name, lm, ll, lr), unit)
        return DiskState(source=self.meta.get("model", "table"), **kwargs)


def gravitational_radius_cgs(M):
    """R_g = G M / c^2 in cm for ``M`` in g."""
    return G_CGS * M / C_CGS**2


def gravitational_radius(smbh_mass):
    """R_g = G M / c^2 as a Quantity in cm."""
    return quantity(gravitational_radius_cgs(to_value(smbh_mass, u.g, "smbh_mass")), u.cm)
