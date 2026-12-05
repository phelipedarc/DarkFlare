"""Unit checking at the boundary between the public API and the kernels.

The public API only accepts ``astropy.units.Quantity`` values.  A bare number,
or a quantity whose unit cannot be converted to the expected one, raises an
error instead of being silently interpreted.

Dimensionless parameters (Eddington ratio, efficiencies, angles in radians...)
are passed as ``Quantity`` with ``u.dimensionless_unscaled`` or, for angles,
``u.deg``/``u.rad``.  For convenience a plain number is accepted for a
parameter whose unit is dimensionless.
"""

import numpy as np
import astropy.units as u


class UnitError(TypeError):
    """Raised when a value has no unit, or a unit of the wrong physical type."""


def to_value(value, unit, name="value"):
    """Return ``value`` converted to ``unit`` as a float or numpy array.

    Parameters
    ----------
    value : `~astropy.units.Quantity` (or number, if ``unit`` is dimensionless)
    unit : `~astropy.units.UnitBase` or str
        Unit the kernels expect, e.g. ``u.cm`` or ``"g / cm3"``.
    name : str
        Parameter name, used in error messages.
    """
    unit = u.Unit(unit)
    if isinstance(value, u.Quantity):
        try:
            out = value.to_value(unit)
        except u.UnitConversionError as exc:
            raise UnitError(
                f"{name!r} has unit {value.unit}, which cannot be converted to {unit}"
            ) from exc
    else:
        if unit.physical_type != "dimensionless":
            raise UnitError(
                f"{name!r} must be an astropy Quantity convertible to {unit} "
                f"(got {type(value).__name__}); e.g. {name}=1.0 * u.Unit('{unit}')"
            )
        out = value
    out = np.asarray(out, dtype=float)
    return out.item() if out.ndim == 0 else out


def quantity(value, unit):
    """Wrap a kernel output (float or array, already in ``unit``) as a Quantity."""
    return u.Quantity(value, unit)
