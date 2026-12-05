"""Disk properties at the merger radius, with units."""

from dataclasses import dataclass, field
from typing import Optional

import astropy.units as u

from ..units import to_value


@dataclass(frozen=True)
class DiskState:
    """Local AGN disk properties at the position of the merger.

    All attributes are Quantities.  ``scale_height`` and ``density`` are the
    ones every model needs; the rest are filled when the source provides them.
    """

    scale_height: u.Quantity
    density: u.Quantity
    sound_speed: Optional[u.Quantity] = None
    midplane_temperature: Optional[u.Quantity] = None
    effective_temperature: Optional[u.Quantity] = None
    optical_depth: Optional[u.Quantity] = None
    source: str = field(default="", compare=False)

    def __post_init__(self):
        to_value(self.scale_height, u.cm, "scale_height")
        to_value(self.density, u.g / u.cm**3, "density")
        if self.sound_speed is not None:
            to_value(self.sound_speed, u.cm / u.s, "sound_speed")
        for name in ("midplane_temperature", "effective_temperature"):
            value = getattr(self, name)
            if value is not None:
                to_value(value, u.K, name)
