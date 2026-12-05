"""AGN disk properties at the merger radius.

Models take the local disk state (scale height, density, sound speed) as
input.  It can come from

* :mod:`~darkflare.disk.shakura_sunyaev`: analytic Shakura & Sunyaev forms;
* :class:`~darkflare.disk.tables.DiskTable`: interpolated ``pagn`` solutions
  (Sirko & Goodman 2003), built by :mod:`~darkflare.disk.build_tables`;
* any user-supplied :class:`~darkflare.disk.state.DiskState`.
"""

from .state import DiskState
from .tables import DiskTable, gravitational_radius
from . import shakura_sunyaev

__all__ = ["DiskState", "DiskTable", "gravitational_radius", "shakura_sunyaev"]
