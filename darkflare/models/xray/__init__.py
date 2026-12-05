"""X-ray model family.

Models here describe emission whose X-ray part is a component of its own,
not the hot tail of an optical photosphere: for example shock breakout of a
jet head or of a remnant's outflow, or non-thermal (synchrotron / inverse
Compton) emission.  They follow the same interface as the optical family
(:class:`darkflare.models.base.Model`) with ``family = "xray"``:

* ``photosphere_cgs`` gives the thermal photosphere if the model has one
  (R = 0 otherwise);
* ``flare_fnu_cgs(nu_obs, t_rest, T, R, p, z, dl, xp)`` gives the full flare
  spectrum at any observed frequency, so the same model returns X-ray band
  fluxes (erg s^-1 cm^-2), optical/UV flux densities (µJy) and
  ``Model.spectrum``;
* the quiescent AGN includes the X-ray corona (``darkflare.xray``) for the
  flare/AGN visibility test.

Thermal models of the optical family already return X-ray band fluxes from
their photosphere (``Model.evaluate(..., band="swift-xrt")``); this package
is for papers whose X-ray emission needs its own physics.  Each model gets an
audit (``audits/<model>.md``) and a page (``docs/models/<model>.md``) as in
the optical family.

Models: ``chen24`` (Chen & Dai 2024: jet breakout, disk-cocoon and jet-cocoon cooling).
"""

from . import chen24  # noqa: F401  (registers the model)
