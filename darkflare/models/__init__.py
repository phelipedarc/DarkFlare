"""Light-curve models.  Each paper gets one module that registers its model.

Two families (``Model.family``):

* ``"optical"`` (this package): thermal photospheres; optical, UV and X-ray
  fluxes all come from the same spectrum;
* ``"xray"`` (:mod:`darkflare.models.xray`): models whose X-ray emission is a
  component of its own.
"""

from .base import (Prior, uniform, loguniform, Parameter, REDSHIFT, LightCurve, Spectrum, Model,
                   register_model, get_model, available_models, PHOTOMETRIC_UNIT, XRAY_UNIT)
from . import mck19, graham20, graham23, tgw24, jrr24, jrr25, ma24  # noqa: F401  (registers the models)
from . import xray  # noqa: F401  (X-ray family)

__all__ = ["Prior", "uniform", "loguniform", "Parameter", "REDSHIFT", "LightCurve", "Spectrum", "Model",
           "register_model", "get_model", "available_models", "PHOTOMETRIC_UNIT", "XRAY_UNIT"]
