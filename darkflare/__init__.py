"""DarkFlare: light-curve models for EM counterparts of BBH mergers in AGN disks."""

__version__ = "0.1.0.dev0"

from . import constants, cosmology, photometry, xray, disk, physics, models, simulate
from .models import get_model, available_models
from .units import UnitError

__all__ = ["constants", "cosmology", "photometry", "xray", "disk", "models", "simulate", "get_model",
           "available_models", "UnitError", "__version__"]
