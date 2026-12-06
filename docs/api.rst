API reference
=============

Models
------

.. autofunction:: darkflare.get_model

.. autofunction:: darkflare.available_models

.. autoclass:: darkflare.models.base.Model
   :members: evaluate, spectrum, temperature, compile, all_parameters, parameter_names, defaults

.. autoclass:: darkflare.models.base.LightCurve
   :members: magnitude

.. autoclass:: darkflare.models.base.Spectrum
   :members: nu_fnu, nu_lnu, energy, wavelength

.. autoclass:: darkflare.models.base.Parameter
   :members: scale_to_kernel

.. autoclass:: darkflare.models.base.Prior

.. autofunction:: darkflare.models.base.register_model

Simulation
----------

.. automodule:: darkflare.simulate

Photometry
----------

Band fluxes are photon-counting (AB) means over the filter response, so the AB
magnitudes are identical to speclite's. A blackbody photosphere of radius :math:`R` and
temperature :math:`T` at redshift :math:`z` gives
:math:`f_\nu = (1+z)\,\pi R^2 B_\nu(T, \nu(1+z)) / D_L^2`.

.. currentmodule:: darkflare.photometry

.. autofunction:: get_band

.. autofunction:: stack_bands

.. autofunction:: blackbody_band_flux

.. autofunction:: flux_to_abmag

.. autofunction:: abmag_to_flux

.. currentmodule:: None

X-rays
------

.. automodule:: darkflare.xray
   :members: xray_range_kev, photoabsorption_cross_section_cm2, transmission, lusso_risaliti_l2kev, corona_lnu_cgs

Disk
----

.. automodule:: darkflare.disk
