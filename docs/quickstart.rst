Quickstart
==========

1. Pick a model and its parameters
----------------------------------

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import darkflare

   darkflare.available_models()          # the eight models
   model = darkflare.get_model("tgw24")
   model.parameter_table()               # name, unit, default, prior and range

.. code-block:: text

          name         unit  default   prior     low     high
   ----------------- ------- ------- ---------- ------ -------
           smbh_mass solMass   1e+08 loguniform  1e+06   1e+09
         binary_mass solMass     100    uniform     20     160
           radius_rg            5000 loguniform     20 2.1e+07
     eddington_ratio            0.05      fixed   0.05    0.05
      jet_bhl_factor              30 loguniform      1     300
    delay_correction               3    uniform      1   4.775
   jet_opening_angle     rad  0.2094      fixed 0.2094  0.2094
            redshift             nan    uniform      0       1

Parameters are keyword arguments with units. ``redshift`` is required; any
parameter you leave out takes its default. A bare number for a dimensional
parameter raises ``darkflare.UnitError``.

.. code-block:: python

   params = dict(redshift=0.1, smbh_mass=1e7 * u.Msun, binary_mass=60 * u.Msun, radius_rg=1e4)

2. Complete light curve
-----------------------

Times are observer-frame Quantities, measured from the gravitational-wave (GW)
trigger.

.. code-block:: python

   t = np.geomspace(0.1, 1000, 500) * u.day
   lc = model.evaluate(t, "g", **params)

   lc.flare_flux          # µJy, flare alone (difference imaging)
   lc.agn_flux            # µJy, quiescent AGN
   lc.observed_flux       # flare where it is visible against the AGN, else 0
   lc.magnitude("flare_flux")
   lc.temperature, lc.radius, lc.luminosity   # photosphere: K, cm, erg/s

Bands are the LSST letters ``u g r i z y``, any speclite filter
(``"galex-nuv"``, ``"decam2014-r"``) or an X-ray band (:doc:`xray`).

.. plot::
   :include-source:

   import darkflare

   model = darkflare.get_model("tgw24")
   params = dict(redshift=0.1, smbh_mass=1e7 * u.Msun, binary_mass=60 * u.Msun, radius_rg=1e4)
   t = np.geomspace(0.1, 1000, 500) * u.day
   fig, ax = plt.subplots(figsize=(4.5, 3.2))
   for band, color in zip("gri", ["#009E73", "#D55E00", "#E69F00"]):
       lc = model.evaluate(t, band, **params)
       ax.plot(t, lc.magnitude("flare_flux"), color=color, label=band)
   ax.set(xscale="log", xlabel="time since GW trigger [d]", ylabel="flare [AB mag]", ylim=(24, 15))
   ax.legend()

3. Your own cadence
-------------------

``band`` is one label for all times or one label per time, so any cadence is
one call. :func:`~darkflare.simulate.simulate_photometry` adds noise at the
LSST single-visit depths (or your own ``m5``), and
:func:`~darkflare.simulate.lsst_cadence` makes a Wide-Fast-Deep-like cadence
(see :doc:`simulation`).

.. plot::
   :include-source:

   import darkflare
   from darkflare.simulate import simulate_photometry

   model = darkflare.get_model("tgw24")
   params = dict(redshift=0.1, smbh_mass=1e7 * u.Msun, binary_mass=60 * u.Msun, radius_rg=1e4)

   # g and r every night for two weeks, then i every 5 days
   nights = np.arange(1.0, 15.0)
   time = np.concatenate([nights, nights + 0.02, np.arange(15.0, 120.0, 5.0)]) * u.day
   band = ["g"] * 14 + ["r"] * 14 + ["i"] * 21

   lc = model.evaluate(time, band, **params)                            # noiseless
   obs = simulate_photometry(model, time, band, seed=1, **params)       # with noise

   fig, ax = plt.subplots(figsize=(4.5, 3.2))
   tt = np.geomspace(0.5, 150, 300) * u.day
   for b, color in zip("gri", ["#009E73", "#D55E00", "#E69F00"]):
       ax.plot(tt, model.evaluate(tt, b, **params).flare_flux, color=color, lw=0.8)
       m = obs["band"] == b
       ax.errorbar(obs["time"][m], obs["flux"][m], obs["flux_err"][m], fmt="o", ms=3, color=color, label=b)
   ax.set(xscale="log", xlabel="time since GW trigger [d]", ylabel=r"flare flux [$\mu$Jy]")
   ax.legend()

``simulate_photometry`` returns an :class:`astropy.table.Table` with ``time``,
``band``, ``flux``, ``flux_err``, ``snr``, ``mag``, ``mag_err``, ``detected``
(S/N ≥ 5) and the noiseless ``true_flux``.

4. Fast evaluation: NumPy and JAX
---------------------------------

For many parameter sets (fits, prior sweeps), compile the cadence once. The
compiled function takes a plain parameter vector in the order of
``f.parameter_names`` and returns fluxes in ``f.output_unit``;
``f.theta(**params)`` builds that vector from Quantities.

.. code-block:: python

   f = model.compile(time, band)                    # NumPy
   theta = f.theta(**params)
   flux = f(theta)                                  # µJy, one value per point

   import jax
   fj = model.compile(time, band, backend="jax")    # JAX, float64, jitted
   flux = fj(theta)
   batch = jax.jit(jax.vmap(fj.jitted))             # many parameter vectors at once
   fluxes = batch(np.tile(theta, (1000, 1)))         # shape (1000, n_points)
   grad = jax.grad(lambda th: fj.jitted(th).sum())(theta)

Every model has a JAX version; ``legacy=True`` is NumPy only. Time per light
curve for one year of LSST-like cadence (92 points, *ugrizy*; ``chen24`` in
Swift-XRT) on a desktop CPU (AMD Zen 3, 16 threads), from
``python examples/benchmark.py``:

.. list-table::
   :header-rows: 1
   :widths: 14 14 14 14 16 18

   * - model
     - ``evaluate`` [ms]
     - NumPy [ms]
     - JAX [ms]
     - JAX first call [s]
     - JAX ``vmap`` [ms/curve]
   * - ``chen24``
     - 5.8
     - 5.5
     - 0.75
     - 1.6
     - 0.66
   * - ``graham20``
     - 8.8
     - 8.3
     - 1.3
     - 0.7
     - 1.2
   * - ``graham23``
     - 9.6
     - 10
     - 1.3
     - 0.5
     - 1.2
   * - ``jrr24``
     - 4.5
     - 3.9
     - 0.58
     - 1.2
     - 0.40
   * - ``jrr25``
     - 3.0
     - 2.5
     - 0.55
     - 0.4
     - 0.40
   * - ``ma24``
     - 189
     - 189
     - 5.5
     - 1.7
     - 1.2
   * - ``mck19``
     - 9.6
     - 8.1
     - 3.0
     - 0.5
     - 1.2
   * - ``tgw24``
     - 9.9
     - 8.3
     - 1.4
     - 0.5
     - 1.2

``evaluate`` includes the unit handling; the compiled functions skip it. The
first JAX call traces and compiles the function, so JAX pays off when the same
cadence is evaluated many times: 3–35 times faster than NumPy per curve. The
``vmap`` column evaluates 1000 prior draws in one call.

GPU
~~~

JAX runs on an NVIDIA GPU when a CUDA build of ``jaxlib`` is installed; no
change to ``DarkFlare`` code is needed. CUDA builds exist for Linux only (on
Windows use WSL2):

.. code-block:: bash

   pip install -U "jax[cuda12]"
   python -c "import jax; print(jax.devices())"     # [CudaDevice(id=0)]
   python examples/benchmark.py                     # prints the device it ran on
   JAX_PLATFORMS=cpu python examples/benchmark.py   # force the CPU for comparison

``DarkFlare`` computes in float64. Consumer GPUs (GeForce) run float64 at
1/32–1/64 of their float32 speed, so a GPU helps mostly for large ``vmap``
batches; data-centre GPUs (A100, H100) do not have this limit. GPU times are
not included yet.

5. Spectrum, X-rays and legacy mode
-----------------------------------

.. code-block:: python

   sp = model.spectrum([1, 10, 60] * u.day, np.geomspace(1e-4, 10, 300) * u.keV, redshift=0.1)
   sp.flare_fnu, sp.agn_fnu, sp.nu_lnu("flare")

   xr = model.evaluate(t, "swift-xrt", redshift=0.1, nh_galactic=3e20 * u.cm**-2)
   xr.flare_flux          # erg s^-1 cm^-2, 0.3-10 keV

X-ray bands return band energy fluxes and cannot be mixed with optical bands in
one call (:doc:`xray`). ``legacy=True`` reproduces the original research
scripts of the S231206cc follow-up for ``mck19``, ``tgw24``, ``jrr24`` and
``jrr25`` (optical bands only); the model pages list what it changes.
