Simulated LSST data
===================

:mod:`darkflare.simulate` draws noisy photometry from any model at a
Wide-Fast-Deep-like cadence. The noise model is deliberately simple: each point
has :math:`\sigma = F_5/5`, where :math:`F_5` is the flux at the single-visit
5σ depth :math:`m_5` of its band. No sky, seeing, airmass or host terms are
modelled.

Cadence
-------

:func:`~darkflare.simulate.lsst_cadence` returns observation times and bands
for one field: nights about ``revisit`` apart (random factor 0.5–1.5), one or
two filters per night, and seasonal gaps (observable for ``season``, default
180 d, then hidden for ``gap``, default 185 d). The same ``seed`` gives the
same cadence.

.. code-block:: python

   from darkflare.simulate import LSST_M5, lsst_cadence, simulate_photometry, detectability

   time, band = lsst_cadence(400 * u.day, revisit=3 * u.day, seed=1)
   time, band = lsst_cadence(400 * u.day, bands="gri", weights={"g": 1, "r": 2, "i": 1}, seed=1)

``LSST_M5`` holds the design single-visit depths (Ivezić et al. 2019, Table 2):
u 23.9, g 25.0, r 24.7, i 24.0, z 23.3, y 22.1 AB mag.

Photometry
----------

:func:`~darkflare.simulate.simulate_photometry` returns an
:class:`astropy.table.Table` with ``time``, ``band``, ``flux``, ``flux_err``,
``snr``, ``mag``, ``mag_err`` (NaN where the flux is not positive, and for
X-ray bands), ``detected`` (SNR ≥ 5) and the noiseless ``true_flux``.
``meta`` stores the model name, parameters, ``kind``, ``legacy`` and depths.

* ``kind="difference"`` (default): the flare alone, as measured by forced
  photometry on difference images.
* ``kind="total"``: AGN + flare. The noise still comes from :math:`m_5` only, so
  the AGN photon noise is not included.

Depths can be changed per band (``m5={"g": 24.5}``) or for all bands
(``m5=24``). X-ray bands need ``m5`` as a flux limit in erg s\ :sup:`-1`
cm\ :sup:`-2`, for example ``m5={"swift-xrt": 3e-14 * u.erg / u.s / u.cm**2}``.

.. plot::
   :include-source:
   :caption: One simulated season of LSST forced photometry of ``mck19`` at
      z = 0.2. Filled symbols are 5σ detections, open symbols are not; lines are
      the noiseless model.

   import darkflare
   from darkflare.simulate import lsst_cadence, simulate_photometry

   model = darkflare.get_model("mck19")
   time, band = lsst_cadence(180 * u.day, seed=7)
   obs = simulate_photometry(model, time, band, redshift=0.2, seed=8)

   colors = {"u": "#0072B2", "g": "#009E73", "r": "#D55E00", "i": "#E69F00", "z": "#CC79A7", "y": "#000000"}
   markers = dict(zip("ugrizy", "v o s D ^ <".split()))
   t = np.linspace(0, 180, 400) * u.day
   fig, ax = plt.subplots(figsize=(6.0, 3.4))
   for b in "ugrizy":
       ax.plot(t, model.evaluate(t, b, redshift=0.2).flare_flux, color=colors[b], lw=1)
       sel = obs["band"] == b
       for det, mfc in ((True, colors[b]), (False, "white")):
           s = sel & (obs["detected"] == det)
           ax.errorbar(obs["time"][s], obs["flux"][s], obs["flux_err"][s], fmt=markers[b], ms=4,
                       color=colors[b], mfc=mfc, label=b if det else None)
   ax.axhline(0, color="0.6", lw=0.6)
   ax.set(xlabel="time since GW trigger [d]", ylabel="difference flux [µJy]", xlim=(0, 180))
   ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))

Detectability
-------------

:func:`~darkflare.simulate.detectability` answers whether the noiseless flare
would be detected in a given sampling: at least ``n_points`` (default 2)
points above ``n_sigma`` (default 5) times :math:`\sigma` and, with
``require_visible=True`` (default), flagged by the model as visible against
the AGN.

.. code-block:: python

   detectability(model, time, band, redshift=0.2)                 # True / False
   detectability(darkflare.get_model("jrr25"), time, band, redshift=0.1)

Looping it over a parameter grid gives detection fractions for survey
planning, for example as a function of kick velocity:

.. code-block:: python

   kicks = np.geomspace(50, 1000, 20) * u.km / u.s
   seeds = range(50)
   fraction = [np.mean([detectability(model, *lsst_cadence(400 * u.day, seed=s), redshift=0.2,
                                      kick_velocity=v) for s in seeds]) for v in kicks]
