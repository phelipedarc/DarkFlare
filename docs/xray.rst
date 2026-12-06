X-rays and other wavelengths
============================

Every model returns its full spectrum and band fluxes from the radio to hard
X-rays. Optical-family models are thermal, so their X-rays are the Wien tail of
the same photosphere; ``chen24`` has components that peak in X-rays.

Bands
-----

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Label
     - Range
     - Returned quantity
   * - ``u g r i z y``
     - LSST filters
     - flux density, µJy
   * - any speclite name
     - e.g. ``galex-fuv``, ``galex-nuv``, ``sdss2010-g``
     - flux density, µJy
   * - ``swift-xrt``, ``ep-fxt``
     - 0.3–10 keV
     - band energy flux, erg s\ :sup:`-1` cm\ :sup:`-2`
   * - ``ep-wxt``
     - 0.5–4 keV
     - idem
   * - ``erosita``
     - 0.2–2.3 keV
     - idem
   * - ``chandra``
     - 0.5–7 keV
     - idem
   * - ``xmm``, ``nicer``
     - 0.2–12 keV
     - idem
   * - ``nustar``
     - 3–79 keV
     - idem
   * - ``maxi-gsc``
     - 2–30 keV
     - idem
   * - ``rosat``
     - 0.1–2.4 keV
     - idem
   * - ``"xray:E1-E2"``
     - any range in keV
     - idem

X-ray bands are nominal energy ranges without instrument response. The band
flux is :math:`F = \int_{\nu_1}^{\nu_2} f_\nu\,d\nu`, the quantity quoted in X-ray
light curves and upper limits. Optical/UV and X-ray bands return different
quantities, so they are evaluated or compiled separately
(``f.output_unit`` says which). Swift-UVOT, ULTRASAT and UVEX curves are not in
speclite; their emission is available through ``model.spectrum``.

Absorption
----------

``nh_galactic`` and ``nh_host`` (cm\ :sup:`-2`) apply photoelectric absorption
with the Morrison & McCammon (1983) cross-sections (the XSPEC ``wabs`` model):
Galactic at the observed energy, host at the rest energy :math:`E(1+z)`.
Absorption acts only above 13.6 eV, so optical and UV bands are unaffected
(dust extinction is not modelled).

.. code-block:: python

   lc = model.evaluate(t, "erosita", redshift=0.05,
                       nh_galactic=3e20 * u.cm**-2, nh_host=1e21 * u.cm**-2)
   f = model.compile(t, "swift-xrt", nh_galactic=3e20 * u.cm**-2)   # fixed N_H

Quiescent AGN corona
--------------------

Every model's AGN includes an X-ray corona tied to its own UV emission:
:math:`L_\nu(2\,\mathrm{keV})` from :math:`L_\nu(2500\,\text{Å})` with the Lusso &
Risaliti (2016) relation,

.. math::

   \log L_{2\,\mathrm{keV}} = 0.642\,\log L_{2500} + 6.965,\qquad
   L_\nu(E) = L_{2\,\mathrm{keV}}\,(E/2\,\mathrm{keV})^{1-\Gamma}\,e^{-E/E_c},

with :math:`\Gamma = 1.9`, :math:`E_c = 300` keV, above 0.1 keV in the rest frame
(``Model.xray_photon_index``, ``xray_cutoff_kev``, ``xray_min_kev``,
``agn_corona``). The resulting :math:`\alpha_\mathrm{ox}` agrees with Just et al.
(2007) to 0.04. The soft excess and the far-UV gap between disk and corona are
not modelled.

Spectra over time
-----------------

.. plot::
   :include-source:
   :caption: ``tgw24`` at z = 0.1: flare spectra at six times (solid) and the
      quiescent AGN disk + corona (dashed). Shaded: the LSST *ugrizy* range and the
      eROSITA and Swift-XRT range (0.2–10 keV). The step in the AGN at
      0.1 keV (rest) is where the corona is switched on.

   import darkflare
   from matplotlib import colormaps

   model = darkflare.get_model("tgw24")
   energy = np.geomspace(1e-4, 100, 600) * u.keV
   times = [0.5, 1, 3, 10, 30, 100] * u.day
   sp = model.spectrum(times, energy, redshift=0.1)

   fig, ax = plt.subplots(figsize=(6.0, 3.8))
   colors = colormaps["cividis"](np.linspace(0, 0.85, len(times)))
   for k, color in enumerate(colors):
       ax.plot(energy, sp.nu_lnu("flare")[k], color=color, label=f"{times[k].value:g} d")
   ax.plot(energy, sp.nu_lnu("agn"), "k--", lw=1, label="AGN")
   for lo, hi, name in [(1.15e-3, 3.9e-3, "LSST"), (0.2, 10, "eROSITA, XRT")]:
       ax.axvspan(lo, hi, color="0.88", lw=0, zorder=0)
       ax.text(np.sqrt(lo * hi), 1.5e46, name, ha="center", fontsize=8)
   ax.set(xscale="log", yscale="log", ylim=(1e38, 5e46), xlim=(1e-4, 100),
          xlabel="observed photon energy [keV]", ylabel=r"$\nu L_\nu$ [erg s$^{-1}$]")
   ax.legend(ncol=2, loc="lower left")

Band light curves follow the same pattern as the optical ones:

.. code-block:: python

   chen = darkflare.get_model("chen24")
   t = np.linspace(5.0, 8.0, 500) * u.day
   for b in ["swift-xrt", "erosita", "ep-wxt", "nustar"]:
       lc = chen.evaluate(t, b, redshift=0.05)
       lc.flare_flux, lc.agn_flux, lc.visible
