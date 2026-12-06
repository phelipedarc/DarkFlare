Physics library
===============

The models are built from shared functions in :mod:`darkflare.physics`. Each
takes plain cgs floats or arrays and, where it needs array functions, an array
backend ``xp`` (NumPy or JAX), so it works inside any model kernel and can be
differentiated. Each docstring
names the papers and equations it implements. ``ma24`` and ``chen24`` are
written entirely on these functions; ``jrr24`` and ``jrr25`` use them for their
shared steps. New models can be assembled from the same pieces.

.. list-table::
   :header-rows: 1
   :widths: 14 46 40

   * - Module
     - Content
     - Papers
   * - ``accretion``
     - Bondi–Hoyle–Lyttleton rate and radius, :math:`t_\mathrm{BHL}`, outflow
       and jet powers, Eddington luminosity
     - Edgar (2004); Ma et al. (2024) eqs. 2, 3, 12; Chen & Dai (2024) eqs. 4–5;
       Rodríguez-Ramírez et al. (2024) eq. 8, (2025) eq. 9
   * - ``kicks``
     - Mass-ratio recoil kick, GW inspiral time, Hill radius, cavity radius
       and crossing time
     - Campanelli et al. (2007); Peters (1964); Chen & Dai (2024) eqs. 1–3;
       Rodríguez-Ramírez et al. (2025) eq. 1
   * - ``vertical``
     - Gaussian vertical disk: density, column, optical depth, photosphere and
       breakout heights, enclosed mass, diffusion time (closed forms)
     - Kato et al. (2008); Ginzburg & Balberg (2012); Ma et al. (2024) eqs. 1,
       16–18; Rodríguez-Ramírez et al. (2025) eqs. 3, 14, 18–19
   * - ``shells``
     - Weaver wind bubble; thin-shell forward/reverse-shock outflow integrated
       to breakout
     - Weaver et al. (1977); Faucher-Giguère & Quataert (2012); Ma et al.
       (2024) eqs. 4–11; Rodríguez-Ramírez et al. (2025) eq. 26
   * - ``jets``
     - Collimation parameter, head velocity and height, cocoon radius,
       pressure and velocity, jet cross-section, kink stability, breakout,
       cocoon energy
     - Bromberg et al. (2011); Chen & Dai (2024) eqs. 6–15, 32; Ma et al.
       (2024) eqs. 13–15
   * - ``radiation``
     - Shock temperature, thermal coupling, Comptonization, observed
       temperature with a 100 keV cap
     - Nakar & Sari (2010); Chen & Dai (2024) eqs. 16–20, 23–25
   * - ``cocoons``
     - Disk-cocoon and jet-cocoon cooling emission after jet breakout
     - Chen & Dai (2024) eqs. 21–30
   * - ``lightcurves``
     - Arnett diffusion curve; breakout + cooling shape; :math:`T_\mathrm{eff}`
       from :math:`L` and :math:`R` (log form, finite JAX gradients)
     - Arnett (1980); Chatzopoulos et al. (2012); Ma et al. (2024) eqs. 19–20;
       Rodríguez-Ramírez et al. (2024) eqs. 23–24, (2025) eqs. 31, 33

Disk models
-----------

The local disk state (scale height, density, sound speed, optical depth)
comes from one of:

* ``"sg03"`` (default): Sirko & Goodman (2003) disks computed with pagn
  (Gangardt et al. 2024; :math:`\alpha = 0.01`, :math:`X = 0.7`, :math:`\epsilon = 0.1`),
  tabulated over :math:`\log(M/M_\odot) = 5`–10.5, :math:`\log\lambda_\mathrm{Edd} = -2`–0 and
  :math:`\log R/R_g = 1`–7.5 and interpolated trilinearly
  (:class:`darkflare.disk.DiskTable`). The interpolation agrees with direct
  pagn solves to a median of 0.001 dex in :math:`\rho`, worse only in narrow
  bands around regime changes. Rebuild the table with
  ``darkflare.disk.build_tables`` (``pip install -e ".[disk]"``).
* ``"ss"``: three-zone Shakura–Sunyaev disk (Kato, Fukue & Mineshige 2008).
  The inner (radiation-pressure) zone coefficient is not yet checked against
  Kato et al. (2008) (possibly 4× in :math:`H`); avoid ``"ss"`` where the
  merger radius lies in the inner zone.
* ``"fkr"``: gas-pressure/Kramers zone of Frank, King & Raine (2002), eq. 5.49.
* ``"free"``: aspect ratio and density as model parameters (``graham20`` and
  ``graham23`` add the optical depth).

Modules
-------

.. automodule:: darkflare.physics.accretion

.. automodule:: darkflare.physics.kicks

.. automodule:: darkflare.physics.vertical

.. automodule:: darkflare.physics.shells

.. automodule:: darkflare.physics.jets

.. automodule:: darkflare.physics.radiation

.. automodule:: darkflare.physics.cocoons

.. automodule:: darkflare.physics.lightcurves
