Models
======

A binary black hole that merges inside an AGN disk is surrounded by dense gas.
If the two black holes differ in mass or spin, the gravitational waves carry
away net momentum and the remnant receives a recoil kick of a few hundred
km/s. Moving supersonically through the disk, the remnant can be lit up in
several ways, and each model below follows one of them:

* the gas bound to the binary (its Hill sphere) is dragged through the disk and
  shock-heated by ram pressure, leaving an off-centre hot spot (``mck19``);
* the remnant accretes disk gas at the Bondi–Hoyle–Lyttleton (BHL) rate, far
  above the Eddington rate, and shines directly (``graham20``, ``graham23``);
* this accretion powers a wind, carrying a fraction of the accretion power,
  that breaks out of the disk or pushes disk gas out of it; the hot ejected gas
  expands and cools, giving UV and optical emission (``jrr25``, the outflow component of ``ma24``);
* accretion of magnetised gas launches a jet; the jet deposits energy in a
  hot cocoon, whose breakout and cooling give the flare (``tgw24``, ``jrr24``,
  the jet components of ``ma24`` and ``chen24``).

The flare typically appears days to months after the merger and lasts days to
a year, depending mainly on the kick velocity, the remnant mass and the local
disk density. Many binaries are expected to merge inside a low-density cavity
that they opened earlier; the remnant must first cross it, which adds a delay.

.. list-table::
   :header-rows: 1
   :widths: 10 30 44 8 8

   * - Key
     - Paper
     - Emission
     - Family
     - Legacy
   * - :doc:`mck19 <models/mck19>`
     - McKernan et al. (2019)
     - Shocked Hill sphere stripped by a GW kick
     - optical
     - yes
   * - :doc:`graham20 <models/graham20>`
     - Graham et al. (2020)
     - Ram pressure, then Bondi accretion, smeared by diffusion
     - optical
     - no
   * - :doc:`graham23 <models/graham23>`
     - Graham et al. (2023)
     - Bondi accretion until the remnant leaves the disk
     - optical
     - no
   * - :doc:`tgw24 <models/tgw24>`
     - Tagawa et al. (2024)
     - Jet cocoon breakout and shock cooling
     - optical
     - yes
   * - :doc:`jrr24 <models/jrr24>`
     - Rodríguez-Ramírez et al. (2024)
     - Jet cocoon emerging from the disk (Arnett cooling)
     - optical
     - yes
   * - :doc:`jrr25 <models/jrr25>`
     - Rodríguez-Ramírez et al. (2025)
     - Wind-driven disk eruptions (Arnett cooling)
     - optical
     - yes
   * - :doc:`ma24 <models/ma24>`
     - Ma et al. (2024)
     - Outflow, jet head and cocoon breakouts
     - optical
     - no
   * - :doc:`chen24 <models/chen24>`
     - Chen & Dai (2024)
     - Jet breakout, disk cocoon and jet cocoon
     - X-ray
     - no

Common conventions
------------------

* Times are observer-frame since the GW trigger; the rest-frame time is
  :math:`t/(1+z)`.
* The flare is a blackbody photosphere of radius :math:`R` and temperature
  :math:`T`, seen as a face-on patch of area :math:`\pi R^2`:
  :math:`f_\nu = (1+z)\,\pi R^2 B_\nu\!\left(T, (1+z)\nu\right) / D_L^2`.
  Multi-component models (``ma24``, ``chen24``) add the fluxes of their
  components.
* The quiescent AGN is a face-on multicolour disk (or the paper's template)
  plus an X-ray corona, so flare/AGN ratios do not depend on inclination.
* ``visible`` marks points where the flare exceeds the model's
  ``visibility_ratio`` times the AGN band flux (by default the paper's
  threshold, or a comparable cut where the paper gives none; change it with
  ``get_model(key, visibility_ratio=...)``).
* Disk-dependent models take the local disk state (scale height, density,
  sound speed) from Sirko & Goodman (2003) disks computed with pagn
  (``disk="sg03"``, default). ``disk="free"`` makes ``aspect_ratio`` and
  ``density`` free parameters (``graham20`` and ``graham23`` add
  ``optical_depth``); all models also accept ``"ss"``
  (three-zone Shakura–Sunyaev) and ``"fkr"`` (gas-pressure/Kramers zone,
  Frank, King & Raine 2002).
* The optical family is thermal: optical, UV and X-ray fluxes come from the
  same spectrum. The X-ray family has components whose emission peaks in
  X-rays.

Each page below gives the paper, the scenario, the equations used to build
the light curve, what sets the rise to peak, the main assumptions, the
parameter table generated from the code and a light curve at the default
parameters.

.. toctree::
   :maxdepth: 1

   models/mck19
   models/graham20
   models/graham23
   models/tgw24
   models/jrr24
   models/jrr25
   models/ma24
   models/chen24
