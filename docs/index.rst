``DarkFlare``
=============

Whether binary black hole (BBH) mergers produce observable electromagnetic (EM)
counterparts is an open question, and no emission mechanism has been
established. The proposed mechanisms give a wide variety of delays, time-scales
and flare shapes, which makes such transients hard to confirm.

``DarkFlare`` computes light curves and spectra of EM counterparts of BBH
mergers in the accretion disks of active galactic nuclei (AGN). With
``DarkFlare`` you can explore the parameter space of each scenario: delay
times, peak absolute magnitudes and light-curve evolution. The Sirko & Goodman
(2003) disk tables are computed with pagn (Gangardt et al. 2024). Eight
published models are
implemented (:doc:`models`):

* ``mck19``: McKernan et al. (2019), ram-pressure-stripped Hill sphere;
* ``graham20``: Graham et al. (2020), ram pressure and Bondi accretion;
* ``graham23``: Graham et al. (2023), Bondi accretion until the remnant leaves the disk;
* ``tgw24``: Tagawa et al. (2024), jet-cocoon breakout and shock cooling;
* ``jrr24``: Rodríguez-Ramírez et al. (2024), jet cocoon emerging from the disk;
* ``jrr25``: Rodríguez-Ramírez, Nemmen & Bom (2025), wind-driven disk eruptions;
* ``ma24``: Ma et al. (2024), outflow, jet head and cocoon breakouts;
* ``chen24``: Chen & Dai (2024), jet breakout and cocoon cooling in X-rays.

Each returns the photosphere temperature and radius, the spectrum from radio to
hard X-rays, fluxes in optical and UV filters (LSST *ugrizy* by default, any
speclite filter) and band fluxes for X-ray instruments, together with the
quiescent AGN emission. The output can be compared directly with
difference-imaging, forced photometry or X-ray light curves, simulated at LSST
cadence, or wrapped in a likelihood for Bayesian inference with any sampler.

``DarkFlare`` was conceived, written and developed by Phelipe Darc at the
Computing and Artificial Intelligence Laboratory (LAB-IA) of the Brazilian
Center for Research in Physics (CBPF). It is based on the legacy models of the
paper "Long-Term Optical Follow Up of S231206cc: Multi-Model Constraints on BBH
Merger Emission in AGN Disks" (Darc et al. 2025).

If you use ``DarkFlare`` for science, follow-up planning or a publication,
please cite Darc et al. (2025) and the papers of the scenarios you use (see
:doc:`credits`).

Origin of the term
------------------

The term "dark flare" was first used by Darc et al. (2025) for an EM
counterpart of a BBH merger in an AGN disk. It distinguishes these events from
ordinary AGN flares and emphasises their origin. Among physicists "dark" means
invisible or unknown: BBH mergers are expected to be dark, and the term
reflects both their connection to BBH mergers and the still-unconfirmed, yet
theoretically motivated, possibility of an EM counterpart powered by novel
physical processes.

Dark flares are also hard to catch. Current models (Rodríguez-Ramírez et al.
2025; Chen & Dai 2024; Tagawa et al. 2024) predict delays from about 1 day to
about 450 days after the merger, so continuous monitoring is demanding.
Launching a jet from the kicked remnant probably needs a strongly magnetised
disk, and the magnetisation of AGN disks is poorly constrained: a low
ionisation fraction in the outer disk could decouple the gas from the magnetic
field, suppress the magnetorotational instability and prevent the jet (Chen &
Dai 2024). Detectable dark flares therefore need favourable conditions, and the
rate of dark flares may be much smaller than the BBH merger rate in AGN disks.

Counterparts may also appear in gamma rays (Zhang et al. 2026), X-rays (Kimura
et al. 2021; Chen & Dai 2024) and radio (Yi & Cheng 2019); the radio emission
may resemble fast radio bursts, on longer time-scales. Infrared and hard X-ray
emission should stay relatively unobscured even inside a geometrically thick
AGN disk (Zhang et al. 2026), so coordinated multiwavelength observations are a
promising way to find these counterparts.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   install
   quickstart
   models
   inference
   simulation
   explorer
   xray

.. toctree::
   :maxdepth: 2
   :caption: Reference

   physics
   api
   credits
