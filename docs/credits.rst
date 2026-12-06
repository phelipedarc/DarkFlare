Credits and references
======================

``DarkFlare`` was conceived, written and developed by Phelipe Darc at the
Computing and Artificial Intelligence Laboratory (LAB-IA) of the Brazilian
Center for Research in Physics (CBPF). It is based on the legacy models from
the paper "Long-Term Optical Follow Up of S231206cc: Multi-Model Constraints on
BBH Merger Emission in AGN Disks" (Darc et al. 2025). If you use ``DarkFlare``
for science, follow-up planning or a publication, cite that paper and the
papers of the models you use.

Models
------

* ``mck19``: McKernan, B., Ford, K. E. S., Bartos, I., et al. 2019, ApJL, 884,
  L50, `doi:10.3847/2041-8213/ab4886 <https://doi.org/10.3847/2041-8213/ab4886>`_
* ``graham20``: Graham, M. J., Ford, K. E. S., McKernan, B., et al. 2020, PRL,
  124, 251102, `arXiv:2006.14122 <https://arxiv.org/abs/2006.14122>`_
* ``graham23``: Graham, M. J., McKernan, B., Ford, K. E. S., et al. 2023, ApJ,
  942, 99, `doi:10.3847/1538-4357/aca480 <https://doi.org/10.3847/1538-4357/aca480>`_
* ``tgw24``: Tagawa, H., Kimura, S. S., Haiman, Z., Perna, R., & Bartos, I.
  2024, `arXiv:2310.18392 <https://arxiv.org/abs/2310.18392>`_
* ``jrr24``: Rodríguez-Ramírez, J. C., Bom, C. R., Fraga, B., & Nemmen, R.
  2024, MNRAS, 527, 6076,
  `doi:10.1093/mnras/stad3575 <https://doi.org/10.1093/mnras/stad3575>`_
* ``jrr25``: Rodríguez-Ramírez, J. C., Nemmen, R., & Bom, C. R. 2025,
  `arXiv:2407.09945v2 <https://arxiv.org/abs/2407.09945>`_
* ``ma24``: Ma, Z.-P., Wang, K., Wu, Q., & Wang, J.-M. 2025, PhRvD, 111,
  083033, `doi:10.1103/PhysRevD.111.083033 <https://doi.org/10.1103/PhysRevD.111.083033>`_
  (`arXiv:2409.18567 <https://arxiv.org/abs/2409.18567>`_, 2024)
* ``chen24``: Chen, K., & Dai, Z.-G. 2024, ApJ, 961, 206,
  `doi:10.3847/1538-4357/ad0dfd <https://doi.org/10.3847/1538-4357/ad0dfd>`_
  (`arXiv:2311.10518 <https://arxiv.org/abs/2311.10518>`_)

Dark flares and other wavelengths
---------------------------------

* Darc, P., Bom, C. R., Kilpatrick, C. D., et al. 2025, PhRvD, 112, 063019,
  `doi:10.1103/6rg8-2xxz <https://doi.org/10.1103/6rg8-2xxz>`_
  (`arXiv:2506.02224 <https://arxiv.org/abs/2506.02224>`_)
* Zhang, S.-R., Wang, Y., Yuan, Y.-F., et al. 2026, ApJ, 998, 171,
  `doi:10.3847/1538-4357/ae3319 <https://doi.org/10.3847/1538-4357/ae3319>`_
  (`arXiv:2505.10395 <https://arxiv.org/abs/2505.10395>`_, 2025)
* Kimura, S. S., Murase, K., & Bartos, I. 2021, ApJ, 916, 111,
  `doi:10.3847/1538-4357/ac0535 <https://doi.org/10.3847/1538-4357/ac0535>`_
* Yi, S.-X., & Cheng, K. S. 2019, ApJL, 884, L12,
  `doi:10.3847/2041-8213/ab459a <https://doi.org/10.3847/2041-8213/ab459a>`_

Software
--------

* pagn: Gangardt, D., Trani, A. A., Bonnerot, C., & Gerosa, D. 2024, MNRAS,
  530, 3689. Used to compute the Sirko & Goodman (2003) disk tables shipped
  with ``DarkFlare`` (``darkflare/disk/build_tables.py``) and the ``jrr25`` legacy
  disk.
* astropy: Astropy Collaboration 2013, A&A, 558, A33; 2018, AJ, 156, 123;
  2022, ApJ, 935, 167. Units, cosmology and tables.
* speclite (`github.com/desihub/speclite <https://github.com/desihub/speclite>`_):
  filter response curves.
* NumPy: Harris, C. R., et al. 2020, Nature, 585, 357.
* SciPy: Virtanen, P., et al. 2020, Nature Methods, 17, 261.
* JAX: Bradbury, J., et al. 2018, JAX: composable transformations of
  Python+NumPy programs (`github.com/jax-ml/jax <https://github.com/jax-ml/jax>`_).
* Matplotlib: Hunter, J. D. 2007, Computing in Science & Engineering, 9, 90.
* emcee (inference example only): Foreman-Mackey, D., Hogg, D. W., Lang, D., &
  Goodman, J. 2013, PASP, 125, 306.

Physics
-------

* Arnett, W. D. 1980, ApJ, 237, 541 (diffusion light curve of an expanding sphere)
* Bromberg, O., Nakar, E., Piran, T., & Sari, R. 2011, ApJ, 740, 100 (jet head and cocoon)
* Campanelli, M., Lousto, C., Zlochower, Y., & Merritt, D. 2007, ApJL, 659, L5 (recoil kicks)
* Chatzopoulos, E., Wheeler, J. C., & Vinko, J. 2012, ApJ, 746, 121 (diffusion light curves)
* Edgar, R. 2004, New Astron. Rev., 48, 843 (Bondi–Hoyle–Lyttleton accretion)
* Faucher-Giguère, C.-A., & Quataert, E. 2012, MNRAS, 425, 605 (thin-shell outflow)
* Ginzburg, S., & Balberg, S. 2012, ApJ, 757, 178 (diffusion time after breakout)
* Nakar, E., & Sari, R. 2010, ApJ, 725, 904 (breakout temperature and Comptonization)
* Peters, P. C. 1964, Phys. Rev., 136, B1224 (GW inspiral time)
* Weaver, R., McCray, R., Castor, J., Shapiro, P., & Moore, R. 1977, ApJ, 218, 377 (wind bubble)

Disks, AGN, X-rays and surveys
------------------------------

* Sirko, E., & Goodman, J. 2003, MNRAS, 341, 501 (disk model)
* Frank, J., King, A., & Raine, D. 2002, Accretion Power in Astrophysics, 3rd ed.
* Kato, S., Fukue, J., & Mineshige, S. 2008, Black-Hole Accretion Disks
* Ho, L. C. 2008, ARA&A, 46, 475 (AGN template SED)
* Morrison, R., & McCammon, D. 1983, ApJ, 270, 119 (photoelectric absorption)
* Lusso, E., & Risaliti, G. 2016, ApJ, 819, 154 (:math:`L_{2\,\mathrm{keV}}`–:math:`L_{2500}` relation)
* Just, D. W., Brandt, W. N., Shemmer, O., et al. 2007, ApJ, 665, 1004 (:math:`\alpha_\mathrm{ox}` check)
* Ivezić, Ž., et al. 2019, ApJ, 873, 111 (LSST single-visit depths)
