``chen24``: Chen & Dai (2024)
=============================

Chen, K., & Dai, Z.-G. 2024, ApJ, 961, 206, "Electromagnetic Counterparts Powered by Kicked Remnants of
Black Hole Binary Mergers in AGN Disks" (`doi:10.3847/1538-4357/ad0dfd
<https://doi.org/10.3847/1538-4357/ad0dfd>`_, `arXiv:2311.10518 <https://arxiv.org/abs/2311.10518>`_).

Scenario
--------

Two black holes merge inside an AGN disk. The remnant (mass :math:`m_\mathrm{bin}`) is kicked in the disk plane
at :math:`v_k`, so it stays in the dense mid-plane. It accretes gas at the Bondi–Hoyle–Lyttleton (BHL) rate, the
rate at which a moving mass captures gas from its path by gravity, and launches a jet perpendicular to the disk.
The gas shocked by the jet head flows sideways into a cocoon, a hot sheath around the jet. Three thermal flares
follow: the jet breakout (under a second to minutes, up to 100 keV), the jet cocoon (soft X-rays, 1–10 keV in the
paper, minutes to hours) and the disk cocoon (UV/EUV, hours to days). The first two can outshine the AGN. The disk
cocoon is usually fainter and its EUV is absorbed in the host galaxy. So the paper predicts a jet-cocoon soft
X-ray flare :math:`O(10)` d after the GW trigger. Use X-ray bands.

Building the light curve
------------------------

The disk gives the density :math:`\rho`, sound speed :math:`c_s` and half-thickness :math:`H`. A fraction :math:`f`
of the accreted rest-mass energy powers the jet, which starts after the BHL crossing time
:math:`t_\mathrm{BHL} = G m_\mathrm{bin}/[(v_k^2 + c_s^2)\,v_k]`. Its head moves at :math:`\beta_h c` (opening angle
:math:`\theta_0`, time since launch :math:`t`). It breaks out at :math:`t_\mathrm{bre}`, when the optical depth above
it is :math:`1/\beta_h`, i.e. at depth :math:`d_\mathrm{bre} = 1/(\kappa\rho\beta_h)` (:math:`\kappa = 0.34`
cm\ :sup:`2` g\ :sup:`-1`):

.. math::

   \dot M_\mathrm{BHL} = \frac{4\pi G^2 m_\mathrm{bin}^2\rho}{(v_k^2 + c_s^2)^{3/2}},\qquad
   L_j = f\dot M_\mathrm{BHL} c^2 ,

   \beta_h = \frac{1}{1+\tilde L^{-1/2}},\quad \tilde L = \left(\frac{L_j}{\rho t^2\theta_0^4c^5}\right)^{2/5},\quad
   \beta_h c\,t_\mathrm{bre} + \frac{1}{\kappa\rho\beta_h} = H .

The cocoon then holds :math:`E_c = L_j t_\mathrm{bre}(1-\beta_h)` in
:math:`V_c = \pi\beta_h\beta_c^2c^3t_\mathrm{bre}^3` (sideways speed :math:`\beta_c c`); its pressure sets the jet
cross-section :math:`\Sigma_j`. The breakout shines at :math:`L_h` for one photon diffusion time :math:`t_h`. Let
:math:`\eta` be the ratio of blackbody to free-free photons made in :math:`t_h`. If :math:`\eta \le 1`, the
temperature is the blackbody :math:`T_\mathrm{BB}` (radiation constant :math:`a`). Otherwise the gas is hotter; the
Comptonization factor :math:`\xi \ge 1` accounts for photons gaining energy by scattering off hot electrons:

.. math::

   L_h = \Sigma_j \rho \beta_h^3 c^3,\quad t_h = \frac{1}{\kappa\rho\beta_h^2 c},\quad
   T_\mathrm{BB} = \left(\frac{18\rho\beta_h^2c^2}{7a}\right)^{1/4},\quad
   T\,\xi(T)^2 = T_\mathrm{BB}\,\eta^2\ (\eta > 1),\quad T \le 100\ \mathrm{keV}.

The disk cocoon (first line below) holds :math:`E_c/2` in a mass :math:`m_c = \rho V_c` moving at
:math:`v_c = (E_c/m_c)^{1/2}`. Its breakout temperature :math:`T_{c,\mathrm{bre}}` follows the same recipe from
:math:`T_{\mathrm{BB},c} = [E_c/(2aV_c)]^{1/4}` (photons made in :math:`t_\mathrm{bre}`); expansion then cools it.
The jet cocoon (second line) holds a fraction :math:`f_{\Gamma\beta}` of :math:`E_c`, moving at
:math:`\beta_{cj}c` with :math:`\beta_{cj} = \min(\beta_\mathrm{cr}, 0.7)`; :math:`\beta_\mathrm{cr}` marks material
still opaque at breakout. Its mass is :math:`m_{cj} = f_{\Gamma\beta}E_c/(\beta_{cj}c)^2` and its volume
:math:`V_{cj} = \Sigma_j(H - d_\mathrm{bre})`. Its temperature follows the disk-cocoon recipe with energy
:math:`f_{\Gamma\beta}E_c/2`, mass :math:`m_{cj}` and volume :math:`V_{cj}`:

.. math::

   t_{\mathrm{diff},c} = \left(\frac{\kappa m_c}{4\pi v_c c}\right)^{1/2},\quad
   L_c = \frac{2\pi c E_c V_c^{1/3}}{\kappa m_c},\quad
   T_c = T_{c,\mathrm{bre}}\frac{V_c^{1/3}}{V_c^{1/3} + v_c t_{\mathrm{diff},c}} .

   \beta_\mathrm{cr} = \frac{\kappa f_{\Gamma\beta}E_c}{V_{cj}^{2/3}c^2},\quad
   L_{cj} = \frac{2\pi\beta_{cj}^2 c^3 V_{cj}^{1/3}}{\kappa},\quad
   t_{\mathrm{diff},cj} = \left(\frac{\kappa f_{\Gamma\beta}E_c}{4\pi\beta_{cj}^3 c^4}\right)^{1/2} .

Each component (luminosity :math:`L`, duration :math:`t_d`, temperature :math:`T`) radiates :math:`E = L t_d` at
constant :math:`T` from :math:`t_0 = t_\mathrm{kick} + t_\mathrm{BHL} + t_\mathrm{bre}`. Here :math:`t_\mathrm{kick}`,
zero by default, is the time to cross the low-density cavity that the binary's pre-merger outflow may have opened.
The components add up (see :doc:`../models`). With :math:`s = t - t_0` (rest frame):

.. math::

   L(s) = \frac{E}{t_d}\left(1 - e^{-s/t_d}\right)\ (s < t_d),
   \qquad L(s) = \frac{E}{t_d}\,(e - 1)\,e^{-s/t_d}\ (s \ge t_d).

Rising phase
------------

Each flare brightens as photons diffuse out of the shocked gas. The paper gives no rise shape. The rise is a
``DarkFlare`` choice, taken from Ma et al. (2024) eq. 19: a :math:`1 - e^{-s/t_d}` rise over one diffusion time
(:math:`t_h`, :math:`t_{\mathrm{diff},cj}` or :math:`t_{\mathrm{diff},c}`), then an exponential decay. The peak, at
:math:`t_0 + t_d`, falls at the paper's delay (eq. 31); it reaches :math:`1 - 1/e \approx 0.63` of the paper's
:math:`L`. At the defaults (rest frame) the rise takes 0.17 s for the jet breakout, 21 min for the jet cocoon and
1.6 d for the disk cocoon, all from 4.8 d after merger.

Main assumptions
----------------

* Disk: Sirko & Goodman (2003), :math:`\alpha = 0.01`. The paper uses Sirko & Goodman (main case) and Thompson,
  Quataert & Murray (2005) disks with :math:`\alpha = 0.1`; ``disk="ss"`` and ``"fkr"`` use :math:`\alpha = 0.1`.
* Jet at the speed of light from the mid-plane, through a uniform layer of height :math:`H`.
* Electron-scattering opacity; no flare if the disk is optically thin (:math:`\kappa\rho H < 1`), as in the paper.
* One blackbody per component, capped at 100 keV (pair production); no non-thermal emission.
* As in the paper, a cocoon transparent at breakout gets :math:`L_j/2` for :math:`t_\mathrm{bre} + t_h`, at the
  breakout temperature.
* Exponential decay for all components, not the paper's :math:`L_{cj} \propto t^{-4/(n+2)}` (:math:`n` unspecified).
* :math:`v_k` is free; the kick from the mass ratio, the inspiral time and the jet's kink stability (paper eqs. 2,
  1, 32) do not enter.
* The paper compares each luminosity with the AGN's :math:`L_\mathrm{bol,AGN} = 0.1\dot M c^2` (:math:`\dot M` of
  the SMBH); for visibility here, see :doc:`../models`.

Parameters
----------

.. darkflare-parameters:: chen24

Options: ``components`` (any of ``"jet_breakout"``, ``"disk_cocoon"``,
``"jet_cocoon"``; all by default), ``disk`` (``"sg03"``, ``"ss"``, ``"fkr"``,
``"free"``), ``alpha`` (0.1), ``cavity`` (False; True adds the cavity-crossing
time of eq. 3), ``r_in``, ``r_disk``, ``visibility_ratio`` (1.0).

.. plot::
   :caption: ``chen24`` at the default parameters (the paper's §5.1 example
      at 700 r\ :sub:`g`), z = 0.05, against the time since the jet breakout.
      (a, b) LSST bands, (c, d) Swift-XRT (0.3–10 keV) and eROSITA (0.2–2.3 keV)
      band fluxes, (e, f) temperature and radius of the dominant component.
      The jet breakout (< 1 s at 100 keV), the jet cocoon (EUV to soft X-rays,
      tens of minutes) and the disk cocoon (EUV, days) follow each other.

   from dfdocs import light_curve_figure
   light_curve_figure("chen24", time=(1e-6, 30), redshift=0.05, xray_bands=["swift-xrt", "erosita"],
                      since_onset=True)

Notes
-----

* No ``legacy`` mode: the notebook in the original repository belongs to another paper.
* Reproduced (§5.1): delays 4.8, 144, 5.0 d (paper 5, 154, 5 d); durations within factors of 2–5, mostly from the
  disk model. The jet cocoon is cooler than the paper's 1–10 keV in two of three cases (0.06 keV at the defaults).
* One :math:`t_\mathrm{BHL}` before the jet, as in eq. 31 (the text says a few). Jet-cocoon photons use the density
  :math:`m_{cj}/V_{cj}`, as implied by the paper's substitution. The paper's longer jet-cocoon durations at
  :math:`L_{cj} = L_\mathrm{bol,AGN}` are not modelled.
* Paper typos: eq. 1's 5/128 should be 5/64 for equal masses; eq. 4's 1.6 :math:`\times 10^7` needs
  :math:`\dot M_\mathrm{Edd} = L_\mathrm{Edd}/c^2` (:math:`L_\mathrm{Edd}/(\eta c^2)` gives 1.6 :math:`\times 10^6`).
* ``cavity=True`` adds :math:`t_\mathrm{kick} = r_\mathrm{cav}/v_k` (eq. 3), with
  :math:`r_\mathrm{cav} = \min(r_\mathrm{BHL}, r_\mathrm{Hill})`. The cavity forms before the merger, so
  :math:`r_\mathrm{BHL} = Gm_\mathrm{bin}/c_s^2` uses the binary's velocity relative to the gas (about zero), not
  the kick; at the paper's radii :math:`r_\mathrm{cav} = r_\mathrm{Hill} = R\,(m_\mathrm{bin}/3M)^{1/3}`. The
  §5.1 flares then start at 31, 1329 and 86 d (paper: 31, 1314, 80 d); the residual comes from the disk table.
  The Fig. 1 caption's :math:`v_\mathrm{rel} \sim v_k` would give :math:`t_\mathrm{kick} = t_\mathrm{BHL}`,
  which contradicts the paper's own delays.
