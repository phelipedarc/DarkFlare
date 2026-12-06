``tgw24``: Tagawa et al. (2024)
===============================

Tagawa, H., Kimura, S. S., Haiman, Z., Perna, R., & Bartos, I. 2024, "Shock
Cooling and Breakout Emission for Optical Flares Associated with Gravitational
Wave Events" (`arXiv:2310.18392 <https://arxiv.org/abs/2310.18392>`_).

Scenario
--------

Black holes in an AGN disk accrete fast enough to launch jets that open a cavity. At
merger the remnant's jet changes direction, through spin reorientation or a GW recoil kick
that shocks its small disk. The new jet is fed at about the Bondi–Hoyle–Lyttleton (BHL)
rate, the rate at which a moving mass captures gas by gravity. It drills through
unshocked disk gas. After a delay the jet head and the shocked gas around it (the cocoon)
break out in a short, hot X-ray flash (about :math:`10^6` K at the defaults). The cocoon
then expands like a small supernova envelope. The radiation leaking out on the photon
diffusion time is the optical flare.

Building the light curve
------------------------

:math:`t` is the rest-frame time since the merger (:doc:`../models`), :math:`t' = t -
t_\mathrm{break}` the time since breakout. The remnant (mass :math:`m_\mathrm{BH}`) orbits
a black hole of mass :math:`M_\mathrm{SMBH}` at radius :math:`R_\mathrm{BH}`, where the
disk has scale height :math:`H`, density :math:`\rho` and Keplerian frequency
:math:`\Omega`. Inside its Hill radius :math:`r_\mathrm{Hill}` its gravity beats the SMBH
tide. It captures gas there (capture normalisation :math:`f_c = 10`) and powers a jet
:math:`L_j`, with :math:`f_\mathrm{jet/BHL} = f_c f_\mathrm{acc}\eta_j` (capture × fraction
accreted × jet efficiency). The jet head (opening angle :math:`\theta_0`, speed
:math:`\beta_h c`) drives a forward shock at :math:`\beta_\mathrm{FS}c` across a path
:math:`f_\mathrm{corr}H` (:math:`f_\mathrm{corr}`: see Main assumptions). This takes
:math:`t_\mathrm{break}`, the delay before anything is seen: 0.31 d (rest frame) at the
defaults. Paper eqs. 1–4, with eqs. 3–4 solved in closed form:

.. math::

   \dot m = f_c\,\min(r_\mathrm{Hill}, H)\,\rho\,r_\mathrm{Hill} H\,\Omega,\qquad
   r_\mathrm{Hill} = R_\mathrm{BH}\left(\frac{m_\mathrm{BH}}{3M_\mathrm{SMBH}}\right)^{1/3},\qquad
   L_j = f_\mathrm{jet/BHL}\,\dot m\,c^2/f_c

   \beta_h^5 = \frac{L_j}{\rho\,t_\mathrm{break}^2\,\theta_0^4 c^5},\qquad
   t_\mathrm{break} = \frac{3}{5}\,\frac{f_\mathrm{corr} H}{\beta_\mathrm{FS}\,c},\qquad
   \beta_\mathrm{FS} = \frac{7}{6}\,\beta_h

The cocoon expands at :math:`v_\mathrm{ej} = \beta_c c = \beta_h\theta_0 c`. Its breakout
mass and energy set the diffusion time (opacity :math:`\kappa`) and the shock-cooling
luminosity. :math:`R_\mathrm{diff} = v_\mathrm{ej}t_\mathrm{diff}` is the cocoon radius at
:math:`t_\mathrm{diff}`; :math:`R_\mathrm{BO} = (m_\mathrm{BO}/4\pi\rho)^{1/3}` is the radius
of a sphere of disk gas of mass :math:`m_\mathrm{BO}`. :math:`T_\mathrm{BB}` is the
temperature at :math:`t_\mathrm{diff}` (ejecta optical depth :math:`\tau_\mathrm{ej} =
c/v_\mathrm{ej}`; :math:`a`: radiation constant), :math:`T_\mathrm{BB,0}` the breakout
temperature (paper eqs. 5–11, 15–16, 25):

.. math::

   m_\mathrm{BO} = 2\pi f_\mathrm{corr}^3 H^3\theta_0^2\rho,\qquad
   e_\mathrm{BO} = \tfrac12 m_\mathrm{BO} v_\mathrm{ej}^2,\qquad
   t_\mathrm{diff} = \left(\frac{\kappa\,m_\mathrm{BO}}{4\pi c\,v_\mathrm{ej}}\right)^{1/2},\qquad
   L_\mathrm{SC} = \frac{e_\mathrm{BO}}{t_\mathrm{diff}}\,\frac{R_\mathrm{BO}}{R_\mathrm{diff}}

   T_\mathrm{BB} = \left(\frac{L_\mathrm{SC}\,\tau_\mathrm{ej}}{4\pi R_\mathrm{diff}^2\,c\,a}\right)^{1/4},\qquad
   T_\mathrm{BB,0} = \left(\frac{7\rho\,\beta_c^2 c^2}{2a}\right)^{1/4}

The luminosity has a plateau :math:`L_0 = e_\mathrm{BO}v_\mathrm{ej}/H` until
:math:`t_\mathrm{pl} = 1/(\beta_c^2 c\,\kappa\rho)`; a planar phase, while the cocoon is
still smaller than :math:`R_\mathrm{BO}`, until :math:`t_\mathrm{sph} =
R_\mathrm{BO}/v_\mathrm{ej}`; a spherical phase; and after :math:`t_\mathrm{diff}` a cooling
envelope, where radiation leaks out of the whole cocoon (paper eq. 23):

.. math::

   L(t') = \begin{cases}
     L_0 & 0 < t' < t_\mathrm{pl}\\
     L_0\,(t'/t_\mathrm{pl})^{-4/3} & t_\mathrm{pl} \le t' < t_\mathrm{sph}\\
     L(t_\mathrm{sph})\,(t'/t_\mathrm{sph})^{k},\quad k = -\dfrac{2.28n - 2}{3(1.19n + 1)} & t_\mathrm{sph} \le t' < t_\mathrm{diff}\\
     L_\mathrm{SC}\exp\!\left[-\tfrac12\left(t'^2/t_\mathrm{diff}^2 - 1\right)\right] & t' \ge t_\mathrm{diff}
   \end{cases}

The temperature (paper eq. 24) starts at :math:`T_\mathrm{BB,0}` and falls as
:math:`t'^{-(2/3)(9n+5)/(17n+9)}`, then :math:`t'^{\,n_T}`, then
:math:`T_\mathrm{BB}(t'/t_\mathrm{diff})^{-1/2}`. :math:`n` is the slope of the vertical
disk density profile where photons start to escape; :math:`n` and :math:`n_T` keep
:math:`L` and :math:`T` continuous at :math:`t_\mathrm{diff}`. The photosphere (where the
gas becomes transparent) has radius :math:`R` from :math:`L = 4\pi R^2\sigma T^4`
(:math:`\sigma`: Stefan–Boltzmann constant).

Rising phase
------------

The optical rise is the spherical phase: :math:`L` grows as :math:`t'^{\,k}` while
:math:`T` falls, so the photosphere and optical flux grow until :math:`t_\mathrm{diff}`,
38 d (rest frame) at the defaults (:math:`k = 0.71`, :math:`n_T = -0.38`). At z = 0.1 the
g band rises from a minimum at 1.2 d to its peak at 42 d (observer frame), after a
breakout spike 4.3 mag fainter. The power laws and continuity condition are the paper's;
inverting :math:`k(n)` as :math:`n = (2 - 3k)/(2.28 + 3.57k)` and clipping :math:`n` to
[−0.5, 5] are ``DarkFlare`` choices.

Main assumptions
----------------

* Disk: Sirko & Goodman (2003) by default; the paper uses a Shakura–Sunyaev disk with
  :math:`\alpha = 0.1` (``disk="ss"``).
* Breakout geometry: a cylinder of height :math:`f_\mathrm{corr}H`, radius
  :math:`f_\mathrm{corr}H\theta_0`, then a sphere; :math:`f_\mathrm{corr}` (1 to
  :math:`1/\theta_0`) corrects for jet inclination and the cavity.
* Electron scattering (:math:`\kappa = 0.4` cm\ :sup:`2` g\ :sup:`-1`); blackbody photosphere.
* Runs forwards (the paper infers the disk from each flare); :math:`f_\mathrm{jet/BHL}` and
  :math:`f_\mathrm{corr}` are free and strongly degenerate.
* No kick parameter: as in the paper, capture ignores the remnant's speed.
* Not modelled: non-thermal jet-head breakout and relativistic jet heads (:math:`\beta_h =
  0.86` at the defaults, above the paper's limit of about 0.8).
* The paper's thermal model ends at :math:`t_\mathrm{diff}/\sqrt{\beta_c}` (89 d at the
  defaults); later times are extrapolated.
* A flare is seen above 10 % of the AGN band flux (Graham et al. 2023); the paper sets none.

Parameters
----------

.. darkflare-parameters:: tgw24

Options: ``disk`` (``"sg03"``, ``"ss"`` three-zone Shakura–Sunyaev with
``alpha`` = 0.1 as in the paper, ``"free"``), ``alpha``, ``r_in``, ``r_disk``,
``visibility_ratio`` (0.10), ``capture`` (``"general"`` or ``"normalised"``),
``components`` (``"breakout"``, ``"shock_cooling"``; both by default).

The paper has a single emitter, the cocoon, so the two components are time
windows of one light curve, not separate emitters; together they give the full
curve. ``breakout`` is the plateau and planar phase, before
:math:`t' = \max(t_\mathrm{pl}, t_\mathrm{sph})` (0.8 d at the defaults): soft X-rays
and EUV for minutes to hours. ``shock_cooling`` is everything after: the
optical/UV flare. For example ``get_model("tgw24", components="breakout")`` gives
the X-ray precursor alone.

.. plot::
   :caption: ``tgw24`` at the default parameters, z = 0.1. The early hot phase
      (breakout plateau and planar phase) is visible in u below 1 d. Panels as
      in ``mck19``.

   from dfdocs import light_curve_figure
   light_curve_figure("tgw24", time=(0.1, 500), redshift=0.1)

Notes
-----

* Capture uses the first line of eq. 1 with the paper's
  :math:`r_w(c_s^2+v_\mathrm{sh}^2)^{1/2} \approx r_\mathrm{Hill}H\Omega`. It keeps
  :math:`\min(r_\mathrm{Hill}, H)`, as :math:`r_\mathrm{Hill}/H = 1.13` at the defaults;
  the printed normalised form needs :math:`r_\mathrm{Hill} < H`.
* Eq. 17 and Fig. 3c miss a factor :math:`\pi` (:math:`\int B_\nu d\nu = \sigma T^4/\pi`),
  so the paper's optical luminosities are 1.24 mag too faint.
* The printed last row of eq. 24 diverges at :math:`t_\mathrm{diff}`; ``DarkFlare`` follows Fig. 3b.
* :math:`\theta_0 = 12°` and the log-uniform :math:`R_\mathrm{BH}` prior (:math:`10^{-3}`
  to 1 pc) follow the S231206cc follow-up; the paper uses :math:`\theta_0 = 0.2` rad (about
  11.5°). The parameter table shows the prior's envelope in :math:`r_g = GM_\mathrm{SMBH}/c^2`.
* Reproduced: Table 2, pair 1 (:math:`\beta_c` = 0.17 vs 0.2, :math:`T_\mathrm{BB} =
  1.38\times10^4` K vs :math:`1.4\times10^4` K, :math:`t_\mathrm{break}` = 0.85 vs 0.9 d), Fig. 3 phases.
* ``legacy=True`` reproduces ``TGW24_Model.py`` (< 0.0013 mag): u loaded as "i", fixed
  colour radius, hard-coded :math:`n, n_T` and :math:`f_\mathrm{jet/BHL} = 2.45`, no
  redshift or breakout delay, no factor :math:`\pi`, a single sphere as the AGN.
