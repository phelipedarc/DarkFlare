``jrr25``: Rodríguez-Ramírez, Nemmen & Bom (2025)
=================================================

Rodríguez-Ramírez, J. C., Nemmen, R., & Bom, C. R. 2025, "Optical and UV Flares from
Binary Black Hole Mergers in Active Galactic Nuclei"
(`arXiv:2407.09945v2 <https://arxiv.org/abs/2407.09945>`_; version 1 describes a different
model).

Scenario
--------

A binary black hole merges at the disk mid-plane, inside a low-density cavity about the size of
its Hill sphere (where the binary's gravity exceeds the tide of the supermassive black hole, SMBH).
The kicked remnant (speed :math:`v_k`, small angle :math:`\theta_k` to the disk plane) enters the
denser disk, accretes far above the Eddington rate and drives a bipolar wind.

The wind pushes out an "upper" eruption, where the remnant leaves the disk, and a "lower" one.
Each expands and cools like a small supernova envelope; its UV and optical emission is the flare.
``DarkFlare`` models one eruption per light curve: the one on the observer's side. It is detectable
when its band flux exceeds 0.25 times the AGN's (:math:`r_\mathrm{th}`, paper Sec. III).

Building the light curve
------------------------

Times :math:`t'` are in the rest frame, counted from the merger. The remnant (mass
:math:`M_\bullet`) sits at radius :math:`a` from the SMBH (mass :math:`M_\mathrm{S}`). There the
disk has scale height :math:`h_d`, sound speed :math:`c_s`, mid-plane density :math:`\rho_c` and
density :math:`\rho(s) = \rho_c e^{-s^2/2h_d^2}` at height :math:`s` above the mid-plane.

The flare starts at :math:`t_0`. By then the remnant has crossed the cavity (radius
:math:`r_\mathrm{cav}`) and travelled one Bondi–Hoyle–Lyttleton radius :math:`R_\mathrm{HL}`
(within which its gravity captures the gas it passes) to ignite its wind. The wind then inflates
a bubble (Weaver et al. 1977) from
:math:`s_{m,w} = \tan\theta_k r_\mathrm{cav} + \sin\theta_k R_\mathrm{HL}` to
:math:`s_M = 2h_d` (upper) or :math:`-s_M` (lower); this takes the breakout time
:math:`\Delta t_\mathrm{bo}`:

.. math::

   r_\mathrm{cav} = a\left(\frac{M_\bullet}{3M_\mathrm{S}}\right)^{1/3},\qquad
   R_\mathrm{HL} = \frac{2GM_\bullet}{v_k^2},\qquad
   t_0 = \frac{r_\mathrm{cav}}{v_k\cos\theta_k} + \frac{R_\mathrm{HL}}{v_k} + \Delta t_\mathrm{bo},

.. math::

   \Delta t_\mathrm{bo} = v_k\left[\tfrac{250}{77}\eta_\mathrm{w}\eta_\mathrm{in}(GM_\bullet c)^2\right]^{-1/3}
   \times\begin{cases}(s_M - s_{m,w})^{5/3} & \text{upper},\\
   \left[\rho_c/\rho(s_{m,w})\right]^{1/3}(s_M + s_{m,w})^{5/3} & \text{lower}.\end{cases}

The wind power is :math:`\eta_\mathrm{w}\dot M_\mathrm{in}c^2`. The inflow rate
:math:`\dot M_\mathrm{in}` is a fraction :math:`\eta_\mathrm{in}` of the Bondi–Hoyle–Lyttleton
rate :math:`4\pi\rho(GM_\bullet)^2/(c_s^2+v_k^2)^{3/2}`. Each eruption gets half of the wind
energy released along the path:

.. math::

   E_0 = \frac{\eta_\mathrm{w}\eta_\mathrm{in}\,2\pi(GM_\bullet c)^2}
   {\sin\theta_k\,v_k\,(c_s^2 + v_k^2)^{3/2}}\int_{s_{m,w}}^{h_d}\rho\,ds.

The erupted gas is the disk gas swept by the wind cone (half-opening angle :math:`\theta_w`,
cross-section :math:`A^\pm(s)`) up to :math:`s_M` or down to :math:`-s_M`. It becomes a uniform
sphere of volume :math:`V_0`, mass :math:`M_0`, radius :math:`R_0` and expansion speed
:math:`u_0`:

.. math::

   V_0 = \int A^\pm\,ds,\qquad M_0 = \int A^\pm\rho\,ds,\qquad
   R_0 = \left(\frac{3V_0}{4\pi}\right)^{1/3},\qquad u_0 = \left(\frac{E_0}{M_0}\right)^{1/2}.

Half of :math:`E_0` is thermal, half kinetic. The sphere shines as in Arnett (1980), with
diffusion time :math:`t_{d,0} = \kappa M_0/(bcR_0)` (electron-scattering opacity
:math:`\kappa`, :math:`b = 4\pi^3/9`) and expansion time :math:`t_{h,0} = R_0/u_0`. With
:math:`\tau = t' - t_0`, photosphere radius :math:`R` and temperature :math:`T`:

.. math::

   L = \frac{E_0}{2t_{d,0}}\exp\!\left(-\frac{\tau^2}{2t_{d,0}t_{h,0}} - \frac{\tau}{t_{d,0}}\right),\qquad
   R = R_0 + u_0 \tau,\qquad L = 4\pi R^2\sigma T^4.

The photon-escape time is
:math:`t_\mathrm{ph} = (t_{d,0}t_{h,0})^{1/2} = (9\kappa M_0/4\pi^3 c u_0)^{1/2}`.

Rising phase
------------

The bolometric luminosity is largest at :math:`t_0`, but the band flux rises as the photosphere
grows and cools towards the optical. In the Rayleigh–Jeans limit (flux
:math:`\propto R^{3/2}L^{1/4}`) it would peak at :math:`\tau = \sqrt{6}\,t_\mathrm{ph} - t_{h,0}`:
9.7 h at the defaults (upper eruption, :math:`t_0` = 12.3 d, :math:`t_\mathrm{ph}` = 0.18 d).
At z = 0.1 the g band peaks sooner, about 7 h after :math:`t_0` in the rest frame, as
:math:`T` falls from :math:`1.7\times10^5` to :math:`3\times10^4` K. The heavier lower eruption
takes about 1.4 d.

This rise is a ``DarkFlare`` choice (``onset="emergence"``); the paper does not compute it. The
paper keeps :math:`L = 0` until :math:`t_0 + t_\mathrm{ph}`, then switches on at full
luminosity (``onset="t_max"``). With ``"t_max"`` the g band still rises for about 5 h after
switch-on.

Main assumptions
----------------

* Disk: Sirko & Goodman (2003), tabulated for SMBH accretion rates of at least 0.01 Eddington
  (the paper goes down to 0.005). No flare beyond
  :math:`a_\mathrm{max} = 10^4 (M_\mathrm{S}/10^8 M_\odot)^{-1/2} R_g`, with
  :math:`R_g = GM_\mathrm{S}/c^2`.
* A straight path and a uniform sphere in homologous expansion (velocity proportional to
  radius). No flare unless :math:`R_\mathrm{HL} < h_d` and :math:`s_{m,w} < h_d`: a sharp cut
  in parameter space.
* Electron scattering with hydrogen fraction X = 0.85 (:math:`\kappa` = 0.37 cm² g⁻¹), as in
  the authors' code; the paper gives no X. One blackbody photosphere.
* Free: the eruption facing the observer (``eruption``, set by the unknown kick direction) and
  :math:`\theta_w` (15°–75°; the paper uses 45°).
* AGN: the Ho (2008) template, scaled as in ``jrr24``.
* Not modelled: energy injected after :math:`t_0`; the bubble's own breakout emission (mainly
  soft X-rays, according to the paper).

Parameters
----------

.. darkflare-parameters:: jrr25

Options: ``eruption`` (``"upper"`` or ``"lower"``), ``disk`` (``"sg03"``,
``"ss"``, ``"fkr"``, ``"free"``), ``alpha`` (0.01), ``outer_edge`` (True),
``onset`` (``"emergence"`` or ``"t_max"``), ``visibility_ratio`` (0.25).

.. plot::
   :caption: ``jrr25`` (upper eruption) at the paper's fiducial parameters,
      z = 0.1. The flare lasts less than a day. Panels as in ``mck19``.

   from dfdocs import light_curve_figure
   light_curve_figure("jrr25", time=(13.4, 14.4), redshift=0.1, xscale="linear")

Notes
-----

* :math:`\eta_\mathrm{w}` and :math:`\eta_\mathrm{in}` appear only as a product: fix one. As in
  the paper, :math:`c_s` enters :math:`E_0` but not :math:`\Delta t_\mathrm{bo}`.
* Paper typos (eqs. 4–5 are used): :math:`\tan\theta_w` in :math:`s_{m,w}` after eq. 20;
  :math:`2GM_\bullet/c^2` for :math:`R_\mathrm{HL}` in Fig. 2; eq. 31 must count from
  :math:`t_0`.
* The integrals are done in closed form. ``legacy=True`` (with pagn installed) matches the authors'
  script to < 0.0007 mag. That script picks the side at random, uses 100-step sums (about 1 %
  low) and SDSS filters, and hard-codes :math:`\eta_\mathrm{w}`, :math:`\eta_\mathrm{in}`, the
  SMBH accretion rate and the distance.
* Reproduced: all eight delays in Figs. 4–5 to < 1 % and the Fig. 10 delay budget. Fig. 6
  g-band peak (``onset="t_max"``, z = 0.04): 0.45 mag above the AGN at 13.2 d, vs about 0.5 mag
  at about 14 d in the figure; the AGN level is about 0.2 mag off (unresolved).
