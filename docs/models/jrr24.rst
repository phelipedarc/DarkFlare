``jrr24``: Rodríguez-Ramírez et al. (2024)
==========================================

Rodríguez-Ramírez, J. C., Bom, C. R., Fraga, B., & Nemmen, R. 2024, MNRAS, 527, 6076, "Optical emission
model for Binary Black Hole merger remnants travelling through discs of Active Galactic Nuclei"
(`doi:10.1093/mnras/stad3575 <https://doi.org/10.1093/mnras/stad3575>`_).

Scenario
--------

A second- or higher-generation binary black hole merges above the AGN disk; the kick drives the remnant
into it. It captures gas by gravity (Bondi–Hoyle–Lyttleton accretion) and launches two jets roughly parallel
to the disk, each inflating a cocoon of shocked gas. The observer-side cocoon bursts out, expands as a hot
sphere and cools as photons diffuse out. It radiates as a single blackbody (the only emission component) and
can outshine the AGN in the optical and UV for a few days.

Building the light curve
------------------------

The disk model gives the half-thickness :math:`h_d`, density :math:`\rho` and sound speed :math:`c_s` at
radius :math:`a`, for SMBH mass :math:`M_\mathrm{s}` and accretion rate :math:`\dot m`. The remnant (mass
:math:`M_\bullet`, kick :math:`v_k` at :math:`\theta_k` from the disk normal) starts at height :math:`z_0`
above the mid-plane, enters the disk after :math:`t_\mathrm{ent}` and forms its jets :math:`t_j` later.
:math:`R_\mathrm{HL}` is the Bondi–Hoyle–Lyttleton capture radius, and :math:`f_\beta = 2` is the jet
formation time in units of :math:`R_\mathrm{HL}/v_k` (simulations of Kaaz et al. 2023). A flare needs
:math:`h_d > f_\beta R_\mathrm{HL}`: the remnant must travel less than :math:`h_d` while its jet forms. The
jet power :math:`L_j` is :math:`c^2` times the accretion rate, a fraction :math:`f_\mathrm{acc} = 0.1` of the
Bondi–Hoyle–Lyttleton rate; the cocoon gets :math:`E_0`, the jet energy until the remnant exits:

.. math::

   t_\mathrm{ent} = \frac{z_0 - h_d}{v_k\cos\theta_k},\quad t_j = \frac{f_\beta R_\mathrm{HL}}{v_k},\quad
   R_\mathrm{HL} = \frac{2GM_\bullet}{v_k^2},\quad h_d > f_\beta R_\mathrm{HL}.

   L_j = f_\mathrm{acc}\,\frac{4\pi\rho\,(GM_\bullet)^2}{(c_s^2 + v_k^2)^{3/2}}\,c^2,\qquad
   E_0 = L_j\left(\frac{2h_d}{v_k\cos\theta_k} - t_j\right).

With :math:`\tau` the time since the jet formed, the cocoon is a cylinder (height :math:`z_H`, radius
:math:`r_c`) growing as in the collimated-jet solution of Bromberg et al. (2011) for jet opening angle
:math:`\theta_0`. :math:`\tilde L` is the jet energy density over the gas rest-mass energy density at the jet
head, and :math:`A = 0.7` is a calibration constant. The cocoon breaks out at :math:`\tau = t_c`, on reaching the far disk surface, with swept-up mass :math:`M_0`:

.. math::

   \tilde L = A\left(\frac{L_j}{\rho\,\theta_0^4 c^5}\right)^{2/5} \tau^{-4/5},\quad
   z_H = c\int_0^\tau \frac{d\tau'}{1 + \tilde L^{-1/2}},\quad r_c = c\int_0^\tau \frac{\theta_0}{2}\tilde L^{1/2}\,d\tau',

   r_c(t_c)\cos\theta_k + z_H(t_c)\sin\theta_k + v_k t_c\cos\theta_k = 2h_d - f_\beta R_\mathrm{HL}\cos\theta_k,\qquad
   M_0 = \rho\,\pi r_c^2 z_H.

The cocoon becomes a sphere of equal volume :math:`V_0 = \pi r_c^2 z_H`, with initial radius :math:`R_0` and
expansion speed :math:`u_0`; half of :math:`E_0` is thermal (:math:`E_\mathrm{th}`), half kinetic. With
:math:`t_e = t/(1+z) - t_\mathrm{ent} - t_j - t_c` the rest-frame time since emergence, :math:`L` follows the
Arnett (1980) solution for a freely expanding sphere cooling by photon diffusion. This is the paper's eq. 23
with :math:`t - t_\mathrm{max}` replaced by :math:`t_e` (see Rising phase). :math:`T` follows from
:math:`L = 4\pi R^2\sigma T^4`:

.. math::

   R_0 = \left(\frac{3V_0}{4\pi}\right)^{1/3},\quad u_0 = \left(\frac{E_0}{M_0}\right)^{1/2},\quad
   L = \frac{E_\mathrm{th}}{t_{d,0}}\exp\!\left(-\frac{t_e^2}{2t_{d,0}t_{h,0}} - \frac{t_e}{t_{d,0}}\right),\quad
   R = R_0 + u_0 t_e,

with initial photon diffusion time :math:`t_{d,0} = \kappa M_0/(bcR_0)`, initial expansion time :math:`t_{h,0} = R_0/u_0`,
:math:`b = 4\pi^3/9`, and electron-scattering opacity :math:`\kappa = \sigma_T(1+X)/(2m_u)`
(:math:`\sigma_T` Thomson cross-section, :math:`m_u` atomic mass unit, hydrogen fraction :math:`X = 0.85`).

Rising phase
------------

The paper does not model the rise: it switches the flare on at full brightness, after emergence, at
:math:`t_\mathrm{max} = \left(\kappa M_0/(b c u_0)\right)^{1/2} = (t_{d,0}t_{h,0})^{1/2}`. As a ``DarkFlare`` choice,
the Arnett solution starts at emergence instead, so :math:`L` only declines. The optical flux still rises,
because :math:`R` grows while :math:`T` falls from about :math:`1.1\times10^5` K, moving the blackbody peak
into the optical; the optical flux peaks close to :math:`t_\mathrm{max}`. At the defaults
:math:`t_{d,0} = 70` d, :math:`t_{h,0} = 0.12` d and :math:`t_\mathrm{max} = 2.9` d (rest frame). At z = 0.1 the
flare starts 12.3 d after the GW, and g peaks 3.8 d later (3.4 d rest frame) at :math:`T \approx 1.7\times10^4` K.
The paper's switch-on (``onset="t_max"``) is 0.6 mag brighter in g at the defaults.

Main assumptions
----------------

* Sirko & Goodman (2003) disk by default, uniform within :math:`h_d` and empty outside; straight remnant
  path; cylindrical cocoon, no jet bending; only the observer-side cocoon is seen.
* Jet collimation (:math:`\tilde L < 1`) is assumed, not enforced; ``model.cocoon(p)["L_tilde_c"]`` is
  :math:`8\times10^{-3}` at the defaults.
* The sphere expands into vacuum at constant :math:`u_0` and constant opacity, and emits as one blackbody
  at its outer radius. The brief high-energy flash the paper expects at breakout is not modelled.
* AGN: Ho (2008) mean quasar SED for :math:`L/L_\mathrm{Edd} = 0.1`–1, scaled at 4400 Å to the SMBH mass and
  accretion rate (paper eq. 28, bolometric correction :math:`f_c = 3`), at rest-frame frequency. The flare
  counts as visible when it exceeds 50 % of the AGN flux in the band.
* Defaults: the paper's most promising case (:math:`M_\mathrm{s} = 5\times10^6\,M_\odot`,
  :math:`M_\bullet = 100\,M_\odot`, :math:`a = 5000\,R_g`), :math:`\dot m = 0.05`, :math:`v_k = 800` km/s,
  :math:`z_0 = 5h_d`, :math:`\theta_k = 8^\circ`. Exception: :math:`\theta_0 = 12^\circ` is a ``DarkFlare``
  choice (the paper uses :math:`15^\circ`; see Notes).

Parameters
----------

.. darkflare-parameters:: jrr24

Options: ``disk`` (``"sg03"``, ``"fkr"`` the paper code's gas-pressure/Kramers
zone, ``"ss"``, ``"free"``), ``alpha`` (0.3), ``onset`` (``"emergence"`` or
``"t_max"``), ``visibility_ratio`` (0.5).

.. plot::
   :caption: ``jrr24`` at the default parameters (the paper's most promising
      case), z = 0.1. Panels as in ``mck19``.

   from dfdocs import light_curve_figure
   light_curve_figure("jrr24", time=(10, 30), redshift=0.1, xscale="linear")

Notes
-----

* The flare condition is a cliff in the likelihood: at the defaults :math:`h_d = 2.0\,f_\beta R_\mathrm{HL}`,
  and there is no flare for :math:`v_k \lesssim 565` km/s or :math:`M_\bullet \gtrsim 201\,M_\odot`.
* The paper's "luminosity distance" is comoving, so its fluxes are :math:`(1+z)^2` too bright (0.79 mag at
  z = 0.438); ratios and delays are unaffected, and ``DarkFlare`` uses the true :math:`D_L`. The paper's
  :math:`t'` is the time since emergence in eq. 23 but the time since the GW in eq. 26.
* The paper's disk is Shakura & Sunyaev with no :math:`\alpha`; the authors' code used ``disk="fkr"``,
  :math:`\alpha = 0.3`. The paper's :math:`\theta_0 = 15^\circ`; ours is from the S231206cc prior.
* ``legacy=True`` reproduces the authors' script to < 0.0007 mag (comoving distance, observed-frame AGN
  template, 20 samples after :math:`t_\mathrm{max}` then a cut, :math:`z_0 = 5h_d`, :math:`c_s` dropped, rounded
  constants).
* With ``disk="fkr"``: Fig. 4 delays 16.6, 78.1, 20.9, 104.9 d (paper 16.9, 75.9, 20.7, 100.7 d; authors'
  code within 0.5 %); the Fig. 2 delay components and Fig. 6 g excess also match.
