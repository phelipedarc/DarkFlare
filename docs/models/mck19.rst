``mck19``: McKernan et al. (2019)
=================================

McKernan, B., Ford, K. E. S., Bartos, I., et al. 2019, ApJL, 884, L50,
"Ram-pressure Stripping of a Kicked Hill Sphere"
(`doi:10.3847/2041-8213/ab4886 <https://doi.org/10.3847/2041-8213/ab4886>`_).

Scenario
--------

A binary black hole of mass :math:`M_b` merges in the AGN disk, a distance
:math:`a` from the SMBH. Gas bound to the binary fills its Hill sphere, the
region of radius :math:`R_H` where the binary's gravity beats the SMBH's tidal
pull. The gravitational-wave recoil kick :math:`v_\mathrm{kick}` drives this
gas into the disk gas, which shocks and heats it. The flare is this hot spot,
a blackbody the size of the Hill sphere; no accretion flare or jet is
modelled. If the sphere sticks out of the disk (:math:`R_H \ge H`, the scale
height), we see it directly. If it is buried in an optically thick disk, its
light diffuses out later and cooler.

Building the light curve
------------------------

Times are in the rest frame (:doc:`../models`). At :math:`a` the disk gives
:math:`H`, the mid-plane density :math:`\rho` and the optical depth to the
surface, :math:`\tau = \kappa\rho H` (opacity :math:`\kappa`). The kick sets
the shock temperature :math:`T_0`; the Hill sphere radiates :math:`L_0`,
rising over the emergence time :math:`t_\mathrm{UV}` and decaying over
:math:`t_\mathrm{dur}`, the time to cross one Hill radius:

.. math::

   R_H = a\left(\frac{q}{3}\right)^{1/3},\quad q = \frac{M_b}{M_\mathrm{SMBH}},
   \quad a = (a/r_g)\,r_g,\quad r_g = \frac{G M_\mathrm{SMBH}}{c^2},\qquad
   T_0 = 10^5\,\mathrm{K}\left(\frac{v_\mathrm{kick}}{100\ \mathrm{km\,s^{-1}}}\right)^2,

   L_0 = 4\pi R_H^2\,\sigma_\mathrm{SB} T_0^4,\qquad
   t_\mathrm{UV} = \frac{R_H}{5\,v_\mathrm{kick}},\qquad
   t_\mathrm{dur} = \frac{R_H}{v_\mathrm{kick}}.

The spot is buried if :math:`R_H < H` and :math:`\tau \ge 1`. Photons from
depth :math:`d` random-walk out (mean free path :math:`eH/\tau` near the
surface, with :math:`e` Euler's number) and emerge between :math:`t_1` and
:math:`t_2` at :math:`T_\mathrm{eff}`. ``DarkFlare`` adds a light-travel floor
:math:`d/c` and spreads the same energy over
:math:`t_\mathrm{dec} = \max(t_\mathrm{dur}, t_2 - t_1)`, lowering the peak
to :math:`L_\mathrm{pk}`. An open spot has :math:`T = T_0`,
:math:`t_1 = 0`, :math:`t_\mathrm{dec} = t_\mathrm{dur}` and
:math:`L_\mathrm{pk} = L_0`. The radius :math:`R` follows from :math:`L`:

.. math::

   t(d) = \max\!\left(\frac{d^2\,\tau}{e H c},\ \frac{d}{c}\right),\qquad
   t_1 = t(H - R_H),\qquad t_2 = t(H),

   T_\mathrm{eff} = \left(\tfrac{3}{8}\tau + \frac{1}{4\tau}\right)^{-1/4} T_0,
   \qquad
   L_\mathrm{pk} = L_0\,\frac{t_\mathrm{UV}/2 + t_\mathrm{dur}}{t_\mathrm{UV}/2 + t_\mathrm{dec}},

   L(t) = L_\mathrm{pk}\,s(t - t_1),\qquad
   s(x) = \begin{cases}
     \sin^2\!\left(\pi x / 2 t_\mathrm{UV}\right) & 0 \le x < t_\mathrm{UV}\\
     \exp\!\left[-(x - t_\mathrm{UV})/t_\mathrm{dec}\right] & x \ge t_\mathrm{UV}
   \end{cases},\qquad
   R(t) = \left[\frac{L(t)}{4\pi\sigma_\mathrm{SB} T^4}\right]^{1/2}.

Rising phase
------------

The rise has a :math:`\sin^2` shape and lasts :math:`t_\mathrm{UV}`, the time
the shocked gas takes to emerge. At the defaults :math:`R_H \approx 6.0\,r_g`,
:math:`t_\mathrm{UV} \approx 20.5` d (22.6 d observed at z = 0.1); the decay
e-folds in 103 d (113 d observed). The SG03 disk there has
:math:`H \approx 3.5\,r_g`, so the spot is open; the paper (§2.4) takes
:math:`H \approx 10\,r_g` and a buried spot. A buried spot rises only after
:math:`t_1`: about 2200 d (rest frame) for :math:`10^9 M_\odot` at
:math:`10^3\,r_g`, other parameters at their defaults. The time-scales use the
paper's definitions; the shapes and buried delay are ``DarkFlare`` choices.

Main assumptions
----------------

* Disk: Sirko & Goodman (2003, SG03), Rosseland opacity. ``disk="free"``
  makes :math:`H/a` and :math:`\rho` parameters, with electron scattering.
* The whole Hill sphere radiates at :math:`T_0 = 10^5` K (Figs. 1–2; the paper
  gives only :math:`O(10^5)` K). For :math:`10^8`–:math:`10^9 M_\odot` at
  :math:`10^3`–:math:`10^4\,r_g` this is :math:`10^4`–:math:`4\times10^8`
  times the paper's own estimate, the gas kinetic energy divided by
  :math:`t_\mathrm{dur}`; fluxes are upper limits.
* Buried spot: exponential atmosphere as in §2.4, and :math:`T_\mathrm{eff}`
  from :math:`T_0` (the paper writes it with the mid-plane temperature). The
  light-travel floor and the equal energy are ``DarkFlare`` choices. For
  :math:`\tau < 1` the spot is treated as open.
* AGN: :math:`T(r) = T_\mathrm{max} r^{-3/4}` from 6 :math:`r_g` (``DarkFlare``
  choice) to :math:`10^4\,r_g`,
  :math:`T_\mathrm{max} = 6\times10^5\,\mathrm{K}\,(M_\mathrm{SMBH}/10^8
  M_\odot)^{-1/4}\dot m^{1/4}` (:math:`\dot m` the Eddington ratio). The flare
  is visible above 5 % of the AGN flux.
* Not modelled: the jet or accretion burst, collisions inside the Hill sphere
  and the broad-line asymmetry.

Parameters
----------

.. darkflare-parameters:: mck19

Options: ``disk`` (``"sg03"``, ``"free"``), ``r_in``, ``r_disk``,
``visibility_ratio`` (0.05), ``opacity`` (for ``disk="free"``).

.. plot::
   :caption: ``mck19`` at the default parameters, z = 0.1. (a) Flare alone,
      (b) AGN + flare with the quiescent AGN (thin lines), (c) temperature and
      (d) radius of the photosphere.

   from dfdocs import light_curve_figure
   light_curve_figure("mck19", time=(1, 1000), redshift=0.1)

Notes
-----

* Paper typos: :math:`T_\mathrm{max}` is printed with
  :math:`M_\mathrm{SMBH}^{+1/4}`, but only :math:`M_\mathrm{SMBH}^{-1/4}`
  reproduces Figs. 1–2; §2.3 drops the square in :math:`T_0`. The
  :math:`T_\mathrm{eff}` factor exceeds 1 for :math:`1 \le \tau < 2.4` (by at
  most 12.5 %); it is used as written.
* The paper quotes shorter rises (2 d; 6 months at :math:`10^9 M_\odot`) than
  its definitions give (20.5 d; 476 d). It also treats the
  :math:`10^9 M_\odot` case as open, with a different disk model.
* ``legacy=True`` reproduces ``grid_generator_MCK19.py`` (< 0.002 mag). That
  code took its timing and radius from Graham et al. (2020), used
  :math:`T \propto v_\mathrm{kick}`, missed a factor :math:`\pi` in the flux,
  and modelled the AGN as a single sphere at :math:`T(a)`.
* Reproduced: Figs. 1–2 g-band spot/AGN ratios to 0.1–0.3 dex; buried and
  open spots radiate the same energy to 0.2 %.
