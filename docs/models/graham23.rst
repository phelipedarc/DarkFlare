``graham23``: Graham et al. (2023)
==================================

Graham, M. J., McKernan, B., Ford, K. E. S., et al. 2023, ApJ, 942, 99,
"A Light in the Dark: Searching for Electromagnetic Counterparts to Black
Hole–Black Hole Mergers in LIGO/Virgo O3 with the Zwicky Transient Facility"
(`doi:10.3847/1538-4357/aca480 <https://doi.org/10.3847/1538-4357/aca480>`_).

Scenario
--------

Two black holes merge inside the accretion disk of an active galactic nucleus
(AGN), and the remnant gets a gravitational-wave recoil kick. It crosses the disk
faster than the sound speed and captures gas as it goes (Bondi–Hoyle–Lyttleton, or
BHL, accretion). The flare starts once the remnant has left its bound gas behind.
It stays constant until the remnant reaches the height where the disk turns
transparent. ``DarkFlare`` then lets it fade; the paper gives no decay. This simplified version of
``graham20`` was used in the paper's ZTF search for counterparts to mergers from
the third LIGO/Virgo observing run (O3).

Building the light curve
------------------------

Times are rest-frame times since the merger. The remnant (mass
:math:`M_\mathrm{BBH}`, kick :math:`v_k`) is dark until :math:`t_\mathrm{ram}`, when
it has crossed its bound gas (eq. 1):

.. math::

   t_\mathrm{ram} = \frac{G M_\mathrm{BBH}}{v_k^3}.

It then accretes mid-plane gas (density :math:`\rho`, sound speed :math:`c_s`) with
radiative efficiency :math:`\eta` (eqs. 2–3):

.. math::

   L_\mathrm{BHL} = \eta\,\dot M_\mathrm{BHL}\,c^2,\qquad
   \dot M_\mathrm{BHL} = \frac{4\pi G^2 M_\mathrm{BBH}^2\,\rho}{(v_k + c_s)^3}.

The atmosphere is Gaussian, :math:`\rho(z) = \rho\,e^{-z^2/2H^2}` at height
:math:`z` with scale height :math:`H`. If the optical depth above :math:`z` scales
with the local density (the paper's approximation), the remnant reaches the
:math:`\tau = 1` surface at (eq. 4)

.. math::

   t_\mathrm{exit} = \frac{H\sqrt{2\ln\tau_\mathrm{mp}}}{v_k},

where :math:`\tau_\mathrm{mp}` (``optical_depth``) is the optical depth from the
mid-plane to the surface. The luminosity is zero before :math:`t_\mathrm{ram}`,
rises linearly to :math:`L_\mathrm{BHL}` at :math:`2t_\mathrm{ram}`, stays flat
until :math:`t_\mathrm{exit}`, then decays with e-folding time :math:`t_e` (the
time to drop by a factor :math:`e`):

.. math::

   L(t) = L_\mathrm{BHL}\,\min\!\left[1, \max\!\left(0,
     \frac{\min(t, t_\mathrm{exit}) - t_\mathrm{ram}}{t_\mathrm{ram}}\right)\right]
     e^{-\max(t - t_\mathrm{exit},\,0)/t_e}.

The temperature :math:`T` is a free constant. The Stefan–Boltzmann law (constant
:math:`\sigma`) then gives the radius of the photosphere, the surface the light
escapes from (flux and visibility as in the :doc:`common conventions <../models>`):

.. math::

   R(t) = \left(\frac{L(t)}{4\pi\sigma T^4}\right)^{1/2}.

Rising phase
------------

The rise is a linear ramp from :math:`t_\mathrm{ram}` to :math:`2t_\mathrm{ram}`,
while the disk gas rearranges itself around the remnant; shape and length both come
from the paper. At the defaults (:math:`100\,M_\odot`, 200 km/s) it runs from 19 d
to 38 d in the rest frame (28 d to 55 d observed in the figure). The paper puts the
peak near :math:`t_\mathrm{exit}`; here the maximum is reached at
:math:`2t_\mathrm{ram}` and held until :math:`t_\mathrm{exit}`.

Main assumptions
----------------

* Disk: by default the Sirko & Goodman (2003) model, tabulated with the pagn
  code. It gives :math:`H`, :math:`\rho`, :math:`c_s` and :math:`\tau_\mathrm{mp}`
  (from the Rosseland mean opacity) at the merger radius :math:`a`, in units of
  :math:`r_g = G M_\mathrm{SMBH}/c^2`. The paper takes :math:`c_s \approx 50` km/s;
  the code uses the disk value.
* The kick points at the observer (a remnant kicked away is hidden by the disk);
  the remnant keeps its speed and sees the mid-plane density until it exits.
* No photon diffusion and no bound-gas shock (faint). No jet or outflow, though
  the paper notes one may be needed for the light to escape.
* The paper gives no temperature and no decay. ``DarkFlare`` uses one blackbody at a
  free, constant :math:`T`, and an exponential decay. The decay is the second half
  of the paper's selection template (eq. 13), whose fits give rest-frame
  :math:`t_e` = 18–123 d (Table 3).
* :math:`\eta` is free from 0.01 to 0.3. The paper uses 0.1 (0.3 in one case) and
  cites :math:`\eta \approx 0.01` for accretion far above the Eddington limit
  (Jiang et al. 2019).

Parameters
----------

.. darkflare-parameters:: graham23

With ``disk="free"``, ``aspect_ratio``, ``density`` and ``optical_depth``
(:math:`\tau_\mathrm{mp}`) replace the disk table, and :math:`c_s = H\Omega_K`
(Keplerian :math:`\Omega_K`). Options: ``disk``, ``r_in``, ``r_disk``,
``visibility_ratio`` (0.10, the paper's 10 % amplitude cut, §4.2), ``opacity``
(used only by ``disk="ss"`` or ``"fkr"``).

.. plot::
   :caption: ``graham23`` on the disk of the ``graham20`` figure (``disk="free"``,
      H/a = 0.01, ρ = 10\ :sup:`-10` g cm\ :sup:`-3`, a = 700 r\ :sub:`g`),
      τ\ :sub:`mp` = 10\ :sup:`4`, η = 0.1, v\ :sub:`k` = 200 km/s, at the
      redshift of J1249+3449 (z = 0.438). Panels as in ``mck19``.

   from dfdocs import light_curve_figure
   light_curve_figure("graham23", time=(10, 1000), redshift=0.438, options={"disk": "free"},
                      params={"radius_rg": 700, "optical_depth": 1e4})

Notes
-----

* No original code exists, so ``legacy=True`` raises an error.
* Reproduced: eqs. 1, 3 and 4, and the 5 km/s minimum kick of J1249+3449 (Table 3).
  The kick uses the paper's assumptions: :math:`a = 100\,r_g`, :math:`c_s = 10` km/s,
  a 200-d window and :math:`\tau_\mathrm{mp} \approx 10^4`.
* Checked: the radiated energy is
  :math:`L_\mathrm{BHL}(t_\mathrm{exit} - 1.5\,t_\mathrm{ram} + t_e)`.
* On the default Sirko & Goodman disk (:math:`10^8\,M_\odot`, :math:`1000\,r_g`),
  the plateau ends late: :math:`t_\mathrm{exit}` = 153 d (rest frame). Also
  :math:`L_\mathrm{BHL} = 7\times10^{46}` erg/s, :math:`6\times10^6` times the
  remnant's Eddington luminosity, which the paper leaves open. The figure therefore
  uses ``disk="free"``.
* Eq. 4 assumes :math:`\tau \propto \rho`; the exact :math:`\tau = 1` height of a
  Gaussian atmosphere is 7–9 % lower for :math:`\tau_\mathrm{mp} = 10^4`–:math:`3\times10^5`.
* Eq. 6 (maximum kick, unused) is misprinted. It lacks the 200 km/s prefactor,
  uses :math:`2\times10^{45}` instead of eq. 3's :math:`2.5\times10^{45}` erg/s, and
  bounds :math:`v_k` where it should bound :math:`v_k + c_s`.
