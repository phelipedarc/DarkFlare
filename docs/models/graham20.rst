``graham20``: Graham et al. (2020)
==================================

Graham, M. J., Ford, K. E. S., McKernan, B., et al. 2020, PRL, 124, 251102,
"Candidate Electromagnetic Counterpart to the Binary Black Hole Merger
Gravitational-Wave Event S190521g"
(`arXiv:2006.14122 <https://arxiv.org/abs/2006.14122>`_).

Scenario
--------

A binary black hole merges in the AGN disk at a distance :math:`a` from the central
supermassive black hole (SMBH). The merger kicks the remnant (mass :math:`M_\mathrm{BBH}`)
at speed :math:`v_k` and angle :math:`\theta` to the mid-plane. Its bound gas first hits
the disk gas in a short, faint shock. The remnant then accretes disk gas at the
Bondi–Hoyle–Lyttleton (BHL) rate, the rate at which a moving mass captures the gas its
gravity focuses behind it, until it leaves the disk. This happens far below the
photosphere (the layer where the disk becomes transparent), so the light diffuses out
slowly and the flare is delayed and smoothed.
The paper fits it to ZTF19abanrhr in the AGN J1249+3449, the proposed counterpart of S190521g.

Building the light curve
------------------------

Times are in the rest frame (see :doc:`../models`); :math:`G`, :math:`c`,
:math:`\sigma_\mathrm{SB}`, :math:`k_B`, :math:`m_H` are the usual constants. At :math:`a`
the disk gives the scale height :math:`H`, density :math:`\rho`, sound speed :math:`c_s`
and optical depth :math:`\tau` from the mid-plane to the surface.

Ram phase: crossing the bound gas (radius :math:`R_\mathrm{bound}`, mass :math:`M_b`)
takes :math:`t_\mathrm{ram}` and radiates its kinetic energy :math:`E_b`. ``DarkFlare``
scales the paper's :math:`\sin^2` shape so that this phase emits exactly :math:`E_b`.

.. math::

   R_\mathrm{bound} = \frac{G M_\mathrm{BBH}}{v_k^2},\quad
   t_\mathrm{ram} = \frac{R_\mathrm{bound}}{v_k},\quad
   E_b = \tfrac12 M_b v_k^2 = \tfrac{2\pi}{3}\rho R_\mathrm{bound}^3 v_k^2,

   L_\mathrm{ram} = \frac{2E_b}{t_\mathrm{ram}}
   \sin^2\!\left(\frac{\pi t}{2 t_\mathrm{ram}}\right),\quad 0 \le t < t_\mathrm{ram}.

Bondi phase: accretion with radiative efficiency :math:`\eta`, until the remnant
leaves the disk (:math:`t_\mathrm{end}`) or drag stops it (:math:`t_\mathrm{dec}`).

.. math::

   L_\mathrm{BHL} = \eta\,\dot M_\mathrm{BHL}\,c^2,\quad
   \dot M_\mathrm{BHL} = \frac{4\pi G^2 M_\mathrm{BBH}^2\,\rho}{(v_k + c_s)^3},
   \quad t_\mathrm{ram} \le t < \min\!\left(\frac{H}{v_k \sin\theta},\,
   \frac{M_\mathrm{BBH}}{\dot M_\mathrm{BHL}}\right) \equiv
   \min(t_\mathrm{end}, t_\mathrm{dec}).

Diffusion: :math:`L_\mathrm{int} = L_\mathrm{ram} + L_\mathrm{BHL}` is convolved with a
Maxwell–Boltzmann distribution :math:`p` of photon delays, of mean :math:`t_\mathrm{diff}` (paper eq. 8).

.. math::

   L(t) = \int_0^t L_\mathrm{int}(t')\,p(t - t')\,\mathrm{d}t',\quad
   p(s) = \sqrt{\frac{2}{\pi}}\,\frac{s^2}{s_0^3}\,e^{-s^2/2s_0^2},\quad
   s_0 = t_\mathrm{diff}\sqrt{\frac{\pi}{8}},\quad
   t_\mathrm{diff} = \frac{2\tau H}{c}.

Rising phase
------------

The rise is set by photon diffusion, as in the paper. The Bondi phase switches on as a
step (a ``DarkFlare`` choice) and the ram phase is about :math:`4\times10^5` times fainter,
so the rise is the leading edge of :math:`p`. When :math:`t_\mathrm{diff}` is much longer
than the Bondi phase, the peak is near the mode of :math:`p`, :math:`0.89\,t_\mathrm{diff}`.
At the defaults (Sirko & Goodman disk, :math:`a = 700\,r_g`, :math:`r_g = G M_\mathrm{SMBH}/c^2`),
:math:`\tau \approx 4\times10^5` and :math:`t_\mathrm{diff} \approx 31` yr. The flare then
rises from 10 % of peak to peak in about 22 yr (rest frame). It peaks 31 yr after the
merger at z = 0.1 (observer frame), below the g visibility threshold.

Main assumptions
----------------

* Disk: Sirko & Goodman (2003) table by default; with ``disk="free"``,
  :math:`\tau` is free (the paper fits it separately from :math:`\rho` and :math:`H`) and
  :math:`c_s = H\Omega_K` (:math:`\Omega_K`: Keplerian angular frequency at :math:`a`).
  ``opacity`` has no effect.
* The merger is at the mid-plane and :math:`v_k` stays constant, so the Bondi
  luminosity is a top hat (constant, then off); its growth as the remnant slows is
  not modelled.
* The BHL rate uses :math:`c_s` from the disk, not the 50 km/s assumed in paper eq. 5.
  Super-Eddington accretion is not capped.
* One blackbody at a constant, free :math:`T` (the paper gives none):
  :math:`R = (L / 4\pi\sigma_\mathrm{SB} T^4)^{1/2}`, and :math:`L` does not depend on :math:`T`.
* The quiescent AGN (not in the paper) is a Shakura–Sunyaev disk from 6 to :math:`10^4\,r_g` at the
  same Eddington ratio. The flare counts as visible above 25 % of the AGN flux, the
  paper's selection cut.

Parameters
----------

.. darkflare-parameters:: graham20

Options: ``disk``, ``r_in``, ``r_disk``, ``visibility_ratio`` (0.25),
``opacity``, ``temperature`` (``"free"`` or ``"shock"``).

.. plot::
   :caption: ``graham20`` with the paper's best-fit values (``disk="free"``,
      H/a = 0.01, ρ = 10\ :sup:`-10` g cm\ :sup:`-3`, a = 700 r\ :sub:`g`,
      θ = 60°) and τ = 325 (t\ :sub:`diff` = 38 d observed) at z = 0.438.
      Panels as in ``mck19``.

   from dfdocs import light_curve_figure
   light_curve_figure("graham20", time=(10, 1000), redshift=0.438, options={"disk": "free"},
                      params={"optical_depth": 325})

Notes
-----

* No original code exists, so ``legacy=True`` raises an error.
* ``temperature="shock"`` (:math:`T_b = m_H v_k^2/3k_B`, :math:`1.6\times10^6` K at 200 km/s) puts the
  flare alone at g ≈ 32 mag at the paper's values (on the Rayleigh–Jeans tail), against an
  observed 0.3 mag brightening.
* Paper typos: eq. 5's :math:`2.5\times10^{45}` erg/s needs :math:`c_s = 0`; its stated 50 km/s
  gives :math:`1.3\times10^{45}` and ``DarkFlare``'s disk value, 113 km/s, :math:`6.5\times10^{44}`
  erg/s. Eq. 7's :math:`1/\sin(\theta/60°)` means :math:`\sin 60°/\sin\theta`.
* The paper's fit is inconsistent. With its best-fit values and :math:`\tau = 325` (chosen
  to give its fitted 38 d observed), :math:`t_\mathrm{diff} = 26` d (rest frame). The rise
  takes 41 d and the peak is at 73 d (rest frame; 59 and 105 d observed at z = 0.438),
  but ZTF19abanrhr peaks at about 50 d.
* Reproduced: :math:`t_\mathrm{end} = 69` d (paper 67 d); eq. 8's 8 d at :math:`\tau = 100`;
  :math:`t_\mathrm{dec} = 228` yr for :math:`c_s = 0` (paper 224 yr; 876 yr with :math:`c_s`); quiescent
  J1249+3449 at g = 19.2 for an Eddington ratio of 0.1 (observed 19.1).
