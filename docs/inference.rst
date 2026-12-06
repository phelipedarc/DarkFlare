Bayesian inference
==================

``DarkFlare`` provides the forward model; sampling is left to any package.
:meth:`Model.compile <darkflare.models.base.Model.compile>` checks units once
and returns a plain function of a parameter vector, fast enough to sit inside
a likelihood.

Compiled model
--------------

.. code-block:: python

   model = darkflare.get_model("mck19")
   f = model.compile(time, band, output="flare_flux")   # time: Quantity, band: labels
   f.parameter_names      # ('smbh_mass', 'binary_mass', ..., 'redshift')
   f.parameter_units      # unit of each entry of theta
   f.output_unit          # µJy (optical/UV) or erg s^-1 cm^-2 (X-ray)
   flux = f(theta)        # theta: plain floats in f.parameter_units

``output`` selects what is compared with the data:

* ``"flare_flux"``: the flare alone. Use it for difference imaging and forced
  photometry on difference images.
* ``"total"``: AGN + flare, for total-flux light curves.
* ``"observed_flux"`` (the default): the flare where the model flags it as
  visible, else 0. The visibility cut is a step, so prefer ``"flare_flux"`` for
  likelihoods.

``luminosity_distance=`` fixes :math:`D_L` (for example from the GW skymap) instead of
deriving it from ``redshift``; ``redshift`` still sets the time dilation.

Likelihood and priors
---------------------

For fluxes :math:`y_i` with Gaussian errors :math:`\sigma_i`:

.. math::

   \ln\mathcal{L}(\theta) = -\frac12\sum_i \left(\frac{y_i - f_i(\theta)}{\sigma_i}\right)^2 + \mathrm{const}

Each :class:`~darkflare.models.base.Parameter` carries a
:class:`~darkflare.models.base.Prior` (``kind`` = ``"uniform"``,
``"loguniform"`` or ``"fixed"``, bounds ``low`` and ``high`` in the parameter
unit). Sample loguniform parameters in :math:`\log_{10}` with flat bounds. To
list the parameters and their priors:

.. code-block:: python

   for p in model.all_parameters:
       print(p.name, p.unit, p.default, p.prior.kind, p.prior.low, p.prior.high)

Example: emcee
--------------

Simulated LSST forced photometry of ``mck19`` (see :doc:`simulation`), fitted
for the kick velocity and the merger radius with the other parameters fixed.
The JAX backend with ``jax.vmap`` evaluates all walkers in one call
(``emcee.EnsembleSampler(..., vectorize=True)``); with
``backend="numpy"``, drop the ``vmap`` and loop over walkers instead.

.. plot::
   :include-source:
   :caption: Simulated difference-imaging photometry (points; open symbols
      below 5σ), 50 posterior draws (lines) and the posterior of the two free
      parameters (truth marked by the cross).

   import emcee
   import jax
   import darkflare
   from darkflare.simulate import lsst_cadence, simulate_photometry

   model = darkflare.get_model("mck19")
   truth = {"kick_velocity": 120 * u.km / u.s, "radius_rg": 1500, "redshift": 0.4}
   time, band = lsst_cadence(400 * u.day, seed=3)
   data = simulate_photometry(model, time, band, seed=4, **truth)

   # Compiled model and the free parameters (sampled in log10 within the priors).
   flux = model.compile(data["time"].quantity, data["band"], output="flare_flux", backend="jax")
   pars = {p.name: p for p in model.all_parameters}
   free = ["kick_velocity", "radius_rg"]
   index = [flux.parameter_names.index(n) for n in free]
   theta0 = flux.theta(redshift=0.4)       # defaults for the parameters not fitted
   lo = np.log10([pars[n].prior.low.to_value(pars[n].unit) for n in free])
   hi = np.log10([pars[n].prior.high.to_value(pars[n].unit) for n in free])
   y, sigma = data["flux"].value, data["flux_err"].value
   batch = jax.jit(jax.vmap(flux.jitted))

   def log_prob(x):                      # x: (n_walkers, 2) log10 values
       theta = np.tile(theta0, (len(x), 1))
       theta[:, index] = 10.0 ** x
       chi2 = np.sum(((y - np.asarray(batch(theta))) / sigma) ** 2, axis=1)
       inside = np.all((x > lo) & (x < hi), axis=1)
       return np.where(inside, -0.5 * chi2, -np.inf)

   start = np.log10([150, 2000]) + 0.05 * np.random.default_rng(0).standard_normal((16, 2))
   sampler = emcee.EnsembleSampler(16, 2, log_prob, vectorize=True)
   sampler.run_mcmc(start, 1500)
   chain = 10 ** sampler.get_chain(discard=500, flat=True)

   # Figure: data and posterior draws (g, r, i), and the joint posterior.
   fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), width_ratios=(1.6, 1))
   t = np.linspace(0, 400, 400) * u.day
   draws = np.tile(theta0, (50, 1))
   draws[:, index] = chain[np.random.default_rng(1).choice(len(chain), 50)]
   for b, color, marker in zip("gri", ["#009E73", "#D55E00", "#E69F00"], "osD"):
       draw = model.compile(t, b, output="flare_flux")
       for th in draws:
           ax.plot(t, draw(th), color=color, lw=0.3, alpha=0.3)
       sel = data["band"] == b
       det = sel & data["detected"]
       ax.errorbar(data["time"][det], y[det], sigma[det], fmt=marker, ms=3.5, color=color, label=b)
       ax.errorbar(data["time"][sel & ~det], y[sel & ~det], sigma[sel & ~det], fmt=marker, ms=3.5,
                   mfc="white", color=color)
   ax.set(xlabel="time since GW trigger [d]", ylabel="difference flux [µJy]", xlim=(0, 400))
   ax.legend()
   bx.plot(chain[:, 0], chain[:, 1], ",", color="0.3", alpha=0.3)
   bx.plot(120, 1500, "x", color="#D55E00", ms=8, mew=2)
   bx.set(xlabel=r"$v_\mathrm{kick}$ [km s$^{-1}$]", ylabel=r"$a/r_g$")
   fig.tight_layout()

JAX: gradients and vectorisation
--------------------------------

``backend="jax"`` returns a jitted float64 function; ``f.jitted`` is the raw
JAX function for ``jax.grad``, ``jax.vmap`` and samplers such as numpyro or
blackjax. All eight models support it (paper versions only).

.. code-block:: python

   import jax, jax.numpy as jnp

   # data, y, sigma and theta0 as in the emcee example
   f = model.compile(data["time"].quantity, data["band"], output="flare_flux", backend="jax")
   log_like = lambda theta: -0.5 * jnp.sum(((y - f.jitted(theta)) / sigma) ** 2)
   grad = jax.grad(log_like)(theta0)                # finite for all models
   values = jax.vmap(log_like)(np.tile(theta0, (8, 1)))   # (n, n_par) -> (n,)

With numpyro, sample each free parameter from its prior, build ``theta`` with
``jnp.array``, and add ``numpyro.factor("like", log_like(theta))``; NUTS then
uses the gradients. With blackjax, pass the sum of ``log_like`` and the
log-prior to ``blackjax.nuts`` as the log-density.

Typical times per light curve are 0.5–5 ms with JAX and 2.5–190 ms with NumPy
(``ma24`` is the slowest: it integrates the thin-shell outflow); see the table in
:doc:`quickstart` or run ``python examples/benchmark.py``.

Caveats
-------

* ``legacy=True`` reproduces the original research scripts, including their
  errors (see each model page). It runs with NumPy only and is meant for
  comparison with earlier results, not for new inference.
* Several models switch off entirely in parts of parameter space (no cocoon in
  ``jrr24``, no ejection in ``jrr25``, exit before :math:`t_\mathrm{ram}` in
  ``graham23``): the likelihood is flat there. Start walkers where the model
  produces a flare.
* Some parameters are degenerate by construction, for example
  :math:`\eta_w\eta_\mathrm{in}` in ``jrr25`` or :math:`f_\mathrm{jet/BHL}` and
  :math:`f_\mathrm{corr}` in ``tgw24``. Fix one or sample the combination.
* Non-detections: with forced photometry, keep them as measured fluxes in the
  Gaussian likelihood rather than converting them to upper limits.
