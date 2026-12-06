"""Approximate Bayesian Computation fit of Ma et al. (2024) to an EM counterpart candidate.

In the spirit of Graham et al. (2020, 2023) and Ma et al. (2024): the free
parameters are the merger radius ``radius_rg`` and the outflow efficiency
``wind_efficiency`` (ma24 outflow component, model priors); the SMBH mass,
remnant mass, kick and redshift are fixed by the GW event and the host
(defaults: GW190521 / ZTF19abanrhr, z = 0.438, and the ma24 defaults of
Ma et al. 2024, Table 1).

Data: a CSV with columns mjd, band, mag, mag_err (AB).  Rows with an empty
mag_err, or ``kind == "limit"``, are 5-sigma upper limits and enter as flux
0 +- F_lim/5.  Times are counted from ``--t-gw`` (MJD); rows before it, or
after ``--t-max`` days, are dropped.  ``--filters`` maps one-letter bands to
speclite filters (default Pan-STARRS, a close proxy for ZTF g and r).  The model is the flare flux
(difference imaging, default) or AGN + flare (``--total``).  With ``--baseline``
(implied by ``--total``) a constant per band is fitted analytically (weighted
least squares) to absorb the offset between the observed and the model
quiescent level.

ABC: population Monte Carlo (Beaumont et al. 2009, Biometrika 96, 983).
Particles live in the unit cube of the prior (uniform there); each generation
perturbs them with a Gaussian kernel of twice the weighted covariance.  The
distance is the deterministic chi^2 between data and model (the data already
carry the noise); the tolerance is the median distance of the previous
population, floored at chi^2_min + 9.2 (99 per cent region for two
parameters).  It stops at the floor, when fewer than 2 per cent of the
proposals are accepted, or after ``--generations``.  A final importance step,
w -> w exp(-(chi^2 - chi^2_min) / 2), turns the ABC population into the
Gaussian-likelihood posterior (truncated at the floor).  Model evaluations are
vectorised with ``jax.vmap``.

``--demo`` injects ma24 at known parameters into a ZTF-like cadence (g and r,
~3 d revisits, 5-sigma depth 20.5) with ``darkflare.simulate`` and fits it.

    python examples/fit_ma24.py --demo
    python examples/fit_ma24.py --data examples/data/ztf19abanrhr.csv --t-max 60

The second command fits the 2019 ZTF flare of ZTF19abanrhr (Graham et al. 2020);
``--t-max 60`` excludes the 2021 detection, 903 d after GW190521.
"""

import argparse
from pathlib import Path

import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
from astropy.table import Table
from scipy.stats import multivariate_normal

import darkflare
from darkflare.photometry import abmag_to_flux
from darkflare.simulate import lsst_cadence, simulate_photometry
from common import PAR_LABELS, WIDTH, batched, from_unit_cube, save, setup, theta_matrix

FREE = ["radius_rg", "wind_efficiency"]
TRUTH = {"radius_rg": 3000.0, "wind_efficiency": 2.0}             # demo injection
MIN_ACCEPTANCE = 0.02                                               # stop ABC below this
DCHI2_FLOOR = 9.21                                                  # 99 % region, 2 parameters
BAND_COLORS = {"g": "#009E73", "r": "#D55E00"}


def load(path, t_gw, filters, t_max):
    """Table of time [d since t_gw], band (speclite name), flux, flux_err [uJy] and limit."""
    tab = Table.read(path, format="ascii.csv", comment="#")
    err = np.ma.filled(np.ma.asarray(tab["mag_err"], dtype=float), np.nan)
    limit = ~np.isfinite(err)
    if "kind" in tab.colnames:
        limit |= np.asarray(tab["kind"]) == "limit"
    mag = np.asarray(tab["mag"], float)
    flux = abmag_to_flux(mag).to_value(u.uJy)
    sigma = np.where(limit, flux / 5, flux * np.log(10) / 2.5 * err)
    flux = np.where(limit, 0.0, flux)
    t = np.asarray(tab["mjd"], float) - t_gw
    band = np.array([f"{filters}-{b}" if len(b) == 1 else b for b in tab["band"]])
    keep = (t > 0) & (t < t_max)
    return Table([t, band, flux, sigma, limit], names=("time", "band", "flux", "flux_err", "limit"))[keep]


def demo_data(model, fixed, seed):
    """ZTF-like difference photometry of an ma24 injection at TRUTH."""
    bands = ["panstarrs-g", "panstarrs-r"]
    t, band = lsst_cadence(250 * u.day, bands=bands, revisit=3 * u.day, gap=0 * u.day, seed=seed)
    params = {p.name: (fixed | TRUTH)[p.name] * p.unit for p in model.all_parameters if p.name in fixed | TRUTH}
    tab = simulate_photometry(model, t, band, m5={b: 20.5 for b in bands}, seed=seed, **params)
    tab["limit"] = False
    return Table({k: np.asarray(tab[k]) for k in ("time", "band", "flux", "flux_err", "limit")})


def offsets(resid, err, groups):
    """Weighted mean residual per band (rows of resid are simulations)."""
    w = 1 / err**2
    c = np.zeros_like(resid)
    for g in groups:
        c[:, g] = (resid[:, g] * w[g]).sum(axis=1, keepdims=True) / w[g].sum()
    return c


def abc_pmc(sim, data, err, groups, baseline, n_dim, n, n_gen, rng):
    """Population Monte Carlo ABC with a final importance step to the likelihood.
    ``sim(x)`` gives model fluxes for unit-cube points x (N, n_dim)."""
    def distance(x):
        r = data - sim(x)
        if baseline:
            r = r - offsets(r, err, groups)
        return ((r / err) ** 2).sum(axis=1)

    x = rng.uniform(size=(n, n_dim))
    d, w = distance(x), np.full(n, 1 / n)
    d_min = d.min()
    for gen in range(1, n_gen + 1):
        at_floor = np.median(d) <= d_min + DCHI2_FLOOR
        eps, cov = max(np.median(d), d_min + DCHI2_FLOOR), 2 * np.cov(x.T, aweights=w)
        new_x, new_d, tried = [], [], 0
        while sum(map(len, new_x)) < n:
            prop = x[rng.choice(n, size=2 * n, p=w)] + rng.multivariate_normal(np.zeros(n_dim), cov, size=2 * n)
            prop = prop[np.all((prop > 0) & (prop < 1), axis=1)]
            dist = distance(prop)
            tried += len(prop)
            new_x.append(prop[dist < eps])
            new_d.append(dist[dist < eps])
            d_min = min(d_min, dist.min(initial=np.inf))
        rate = sum(map(len, new_x)) / tried
        x_new, d = np.concatenate(new_x)[:n], np.concatenate(new_d)[:n]
        kernel = multivariate_normal(np.zeros(n_dim), cov).pdf(x_new[:, None, :] - x[None, :, :])
        w = 1 / (kernel.reshape(n, n) @ w)
        x, w = x_new, w / w.sum()
        print(f"generation {gen}: tolerance chi2 < {eps:.1f} (min {d_min:.1f}), acceptance {rate:.3f}")
        if rate < MIN_ACCEPTANCE or at_floor:
            break
    w = w * np.exp(-(d - d.min()) / 2)
    w /= w.sum()
    print(f"chi2_min = {d.min():.1f} for {len(data)} points; effective sample size {1 / (w**2).sum():.0f}")
    return x, w


def quantiles(v, w, q=(0.16, 0.5, 0.84)):
    i = np.argsort(v)
    return np.interp(q, np.cumsum(w[i]) - 0.5 * w[i], v[i])


def plot_corner(post, w, truth, tag):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH), gridspec_kw=dict(hspace=0.08, wspace=0.08))
    for i in range(2):
        for j in range(2):
            ax = axes[i, j]
            if j > i:
                ax.set_axis_off()
                continue
            if i == j:
                ax.hist(post[:, i], bins=25, weights=w, histtype="step", color="k")
                ax.set_yticks([])
                if truth is not None:
                    ax.axvline(truth[i], color="#D55E00", lw=1)
            else:
                ax.scatter(post[:, j], post[:, i], s=3 + 2e3 * w, color="k", alpha=0.4, lw=0, rasterized=True)
                if truth is not None:
                    ax.axvline(truth[j], color="#D55E00", lw=1)
                    ax.axhline(truth[i], color="#D55E00", lw=1)
                ax.set_ylabel(PAR_LABELS[FREE[i]])
            if i == 1:
                ax.set_xlabel(PAR_LABELS[FREE[j]])
            else:
                ax.tick_params(labelbottom=False)
    axes[0, 0].set_xlim(axes[1, 0].get_xlim())
    save(fig, f"fit_ma24_{tag}_posterior")


def plot_lightcurve(model, theta, data, total, baseline, tag, truth=None):
    """Data and the posterior light curves (median and 68 per cent band); ``truth``: injected theta.
    Upper limits are drawn as open triangles at the 5-sigma flux."""
    t, band, flux, err, limit = (np.asarray(data[k]) for k in ("time", "band", "flux", "flux_err", "limit"))
    fig, ax = plt.subplots(figsize=(WIDTH, 0.75 * WIDTH))
    grid = np.linspace(0.5, t.max() * 1.05, 300)
    bands = np.unique(band)
    for b in bands:
        letter = b[-1]
        sel = band == b
        f = model.compile(grid * u.day, b, output="total" if total else "flare_flux", backend="jax")
        curves = batched(f, chunk=100)(theta)
        if baseline:
            at_data = batched(model.compile(t[sel] * u.day, b, output="total" if total else "flare_flux",
                                            backend="jax"), chunk=100)(theta)
            wgt = 1 / err[sel] ** 2
            curves += (((flux[sel] - at_data) * wgt).sum(axis=1) / wgt.sum())[:, None]
        lo, mid, hi = np.percentile(curves, [16, 50, 84], axis=0)
        color = BAND_COLORS.get(letter, "k")
        ax.fill_between(grid, lo, hi, color=color, alpha=0.25, lw=0)
        ax.plot(grid, mid, color=color, label=f"${letter}$")
        if truth is not None:
            ax.plot(grid, batched(f)(truth)[0], color="k", ls="--", lw=0.8,
                    label="injection" if b == bands[-1] else None)
        det, lim = sel & ~limit, sel & limit
        ax.errorbar(t[det], flux[det], err[det], fmt="o", ms=2.5, color=color, elinewidth=0.7, capsize=0)
        ax.scatter(t[lim], 5 * err[lim], marker="v", s=12, fc="none", ec=color, lw=0.7)
    ax.axhline(0, color="0.5", lw=0.5, zorder=0)
    ax.set(xlabel="Time since GW trigger [d]",
           ylabel=("Total" if total else "Difference") + r" flux density [$\mu$Jy]")
    ax.legend(loc="upper right")
    save(fig, f"fit_ma24_{tag}_lightcurve")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", help="CSV with mjd, band, mag, mag_err")
    ap.add_argument("--demo", action="store_true", help="fit a synthetic injection instead")
    ap.add_argument("--t-gw", type=float, default=58624.1267, help="GW trigger MJD (default GW190521)")
    ap.add_argument("--z", type=float, default=0.438, help="host redshift (default ZTF19abanrhr)")
    ap.add_argument("--smbh-mass", type=float, default=1e8, help="M_SMBH [Msun]")
    ap.add_argument("--binary-mass", type=float, default=150.0, help="remnant mass [Msun]")
    ap.add_argument("--kick", type=float, default=300.0, help="kick velocity [km/s]")
    ap.add_argument("--filters", default="panstarrs", help="speclite group for one-letter bands")
    ap.add_argument("--t-max", type=float, default=np.inf, help="fit only data before this time [d]")
    ap.add_argument("--total", action="store_true", help="fit AGN + flare instead of the difference flux")
    ap.add_argument("--baseline", action="store_true", help="fit a constant per band")
    ap.add_argument("--particles", type=int, default=500)
    ap.add_argument("--generations", type=int, default=20, help="maximum number of generations")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    if not (args.demo or args.data):
        ap.error("give --data or --demo")
    setup()
    rng = np.random.default_rng(args.seed)
    model = darkflare.get_model("ma24")
    fixed = dict(smbh_mass=args.smbh_mass, binary_mass=args.binary_mass, kick_velocity=args.kick, redshift=args.z)
    if args.demo:
        data = demo_data(model, fixed, args.seed)
    else:
        data = load(args.data, args.t_gw, args.filters, args.t_max)
    t, band, flux, err = (np.asarray(data[k]) for k in ("time", "band", "flux", "flux_err"))
    baseline = args.baseline or args.total
    groups = [band == b for b in np.unique(band)]
    print(f"{len(t)} points in {' '.join(sorted(set(band)))}, {t.min():.1f}-{t.max():.1f} d after the GW")

    f = batched(model.compile(t * u.day, band, output="total" if args.total else "flare_flux", backend="jax"),
                chunk=250)
    x, w = abc_pmc(lambda x: f(theta_matrix(model, FREE, x, **fixed)), flux, err, groups, baseline,
                   len(FREE), args.particles, args.generations, rng)
    pars = {p.name: p for p in model.parameters}
    values = np.column_stack([from_unit_cube(pars[n], x[:, k]) for k, n in enumerate(FREE)])
    for k, n in enumerate(FREE):
        lo, mid, hi = quantiles(values[:, k], w)
        true = f"   (true {TRUTH[n]:g})" if args.demo else ""
        print(f"{n:16s} {mid:9.4g} -{mid - lo:.3g} +{hi - mid:.3g}{true}")

    truth = np.log10([TRUTH[n] for n in FREE]) if args.demo else None
    tag = "demo" if args.demo else Path(args.data).stem
    plot_corner(np.log10(values), w, truth, tag)
    draws = x[rng.choice(len(x), size=200, p=w)]
    injected = theta_matrix(model, [], np.empty((1, 0)), **fixed, **TRUTH) if args.demo else None
    plot_lightcurve(model, theta_matrix(model, FREE, draws, **fixed), data, args.total, baseline, tag, injected)


if __name__ == "__main__":
    main()
