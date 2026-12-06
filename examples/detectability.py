"""Rubin detectability over SMBH mass, kick velocity, remnant mass and merger radius.

For every optical model with the parameters smbh_mass, kick_velocity,
binary_mass and radius_rg (chen24 is X-ray only; see ``horizon.py``), ``--n`` points of a Latin hypercube over their priors are drawn
(other parameters at their defaults) at redshift ``--z``.  Each point is
observed with ``--n-cadence`` synthetic one-year LSST cadences
(``darkflare.simulate.lsst_cadence``: ugrizy, ~3 d revisits, 180 d seasons with
a random phase relative to the GW trigger).  A flare is detected when at least
two points of the noiseless difference-image light curve exceed 5 sigma
(single-visit depths ``darkflare.simulate.LSST_M5``) while the model flags the
flare as visible against the AGN: the criterion of
``darkflare.simulate.detectability``, evaluated with JAX.

Figures: one corner plot per model (detection fraction marginalised over the
other parameters) and a summary of the one-dimensional fractions;
``detectability_summary_jets`` keeps the jet models (jrr24, jrr25 and ma24:
tgw24 has no kick and chen24 is X-ray only).

    python examples/detectability.py [--z 0.1] [--n 10000] [--n-cadence 2] [--models jrr24 ma24]
"""

import argparse
import time

import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import qmc

import darkflare
from darkflare.simulate import limiting_flux, lsst_cadence
from common import COLORS, JETS, LABELS, MODELS, PAR_LABELS, WIDTH, batched, save, setup, theta_matrix

FOUR = ("smbh_mass", "kick_velocity", "binary_mass", "radius_rg")
YEAR = 365.0


def detection_fraction(model, theta, rng, n_cadence):
    """Fraction of cadence realisations in which each parameter vector is detected."""
    hits = np.zeros(len(theta))
    for _ in range(n_cadence):
        phase = rng.uniform(0.0, YEAR)
        t, band = lsst_cadence((YEAR + phase) * u.day, start=-phase * u.day, seed=rng)
        t, band = t[t > 0], band[t > 0]
        flux = batched(model.compile(t, band, output="observed_flux", backend="jax"), chunk=100)(theta)
        hits += np.count_nonzero(flux > limiting_flux(band).to_value(u.uJy), axis=1) >= 2
    return hits / n_cadence


def log_range(model, name):
    prior = {p.name: p.prior for p in model.parameters}[name]
    return np.log10([prior.low.to_value(), prior.high.to_value()])


def binned(x, frac, edges):
    """Mean detection fraction in bins of x (1D) or of the columns of x (2D)."""
    if x.ndim == 1:
        n, _ = np.histogram(x, edges)
        s, _ = np.histogram(x, edges, weights=frac)
    else:
        n, *_ = np.histogram2d(x[:, 0], x[:, 1], edges)
        s, *_ = np.histogram2d(x[:, 0], x[:, 1], edges, weights=frac)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def corner(name, logp, frac, edges):
    """Corner plot; the colour scale and the 1D axes run to the largest 2D bin."""
    grids = {(i, j): binned(logp[:, [j, i]], frac, (edges[j], edges[i])).T for i in range(4) for j in range(i)}
    vmax = max(0.05, max(np.nanmax(g) for g in grids.values()))
    fig, axes = plt.subplots(4, 4, figsize=(1.5 * WIDTH, 1.5 * WIDTH), gridspec_kw=dict(hspace=0.08, wspace=0.08))
    for i in range(4):
        for j in range(4):
            ax = axes[i, j]
            if j > i:
                ax.set_axis_off()
                continue
            if i == j:
                centres = 0.5 * (edges[i][1:] + edges[i][:-1])
                ax.plot(centres, binned(logp[:, i], frac, edges[i]), color=COLORS[name], drawstyle="steps-mid")
                ax.set_ylim(0, 1.05 * vmax)
                ax.yaxis.tick_right()
                ax.tick_params(labelright=i == 0, labelleft=False)
            else:
                im = ax.pcolormesh(edges[j], edges[i], grids[i, j], cmap="Blues", vmin=0, vmax=vmax,
                                   rasterized=True)
                if j == 0:
                    ax.set_ylabel(PAR_LABELS[FOUR[i]])
                else:
                    ax.tick_params(labelleft=False)
            ax.set_xlim(edges[j][[0, -1]])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            if i != j:
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            if i == 3:
                ax.set_xlabel(PAR_LABELS[FOUR[j]])
            else:
                ax.tick_params(labelbottom=False)
    cax = fig.add_axes([0.62, 0.80, 0.25, 0.025])
    fig.colorbar(im, cax=cax, orientation="horizontal", label="Rubin detection fraction")
    fig.text(0.745, 0.70, LABELS[name], ha="center", fontsize=10)
    save(fig, f"detectability_{name}")


def summary(results, z, out="detectability_summary"):
    fig, axes = plt.subplots(1, 4, figsize=(2 * WIDTH, 0.42 * 2 * WIDTH), sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    for name, (logp, frac, edges) in results.items():
        for k, ax in enumerate(axes):
            centres = 0.5 * (edges[k][1:] + edges[k][:-1])
            ax.plot(centres, binned(logp[:, k], frac, edges[k]), color=COLORS[name], label=LABELS[name])
    for k, ax in enumerate(axes):
        ax.set_xlabel(PAR_LABELS[FOUR[k]])
        ax.xaxis.set_major_locator(MaxNLocator(4, prune="both"))
    axes[0].set(ylabel="Rubin detection fraction", ylim=(0, 1.02))
    axes[0].text(0.05, 0.95, f"$z = {z:g}$", transform=axes[0].transAxes, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=4, handlelength=1.5)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--z", type=float, default=0.1, help="redshift (default 0.1)")
    ap.add_argument("--n", type=int, default=10000, help="Latin-hypercube points per model")
    ap.add_argument("--n-cadence", type=int, default=2, help="cadence realisations per point")
    ap.add_argument("--bins", type=int, default=12)
    ap.add_argument("--models", nargs="*", help="default: all models with the four parameters")
    ap.add_argument("--seed", type=int, default=2)
    args = ap.parse_args()
    setup()
    rng = np.random.default_rng(args.seed)
    optical = darkflare.available_models(family="optical")
    names = args.models or [m for m in MODELS
                            if m in optical and set(FOUR) <= set(darkflare.get_model(m).parameter_names)]
    results = {}
    for name in names:
        start = time.time()
        model = darkflare.get_model(name)
        x = qmc.LatinHypercube(d=4, seed=rng).random(args.n)
        theta = theta_matrix(model, list(FOUR), x, redshift=args.z)
        logp = np.log10(theta[:, [model.parameter_names.index(p) for p in FOUR]])
        frac = detection_fraction(model, theta, rng, args.n_cadence)
        edges = [np.linspace(*log_range(model, p), args.bins + 1) for p in FOUR]
        results[name] = logp, frac, edges
        print(f"{name:9s} detected fraction {frac.mean():.3f}  ({time.time() - start:.0f} s)")
        corner(name, logp, frac, edges)
    summary(results, args.z)
    summary({k: v for k, v in results.items() if k in JETS}, args.z, "detectability_summary_jets")


if __name__ == "__main__":
    main()
