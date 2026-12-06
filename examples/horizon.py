"""Detection horizon: fraction of prior draws detectable by Rubin and Swift-XRT versus redshift.

For ``--n`` prior draws per model (as in ``phase_space.py``), the peak observed
flux within 10 years (observer frame) of the merger is computed on a grid of
redshifts: the flare where it is visible against the AGN
(``model.compile(..., output="observed_flux")``).  A draw is detectable when
the peak reaches the 5-sigma single-visit limit: LSST g and r
(``darkflare.simulate.LSST_M5``) and Swift-XRT 0.3-10 keV with an assumed
limit of 1e-13 erg s^-1 cm^-2 (``--xrt-limit``; roughly a 2 ks exposure, no
absorption).  This assumes the peak is sampled.  All free parameters except
the Eddington ratio and radiative efficiency (kept at their defaults) are drawn
from their priors, so the fractions are not comparable with
``detectability.py``, which varies four parameters and keeps the others at
their defaults.  The low-redshift plateau below 1 is not set by the flux
limit: it is the share of draws with no flare within 10 years (zero flare flux)
or with a flare that the model never flags as visible against the AGN.  The
peak is located on 5000 log-spaced times (step 0.35 per cent in t) and refined
around the coarse maximum of the flare flux (three zooms of 64 points, final
step ~1e-7 in ln t).  A flare with compact support narrower than the coarse
step can still be missed (about 1 per cent of ma24 and chen24 draws).  The
models include no intergalactic absorption, so the redshift range stops at
z = 2, below where Lyman alpha enters the g band.

``horizon_jets`` repeats the figure for the jet models alone (``common.JETS``),
with Tagawa+24 shown by its shock-cooling window in g and r and by its breakout
window in X-rays.

    python examples/horizon.py [--n 150] [--xrt-limit 1e-13]
"""

import argparse
import time
from types import SimpleNamespace

import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

from darkflare.backend import jax_backend
from darkflare.constants import DAY_CGS, UJY_CGS
from darkflare.cosmology import distance_table
from darkflare.photometry import stack_bands
from darkflare.simulate import limiting_flux
from common import (COLORS, JETS, LABELS, MODELS, TGW24_WINDOW, WIDTH, batched, get_series, sampled, save,
                    setup, theta_matrix)

Z = np.geomspace(1e-3, 2.0, 25)
LOG_GRID = np.linspace(np.log(1e-4), np.log(3652.5), 5000)  # ln(observer days)
ZOOMS, K = 3, 64                                             # refinement levels, points per level
BANDS = {"g": "LSST $g$", "r": "LSST $r$", "swift-xrt": "Swift-XRT 0.3-10 keV"}


def peak_flux(model, band):
    """Jitted theta -> peak observed flux within LOG_GRID (as ``.jitted`` for ``batched``).

    Same flux as ``model.compile(..., output="observed_flux")`` but with the times
    traced, so each draw is zoomed ZOOMS times onto the maximum of its flare flux
    (the visibility cut is monotonic in the flare flux at fixed band).
    """
    xp = jax_backend()
    coarse, fine = stack_bands(np.full(LOG_GRID.size, band)), stack_bands(np.full(K, band))
    scale = 1.0 if coarse.kind == "xray" else UJY_CGS
    log_z, log_dl = distance_table()
    names = model.parameter_names
    scales = np.array([p.scale_to_kernel for p in model.all_parameters])

    def flux(theta, log_t, bands):
        p = dict(zip(names, xp.asarray(theta, dtype=float) * scales))
        dl = 10.0 ** xp.interp(xp.log10(p["redshift"]), log_z, log_dl)
        _, _, flare, _, visible = model._evaluate_cgs(xp.exp(log_t) * DAY_CGS, bands, p, dl, False, xp)
        obs = xp.where(visible, flare, 0.0) / scale
        return xp.where(xp.isnan(obs), 0.0, obs), xp.where(xp.isnan(flare), -xp.inf, flare)

    def peak(theta):
        obs, flare = flux(theta, LOG_GRID, coarse)
        best = xp.max(obs)
        i, grid = xp.argmax(flare), xp.asarray(LOG_GRID)
        lo, hi = grid[xp.maximum(i - 1, 0)], grid[xp.minimum(i + 1, LOG_GRID.size - 1)]
        for _ in range(ZOOMS):
            log_t = xp.linspace(lo, hi, K)
            obs, flare = flux(theta, log_t, fine)
            best = xp.maximum(best, xp.max(obs))
            j, step = xp.argmax(flare), (hi - lo) / (K - 1)
            lo, hi = xp.maximum(log_t[j] - step, LOG_GRID[0]), xp.minimum(log_t[j] + step, LOG_GRID[-1])
        return best

    return SimpleNamespace(jitted=peak)


def detectable(model, band, theta, limit):
    """Boolean (draw, redshift): peak observed flux >= limit (the redshift column of theta is replaced)."""
    iz = model.parameter_names.index("redshift")
    rows = np.repeat(theta, len(Z), axis=0)
    rows[:, iz] = np.tile(Z, len(theta))
    peak = batched(peak_flux(model, band), chunk=20)(rows)
    return (peak >= limit).reshape(len(theta), len(Z))


def figure(fracs, names, name, tgw24_label=None):
    """Detectable fraction versus redshift, one panel per band, from {(series, band): fraction}."""
    fig, axes = plt.subplots(1, 3, figsize=(2 * WIDTH, 0.36 * 2 * WIDTH), sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    for ax, band in zip(axes, BANDS):
        for series in names:
            if (series, band) not in fracs:
                continue
            base = series.partition(":")[0]
            label = tgw24_label if base == "tgw24" and tgw24_label else LABELS[base]
            ax.plot(Z, fracs[series, band], color=COLORS[base], label=label)
    for ax, label in zip(axes, BANDS.values()):
        ax.set(xscale="log", xlim=(Z[0], Z[-1]), xticks=[1e-2, 1e-1, 1], xlabel="Redshift $z$")
        ax.text(0.95, 0.95, label, transform=ax.transAxes, ha="right", va="top")
    axes[0].set(ylim=(0, 1.02), ylabel="Fraction of prior draws detectable")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.9),
               ncol=4, frameon=False, handlelength=1.5)
    save(fig, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=150, help="prior draws per model")
    ap.add_argument("--xrt-limit", type=float, default=1e-13, help="Swift-XRT 5-sigma limit [erg/s/cm^2]")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()
    setup()
    rng = np.random.default_rng(args.seed)
    limits = {"g": limiting_flux("g").to_value(u.uJy)[0], "r": limiting_flux("r").to_value(u.uJy)[0],
              "swift-xrt": args.xrt_limit}
    windows = {TGW24_WINDOW["optical"]: ("g", "r"), TGW24_WINDOW["xray"]: ("swift-xrt",)}
    fracs = {}
    for name in MODELS + tuple(windows):
        start = time.time()
        model = get_series(name)
        free = sampled(model)
        theta = theta_matrix(model, free, rng.uniform(size=(args.n, len(free))), redshift=Z[0])
        for band in windows.get(name, BANDS):
            fracs[name, band] = frac = detectable(model, band, theta, limits[band]).mean(axis=0)
            print(f"{name:19s} {band:9s} detectable fraction at z = 0.01, 0.1, 1: "
                  + ", ".join(f"{np.interp(np.log10(z), np.log10(Z), frac):.2f}" for z in (0.01, 0.1, 1)))
        print(f"          ({time.time() - start:.0f} s)")
    figure(fracs, MODELS, "horizon")
    jets = [s for s in JETS if s != "tgw24"] + list(windows)
    figure(fracs, jets, "horizon_jets", tgw24_label="Tagawa+24 (shock cooling; breakout in X-rays)")


if __name__ == "__main__":
    main()
