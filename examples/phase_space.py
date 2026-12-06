"""Peak absolute magnitude and peak delay versus characteristic timescale for every model.

For each model, ``--n`` parameter sets are drawn from the priors
(``Parameter.prior``; parameters with a fixed prior, the Eddington ratio and the
radiative efficiency keep their default) and the
flare alone is evaluated at D_L = 10 pc and z = 1e-4, so magnitudes are
absolute.  The timescale t_1/2 is the rest-frame time between the first and the
last time the flare is at half its peak flux (bolometric luminosity with
``--band bol``; there, multi-component models use the dominant photosphere).
Draws without a flare brighter than M = -5, or with t_1/2 not inside 1e-5 to
1e6 d, are skipped.

Known transient classes are shown as rectangles in (t_1/2, M_peak) taken from
the references in ``TRANSIENTS``.  They are approximate, deliberately broad
ranges of optical (mostly g/r) peak magnitudes and widths above half maximum,
for orientation only: individual objects fall outside them.

The legacy accretion luminosities are not Eddington-limited: the brightest
draws (mck19 and tgw24 reach M < -25, L > 3e45 erg/s) come from uncapped
Bondi/BHL rates at the edges of the priors.  Draws brighter than the top of
the plot (M = -34) are drawn as arrows at the edge; the script prints their
number per model (defaults, g band: 17 of 300 mck19 draws, down to M = -42.7).

``phase_space_<band>_jets`` repeats the figure for the jet models alone
(``common.JETS``: no mck19, graham20 and graham23), with each ma24 component (outflow, jet head, jet cocoon, disk
cocoon) drawn separately and tgw24 shown by its shock-cooling window alone;
``get_model("ma24")`` alone is the outflow only.
``phase_space_<band>_ma24`` shows the four ma24 components alone.

``delays_<band>`` and ``delays_<band>_jets`` show the rest-frame delay of the
peak after the merger against t_1/2 (multiply by 1 + z for the observer frame).

    python examples/phase_space.py [--band g|r|bol] [--n 300]
"""

import argparse
import time

import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

import darkflare
from common import COLORS, LABELS, MODELS, WIDTH, batched, sampled, save, setup, theta_matrix

Z, DL = 1e-4, 10 * u.pc
GRID = np.geomspace(1e-5, 1e6, 600)          # days since the merger
L_SUN = 3.828e33                             # erg/s (IAU 2015 B3), M_bol,sun = 4.74
FAINTEST = -5.0                              # mag; fainter flares are not plotted
MAG_RANGE = (-4.0, -34.0)                    # plotted range; draws reach M_g ~ -43 (mck19)
MARKS = {"1 d": 1, "1 wk": 7, "1 mo": 30, "1 yr": 365.25, "10 yr": 3652.5}

#: Fill/edge colour per transient class (Paul Tol "muted", distinct from the model colours).
CLASS_COLORS = {"Classical novae": "#88CCEE", "LRNe / ILRTs": "#CC6677", "AT2017gfo": "#882255",
                "FBOTs": "#44AA99", "CC SNe": "#999933", "SNe Ia": "#332288", "TDEs": "#AA4499",
                "SLSNe": "#DDCC77", "Extreme AGN flares": "#117733"}
#: Series of the jet-model figures (``common.JETS``); ma24 is split into its four components and tgw24 is shown
#: by its shock-cooling (optical) window alone.
JET_SERIES = ("tgw24:shock_cooling", "jrr24", "jrr25", "ma24:outflow", "ma24:jet_head", "ma24:jet_cocoon", "ma24:disk_cocoon",
          "chen24")
MA24_MARKERS = {"outflow": "o", "jet_head": "^", "jet_cocoon": "s", "disk_cocoon": "D"}
#: One colour per ma24 component (the outflow keeps the ma24 colour; the others reuse the
#: Okabe-Ito colours of mck19/graham20/graham23, which are not in the subset figures).
MA24_COLORS = {"outflow": "#CC79A7", "jet_head": "#E69F00", "jet_cocoon": "#56B4E9", "disk_cocoon": "#000000"}
MA24 = tuple(f"ma24:{c}" for c in MA24_MARKERS)
#: (colour, marker) of each single-component series "model:component".
COMPONENT_STYLES = {**{f"ma24:{c}": (MA24_COLORS[c], MA24_MARKERS[c]) for c in MA24_MARKERS},
                    "tgw24:shock_cooling": ("#00593D", "v")}
POINT_SIZE = 16

#: class, log10 t_1/2 [d] range, M_peak range, label position (log10 t, M), arrow tip
#: (log10 t, M) or None, reference.
TRANSIENTS = [
    ("Classical novae", (0.0, 2.0), (-5.0, -10.0), (1.0, -5.6), None, "Kasliwal et al. 2011, ApJ 735, 94"),
    ("LRNe / ILRTs", (1.0, 2.3), (-10.0, -15.0), (1.65, -10.6), None, "Kasliwal 2012, PASA 29, 482"),
    ("AT2017gfo", (-0.2, 0.4), (-15.0, -16.5), (0.1, -14.4), None,
     "Cowperthwaite et al. 2017; Villar et al. 2017"),
    ("FBOTs", (0.0, 1.1), (-16.0, -21.0), (0.55, -20.5), None, "Drout et al. 2014; Ho et al. 2023, ApJ 949, 120"),
    ("CC SNe", (1.1, 2.1), (-14.5, -19.0), (1.85, -16.3), None, "Perley et al. 2020, ApJ 904, 35"),
    ("SNe Ia", (1.2, 1.55), (-17.5, -19.8), (0.9, -23.5), (1.3, -19.8), "Perley et al. 2020, ApJ 904, 35"),
    ("TDEs", (1.4, 2.3), (-18.5, -22.0), (1.8, -21.5), None, "van Velzen et al. 2021, ApJ 908, 4"),
    ("SLSNe", (1.5, 2.4), (-20.0, -22.5), (1.8, -22.95), None, "Gal-Yam 2019, ARA&A 57, 305"),
    ("Extreme AGN flares", (2.0, 3.0), (-19.0, -23.0), (2.95, -23.5), None, "Graham et al. 2017, MNRAS 470, 4112"),
]


def evaluate(model, theta, band, t):
    """Flare flux [uJy] or, for band 'bol', luminosity [erg/s] at times t [d] (NumPy)."""
    params = {p.name: v * p.unit for p, v in zip(model.all_parameters, theta)}
    lc = model.evaluate(t * u.day, "g" if band == "bol" else band, luminosity_distance=DL, **params)
    return lc.luminosity.to_value(u.erg / u.s) if band == "bol" else lc.flare_flux.to_value(u.uJy)


def half_max(f):
    """(first, last) index at or above half the peak, or None without a flare."""
    f = np.nan_to_num(f)
    if f.max() <= 0:
        return None
    on = np.flatnonzero(f >= 0.5 * f.max())
    return on[0], on[-1]


def measure(model, theta, band, coarse):
    """(t_1/2, M_peak, t_peak) of one draw, refined around the coarse half-maximum (rest-frame days)."""
    t, f, s = GRID, coarse, half_max(coarse)
    for _ in range(2):
        if s is None or s[0] == 0 or s[1] == len(t) - 1:
            return None
        t = np.geomspace(t[s[0] - 1], t[s[1] + 1], 800)
        f = evaluate(model, theta, band, t)
        s = half_max(f)
        if s is not None and s[1] - s[0] > 40:
            break
    if s is None or s[0] == 0 or s[1] == len(t) - 1:
        return None
    width = np.sqrt(t[s[1]] * t[s[1] + 1]) - np.sqrt(t[s[0] - 1] * t[s[0]])
    peak = np.nanmax(f)
    mag = 4.74 - 2.5 * np.log10(peak / L_SUN) if band == "bol" else -2.5 * np.log10(peak * 1e-6 / 3631)
    return width / (1 + Z), mag, t[np.nanargmax(f)] / (1 + Z)


def get(name):
    """Model for ``name``; ``"<model>:<component>"`` selects one component (``"ma24"`` is the outflow)."""
    base, _, comp = name.partition(":")
    return darkflare.get_model(base, components=(comp,)) if comp else darkflare.get_model(base)


def style(name):
    """(colour, label, marker) of a series."""
    base, _, comp = name.partition(":")
    if comp:
        color, marker = COMPONENT_STYLES[name]
        return color, f"{LABELS[base]} {comp.replace('_', ' ')}", marker
    return COLORS[base], LABELS[base] + (" (outflow)" if base == "ma24" else ""), "o"


def phase_space_draws(name, band, n, rng):
    """Draws of model ``name`` with a flare brighter than ``FAINTEST``.

    Returns (points, theta, model): points (N, 3) = t_1/2, M_peak, t_peak and
    theta (N, P) the parameter vectors (order ``model.all_parameters``).
    """
    model = get(name)
    free = sampled(model)
    theta = theta_matrix(model, free, rng.uniform(size=(n, len(free))), redshift=Z)
    if band == "bol":
        coarse = np.array([evaluate(model, th, band, GRID) for th in theta])
    else:
        f = model.compile(GRID * u.day, band, output="flare_flux", backend="jax", luminosity_distance=DL)
        coarse = batched(f, chunk=25)(theta)
    out = [measure(model, th, band, c) for th, c in zip(theta, coarse)]
    keep = np.array([o is not None and o[1] < FAINTEST for o in out], bool)
    points = np.array([o for o, k in zip(out, keep) if k]).reshape(-1, 3)
    return points, theta[keep], model


def phase_space(name, band, n, rng):
    """(N, 3) array of t_1/2, M_peak, t_peak for the draws of model ``name`` with a flare."""
    return phase_space_draws(name, band, n, rng)[0]


def plot(points, band, suffix="", mag_range=MAG_RANGE):
    """Timescale-magnitude figure from {series: output of phase_space}."""
    fig, ax = plt.subplots(figsize=(2 * WIDTH, 0.68 * 2 * WIDTH))
    for label, (x0, x1), (y0, y1), (xl, yl), tip, _ in TRANSIENTS:
        c = CLASS_COLORS[label]
        ax.fill_between([10**x0, 10**x1], y0, y1, fc=c, alpha=0.22, ec="none", zorder=1)
        ax.fill_between([10**x0, 10**x1], y0, y1, fc="none", ec=c, lw=1.8, zorder=3)
        ax.annotate(label, (10**tip[0], tip[1]) if tip else (10**xl, yl), (10**xl, yl), ha="center", va="center",
                    fontsize=7.5, color="0.05", zorder=4, bbox=dict(fc="white", ec=c, lw=0.8, alpha=0.9, pad=1.2),
                    arrowprops=dict(arrowstyle="-", color=c, lw=1.0, shrinkA=0, shrinkB=0) if tip else None)
    top = mag_range[1]
    for name, pts in points.items():
        color, label, marker = style(name)
        clipped = pts[:, 1] < top
        ax.scatter(pts[~clipped, 0], pts[~clipped, 1], s=POINT_SIZE, marker=marker, color=color, alpha=0.6,
                   lw=0.3, ec="white", label=label, zorder=2, rasterized=True)
        ax.scatter(pts[clipped, 0], np.full(clipped.sum(), top + 0.4), s=2 * POINT_SIZE, marker="^", color=color,
                   alpha=0.8, lw=0, zorder=2)
        if clipped.any():
            print(f"{name:17s} {clipped.sum()} draws brighter than M = {top:g} (to {pts[:, 1].min():.1f})")
    what = r"M_\mathrm{bol}" if band == "bol" else rf"M_{{{band}}}"
    ax.set(xscale="log", xlabel=r"Rest-frame time above half maximum, $t_{1/2}$ [d]",
           ylabel=rf"Peak absolute magnitude, ${what}$ [mag]")
    ax.set_ylim(mag_range)
    ax.legend(loc="upper left", markerscale=1.4, handletextpad=0.2, borderaxespad=0.6, framealpha=0.9,
              frameon=True, edgecolor="0.8")
    save(fig, f"phase_space_{band}{suffix}")


def plot_delays(points, band, suffix=""):
    """Peak delay versus t_1/2 from {model: output of phase_space}."""
    fig, ax = plt.subplots(figsize=(1.4 * WIDTH, 1.1 * WIDTH))
    for name, pts in points.items():
        color, label, marker = style(name)
        ax.scatter(pts[:, 2], pts[:, 0], s=POINT_SIZE, marker=marker, color=color, alpha=0.6, lw=0, label=label,
                   rasterized=True)
    lim = (1e-3, 1e6)
    ax.plot(lim, lim, color="0.5", lw=0.6, ls="--", zorder=0)
    for label, t in MARKS.items():
        ax.axvline(t, color="0.75", lw=0.6, ls=":", zorder=0)
        ax.text(t * 1.15, 2e5, label, rotation=90, va="top", ha="left", fontsize=7, color="0.35")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
           xlabel=r"Rest-frame peak delay after the merger, $t_\mathrm{peak}$ [d]",
           ylabel=r"Rest-frame time above half maximum, $t_{1/2}$ [d]")
    ax.legend(loc="upper left", markerscale=2.5, handletextpad=0.1)
    save(fig, f"delays_{band}{suffix}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", default="g", help="LSST letter, speclite name or 'bol' (default g)")
    ap.add_argument("--n", type=int, default=300, help="prior draws per model")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    setup()
    points = {}
    for name in MODELS + tuple(s for s in JET_SERIES if ":" in s and s != "ma24:outflow"):
        start = time.time()
        points[name] = phase_space(name, args.band, args.n, rng)
        pts = points[name]
        median = (f"median t_peak {np.median(pts[:, 2]):.3g} d, t_1/2 {np.median(pts[:, 0]):.3g} d" if len(pts)
                  else "no flares")
        print(f"{name:17s} {len(pts):4d}/{args.n} draws with M_peak < {FAINTEST}, {median}  "
              f"({time.time() - start:.0f} s)")
    points["ma24:outflow"] = points["ma24"]
    plot({k: points[k] for k in MODELS}, args.band)
    plot({k: points[k] for k in JET_SERIES}, args.band, suffix="_jets", mag_range=(-4.0, -30.0))
    plot({k: points[k] for k in MA24}, args.band, suffix="_ma24", mag_range=(-4.0, -28.0))
    plot_delays({k: points[k] for k in MODELS}, args.band)
    plot_delays({k: points[k] for k in JET_SERIES}, args.band, suffix="_jets")


if __name__ == "__main__":
    main()
