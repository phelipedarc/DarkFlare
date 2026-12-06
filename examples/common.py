"""Plot style and small helpers shared by the example scripts."""

from pathlib import Path

import numpy as np
import astropy.constants as const
import astropy.units as u
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent / "figures"

#: One colour per model, Okabe & Ito (2008) colour-blind-safe palette.
COLORS = {"mck19": "#000000", "graham20": "#E69F00", "graham23": "#56B4E9", "tgw24": "#009E73",
          "jrr24": "#D55E00", "jrr25": "#0072B2", "ma24": "#CC79A7", "chen24": "#999999"}
MODELS = tuple(COLORS)       # chronological order, used for legends
LABELS = {"mck19": "McKernan+19", "graham20": "Graham+20", "graham23": "Graham+23", "tgw24": "Tagawa+24",
          "jrr24": "Rodríguez-Ramírez+24", "jrr25": "Rodríguez-Ramírez+25", "ma24": "Ma+24",
          "chen24": "Chen & Dai 24"}
#: Jet-driven models: the ``*_jets`` figures show only these.  There tgw24 is shown by one
#: emission window, shock cooling in optical/UV bands and breakout in X-rays.
JETS = ("tgw24", "jrr24", "jrr25", "ma24", "chen24")
TGW24_WINDOW = {"optical": "tgw24:shock_cooling", "xray": "tgw24:breakout"}
#: Labels of single-component series ("<model>:<component>").
SERIES_LABELS = {"tgw24:shock_cooling": "Tagawa+24 shock cooling", "tgw24:breakout": "Tagawa+24 breakout"}


def get_series(name, **options):
    """Model of a series name: ``"<model>"`` or ``"<model>:<component>"`` (one component)."""
    import darkflare
    base, _, comp = name.partition(":")
    return darkflare.get_model(base, components=(comp,), **options) if comp else darkflare.get_model(base, **options)


#: Axis labels of common parameters (value as plotted, unit).
PAR_LABELS = {"smbh_mass": r"$\log_{10} M_\mathrm{SMBH}\ [M_\odot]$",
              "kick_velocity": r"$\log_{10} v_\mathrm{kick}\ [\mathrm{km\,s^{-1}}]$",
              "binary_mass": r"$\log_{10} M_\mathrm{BH}\ [M_\odot]$",
              "radius_rg": r"$\log_{10} R_\mathrm{BH}/R_g$",
              "wind_efficiency": r"$\log_{10} \eta_w$"}
WIDTH = 3.5        # inches, one journal column; two columns = 7.1
#: Parameters kept at their model default when sampling the priors.
FIXED_AT_DEFAULT = ("eddington_ratio", "radiative_efficiency")


def sampled(model):
    """Names of the parameters drawn from the prior (all but ``FIXED_AT_DEFAULT``)."""
    return [p.name for p in model.parameters if p.name not in FIXED_AT_DEFAULT]


def setup():
    """Serif fonts, inward ticks on all sides, compact sizes for a journal column."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.linewidth": 0.6,
        "lines.linewidth": 1.2, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})


def save(fig, name):
    """Write ``figures/<name>.pdf`` and ``.png``."""
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGURES / name}.pdf/.png")


def from_unit_cube(par, x):
    """Map x in [0, 1] to parameter values (in ``par.unit``) through the prior."""
    if par.prior is None or par.prior.kind == "fixed":
        return np.full_like(x, par.default.to_value(par.unit))
    lo, hi = par.prior.low.to_value(par.unit), par.prior.high.to_value(par.unit)
    if par.prior.kind == "loguniform":
        return 10 ** (np.log10(lo) + x * np.log10(hi / lo))
    return lo + x * (hi - lo)


def theta_matrix(model, free, x, **fixed):
    """Parameter vectors (N, P) for ``model.compile``: ``free`` names from unit-cube
    coordinates ``x`` (N, len(free)); others from ``fixed`` (plain numbers in the
    parameter unit) or the defaults."""
    out = np.empty((len(x), len(model.all_parameters)))
    for j, par in enumerate(model.all_parameters):
        if par.name in free:
            out[:, j] = from_unit_cube(par, x[:, free.index(par.name)])
        elif par.name in fixed:
            out[:, j] = fixed[par.name]
        else:
            out[:, j] = par.default.to_value(par.unit)
    pc_prior = getattr(model, "radius_pc_prior", None)
    if pc_prior is not None and "radius_rg" in free:
        # prior on the radius in parsecs (tgw24): convert with each draw's SMBH mass
        names = [p.name for p in model.all_parameters]
        lo, hi = pc_prior.low.to_value(u.pc), pc_prior.high.to_value(u.pc)
        r_pc = 10 ** (np.log10(lo) + x[:, free.index("radius_rg")] * np.log10(hi / lo))
        rg_pc = (const.G * u.Msun / const.c**2).to_value(u.pc) * out[:, names.index("smbh_mass")]
        out[:, names.index("radius_rg")] = r_pc / rg_pc
    return out


def batched(fn, chunk=64):
    """Vectorise a JAX-compiled model over rows of a parameter matrix, in chunks
    (the last chunk is padded so the function is compiled once)."""
    import jax
    f = jax.jit(jax.vmap(fn.jitted))

    def run(theta):
        n = len(theta)
        theta = np.concatenate([theta, np.repeat(theta[-1:], -n % chunk, axis=0)])
        return np.concatenate([np.asarray(f(theta[i:i + chunk])) for i in range(0, len(theta), chunk)])[:n]
    return run
