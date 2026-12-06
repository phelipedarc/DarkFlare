"""Sphinx helpers for the DarkFlare documentation.

* Every ``DarkFlare`` literal gets the class ``darkflare-name`` (coloured in
  ``_static/darkflare.css``).
* ``.. darkflare-parameters:: <model>`` renders the parameter table of a model
  from its declared :class:`~darkflare.models.base.Parameter` objects.
* :func:`light_curve_figure` and :data:`STYLE` are used by the plot directives.
"""

import ast

import numpy as np
import astropy.units as u
from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

from darkflare import get_model

#: Figure style shared by all plots (passed to ``plot_rcparams``).
STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.linewidth": 0.8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "lines.linewidth": 1.3,
    "savefig.bbox": "tight",
}

#: Okabe & Ito (2008) colour-blind-safe colours, with line styles as a second cue.
BAND_COLORS = {"u": "#0072B2", "g": "#009E73", "r": "#D55E00", "i": "#E69F00", "z": "#CC79A7", "y": "#000000"}
BAND_STYLES = {"u": "-", "g": "--", "r": "-.", "i": ":", "z": (0, (5, 1, 1, 1)), "y": (0, (1, 1))}
XRAY_COLORS = {"swift-xrt": "#0072B2", "erosita": "#D55E00", "ep-wxt": "#009E73"}


def _fmt(q):
    if q is None:
        return "required"
    unit = "" if q.unit == u.one else " " + q.unit.to_string("unicode")
    return f"{q.value:g}{unit}"


def _prior(p):
    if p.prior is None:
        return "none"
    if p.prior.kind == "fixed":
        return "fixed"
    return f"{p.prior.kind} [{_fmt(p.prior.low)}, {_fmt(p.prior.high)}]"


def parameter_rows(model):
    """(name, unit, default, prior, description) strings for each parameter."""
    return [(p.name, "—" if p.unit == u.one else p.unit.to_string("unicode"), _fmt(p.default), _prior(p),
             p.description) for p in model.all_parameters]


def _table(header, rows, widths):
    table = nodes.table(classes=["longtable"])
    group = nodes.tgroup(cols=len(header))
    table += group
    group += [nodes.colspec(colwidth=w) for w in widths]

    def row(cells, literal_first=False):
        r = nodes.row()
        for k, text in enumerate(cells):
            node = nodes.literal(text=text) if literal_first and k == 0 else nodes.Text(text)
            r += nodes.entry("", nodes.paragraph("", "", node))
        return r

    head = nodes.thead()
    head += row(header)
    body = nodes.tbody()
    body += [row(cells, literal_first=True) for cells in rows]
    group += [head, body]
    return table


class ParameterTable(SphinxDirective):
    """``.. darkflare-parameters:: <model>`` with optional ``:options: {"disk": "free"}``."""

    required_arguments = 1
    option_spec = {"options": directives.unchanged}

    def run(self):
        options = ast.literal_eval(self.options.get("options", "{}"))
        model = get_model(self.arguments[0], **options)
        header = ("Parameter", "Unit", "Default", "Prior", "Description")
        return [_table(header, parameter_rows(model), (16, 8, 10, 24, 42))]


def _mark_name(app, doctree):
    """Class ``darkflare-name`` on every ``DarkFlare`` literal, so CSS can colour the package name."""
    for node in doctree.findall(nodes.literal):
        if node.astext() == "DarkFlare":
            node["classes"].append("darkflare-name")


def setup(app):
    app.add_directive("darkflare-parameters", ParameterTable)
    app.connect("doctree-read", _mark_name)
    return {"parallel_read_safe": True, "parallel_write_safe": True}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _onset(model, params, band, t_max=100.0):
    """First observer time [d] with non-zero flare flux in ``band`` (bisection)."""
    def on(t):
        return model.evaluate([t] * u.day, band, **params).flare_flux.value[0] > 0
    grid = np.linspace(0.0, t_max, 2001)
    flux = model.evaluate(grid * u.day, band, **params).flare_flux.value
    k = int(np.argmax(flux > 0))
    lo, hi = (grid[k - 1] if k else 0.0), grid[k]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if on(mid) else (mid, hi)
    return hi


def _mag(flux):
    flux = np.asarray(flux, float)
    out = np.full(flux.shape, np.nan)
    pos = flux > 0
    out[pos] = -2.5 * np.log10(flux[pos] / 3631e6)
    return out


def light_curve_figure(key, time, redshift, options=None, params=None, xscale="log", xray_bands=None,
                       since_onset=False, depth=6.0):
    """LSST ugrizy light curves (flare, AGN + flare), optional X-ray bands, and T, R.

    ``time`` is an observer-frame range (t0, t1) in days.  With ``since_onset``
    the axis is the time since the first non-zero flare flux, sampled
    logarithmically over ``time``.
    """
    import matplotlib.pyplot as plt

    model = get_model(key, **(options or {}))
    params = dict(params or {}, redshift=redshift)
    if since_onset:
        t_on = _onset(model, params, xray_bands[0] if xray_bands else "g")
        x = np.geomspace(*time, 1200)
        t = t_on + x
    else:
        t_on = 0.0
        x = np.geomspace(*time, 800) if xscale == "log" else np.linspace(*time, 800)
        t = x
    t = t * u.day

    nrow = 3 if xray_bands else 2
    fig, axes = plt.subplots(nrow, 2, figsize=(7.0, 2.3 * nrow), sharex=True)
    ax_f, ax_t = axes[0]
    agn_handle = None
    peak = np.inf
    for b in "ugrizy":
        lc = model.evaluate(t, b, **params)
        m_flare = _mag(lc.flare_flux.to_value(u.uJy))
        m_tot = _mag((lc.flare_flux + lc.agn_flux).to_value(u.uJy))
        m_agn = _mag(lc.agn_flux.to_value(u.uJy))[0]
        kw = dict(color=BAND_COLORS[b], ls=BAND_STYLES[b])
        ax_f.plot(x, m_flare, label=b, **kw)
        ax_t.plot(x, m_tot, **kw)
        agn_handle = ax_t.axhline(m_agn, color=BAND_COLORS[b], lw=0.6, alpha=0.6)
        peak = min(peak, np.nanmin(m_flare))
        T, R = lc.temperature.to_value(u.K), lc.radius.to_value(u.cm)
        lum = lc.luminosity.to_value(u.erg / u.s)
        on = lum > 1e-4 * lum.max()          # bolometric flare above 1e-4 of its peak
    ax_f.set_ylim(peak + depth, peak - 0.4)
    ax_t.invert_yaxis()
    ax_f.set_ylabel("flare [AB mag]")
    ax_t.set_ylabel("AGN + flare [AB mag]")
    handles, labels = ax_f.get_legend_handles_labels()
    fig.legend(handles + [agn_handle], labels + ["quiescent AGN"], ncol=7, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.2)

    if xray_bands:
        ax_x, ax_xt = axes[1]
        top, floor = 0.0, np.inf
        for b in xray_bands:
            lc = model.evaluate(t, b, **params)
            flare = lc.flare_flux.to_value(u.erg / u.s / u.cm**2)
            agn = lc.agn_flux.to_value(u.erg / u.s / u.cm**2)
            color = XRAY_COLORS.get(b, "0.3")
            ax_x.plot(x, np.where(flare > 0, flare, np.nan), color=color, label=b)
            ax_xt.plot(x, flare + agn, color=color, label=b)
            ax_xt.axhline(agn[0], color=color, lw=0.6, alpha=0.6)
            top, floor = max(top, np.nanmax(flare + agn)), min(floor, agn[0])
        ax_x.set_ylim(top * 1e-4, top * 3)
        ax_xt.set_ylim(min(floor, top) / 2, top * 2)
        for a in (ax_x, ax_xt):
            a.set_yscale("log")
        ax_x.set_ylabel(r"flare [erg s$^{-1}$ cm$^{-2}$]")
        ax_xt.set_ylabel(r"AGN + flare [erg s$^{-1}$ cm$^{-2}$]")
        ax_x.legend(loc="upper right")

    ax_T, ax_R = axes[-1]
    ax_T.plot(x, np.where(on, T, np.nan), color="k")
    ax_R.plot(x, np.where(on, R, np.nan), color="k")
    ax_T.set_yscale("log")
    ax_R.set_yscale("log")
    ax_T.set_ylabel(r"$T$ [K]")
    ax_R.set_ylabel(r"$R$ [cm]")
    label = (f"time since flare onset [d] (onset {t_on:.2f} d after the GW)" if since_onset
             else "time since GW trigger [d]")
    for a in axes[-1]:
        a.set_xlabel(label)
    for a in axes.flat:
        a.set_xscale("log" if since_onset else xscale)
        a.set_xlim(x[0], x[-1])
    for k, a in enumerate(axes.flat):
        a.text(0.03, 0.95, f"({'abcdef'[k]})", transform=a.transAxes, va="top", zorder=5,
               bbox=dict(fc="white", ec="none", pad=1))
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4, w_pad=1.2)
    return fig
