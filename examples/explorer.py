"""Data for the parameter-space explorer (docs/_static/explorer/explorer.html).

Draws ``--n`` parameter sets per model from the priors (as ``phase_space.py``:
Eddington ratio and radiative efficiency at their defaults, the tgw24 radius
log-uniform in parsecs), keeps the draws with a flare brighter than M = -5,
and writes

* ``docs/_static/explorer/explorer_data.js``: the data the documentation page
  loads (commit it after regenerating);
* ``examples/figures/phase_space_explorer_<band>.html``: the same page with the
  data inlined, a single file to open locally.

The page shows t_1/2 against peak absolute magnitude with the known transient
classes.  Draw a box or lasso to select a region; range sliders restrict the
prior space (shared parameters for all models, the model's own parameters in
the right panel); histograms compare the parameters of the flares in the
region with all flares of the model and with the prior.  The ma24 components
are separate series.  The merger radius is also given in parsecs.

    python examples/explorer.py [--band g] [--n 1000] [--seed 1]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import astropy.constants as const
import astropy.units as u

import darkflare
from common import FIGURES, MODELS, sampled
from phase_space import CLASS_COLORS, FAINTEST, MA24, TRANSIENTS, phase_space_draws, style

PAGE = Path(__file__).resolve().parents[1] / "docs" / "_static" / "explorer" / "explorer.html"
SERIES = MODELS + tuple(s for s in MA24 if s != "ma24:outflow") + ("tgw24:shock_cooling",)
RG_PC = (const.G * u.Msun / const.c**2).to_value(u.pc)
#: One symbol per shared quantity (the models' own symbols differ); others use Parameter.latex.
TEX = {"smbh_mass": r"M_\mathrm{SMBH}", "binary_mass": r"m_\mathrm{BH}", "radius_rg": r"R_\mathrm{BH}",
       "radius_pc": r"R_\mathrm{BH}", "kick_velocity": r"v_\mathrm{kick}", "kick_angle": r"\theta_\mathrm{kick}",
       "jet_opening_angle": r"\theta_0"}
UNIT_TEX = {"solMass": r"M_\odot", "km / s": r"\mathrm{km\,s^{-1}}", "deg": r"\mathrm{deg}", "rad": r"\mathrm{rad}",
            "d": r"\mathrm{d}", "K": r"\mathrm{K}", "pc": r"\mathrm{pc}"}
#: Symbols too terse out of their paper's context.
TEX_SERIES = {("chen24", "jet_efficiency"): r"f_\mathrm{jet}"}


def _param(p, lo, hi, prior, unit, unit_tex, tex):
    return {"name": p, "unit": unit, "unit_tex": unit_tex, "tex": tex, "log": prior in ("loguniform", "derived"),
            "lo": float(lo), "hi": float(hi), "prior": prior}


def series_data(name, band, n, rng):
    """Points and sampled parameters of one series, as JSON-ready lists."""
    pts, theta, model = phase_space_draws(name, band, n, rng)
    names = [p.name for p in model.all_parameters]
    pars, cols = [], []
    for p in model.parameters:
        if p.name not in sampled(model) or p.prior is None or p.prior.kind == "fixed":
            continue
        col = theta[:, names.index(p.name)]
        lo, hi = p.prior.low.to_value(p.unit), p.prior.high.to_value(p.unit)
        unit = p.unit
        if unit == u.rad:                         # angles in degrees, as in the other models
            col, lo, hi, unit = np.degrees(col), np.degrees(lo), np.degrees(hi), u.deg
        pc = p.name == "radius_rg" and getattr(model, "radius_pc_prior", None) is not None
        if pc:                                    # prior is in parsecs: R/R_g is derived
            lo, hi = col.min(), col.max()
        unit_tex = "R_g" if p.name == "radius_rg" else UNIT_TEX.get(str(unit), "")
        unit = "R_g" if p.name == "radius_rg" else str(unit)
        tex = TEX_SERIES.get((name.split(":")[0], p.name), TEX.get(p.name, p.latex))
        pars.append(_param(p.name, lo, hi, "derived" if pc else p.prior.kind, unit, unit_tex, tex))
        cols.append(col)
    if "radius_rg" in names and "smbh_mass" in names:
        r_pc = theta[:, names.index("radius_rg")] * theta[:, names.index("smbh_mass")] * RG_PC
        pc = getattr(model, "radius_pc_prior", None)
        lo, hi = (pc.low.to_value(u.pc), pc.high.to_value(u.pc)) if pc is not None else (r_pc.min(), r_pc.max())
        pars.append(_param("radius_pc", lo, hi, "loguniform" if pc is not None else "derived", "pc",
                           r"\mathrm{pc}", TEX["radius_pc"]))
        cols.append(r_pc)
    color, label, marker = style(name)
    rows = np.column_stack([np.log10(pts[:, 0]), pts[:, 1], np.log10(pts[:, 2])] + cols) if len(pts) else []
    rows = [[float(f"{v:.5g}") for v in r] for r in np.asarray(rows, float)]
    return {"key": name, "label": label, "color": color, "marker": marker, "params": pars, "rows": rows,
            "n_drawn": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", default="g", help="LSST letter or speclite name (default g)")
    ap.add_argument("--n", type=int, default=1000, help="prior draws per model")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    data = {"band": args.band, "faintest": FAINTEST, "version": f"darkflare {darkflare.__version__}", "series": [],
            "transients": [{"label": lab, "x": list(x), "y": list(y), "color": CLASS_COLORS[lab], "ref": ref}
                           for lab, x, y, _, _, ref in TRANSIENTS]}
    for name in SERIES:
        start = time.time()
        s = series_data(name, args.band, args.n, rng)
        data["series"].append(s)
        print(f"{name:17s} {len(s['rows']):5d}/{args.n} flares  ({time.time() - start:.0f} s)")
    js = "window.DARKFLARE_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n"
    if args.band == "g":
        (PAGE.parent / "explorer_data.js").write_text(js, encoding="utf-8")
        print(f"wrote {PAGE.parent / 'explorer_data.js'} ({len(js) / 1e6:.2f} MB)")
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / f"phase_space_explorer_{args.band}.html"
    page = PAGE.read_text(encoding="utf-8").replace('<script src="explorer_data.js"></script>', f"<script>{js}</script>")
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
