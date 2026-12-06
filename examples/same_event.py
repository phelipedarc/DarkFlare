"""Light curves of every model for one GW event, at several SMBH masses.

The parameters the models share are set to the same values: remnant mass
(``binary_mass``), redshift, SMBH mass, migration-trap radius and kick
velocity (Tagawa+24 has no kick).  Every other parameter, including the
Eddington ratio and the radiative efficiency, keeps its model default unless
``--eddington`` is given.  The default event is GW190521 (remnant 142 Msun, Abbott et al.
2020, PRL 125, 101102) in the candidate host J124942.3+344929 (z = 0.438,
Graham et al. 2020).  The defaults R = 3000 R_g and v_kick = 500 km/s are inside
every model's prior and let most models produce a flare: the jet/wind cocoons
of Rodríguez-Ramírez+24/25 form only when the disk scale height exceeds the
Bondi-Hoyle radius, which fails for small kicks, small radii and low SMBH
masses.  Models without a flare are named in each panel.
Ma+24 is the sum of its four components, Chen & Dai 24 of its three.

Top row: flare-only (difference) g-band AB magnitude in the observer frame,
with the LSST single-visit 5-sigma depth.  Bottom row: flare bolometric
luminosity.  Shared values outside a model's prior are listed when the script
runs and those curves are dashed.  ``<name>_<band>_jets`` repeats the figure
for the jet models alone (``common.JETS``), with Tagawa+24 shown by its
shock-cooling window.

    python examples/same_event.py [--binary-mass 142] [--z 0.438] [--smbh-mass 1e6 1e7 1e8]
                                  [--radius-rg 3000] [--kick 500] [--eddington X] [--band g]
"""

import argparse

import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

import darkflare
from darkflare.simulate import LSST_M5
from common import COLORS, JETS, LABELS, MODELS, SERIES_LABELS, TGW24_WINDOW, WIDTH, save, setup

ALL_COMPONENTS = {"ma24": ("outflow", "jet_head", "jet_cocoon", "disk_cocoon"),
                  "chen24": ("jet_breakout", "disk_cocoon", "jet_cocoon")}
T_OBS = np.geomspace(1e-2, 1e4, 1200) * u.day


def get(name):
    """Model of a series: ``"<model>"`` (ma24 and chen24 with all components) or ``"<model>:<component>"``."""
    base, _, comp = name.partition(":")
    comps = (comp,) if comp else ALL_COMPONENTS.get(base)
    return darkflare.get_model(base, components=comps) if comps else darkflare.get_model(base)


def shared(args, smbh_mass):
    out = {"binary_mass": args.binary_mass * u.Msun, "smbh_mass": smbh_mass * u.Msun,
           "radius_rg": args.radius_rg * u.one, "kick_velocity": args.kick * u.km / u.s, "redshift": args.z * u.one}
    if args.eddington is not None:
        out["eddington_ratio"] = args.eddington * u.one
    return out


def outside_prior(model, params):
    """Names of the shared parameters outside the model's prior."""
    bad = []
    for p in model.parameters:
        if p.name in params and p.prior is not None and p.prior.kind != "fixed":
            v = params[p.name].to_value(p.unit)
            if not p.prior.low.to_value(p.unit) <= v <= p.prior.high.to_value(p.unit):
                bad.append(p.name)
    return bad


def light_curve(name, params, band):
    model = get(name)
    names = {p.name for p in model.all_parameters}
    use = {k: v for k, v in params.items() if k in names}
    lc = model.evaluate(T_OBS, band, **use)
    mag = lc.magnitude("flare_flux").value
    return mag, lc.luminosity.to_value(u.erg / u.s), outside_prior(model, use)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--binary-mass", type=float, default=142.0, help="remnant mass [Msun]")
    ap.add_argument("--z", type=float, default=0.438)
    ap.add_argument("--smbh-mass", type=float, nargs="+", default=[1e6, 1e7, 1e8], help="[Msun], one panel each")
    ap.add_argument("--radius-rg", type=float, default=3000.0)
    ap.add_argument("--kick", type=float, default=500.0, help="[km/s]")
    ap.add_argument("--eddington", type=float, default=None, help="default: each model's own")
    ap.add_argument("--band", default="g")
    ap.add_argument("--name", default="same_event", help="output file name")
    args = ap.parse_args()
    setup()

    figure(args, MODELS, f"{args.name}_{args.band}")
    figure(args, [TGW24_WINDOW["optical"] if m == "tgw24" else m for m in JETS], f"{args.name}_{args.band}_jets")


def figure(args, names, out):
    """Light curves of the series ``names`` (top: flare magnitude, bottom: bolometric luminosity)."""
    n = len(args.smbh_mass)
    fig, axes = plt.subplots(2, n, figsize=(2 * WIDTH, 0.75 * 2 * WIDTH), sharex=True, sharey="row",
                             squeeze=False, gridspec_kw=dict(hspace=0.06, wspace=0.06))
    t = T_OBS.to_value(u.day)
    for j, mbh in enumerate(args.smbh_mass):
        params = shared(args, mbh)
        ax_m, ax_l = axes[0, j], axes[1, j]
        silent = []
        for name in names:
            mag, lum, bad = light_curve(name, params, args.band)
            ls = "--" if bad else "-"
            if bad:
                print(f"M_SMBH = {mbh:.0e}: {name:9s} shared values outside its prior: {', '.join(bad)}")
            if np.isfinite(mag).any():
                print(f"M_SMBH = {mbh:.0e}: {name:9s} peak {args.band} = {np.nanmin(mag):5.1f} mag "
                      f"at {t[np.nanargmin(mag)]:.3g} d")
            else:
                print(f"M_SMBH = {mbh:.0e}: {name:9s} no {args.band}-band flare")
                silent.append(SERIES_LABELS.get(name) or LABELS[name])
            label = SERIES_LABELS.get(name) or LABELS[name] + (" (all comp.)" if name in ALL_COMPONENTS else "")
            color = COLORS[name.partition(":")[0]]
            ax_m.plot(t, mag, ls=ls, color=color, label=label)
            ax_l.plot(t, np.where(lum > 0, lum, np.nan), ls=ls, color=color)
        m5 = LSST_M5.get(args.band)
        if m5 is not None:
            ax_m.axhline(m5, color="0.5", lw=0.8, ls=":")
            ax_m.text(1.5e-2, m5 - 0.3, f"LSST {args.band} 5σ", fontsize=7, color="0.4", va="bottom")
        if silent:
            ax_m.text(0.97, 0.97, "No flare:\n" + "\n".join(silent), transform=ax_m.transAxes, fontsize=6.5,
                      ha="right", va="top", color="0.25", bbox=dict(fc="white", ec="0.8", lw=0.5, pad=2))
        ax_m.set_title(rf"$M_\mathrm{{SMBH}} = 10^{{{np.log10(mbh):.0f}}}\,M_\odot$", fontsize=9)
        ax_l.set(xscale="log", yscale="log", xlabel="Observer time since GW [d]", xticks=[1e-1, 1e1, 1e3])
    axes[0, 0].set(ylabel=rf"Flare ${args.band}$ [AB mag]", ylim=(30, 14))
    axes[1, 0].set(ylabel=r"Flare $L_\mathrm{bol}$ [erg s$^{-1}$]", ylim=(1e38, 1e50), xlim=(1e-2, 1e4))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3 if len(names) < 7 else 4, bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.text(0.5, 1.0, rf"$M_\mathrm{{BH}} = {args.binary_mass:g}\,M_\odot$, $z = {args.z:g}$, "
             rf"$R = {args.radius_rg:g}\,R_g$, $v_\mathrm{{kick}} = {args.kick:g}$ km s$^{{-1}}$, "
             + (rf"$\lambda_\mathrm{{Edd}} = {args.eddington:g}$" if args.eddington is not None
                else r"$\lambda_\mathrm{Edd}$ at model defaults"), ha="center", fontsize=8)
    save(fig, out)


if __name__ == "__main__":
    main()
