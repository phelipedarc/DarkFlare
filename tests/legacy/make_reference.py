"""Record the outputs of the original DarkFlare code for reference cases.

Run once (needs pagn for JRR25)::

    python tests/legacy/make_reference.py

Writes ``tests/data/legacy/<model>.npz``.  Each file holds, per case, the
time and magnitude arrays the original code returns, plus internal quantities
(temperature, radius, luminosity, time-scales) so the new ``legacy=True``
implementations can be checked step by step.  The original code is used
exactly as written, apart from the side-effect-free loading in ``loader.py``.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import astropy.units as u

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load, call  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "legacy"

Z_S231206CC = 0.2824626593813402     # value used throughout the original scripts
DL_S231206CC = 1467 * u.Mpc


def _record_calls(ns, name):
    """Wrap ns[name] so its positional arguments are recorded."""
    calls = []
    original = ns[name]

    def wrapper(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    ns[name] = wrapper
    return calls


def _flat(prefix, d):
    return {f"{prefix}__{k}": np.asarray(v, dtype=float) for k, v in d.items()}


# ---------------------------------------------------------------------------
def mck19():
    ns = load("MCK19/grid_generator_MCK19.py")
    cases = [dict(v_kick=200, M_smbh=1e8, M_bh=100, r_bh=1000),
             dict(v_kick=500, M_smbh=1e7, M_bh=60, r_bh=5000)]
    out = {}
    for i, cs in enumerate(cases):
        v = cs["v_kick"] * u.km / u.s
        M, m = cs["M_smbh"] * u.Msun, cs["M_bh"] * u.Msun
        g, r, ii, t = call(ns, "light_curve_hotspot_McKernan_2019", v, M, m, cs["r_bh"], 1e-10,
                           DL_S231206CC, Z_S231206CC)
        r_hot = call(ns, "radius_bounding_gas", M, m, cs["r_bh"], v)          # in R_g
        rg = (ns["G"] * M / ns["c"] ** 2).to(u.cm)
        out.update(_flat(f"case{i}", dict(
            time_day=t, absmag_g=g, absmag_r=r, absmag_i=ii,
            T_flare_K=call(ns, "temperature_flare", v).to_value(u.K),
            r_hotspot_cm=(r_hot * rg).to_value(u.cm),
            t_ram_day=call(ns, "t_ram", r_hot, v, m).to_value(u.day),
            duration_day=call(ns, "duration_flare", v, M, m, cs["r_bh"]).to_value(u.day),
            T_agn_K=call(ns, "temperature_unperturbed_agndisk", M, 0.05, cs["r_bh"]).to_value(u.K),
            **{k: float(val) for k, val in cs.items()})))
    out["meta__z"] = Z_S231206CC
    out["meta__dl_mpc"] = DL_S231206CC.value
    return out


def tgw24():
    ns = load("tagawa24/TGW24_Model.py")
    cases = [dict(M_smbh=1e8, Mdot_smbh=0.1, R_bh=0.01, m_bh=100, theta0=0.2),
             dict(M_smbh=1e7, Mdot_smbh=0.05, R_bh=0.1, m_bh=60, theta0=0.2)]
    out = {}
    for i, cs in enumerate(cases):
        t, g, r, uband = call(ns, "lightcurve_tgw24_model", **cs)
        M = cs["M_smbh"] * u.Msun
        Mdot = cs["Mdot_smbh"] * (1.39e18 * cs["M_smbh"] * u.g / u.s).to(u.Msun / u.yr)
        T, ts, L, tpl, tsph, tdiff, tbr = call(ns, "temperature_bb", cs["R_bh"] * u.pc,
                                               cs["m_bh"] * u.Msun, M, Mdot, cs["theta0"])
        H = call(ns, "Hagn_SS", M, Mdot, cs["R_bh"] * u.pc).to(u.cm)
        rho = call(ns, "rhoagn_SS", M, Mdot, cs["R_bh"] * u.pc)
        vej = call(ns, "vej", H, rho, cs["R_bh"] * u.pc, cs["m_bh"] * u.Msun, M, cs["theta0"])
        out.update(_flat(f"case{i}", dict(
            time_day=t, appmag_g=g, appmag_r=r, appmag_labelled_i_is_u=uband,
            T_time_s=ts, T_K=T, L_erg_s=L, t_pl_s=tpl, t_sph_s=tsph, t_diff_s=tdiff, t_break_s=tbr,
            H_cm=H.value, rho_cgs=rho.to_value(u.g / u.cm**3), v_ej_cm_s=vej.to_value(u.cm / u.s),
            **{k: float(val) for k, val in cs.items()})))
    out["meta__z"] = Z_S231206CC
    out["meta__dl_mpc"] = DL_S231206CC.value
    return out


def jrr24():
    ns = load("JRR24/S231206cc_JUAN_onecocoon_model.py")
    # both satisfy the cocoon condition H > f_beta R_HL (JRR24 eq. 4)
    cases = [dict(M_SMBHs0=1e8, M_BBHs0=100, zrs0=Z_S231206CC, fas0=10000, vks0=300, th_k_deg=3, th_0_deg=15),
             dict(M_SMBHs0=1e7, M_BBHs0=60, zrs0=Z_S231206CC, fas0=30000, vks0=400, th_k_deg=5, th_0_deg=15)]
    out = {}
    for i, cs in enumerate(cases):
        rec = _record_calls(ns, "SphCloudDiff")
        t, g, r, ii = call(ns, "lightcurve_dustextinction_juanPUBLISHED", **cs)
        teff = [a[0] for a in rec]
        rad = [a[1] for a in rec]
        out.update(_flat(f"case{i}", dict(
            time_day=np.asarray(t, float), appmag_g=g, appmag_r=r, appmag_i=ii,
            flare_Teff_K=teff, flare_R_cm=rad, **{k: float(v) for k, v in cs.items()})))
        ns = load("JRR24/S231206cc_JUAN_onecocoon_model.py")       # fresh namespace per case
    return out


def jrr25():
    ns = load("JRR25/JRR_II_model_functions_darc.py")
    from astropy.cosmology import WMAP9, z_at_value
    dl = 526 * u.Mpc                                 # S240413p, as in teglon_lc_JRR_II
    z = z_at_value(WMAP9.luminosity_distance, dl).value
    Msun, Km, Mpc = ns["Msun"], ns["Km"], ns["Mpc"]
    # all satisfy R_HL < H and tan(th_k) r_cav/H + sin(th_k) R_HL/H < 1; case 3 does not (no flare)
    cases = [dict(M_SMBH=1e8, M_BBH=100, fa=3000, vk=300, th_k=5, th_w=45, sense=1),
             dict(M_SMBH=1e8, M_BBH=100, fa=3000, vk=300, th_k=5, th_w=45, sense=-1),
             dict(M_SMBH=1e7, M_BBH=60, fa=10000, vk=400, th_k=15, th_w=45, sense=1),
             dict(M_SMBH=1e8, M_BBH=100, fa=1000, vk=200, th_k=5, th_w=45, sense=1)]
    out = {}
    for i, cs in enumerate(cases):
        params = {"MS": [cs["M_SMBH"] * Msun], "vk": [cs["vk"] * Km], "fa": [cs["fa"]],
                  "eta_w": [0.05], "eta_a": [0.1], "M_BBH": [cs["M_BBH"] * Msun],
                  "cp": [[z, dl.value * Mpc]], "dotm": [0.05], "thkD": [cs["th_k"]], "thwD": [cs["th_w"]]}
        rec = _record_calls(ns, "SphCloudDiff")
        tc, cv = call(ns, "CalcFluxes_SGcalc", cs["sense"], ns["nu_int"], params, "SG03")
        t, g, r, ii = call(ns, "FluxtoMag", params, tc, cv)
        out.update(_flat(f"case{i}", dict(
            time_day=t["0 0 0"], appmag_g=g["0 0 0"], appmag_r=r["0 0 0"], appmag_i=ii["0 0 0"],
            flare_Teff_K=[a[0] for a in rec], flare_R_cm=[a[1] for a in rec],
            z=z, dl_mpc=dl.value, **{k: float(v) for k, v in cs.items()})))
        ns = load("JRR25/JRR_II_model_functions_darc.py")
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    which = sys.argv[1:] or ["mck19", "tgw24", "jrr24", "jrr25"]
    for name in which:
        try:
            data = globals()[name]()
        except Exception as exc:
            print(f"{name}: FAILED: {type(exc).__name__}: {exc}")
            continue
        np.savez_compressed(OUT / f"{name}.npz", **data)
        print(f"{name}: saved {len(data)} arrays to {OUT / (name + '.npz')}")
