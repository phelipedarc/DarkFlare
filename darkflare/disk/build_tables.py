"""Build :class:`~darkflare.disk.tables.DiskTable` files with ``pagn``.

Only needed to (re)generate the tables shipped in ``darkflare/data``; reading
them does not need ``pagn``.  Run as a script to rebuild the default table::

    python -m darkflare.disk.build_tables

Sirko & Goodman (2003) disks are solved with ``pagn.Sirko.SirkoAGN`` using
the settings of the JRR25 code (alpha = 0.01, X = 0.7, b = 0, combined
opacities, eps = 0.1).  The solution at a given radius does not depend on the
outer edge (checked in the tests), so one wide solution per (M, lambda_Edd) is
stored and any outer-edge rule is applied by the model that uses it.

Interpolation accuracy (default grid, 0.125 dex in M and lambda_Edd): see
``tests/test_disk.py``.  SG03 disks have sharp features (opacity bumps, the
radiation-pressure inner zone, the Q = 1 star-formation boundary) whose radius
moves with M and lambda_Edd; within narrow radial bands around them the
trilinear interpolation can be off by a few tenths of a dex.  When M and
lambda_Edd are fixed, solve once with :func:`solve_sirko_goodman` instead.
"""

import contextlib
import io
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .tables import DiskTable

# pagn calls plt.show() when its root finder fails; with an interactive
# backend that blocks forever.  Force a non-interactive backend.
os.environ.setdefault("MPLBACKEND", "Agg")

_FAIL_MARKERS = ("No no star formation regime solution found",
                 "No star formation regime solution found")

DEFAULT_LOG10_MASS = np.arange(5.0, 10.5 + 1e-9, 0.125)
DEFAULT_LOG10_LEDD = np.arange(-2.0, 0.0 + 1e-9, 0.125)
DEFAULT_LOG10_R = np.linspace(1.0, 7.5, 326)    # 10 R_g to ~1 pc at 1e6 Msun
DEFAULT_RMAX_RG = 3e7
DEFAULT_SG03_FILE = "disk_sirko_goodman03_alpha0.01.npz"


def solve_sirko_goodman(mass_msun, ledd, alpha=0.01, X=0.7, b=0, eps=0.1,
                        opacity="combined", rmax_rg=None, n_points=1e4):
    """Solve one Sirko & Goodman disk.

    Returns a dict of cgs arrays over R, plus ``"failed_at_r"``: the radius
    (in R_g) where pagn's root finder gave up, or NaN if it solved the whole
    disk.  Radii beyond a failure are left at zero by pagn and become NaN in
    the table.
    """
    import matplotlib
    matplotlib.use("Agg")
    import pagn.constants as ct
    from pagn import Sirko

    M = mass_msun * ct.MSun
    log = io.StringIO()
    with contextlib.redirect_stdout(log), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = Sirko.SirkoAGN(Mbh=M, le=ledd, alpha=alpha, X=X, b=b, eps=eps, opacity=opacity)
        if rmax_rg is not None:
            sk.Rmax = rmax_rg * ct.G * M / ct.c**2
        sk.solve_disk(N=n_points)
    rg = ct.G * M / ct.c**2
    failed = any(m in log.getvalue() for m in _FAIL_MARKERS)
    return {
        "failed_at_r": float(sk.R[sk.i] / rg) if failed else np.nan,
        "r": np.asarray(sk.R) / rg,
        "H": np.asarray(sk.h) * 1e2,            # m -> cm
        "rho": np.asarray(sk.rho) * 1e-3,       # kg/m^3 -> g/cm^3
        "cs": np.asarray(sk.cs) * 1e2,          # m/s -> cm/s
        "T": np.asarray(sk.T),
        "Teff": np.asarray(sk.Teff4) ** 0.25,
        "tau": np.asarray(sk.tauV),
    }


def _resample(sol, log10_r):
    lr = np.log10(sol["r"])
    order = np.argsort(lr)
    lr = lr[order]
    out = {}
    for name, v in sol.items():
        if name in ("r", "failed_at_r"):
            continue
        v = np.asarray(v, float)[order]
        with np.errstate(divide="ignore", invalid="ignore"):
            lv = np.log10(v)
        good = np.isfinite(lv)
        res = np.interp(log10_r, lr[good], lv[good], left=np.nan, right=np.nan)
        out[name] = res
    return out


def _solve_node(args):
    (i, j, lm, ll), kwargs, log10_r = args
    sol = solve_sirko_goodman(10**lm, 10**ll, **kwargs)
    return i, j, lm, ll, _resample(sol, log10_r), sol["failed_at_r"]


def build_sirko_goodman_table(log10_mass=DEFAULT_LOG10_MASS, log10_ledd=DEFAULT_LOG10_LEDD,
                              log10_r=DEFAULT_LOG10_R, alpha=0.01, X=0.7, b=0, eps=0.1,
                              opacity="combined", rmax_rg=DEFAULT_RMAX_RG, workers=None, progress=True):
    """Solve SG03 disks on a (M, lambda_Edd) grid (in parallel) and return a DiskTable.

    Nodes where pagn failed part-way keep the solved radii; the rest is NaN.
    They are listed in ``table.meta["failed_nodes"]``.
    """
    import pagn

    shape = (len(log10_mass), len(log10_ledd), len(log10_r))
    kwargs = dict(alpha=alpha, X=X, b=b, eps=eps, opacity=opacity, rmax_rg=rmax_rg)
    jobs = [((i, j, lm, ll), kwargs, np.asarray(log10_r))
            for i, lm in enumerate(log10_mass) for j, ll in enumerate(log10_ledd)]
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    values, failed = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (i, j, lm, ll, res, fail_r) in enumerate(pool.map(_solve_node, jobs), 1):
            for name, v in res.items():
                values.setdefault(name, np.full(shape, np.nan))[i, j] = v
            if np.isfinite(fail_r):
                failed.append(f"logM={lm:.2f},logL={ll:.2f},r={fail_r:.4g}")
            if progress:
                status = f"FAILED at r = {fail_r:.3g} R_g" if np.isfinite(fail_r) else "ok"
                print(f"[{n}/{len(jobs)}] SG03 log M = {lm:5.2f}  log lambda = {ll:5.2f}  {status}",
                      flush=True)
    meta = {"model": "Sirko & Goodman (2003) via pagn", "pagn_version": pagn.__version__,
            "alpha": alpha, "X": X, "b": b, "eps": eps, "opacity": opacity, "rmax_rg": rmax_rg,
            "radius_unit": "R_g = G M / c^2", "failed_nodes": ";".join(failed)}
    return DiskTable(np.asarray(log10_mass), np.asarray(log10_ledd), np.asarray(log10_r), values, meta)


if __name__ == "__main__":
    from .tables import DATA_DIR

    DATA_DIR.mkdir(exist_ok=True)
    table = build_sirko_goodman_table()
    print("saved", table.save(DATA_DIR / DEFAULT_SG03_FILE))
