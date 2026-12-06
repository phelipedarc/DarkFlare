"""Delay of the flare peak after the merger versus its duration, for every model.

The multi-messenger time window: when, after the GW trigger, each model
peaks and for how long it stays above half its peak.  Same prior draws and
definitions as ``phase_space.py`` (rest-frame days; t_1/2 = time above half
the peak flux; multiply by 1 + z for the observer frame).  ``delays_<band>``
shows all models; ``delays_<band>_jets`` the jet models alone, with each ma24
component separately and tgw24 by its shock-cooling window.

    python examples/delays.py [--band g] [--n 300]
"""

import argparse

import numpy as np

from common import MODELS, setup
from phase_space import JET_SERIES, phase_space, plot_delays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", default="g", help="LSST letter, speclite name or 'bol' (default g)")
    ap.add_argument("--n", type=int, default=300, help="prior draws per model")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    setup()
    rng = np.random.default_rng(args.seed)
    points = {}
    for name in MODELS + tuple(s for s in JET_SERIES if ":" in s and s != "ma24:outflow"):
        points[name] = pts = phase_space(name, args.band, args.n, rng)
        print(f"{name:17s} median t_peak {np.median(pts[:, 2]):9.3g} d, t_1/2 {np.median(pts[:, 0]):9.3g} d")
    points["ma24:outflow"] = points["ma24"]
    plot_delays({k: points[k] for k in MODELS}, args.band)
    plot_delays({k: points[k] for k in JET_SERIES}, args.band, suffix="_jets")


if __name__ == "__main__":
    main()
