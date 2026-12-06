"""Time one light curve per model: NumPy and JAX, on whichever device JAX finds.

One LSST-like cadence (one year, ugrizy) is evaluated with
``model.evaluate`` (Quantity interface), ``model.compile`` with the NumPy
backend, and ``model.compile(backend="jax")`` for single calls and for a
batch of parameter vectors with ``jax.vmap``.  JAX uses the GPU when a CUDA
build of jaxlib is installed (Linux or WSL2); force the CPU with
``JAX_PLATFORMS=cpu``.

    python examples/benchmark.py              # all models, batch of 1000
    python examples/benchmark.py --batch 4096 --models tgw24 ma24
"""

import argparse
import time

import numpy as np
import astropy.units as u

import darkflare
from darkflare.simulate import lsst_cadence

from common import sampled, theta_matrix


def best(fn, repeat, number=1):
    """Smallest wall time of ``repeat`` runs of ``number`` calls, per call [s]."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(number):
            fn()
        times.append((time.perf_counter() - start) / number)
    return min(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="*", default=darkflare.available_models())
    ap.add_argument("--batch", type=int, default=1000, help="parameter vectors per vmap call")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import jax
    t, band = lsst_cadence(365 * u.day, seed=args.seed)
    dev = jax.devices()[0]
    print(f"{len(t)} points over one year; JAX {jax.__version__} on {dev.platform.upper()} ({dev.device_kind})")
    print(f"{'model':9s} {'evaluate':>10s} {'NumPy':>10s} {'JAX':>10s} {'JAX 1st':>9s} {'vmap/curve':>11s}")
    rng = np.random.default_rng(args.seed)
    for name in args.models:
        model = darkflare.get_model(name)
        b = "swift-xrt" if name in darkflare.available_models("xray") else band
        t_eval = best(lambda: model.evaluate(t, b, redshift=0.1), 5)
        f_np = model.compile(t, b)
        theta0 = f_np.theta(redshift=0.1)
        t_np = best(lambda: f_np(theta0), 5, 3)
        line = f"{name:9s} {t_eval * 1e3:8.2f}ms {t_np * 1e3:8.2f}ms"
        if model.supports_jax:
            f_jx = model.compile(t, b, backend="jax")
            start = time.perf_counter(); f_jx.jitted(theta0).block_until_ready(); first = time.perf_counter() - start
            t_jx = best(lambda: f_jx.jitted(theta0).block_until_ready(), 5, 20)
            free = sampled(model)
            thetas = theta_matrix(model, free, rng.uniform(size=(args.batch, len(free))), redshift=0.1)
            batch = jax.jit(jax.vmap(f_jx.jitted))
            batch(thetas).block_until_ready()
            t_b = best(lambda: batch(thetas).block_until_ready(), 3) / args.batch
            line += f" {t_jx * 1e3:8.2f}ms {first:8.1f}s {t_b * 1e6:9.1f}µs"
        print(line, flush=True)
    print("evaluate: Quantity interface; NumPy/JAX: compiled f(theta), one curve per call; "
          "JAX 1st: first call (tracing and compilation); vmap/curve: batched, per curve.")


if __name__ == "__main__":
    main()
