"""Array backends.

Every model kernel is written once against a small backend object ``xp``
(array namespace plus ``erf``) so the same code runs with NumPy and, traced
and jitted, with JAX.  Kernels must therefore avoid Python branching on array
values: use ``xp.where``.
"""

from dataclasses import dataclass
from types import ModuleType
from typing import Callable

import numpy as np
import scipy.special


@dataclass(frozen=True)
class Backend:
    np: ModuleType
    erf: Callable
    erfc: Callable
    name: str

    def __getattr__(self, item):          # xp.exp, xp.where, ... -> array namespace
        return getattr(self.np, item)

    def safe_sqrt(self, x):
        """sqrt(x) for x > 0, else 0, with a finite derivative everywhere."""
        pos = x > 0
        return self.np.where(pos, self.np.sqrt(self.np.where(pos, x, 1.0)), 0.0)

    def scan(self, f, init, xs):
        """``lax.scan`` semantics: ``carry, y = f(carry, x)`` over the leading axis of
        ``xs``; returns ``(carry, stacked ys)``.  A Python loop for NumPy."""
        if self.name == "jax":
            import jax
            return jax.lax.scan(f, init, xs)
        carry, ys = init, []
        for x in xs:
            carry, y = f(carry, x)
            ys.append(y)
        stacked = tuple(np.stack(c) for c in zip(*ys)) if isinstance(ys[0], tuple) else np.stack(ys)
        return carry, stacked

    def stop_gradient(self, x):
        """``x`` with no derivative (JAX); identity for NumPy.  Used before a
        Newton step that polishes a bisection root, so the root's derivative
        comes from the implicit-function theorem."""
        if self.name == "jax":
            import jax
            return jax.lax.stop_gradient(x)
        return x


NUMPY = Backend(np, scipy.special.erf, scipy.special.erfc, "numpy")

_JAX = None


def jax_backend():
    """JAX backend with float64 enabled."""
    global _JAX
    if _JAX is None:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import jax.scipy.special as jsp
        _JAX = Backend(jnp, jsp.erf, jsp.erfc, "jax")
    return _JAX
