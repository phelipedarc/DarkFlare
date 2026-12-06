"""Wind-blown bubbles.

* Weaver et al. (1977) energy-conserving bubble, R = (250 / 308 pi)^{1/5}
  (L t^3 / rho)^{1/5} (Rodriguez-Ramirez et al. 2025 eq. 26).
* Thin-shell forward/reverse-shock model of an outflow ploughing through the
  Gaussian disk (Weaver et al. 1977; Faucher-Giguere & Quataert 2012; Wang et
  al. 2019; Ma et al. 2024 eqs. 4-11), integrated to shock breakout.
"""

import numpy as np

from ..backend import NUMPY
from ..constants import C_CGS, G_CGS
from . import vertical

WEAVER_COEFF = (250.0 / (308.0 * np.pi)) ** 0.2        # 0.763
R_START = 0.5           # thin-shell start at most this many H from the BH ...
V_START_MAX = 0.5       # ... and at most this fraction of v_w (end of free expansion)
V_MAX = 0.99            # shell velocity cap, units of c


def weaver_radius(L, rho, t):
    """R(t) = (250/308 pi)^{1/5} (L t^3 / rho)^{1/5} (Weaver et al. 1977)."""
    return WEAVER_COEFF * (L * t**3 / rho) ** 0.2


def weaver_time(R, L, rho):
    """Time for the Weaver bubble to reach R: t = (R^5 rho / ((250/308 pi) L))^{1/3}."""
    return (R**5 * rho / (WEAVER_COEFF**5 * L)) ** (1.0 / 3.0)


def reverse_shock_ratio(v_s, v_w, xp=NUMPY, n_iter=12):
    """x = R_rs / R_s at the instantaneous equilibrium of Ma et al. (2024) eq. 6.

    Eq. 6, v_rs = (4/3)(R_s/R_rs)^2 v_s - v_w/3, relaxes on R_rs / v_w, much shorter
    than the expansion time; following it means d(R_rs/R_s)/dt = 0, i.e. v_rs = x v_s:
    v_s x^3 + (v_w/3) x^2 - (4/3) v_s = 0.  Newton from x = (4 v_s / v_w)^{1/2}."""
    v = xp.maximum(v_s, 1e-30)
    x = xp.minimum(xp.sqrt(4.0 * v / v_w), 0.999)
    for _ in range(n_iter):
        f = v * x**3 + v_w * x**2 / 3.0 - 4.0 * v / 3.0
        fp = 3.0 * v * x**2 + 2.0 * v_w * x / 3.0
        x = xp.clip(x - f / fp, 1e-8, 0.99)
    return x


def thin_shell_breakout(L_w, v_w, M_bh, rho0, H, cs, kappa, xp=NUMPY, n_steps=700):
    """Forward shock of an isotropic outflow from a BH at the disk mid-plane, to breakout.

    State (R_s, v_s, E_in, E_th) integrated with RK4 in ln t (Ma et al. 2024)::

        eq. 4       d(M_s v_s)/dt = 4 pi R_s^2 (P_in - P_disk) - G M_tot M_s / R_s^2,
                    M_s = M(<R_s) (eq. 8), M_tot = M_bh + M_s/2 (eq. 9), P_disk = rho c_s^2
        eq. 5       dE_in/dt = (1/2) Mdot_w (1 - v_rs/v_w) [v_w^2 - ((R_s/R_rs)^2 v_s)^2]
                    - 4 pi R_s^2 P_in v_s,  Mdot_w = 2 L_w / v_w^2
        eq. 6       reverse shock at its instantaneous equilibrium (reverse_shock_ratio)
        eq. 7       E_in = 2 pi P_in (R_s^3 - R_rs^3)
        eqs. 10-11  dE_th/dt = (9/8) pi R_s^2 (4 rho) v_s^3

    The printed eq. 5 lacks the square on the last velocity; it is restored here.

    Initial state: the Weaver bubble when its shell moves at v_w / 10 (swept mass >> wind
    mass), moved earlier to R = R_START H if that is further out, so the integration starts
    inside the disk, but never before the shell slows to V_START_MAX v_w.  Breakout (eq. 16
    and §3): first time the optical depth above the shock drops to c / v_s.  If that already
    holds at the start, the thin-shell picture (swept mass >> wind mass) never applies and
    no breakout is returned (``ok`` False).  The state is frozen after breakout; the shell,
    driven by the wind's pressure, is not faster than the wind (v_s <= v_w).  Returns a dict with t_bo, R_bo, v_bo, E_th (= E_th(t_bo)), ``ok`` (a
    breakout was found) and the trajectory (t, R, v).
    """
    mdot_w = 2.0 * L_w / v_w**2
    # Weaver: v = 0.6 R / t = 0.6 * 0.763 (L/rho)^{1/5} t^{-2/5}
    t_at_v = lambda v: (0.6 * WEAVER_COEFF * (L_w / rho0) ** 0.2 / v) ** 2.5
    t0 = xp.minimum(t_at_v(0.1 * v_w), weaver_time(R_START * H, L_w, rho0))
    t0 = xp.maximum(t0, t_at_v(V_START_MAX * v_w))
    R_init = weaver_radius(L_w, rho0, t0)
    t_end = xp.maximum(30.0 * weaver_time(8.0 * H, L_w, rho0), 100.0 * t0)
    u = xp.linspace(0.0, 1.0, n_steps + 1) * xp.log(t_end / t0) + xp.log(t0)
    du = u[1] - u[0]
    log_c = np.log(C_CGS)

    def past_breakout(R, v):
        return vertical.log_optical_depth_above(R, kappa, rho0, H, xp) - (log_c - xp.log(v)) < 0.0

    def rhs(uu, y):
        R, v, E, Eth = y
        t = xp.exp(uu)
        rho = vertical.density(R, rho0, H, xp)
        Ms = vertical.enclosed_mass(R, rho0, H, xp)
        dM = 4.0 * np.pi * R**2 * rho * v
        x = reverse_shock_ratio(v, v_w, xp)
        P_in = E / (2.0 * np.pi * R**3 * (1.0 - x**3))
        dv = (4.0 * np.pi * R**2 * (P_in - rho * cs**2) - G_CGS * (M_bh + 0.5 * Ms) * Ms / R**2 - v * dM) / Ms
        v2 = v / x**2
        dE = 0.5 * mdot_w * (1.0 - x * v / v_w) * (v_w**2 - v2**2) - 4.0 * np.pi * R**2 * P_in * v
        dEth = 4.5 * np.pi * R**2 * rho * v**3
        return tuple(t * d for d in (v, dv, dE, dEth))

    def step(y, uu):
        # after breakout the step is zero: the state (and its derivatives) stays finite
        h = xp.where(past_breakout(y[0], y[1]), 0.0, du)
        k1 = rhs(uu, y)
        k2 = rhs(uu + 0.5 * h, tuple(a + 0.5 * h * b for a, b in zip(y, k1)))
        k3 = rhs(uu + 0.5 * h, tuple(a + 0.5 * h * b for a, b in zip(y, k2)))
        k4 = rhs(uu + h, tuple(a + h * b for a, b in zip(y, k3)))
        y_new = tuple(a + h / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(y, k1, k2, k3, k4))
        y_new = (xp.maximum(y_new[0], y[0]), xp.clip(y_new[1], 1.0, xp.minimum(V_MAX * C_CGS, v_w)), xp.maximum(y_new[2], 0.0),
                 xp.maximum(y_new[3], y[3]))
        return y_new, y_new

    R0 = R_init
    v0 = 0.6 * R0 / t0
    E0 = 5.0 / 11.0 * L_w * t0
    Eth0 = 4.5 * np.pi * R0**2 * rho0 * v0**3 * t0
    y0 = (R0, v0, E0, Eth0)
    _, traj = xp.scan(step, y0, u[:-1])
    R = xp.concatenate([xp.atleast_1d(R0), traj[0]])
    v = xp.concatenate([xp.atleast_1d(v0), traj[1]])
    Eth = xp.concatenate([xp.atleast_1d(Eth0), traj[3]])

    # breakout: ln tau(R_s) = ln(c / v_s); i = 0 means the start is already past it
    g = vertical.log_optical_depth_above(R, kappa, rho0, H, xp) - (log_c - xp.log(v))
    below = g < 0.0
    i = xp.argmax(below)
    ok = xp.any(below) & (i > 0)
    i = xp.maximum(i, 1)
    g0, g1 = g[i - 1], g[i]
    w = xp.where(ok, xp.clip(g0 / xp.where(ok, g0 - g1, 1.0), 0.0, 1.0), 0.0)
    interp = lambda a: a[i - 1] + w * (a[i] - a[i - 1])
    return {"ok": ok, "t_bo": xp.exp(interp(u)), "R_bo": interp(R), "v_bo": interp(v), "E_th": interp(Eth),
            "t": xp.exp(u), "R": R, "v": v}
