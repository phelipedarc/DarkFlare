"""Jet head and cocoon in a uniform medium (Bromberg et al. 2011; Chen & Dai 2024 §3.2).

Collimated (Newtonian-head) regime.  ``A`` is the order-unity coefficient of the
collimation parameter: Chen & Dai (2024) eq. 10 use A = 1; Rodriguez-Ramirez
et al. (2024) eq. 14 use A = 0.7.
"""

import numpy as np

from ..backend import NUMPY
from ..constants import C_CGS


def collimation_parameter(L_j, rho, t, theta0, A=1.0):
    """L-tilde = A (L_j / (rho t^2 theta0^4 c^5))^{2/5} (Bromberg et al. 2011; Chen & Dai 2024 eq. 10)."""
    return A * (L_j / (rho * t**2 * theta0**4 * C_CGS**5)) ** 0.4


def head_velocity(L_tilde, beta_j=1.0):
    """beta_h = beta_j / (1 + L-tilde^{-1/2}) (Bromberg et al. 2011; Chen & Dai 2024 eq. 6;
    Rodriguez-Ramirez et al. 2024 eq. 12; Ma et al. 2024 eq. 13, which prints 1 + L-tilde)."""
    return beta_j / (1.0 + L_tilde**-0.5)


def head_height(t, B, xp=NUMPY):
    """z_H = c int_0^t beta_h dt for L-tilde = B t^{-4/5} (closed form;
    Rodriguez-Ramirez et al. 2024 eqs. 11-12).  B = A (L_j / rho theta0^4 c^5)^{2/5}."""
    x = (xp.maximum(t, 1e-300) ** 0.4 / B**0.5) ** 0.5
    small = x < 1e-2
    xs = xp.where(small, 1.0, x)
    g = xp.where(small, x**5 / 5.0 - x**7 / 7.0, xs**3 / 3.0 - xs + xp.arctan(xs))
    return 5.0 * C_CGS * B**1.25 * g


def cocoon_radius(t, B, theta0):
    """r_c = c int_0^t beta_c dt with beta_c = (theta0/2) L-tilde^{1/2}
    (Bromberg et al. 2011; Rodriguez-Ramirez et al. 2024 eqs. 11, 13)."""
    return C_CGS * theta0 / 2.0 * B**0.5 * (5.0 / 3.0) * t**0.6


def cocoon_pressure(L_j, beta_h, rho, t, xp=NUMPY):
    """Radiation-dominated cocoon pressure P_c = L_j (1 - beta_h) / (3 pi c^3 beta_h beta_c^2 t^2)
    with beta_c = (P_c / rho c^2)^{1/2}, solved for P_c (Chen & Dai 2024 eq. 8)."""
    return xp.sqrt(L_j * (1.0 - beta_h) * rho / (3.0 * np.pi * C_CGS * beta_h * t**2))


def cocoon_velocity(P_c, rho, xp=NUMPY):
    """beta_c = (P_c / rho c^2)^{1/2} (Chen & Dai 2024 §3.2)."""
    return xp.sqrt(P_c / (rho * C_CGS**2))


def jet_cross_section(L_j, theta0, P_c):
    """Sigma_j = L_j theta0^2 / (4 c P_c) (Chen & Dai 2024 eq. 9)."""
    return L_j * theta0**2 / (4.0 * C_CGS * P_c)


def kink_stability(L_j, rho, path, theta0, xp=NUMPY):
    """Lambda = 20 (2 pi / 9)^{1/2} (L_j / (rho path^2 gamma_j^2 c^3))^{1/6}, gamma_j = 1/theta0;
    the jet is kink-stable for Lambda > 2 (Bromberg & Tchekhovskoy 2016; Chen & Dai 2024 eq. 32)."""
    return 20.0 * np.sqrt(2.0 * np.pi / 9.0) * (L_j * theta0**2 / (rho * path**2 * C_CGS**3)) ** (1.0 / 6.0)


def jet_breakout(L_j, rho, H, theta0, kappa, A=1.0, beta_j=1.0, xp=NUMPY, n_iter=90):
    """Jet propagation to breakout through a uniform layer of thickness H (Chen & Dai 2024
    eqs. 6-15).  Breakout when the head is d_bre = 1/(kappa rho beta_h) below the surface
    (eq. 11): beta_h(t) c t + d_bre(t) = H, solved by bisection in ln t plus a Newton step.

    Returns a dict of cgs floats: t_bre, beta_h, L_tilde, d_bre, P_c, beta_c, Sigma_j,
    E_c (eq. 12), V_c (eq. 13), L_h (eq. 14), t_h (eq. 15), Lambda (eq. 32) and ``ok``
    (False when the layer is optically thin, kappa rho H < 1).
    """
    ok = kappa * rho * H > 1.0

    def beta(t):
        return head_velocity(collimation_parameter(L_j, rho, t, theta0, A), beta_j)

    def excess(t):
        b = beta(t)
        return b * C_CGS * t + 1.0 / (kappa * rho * b) - H

    lo = xp.log(1e-6 + 0.0 * H)
    hi = xp.log(1e15 + 0.0 * H)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        up = excess(xp.exp(mid)) > 0
        lo, hi = xp.where(up, lo, mid), xp.where(up, mid, hi)
    t = xp.stop_gradient(xp.exp(0.5 * (lo + hi)))
    dt = 1e-6 * t
    t = t - excess(t) * 2.0 * dt / (excess(t + dt) - excess(t - dt))     # implicit-function derivative
    b = beta(t)
    Lt = collimation_parameter(L_j, rho, t, theta0, A)
    P_c = cocoon_pressure(L_j, b, rho, t, xp)
    beta_c = cocoon_velocity(P_c, rho, xp)
    sigma = jet_cross_section(L_j, theta0, P_c)
    d_bre = 1.0 / (kappa * rho * b)
    return {"ok": ok, "t_bre": t, "beta_h": b, "L_tilde": Lt, "d_bre": d_bre, "P_c": P_c,
            "beta_c": beta_c, "Sigma_j": sigma,
            "E_c": L_j * t * (1.0 - b),                                       # eq. 12
            "V_c": np.pi * b * beta_c**2 * C_CGS**3 * t**3,                   # eq. 13
            "L_h": sigma * rho * b**3 * C_CGS**3,                             # eq. 14 (= L_j beta^3 / L-tilde)
            "t_h": 1.0 / (kappa * rho * b**2 * C_CGS),                        # eq. 15
            "Lambda": kink_stability(L_j, rho, H - d_bre, theta0, xp)}


def cocoon_energy_integral(L_j, rho, theta0, t_end, A=1.0, beta_j=1.0, xp=NUMPY, n=96):
    """int_0^t L_j (1 - beta_h) dt, the energy the jet head passes to the cocoon before t
    (Ma et al. 2024 eq. 15 is half of this per cocoon component; Chen & Dai 2024 eq. 12
    approximates it as L_j t (1 - beta_h(t))).  Trapezoid in ln t."""
    u = xp.linspace(np.log(1e-8), 0.0, n)                     # t / t_end from 1e-8 to 1
    t = t_end * xp.exp(u)
    f = L_j * (1.0 - head_velocity(collimation_parameter(L_j, rho, t, theta0, A), beta_j)) * t
    du = u[1] - u[0]
    return du * (xp.sum(f) - 0.5 * (f[0] + f[-1]))
