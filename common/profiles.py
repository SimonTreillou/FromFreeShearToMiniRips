"""Base-flow profiles U(z) on -h < z < 0, as callables returning (U, U'').

tanh      free shear layer, step 1:  U = U0 tanh((z - z0)/delta)
undertow  step 1b, steady solution of nu_t U'' = const with an onshore surface
          stress (U'(0) > 0), free-slip bed (U'(-h) = 0) and zero net flux:
            U = Us * (3/2) [ (z/h)^2 + 2 (z/h) + 2/3 ]
          U(0) = Us (onshore), U(-h) = -Us/2 (offshore). U'' > 0 everywhere:
          no inflection point, so Rayleigh-stable (no inviscid modal instability).
undertow_bl  step 1b variant: parabola times a bed layer of thickness delta_b,
            U = Upar(z) * (1 - exp(-((z + h)/delta_b)^2)) - mean
          so U(-h) = 0 and U'(-h) = 0 (consistent with CROCO free slip), with an
          offshore jet just above the bed and an inflection point there.
          A kinematic stand-in for the bottom boundary layer, not a solution
          of the momentum equations.
U'' of undertow_bl is computed by finite differences on a fine grid.
"""
import numpy as np


def tanh_profile(U0, delta, z0):
    def f(z):
        t = np.tanh((z - z0) / delta)
        return U0 * t, U0 * (-2.0 * t * (1.0 - t**2)) / delta**2
    return f


def undertow(Us, h):
    def f(z):
        s = z / h
        return 1.5 * Us * (s**2 + 2 * s + 2.0 / 3.0), np.full_like(z, 3.0 * Us / h**2)
    return f


def undertow_bl(Us, h, delta_b, nfine=4001):
    zf = np.linspace(-h, 0.0, nfine)
    s = zf / h
    u = 1.5 * Us * (s**2 + 2 * s + 2.0 / 3.0) * (1.0 - np.exp(-((zf + h) / delta_b) ** 2))
    u -= np.trapezoid(u, zf) / h                       # zero net flux
    upp = np.gradient(np.gradient(u, zf), zf)

    def f(z):
        return np.interp(z, zf, u), np.interp(z, zf, upp)
    return f


def case_profile(c):
    """Profile set for a case dict (keys used: profile, h, U0, delta, delta_b).

    Returns U(z, h) for the initial u, the LSA profile callable, the
    streamfunction envelope g(z, h) (zero at bed and surface), the passive
    dye, and the velocity and length scales used to non-dimensionalise.
    """
    kind = c.get("profile", "tanh")
    h = c["h"]
    if kind == "tanh":
        U0, dl = c["U0"], c["delta"]
        prof = tanh_profile(U0, dl, -0.5 * h)

        def env(z, hl):     # centred on the layer
            return np.exp(-((z + 0.5 * hl) / (2 * dl)) ** 2) * np.sin(np.pi * (z + hl) / hl)

        def dye(z, hl):     # 0 below the layer, 1 above
            return 0.5 * (1.0 + np.tanh((z + 0.5 * hl) / dl))
        scales = (U0, dl)
    else:
        Us = c["U0"]
        prof = undertow(Us, h) if kind == "undertow" else undertow_bl(Us, h, c["delta_b"])

        def env(z, hl):     # whole depth
            return np.sin(np.pi * (z + hl) / hl)

        def dye(z, hl):     # linear in depth
            return (z + hl) / hl
        scales = (Us, h)

    def U_of_z(z, hl):
        return prof(z)[0]
    return U_of_z, prof, env, dye, scales
