"""Write CROCO grid and initial-state netCDF files for idealised shear runs.

Cartesian, doubly-periodic-capable Arakawa C-grid, as read by CROCO's
get_grid.F / get_initial.F (non-analytical configuration):
  rho points : x_rho(i) = (i - 0.5) dx, i = 0..LLm+1 (0 and LLm+1 are ghosts)
  u points   : x_u(i)   = (i - 1) dx,   i = 1..LLm+1 (file index i-1)
  v points   : y_v(j)   = (j - 1) dy,   j = 1..MMm+1
  levels     : z_w(k) = -h + k dz (k = 0..N), z_r(k) = -h + (k - 1/2) dz,
               uniform because theta_s = theta_b = 0 and hc -> infinity.
Bathymetry may vary in x (step 2c), then z_w scales with the local depth.

Perturbation: divergence-free on the C-grid by construction, from two
streamfunctions defined at (u-point, w-level) and (v-point, w-level):
  u = d(psi1)/dz,  v = d(psi2)/dz,  w = -d(psi1)/dx - d(psi2)/dy
With discrete differences the discrete divergence telescopes to zero.
"""
import numpy as np
from netCDF4 import Dataset


def grid_coords(LLm, MMm, dx, dy):
    xr = (np.arange(LLm + 2) - 0.5) * dx
    yr = (np.arange(MMm + 2) - 0.5) * dy
    xu = np.arange(LLm + 1) * dx
    yv = np.arange(MMm + 1) * dy
    return xr, yr, xu, yv


def write_grid(fname, LLm, MMm, dx, dy, h):
    """h: depth at rho points, array (MMm+2, LLm+2), positive down."""
    xr, yr, _, _ = grid_coords(LLm, MMm, dx, dy)
    X, Y = np.meshgrid(xr, yr)
    with Dataset(fname, "w") as nc:
        nc.createDimension("xi_rho", LLm + 2)
        nc.createDimension("eta_rho", MMm + 2)
        nc.createDimension("one", 1)
        v = nc.createVariable("spherical", "S1"); v[...] = np.array("F", "S1")
        nc.createVariable("xl", "f8")[...] = LLm * dx
        nc.createVariable("el", "f8")[...] = MMm * dy
        dims = ("eta_rho", "xi_rho")
        for name, val in [("h", h), ("f", np.zeros_like(h)),
                          ("pm", np.full_like(h, 1.0 / dx)),
                          ("pn", np.full_like(h, 1.0 / dy)),
                          ("x_rho", X), ("y_rho", Y),
                          ("angle", np.zeros_like(h)),
                          ("mask_rho", np.ones_like(h))]:
            nc.createVariable(name, "f8", dims)[:] = val
        nc.title = "FromFreeShearToMiniRips grid"


def sigma_levels(h, N):
    """z_r (N, ...) and z_w (N+1, ...) for depth h (any shape), zeta = 0."""
    s_w = np.linspace(-1.0, 0.0, N + 1)
    s_r = 0.5 * (s_w[1:] + s_w[:-1])
    zr = s_r.reshape((N,) + (1,) * np.ndim(h)) * h
    zw = s_w.reshape((N + 1,) + (1,) * np.ndim(h)) * h
    return zr, zw


def periodic_noise(x, y, Lx, Ly, kmax, lmax, rng, three_d):
    """Sum of Fourier modes with random phases, integer wavenumbers so the
    field is periodic. Equal amplitude for |k| <= kmax (and |l| <= lmax).
    Returns array (len(y), len(x)), max-normalised."""
    X, Y = np.meshgrid(x, y)
    f = np.zeros_like(X)
    mmax = int(np.floor(kmax * Lx / (2 * np.pi)))
    nmax = int(np.floor(lmax * Ly / (2 * np.pi))) if three_d else 0
    for m in range(0, mmax + 1):
        for n in range(-nmax, nmax + 1):
            if m == 0 and n <= 0:
                continue                      # skip mean and duplicate modes
            ph = rng.uniform(0, 2 * np.pi)
            f += np.cos(2 * np.pi * (m * X / Lx + n * Y / Ly) + ph)
    return f / np.abs(f).max()


def write_initial(fname, LLm, MMm, N, dx, dy, h, U_of_z, envelope,
                  amp_w, kmax, lmax=0.0, seed=0, dye_of_z=None,
                  remove_mean=True, phase=None):
    """Base flow u = U(z) (depth-mean removed per column) plus a small
    divergence-free random perturbation with max |w'| = amp_w.

    h         : depth at rho points (MMm+2, LLm+2)
    U_of_z    : callable U(z, hloc) -> base velocity at z (u points)
    envelope  : callable g(z, hloc) -> vertical envelope of the streamfunction
                (must vanish at z = -h and z = 0 so that w' = 0 there)
    kmax,lmax : largest seeded x and y wavenumbers [rad/m]
    dye_of_z  : callable for the passive 'temp' field (Tcoef = 0)
    remove_mean : subtract the depth mean of U (zero net transport)
    phase     : optional callable phi(x): single-wavelength seed sin(phi(x))
                (2DV) instead of the random multi-mode seed
    """
    rng = np.random.default_rng(seed)
    three_d = MMm > 1
    Lx, Ly = LLm * dx, MMm * dy
    xr, yr, xu, yv = grid_coords(LLm, MMm, dx, dy)

    hu = 0.5 * (h[:, 1:] + h[:, :-1])            # (MMm+2, LLm+1) at u points
    hv = 0.5 * (h[1:, :] + h[:-1, :])            # (MMm+1, LLm+2) at v points
    zr_u, zw_u = sigma_levels(hu, N)
    zr_r, zw_r = sigma_levels(h, N)
    zr_v, zw_v = sigma_levels(hv, N)

    # --- base flow at u points; optionally remove depth mean (ubar = 0)
    u = U_of_z(zr_u, hu)
    if remove_mean:
        u -= u.mean(axis=0, keepdims=True)
    v = np.zeros((N,) + hv.shape)

    # --- streamfunctions at w levels
    if phase is not None:
        if three_d:
            raise ValueError("single-wavelength seed is 2DV only")
        n1 = np.broadcast_to(np.sin(phase(xu)), (len(yr), len(xu)))
    else:
        n1 = periodic_noise(xu, yr, Lx, Ly, kmax, lmax, rng, three_d)
    psi1 = envelope(zw_u, hu) * n1[None]
    if three_d:
        n2 = periodic_noise(xr, yv, Lx, Ly, kmax, lmax, rng, three_d)
        psi2 = envelope(zw_v, hv) * n2[None]
    else:
        psi2 = np.zeros((N + 1,) + hv.shape)
    dzu = np.diff(zw_u, axis=0)
    dzv = np.diff(zw_v, axis=0)
    du = np.diff(psi1, axis=0) / dzu
    dv = np.diff(psi2, axis=0) / dzv
    # w at rho points, interior i = 1..LLm, j = 1..MMm
    w = np.zeros((N + 1,) + h.shape)
    w[:, :, 1:-1] -= np.diff(psi1, axis=2) / dx
    w[:, 1:-1, :] -= np.diff(psi2, axis=1) / dy
    # periodic ghosts
    w[:, :, 0], w[:, :, -1] = w[:, :, -2], w[:, :, 1]
    w[:, 0, :], w[:, -1, :] = w[:, -2, :], w[:, 1, :]
    scale = amp_w / np.abs(w).max()
    u += scale * du
    v += scale * dv
    w *= scale

    temp = dye_of_z(zr_r, h) if dye_of_z else np.full((N,) + h.shape, 20.0)
    dz_u = np.diff(zw_u, axis=0)
    ubar = (u * dz_u).sum(0) / hu
    vbar = (v * dzv).sum(0) / hv

    with Dataset(fname, "w") as nc:
        for d, n in [("xi_rho", LLm + 2), ("xi_u", LLm + 1),
                     ("eta_rho", MMm + 2), ("eta_v", MMm + 1),
                     ("s_rho", N), ("s_w", N + 1), ("time", None)]:
            nc.createDimension(d, n)
        nc.createVariable("Vtransform", "f8")[...] = 2.0
        nc.createVariable("time", "f8", ("time",))[0] = 0.0
        nc["time"].units = "seconds since 2000-01-01 00:00:00"
        r3, u3 = ("time", "eta_rho", "xi_rho"), ("time", "eta_rho", "xi_u")
        v3 = ("time", "eta_v", "xi_rho")
        nc.createVariable("zeta", "f8", r3)[0] = np.zeros_like(h)
        nc.createVariable("ubar", "f8", u3)[0] = ubar
        nc.createVariable("vbar", "f8", v3)[0] = vbar
        nc.createVariable("u", "f8", ("time", "s_rho", "eta_rho", "xi_u"))[0] = u
        nc.createVariable("v", "f8", ("time", "s_rho", "eta_v", "xi_rho"))[0] = v
        nc.createVariable("temp", "f8", ("time", "s_rho", "eta_rho", "xi_rho"))[0] = temp
        nc.createVariable("wz", "f8", ("time", "s_w", "eta_rho", "xi_rho"))[0] = w
        nc.title = "FromFreeShearToMiniRips initial state"
    return dict(max_w=float(np.abs(w).max()),
                max_div=float(_divergence(u, v, w, dx, dy, zw_r).max()))


def _divergence(u, v, w, dx, dy, zw_r):
    """Discrete divergence on interior rho cells (check only)."""
    dz = np.diff(zw_r, axis=0)[:, 1:-1, 1:-1]
    dudx = (u[:, 1:-1, 1:] - u[:, 1:-1, :-1]) / dx
    dvdy = (v[:, 1:, 1:-1] - v[:, :-1, 1:-1]) / dy
    dwdz = (w[1:, 1:-1, 1:-1] - w[:-1, 1:-1, 1:-1]) / dz
    # base flow is x-independent, so this measures the perturbation only
    return np.abs(dudx + dvdy + dwdz)


def write_initial_slope(fname, LLm, N, dx, h, D_wetdry, U_of_z, envelope,
                        amp_w, kmax, seed=0, dye_of_z=None, taper=None, phase=None,
                        zeta0=None):
    """2DV initial state over a variable bottom with walls at both ends
    (step 2c). Base flow and perturbation come from one streamfunction psi
    at (u point, w level), so the state is divergence-free in CROCO's flux
    form on the sigma grid:
      Hz_u u_k = psi_k - psi_{k-1}
      Omega_k  = -(psi_k(i) - psi_k(i-1)) / dx   (flux across sigma surfaces)
    with psi = 0 at the bed and at the surface (zero net flux per column).
    The physical vertical velocity is w = Omega + u dz/dx|_s (steady state,
    zeta = 0 where wet).

    h         : depth at rho points (3, LLm+2), negative on the dry beach
    U_of_z    : callable U(z, D) at u points, D = local water depth
    envelope  : callable g(z, zb, D) for the perturbation, zero at bed and surface
    taper     : callable a(D, x) multiplying base flow and perturbation (-> 0
                at the walls and the shoreline); u = 0 at the walls and where
                D <= 2 D_wetdry
    dye_of_z  : callable dye(z, zb, D) at rho points
    phase     : optional callable phi(x): single-wavelength seed sin(phi(x))
                instead of the random multi-mode seed (kmax, seed unused)
    zeta0     : optional initial free surface at rho points (LLm+2,), used
                in wet cells (e.g. the steady setup of a forcing)
    Dry cells: zeta = D_wetdry - h (water depth D_wetdry), no flow.
    """
    rng = np.random.default_rng(seed)
    xr, yr, xu, _ = grid_coords(LLm, 1, dx, dx)
    hr = h[1]                                            # (LLm+2,)
    zeta = np.where(hr < D_wetdry, D_wetdry - hr, 0.0)
    if zeta0 is not None:
        zeta = np.where(hr + zeta0 > D_wetdry, zeta0, zeta)
    Dr = hr + zeta                                       # water depth >= D_wetdry
    s_w = np.linspace(-1.0, 0.0, N + 1)
    zw_r = zeta[None] + Dr[None] * s_w[:, None]          # (N+1, LLm+2), Vtransform 2, hc -> inf
    zw_u = 0.5 * (zw_r[:, 1:] + zw_r[:, :-1])            # (N+1, LLm+1)
    dz_u = np.diff(zw_u, axis=0)                         # Hz at u points (CROCO averaging)
    zr_u = 0.5 * (zw_u[1:] + zw_u[:-1])
    Du = dz_u.sum(0)
    zb_u = zw_u[0]
    wet = Du > 2 * D_wetdry
    wet[0] = wet[-1] = False                             # walls
    a = taper(Du, xu) if taper else np.ones_like(Du)
    a = np.where(wet, a, 0.0)

    # base flow, depth mean removed per column (zero net flux), streamfunction
    ub = a[None] * U_of_z(zr_u, Du)
    ub -= (ub * dz_u).sum(0) / Du
    ub[:, ~wet] = 0.0
    psi_b = np.concatenate([np.zeros((1, LLm + 1)), np.cumsum(ub * dz_u, axis=0)])
    psi_b[-1] = 0.0                                      # exact zero flux (roundoff)

    # perturbation streamfunction: random phases, k <= kmax, zero at walls/dry
    if phase is not None:
        n1 = np.sin(phase(xu))
    else:
        n1 = periodic_noise(xu, yr[:1], LLm * dx, dx, kmax, 0.0, rng, False)[0]
    psi_p = envelope(zw_u, zb_u, Du) * (a * n1)[None]
    w_p = np.zeros((N + 1, LLm + 2))
    w_p[:, 1:-1] = -np.diff(psi_p, axis=1) / dx
    psi = psi_b + amp_w / np.abs(w_p).max() * psi_p

    u = np.diff(psi, axis=0) / np.where(dz_u > 0, dz_u, 1.0)
    u[:, ~wet] = 0.0
    omega = np.zeros((N + 1, LLm + 2))
    omega[:, 1:-1] = -np.diff(psi, axis=1) / dx
    # physical w = Omega + u dz/dx along sigma, at rho points / w levels
    ur = np.zeros((N, LLm + 2))
    ur[:, 1:-1] = 0.5 * (u[:, 1:] + u[:, :-1])
    urw = np.concatenate([ur[:1], 0.5 * (ur[1:] + ur[:-1]), ur[-1:]])
    dzdx = np.zeros((N + 1, LLm + 2))
    dzdx[:, 1:-1] = np.diff(zw_u, axis=1) / dx
    w = omega + urw * dzdx

    # flux-form divergence check on interior rho cells
    flux = u * dz_u
    div = (np.diff(flux, axis=1) / dx + np.diff(omega[:, 1:-1], axis=0))
    zr_r = 0.5 * (zw_r[1:] + zw_r[:-1])
    temp = dye_of_z(zr_r, zw_r[0][None], Dr[None]) if dye_of_z else np.full((N, LLm + 2), 20.0)
    ubar = (u * dz_u).sum(0) / Du

    rep = lambda f: np.repeat(f[..., None, :], 3, axis=-2)   # copy to the 3 eta rows
    with Dataset(fname, "w") as nc:
        for d, n in [("xi_rho", LLm + 2), ("xi_u", LLm + 1), ("eta_rho", 3),
                     ("eta_v", 2), ("s_rho", N), ("s_w", N + 1), ("time", None)]:
            nc.createDimension(d, n)
        nc.createVariable("Vtransform", "f8")[...] = 2.0
        nc.createVariable("time", "f8", ("time",))[0] = 0.0
        nc["time"].units = "seconds since 2000-01-01 00:00:00"
        nc.createVariable("zeta", "f8", ("time", "eta_rho", "xi_rho"))[0] = rep(zeta)
        nc.createVariable("ubar", "f8", ("time", "eta_rho", "xi_u"))[0] = rep(ubar)
        nc.createVariable("vbar", "f8", ("time", "eta_v", "xi_rho"))[0] = np.zeros((2, LLm + 2))
        nc.createVariable("u", "f8", ("time", "s_rho", "eta_rho", "xi_u"))[0] = rep(u)
        nc.createVariable("v", "f8", ("time", "s_rho", "eta_v", "xi_rho"))[0] = np.zeros((N, 2, LLm + 2))
        nc.createVariable("temp", "f8", ("time", "s_rho", "eta_rho", "xi_rho"))[0] = rep(temp)
        nc.createVariable("wz", "f8", ("time", "s_w", "eta_rho", "xi_rho"))[0] = rep(w)
        nc.title = "FromFreeShearToMiniRips initial state (sloping bottom)"
    return dict(max_w=float(np.abs(w).max()), max_u=float(np.abs(u).max()),
                max_div_flux=float(np.abs(div).max()),
                max_flux=float(np.abs(flux).max()), max_ubar=float(np.abs(ubar).max()))
