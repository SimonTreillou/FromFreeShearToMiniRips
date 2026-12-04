"""Diagnostics of CROCO shear-instability runs (periodic in x).

Modal amplitude: for each x-Fourier mode m (k_m = 2 pi m / Lx),
    A_m(t) = sqrt( sum_z |w_hat_m(z, t)|^2 dz )
where w_hat_m is the discrete Fourier coefficient of w(x, z, t) along x
(interior rho points, 2DV row j = 1). The base flow has w = 0, so A_m
measures the perturbation only.

Growth rate: least-squares slope of ln A_m(t) over a window
  t >= t_skip  (eigenmodes have emerged from the random seed) and
  max|w| <= lin_frac * U0  (linear regime),
both set by the caller.
"""
import numpy as np
from netCDF4 import Dataset


def load_2dv(his, h, N):
    """Time, x of rho points, z of w and rho levels, w(t,z,x), u(t,z,x)
    for a flat-bottom 2DV run (row j = 1). Periodic ghost columns removed."""
    with Dataset(his) as nc:
        t = np.array(nc["time"][:])
        w = np.array(nc["w"][:, :, 1, 1:-1])          # (t, N+1, LLm)
        u = np.array(nc["u"][:, :, 1, :-1])           # (t, N,   LLm) u-points 1..LLm
        x = np.array(nc["x_rho"][1, 1:-1]) if "x_rho" in nc.variables else None
        dye = np.array(nc["temp"][:, :, 1, 1:-1]) if "temp" in nc.variables else None
    zw = np.linspace(-h, 0.0, N + 1)
    zr = 0.5 * (zw[1:] + zw[:-1])
    return dict(t=t, w=w, u=u, x=x, zw=zw, zr=zr, dye=dye)


def modal_amplitudes(w, zw, Lx):
    """A[t, m] and k[m] from w(t, z, x)."""
    LLm = w.shape[-1]
    what = np.fft.rfft(w, axis=-1) / LLm               # (t, N+1, m)
    dz = np.gradient(zw)
    A = np.sqrt((np.abs(what) ** 2 * dz[None, :, None]).sum(axis=1))
    k = 2 * np.pi * np.arange(what.shape[-1]) / Lx
    return A, k


def fit_growth(t, A, mask):
    """Slope of ln A over the times where mask is True (per mode)."""
    sig = np.full(A.shape[1], np.nan)
    if mask.sum() < 3:
        return sig
    tt = t[mask]
    for m in range(A.shape[1]):
        a = A[mask, m]
        if np.all(a > 0):
            sig[m] = np.polyfit(tt, np.log(a), 1)[0]
    return sig


def local_growth(t, A):
    """d ln A / dt by centred differences (for plots)."""
    return np.gradient(np.log(np.maximum(A, 1e-300)), t, axis=0)
