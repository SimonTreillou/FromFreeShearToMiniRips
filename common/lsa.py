"""Temporal linear stability of a parallel shear flow U(z), -h < z < 0.

Normal modes: psi(z) exp(i k (x - c t)),  u' = dpsi/dz,  w' = -i k psi.
Growth rate sigma = k * Im(c), phase speed Re(c).

Generalised Orr-Sommerfeld equation, with the anisotropic viscosity that
CROCO actually applies (derivation: take curl of the u and w momentum
equations, each with its own horizontal/vertical viscosity):

  (U - c)(psi'' - k^2 psi) - U'' psi
     = 1/(i k) * [ nu_v psi'''' - (nu_h + nu_wv) k^2 psi'' + nu_wh k^4 psi ]

  nu_v  : vertical viscosity on u          (CROCO: Akv_bak)
  nu_h  : horizontal viscosity on u        (CROCO: visc2, needs UV_VIS2)
  nu_wv : vertical viscosity on w          (CROCO: Akv_bak if NBQ_WDIF, else 0)
  nu_wh : horizontal viscosity on w        (CROCO NBQ: 0, no such term)
  All four equal -> classical Orr-Sommerfeld. All zero -> Rayleigh.

Boundary conditions, matching CROCO with zero bottom drag and zero surface
stress, and a rigid lid (free-surface effect is O(Fr^2) and neglected):
  psi = 0 (w = 0) and psi'' = 0 (du/dz = 0) at z = -h and z = 0.
Inviscid case: psi = 0 only.

Numerics: Chebyshev collocation, written as a 2x2 block system in
(psi, chi = psi'' - k^2 psi) so only second derivatives appear (better
conditioned than D^4). Boundary rows replace equations; this creates
infinite eigenvalues, which are discarded.
"""
import numpy as np
import scipy.linalg as sla
from scipy.interpolate import CubicSpline


def cheb(n):
    """Chebyshev points y_j = cos(pi j / n), j = 0..n, and the first-derivative
    matrix on them (Trefethen, Spectral Methods in MATLAB, 2000, p. 54)."""
    j = np.arange(n + 1)
    y = np.cos(np.pi * j / n)
    c = np.where((j == 0) | (j == n), 2.0, 1.0) * (-1.0) ** j
    dy = y[:, None] - y[None, :]
    d = np.outer(c, 1.0 / c) / (dy + np.eye(n + 1))
    d -= np.diag(d.sum(axis=1))
    return y, d


class ShearLSA:
    """Chebyshev grid on [-h, 0] and the base profile on it.

    profile : callable U(z) returning (U, U'') on an array z, or None if
              `z_data, u_data` are given (sampled profile, e.g. CROCO mean).
    """

    def __init__(self, h, n=128, profile=None, z_data=None, u_data=None):
        y, d = cheb(n)
        self.h = h
        self.z = 0.5 * h * (y - 1.0)             # y in [-1,1] -> z in [-h,0]
        self.D1 = d * (2.0 / h)                  # d/dz = (2/h) d/dy
        self.D2 = self.D1 @ self.D1
        if profile is not None:
            self.U, self.Upp = profile(self.z)
        else:
            # Sampled profile: cubic spline, then its second derivative.
            spl = CubicSpline(z_data, u_data, bc_type="natural")
            self.U, self.Upp = spl(self.z), spl(self.z, 2)

    def eig(self, k, nu_v=0.0, nu_h=0.0, nu_wv=0.0, nu_wh=0.0):
        """All finite eigenvalues c and eigenvectors psi for wavenumber k."""
        m = len(self.z)
        I = np.eye(m)
        L = self.D2 - k**2 * I                       # psi'' - k^2 psi
        U, Upp = np.diag(self.U), np.diag(self.Upp)
        viscous = nu_v > 0 or nu_h > 0 or nu_wv > 0 or nu_wh > 0
        # Block 1: chi - (psi'' - k^2 psi) = 0        (no c)
        # Block 2: U chi - U'' psi - (1/ik) V = c chi
        #   V = nu_v chi'' + (nu_v - nu_h - nu_wv) k^2 psi'' + nu_wh k^4 psi
        A11, A12 = -L, I
        A21 = -Upp.astype(complex)
        A22 = U.astype(complex)
        if viscous:
            fac = 1.0 / (1j * k)
            A21 = A21 - fac * ((nu_v - nu_h - nu_wv) * k**2 * self.D2
                               + nu_wh * k**4 * I)
            A22 = A22 - fac * nu_v * self.D2
        A = np.block([[A11, A12], [A21, A22]]).astype(complex)
        B = np.block([[np.zeros((m, m)), np.zeros((m, m))],
                      [np.zeros((m, m)), I]]).astype(complex)
        # Boundary conditions (rows 0 and m-1 are z = 0 and z = -h).
        for r in (0, m - 1):
            A[r, :] = 0.0; B[r, :] = 0.0
            A[r, r] = 1.0                            # psi = 0
            if viscous:
                A[m + r, :] = 0.0; B[m + r, :] = 0.0
                A[m + r, m + r] = 1.0                # chi = 0  <=> psi'' = 0
        c, vec = sla.eig(A, B)
        ok = np.isfinite(c) & (np.abs(c) < 1e6)
        return c[ok], vec[:m, ok]

    def most_unstable(self, k, **visc):
        """(sigma, c_r, psi) of the least stable mode at wavenumber k."""
        c, psi = self.eig(k, **visc)
        i = np.argmax(c.imag)
        return k * c[i].imag, c[i].real, psi[:, i]

    def dispersion(self, ks, **visc):
        """Growth rate sigma(k) and phase speed c_r(k) of the least stable mode."""
        out = np.array([self.most_unstable(k, **visc)[:2] for k in ks])
        return out[:, 0], out[:, 1]


def tanh_profile(U0, delta, z0):
    """U = U0 tanh((z - z0)/delta), velocity jump 2 U0, vorticity
    thickness 2 delta. Returns a callable giving (U, U'')."""
    def f(z):
        t = np.tanh((z - z0) / delta)
        return U0 * t, U0 * (-2.0 * t * (1.0 - t**2)) / delta**2
    return f


def croco_viscosity(nu, nbq_wdif=True):
    """Viscosity set seen by the LSA when CROCO runs with visc2 = Akv_bak = nu,
    UV_VIS2 + UV_MIX_S, and NBQ_WDIF on/off. CROCO has no horizontal
    viscosity on w under NBQ."""
    return dict(nu_v=nu, nu_h=nu, nu_wv=nu if nbq_wdif else 0.0, nu_wh=0.0)
