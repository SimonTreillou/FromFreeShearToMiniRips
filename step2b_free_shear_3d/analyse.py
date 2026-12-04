"""Step-2b analysis (3D, periodic in x and y): primary vs secondary instability.

  python3 analyse.py [case ...]

Energy split (per unit volume, each velocity component on its own C-grid points):
  E2D(t) = 1/2 < (<u>_y - <u>_xy)^2 + <w>_y^2 >     spanwise-mean (2D) perturbation
  E3D(t) = 1/2 < (u - <u>_y)^2 + (v - <v>_y)^2 + (w - <w>_y)^2 >   spanwise deviations
<.>_y = average along y, <.>_xy along x and y, <.> over the domain.
Growth rates: sigma = 1/2 d ln E / dt (amplitude rate), fitted where E grows.
Primary mode: x-Fourier amplitudes of <w>_y compared with the LSA (step 1).
Spanwise spectrum of the 3D energy at its maximum: dominant spanwise
wavelength lambda_y (a draft measure of rib spacing, to be judged by the user).
Numbers and figures only.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from lsa import ShearLSA, croco_viscosity            # noqa: E402
from profiles import case_profile                    # noqa: E402
from diagnostics import modal_amplitudes, fit_growth  # noqa: E402

RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "..", "results", "step2b")


def analyse(name):
    rd = os.path.join(RUNS, name)
    meta = json.load(open(os.path.join(rd, "case.json")))
    c, d = meta["case"], meta["derived"]
    with Dataset(os.path.join(rd, "his.nc")) as nc:
        t = np.array(nc["time"][:])
        u = np.array(nc["u"][:, :, 1:-1, :-1])        # (t, N, MMm, LLm)
        v = np.array(nc["v"][:, :, :-1, 1:-1])        # (t, N, MMm, LLm)
        w = np.array(nc["w"][:, :, 1:-1, 1:-1])       # (t, N+1, MMm, LLm)
        dye = np.array(nc["temp"][:, :, 1:-1, 1:-1])
    U0, dl = c["U0"], c["delta"]
    tn = t * U0 / dl

    uy, vy, wy = u.mean(2, keepdims=True), v.mean(2, keepdims=True), w.mean(2, keepdims=True)
    uxy = uy.mean(3, keepdims=True)
    E2D = 0.5 * (((uy - uxy) ** 2).mean((1, 2, 3)) + (wy ** 2).mean((1, 2, 3)))
    E3D = 0.5 * (((u - uy) ** 2).mean((1, 2, 3)) + ((v - vy) ** 2).mean((1, 2, 3))
                 + ((w - wy) ** 2).mean((1, 2, 3)))
    rate2 = 0.5 * np.gradient(np.log(E2D), t)
    rate3 = 0.5 * np.gradient(np.log(E3D), t)

    # primary 2D mode: modal amplitudes of <w>_y vs LSA
    zw = np.linspace(-c["h"], 0.0, d["N"] + 1)
    A, k = modal_amplitudes(wy[:, :, 0, :], zw, d["Lx"])
    _, prof, _, _, _ = case_profile(c)
    visc = croco_viscosity(d["nu"], c["nbq_wdif"])
    lsa = ShearLSA(c["h"], 120, prof)
    ms = [m for m in range(1, len(k)) if k[m] * dl <= 1.1]
    sig_lsa = np.array([lsa.most_unstable(k[m], **visc)[0] for m in ms])
    wmax = np.abs(wy).max(axis=(1, 2, 3))
    mask = (t >= 1.5 / sig_lsa.max()) & (wmax <= 0.01 * U0)
    sig_sim = fit_growth(t, A, mask)[ms]

    # spanwise spectrum of the 3D energy when E3D peaks
    ip = int(np.argmax(E3D))
    spec = np.zeros(d["MMm"] // 2 + 1)
    for q, qy in [(u, uy), (v, vy), (w, wy)]:
        spec += (np.abs(np.fft.rfft(q[ip] - qy[ip], axis=1)) ** 2).mean((0, 2))
    ly = np.arange(len(spec))
    jmax = 1 + int(np.argmax(spec[1:]))
    lam_y = d["Ly"] / jmax

    res = dict(name=name, Re=d["Re_eff"], dz_per_delta=c["dz_per_delta"],
               Lx=d["Lx"], Ly=d["Ly"], h=c["h"], delta=dl, U0=U0,
               kdelta=[float(k[m] * dl) for m in ms],
               sigma_primary_sim=[float(s) for s in sig_sim],
               sigma_primary_lsa=[float(s) for s in sig_lsa],
               t_E2D_max_nd=float(tn[np.argmax(E2D)]), t_E3D_max_nd=float(tn[ip]),
               E3D_over_E2D_at_E3D_max=float(E3D[ip] / E2D[ip]),
               max_rate_3D_nd=float(np.nanmax(rate3[1:]) * dl / U0),
               lambda_y_dominant=float(lam_y), lambda_y_over_delta=float(lam_y / dl),
               lambda_y_over_h=float(lam_y / c["h"]),
               # check for the surface mode (README numerical notes)
               max_w_surf=float(np.abs(w[:, -1]).max()), max_w=float(np.abs(w).max()))
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)

    # ---- figures
    x = (np.arange(d["LLm"]) + 0.5) * d["dx"] / dl
    y = (np.arange(d["MMm"]) + 0.5) * d["dy"] / dl
    zr = 0.5 * (zw[1:] + zw[:-1]) / dl
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    a = ax[0, 0]
    a.semilogy(tn, E2D, label="E2D (spanwise mean)")
    a.semilogy(tn, E3D, label="E3D (spanwise deviations)")
    a.set_xlabel(r"$tU_0/\delta$"); a.set_ylabel(r"$E$ [m$^2$/s$^2$]"); a.legend(fontsize=8)
    a.set_title(f"{name}: Re={res['Re']:.0f}, $\\delta/dz$={c['dz_per_delta']}")
    a = ax[0, 1]
    a.plot(tn, rate2 * dl / U0, label="2D"); a.plot(tn, rate3 * dl / U0, label="3D")
    a.axhline(0, color="0.7", lw=0.8); a.set_ylim(-0.3, 0.6)
    a.set_xlabel(r"$tU_0/\delta$"); a.set_ylabel(r"$\frac{1}{2}d\ln E/dt\ \cdot\delta/U_0$")
    a.legend(fontsize=8); a.set_title("energy growth rates")
    a = ax[0, 2]
    a.plot(res["kdelta"], sig_lsa * dl / U0, "k-", label="LSA, initial profile")
    a.plot(res["kdelta"], sig_sim * dl / U0, "o", color="C3", label="CROCO, <w>_y")
    a.set_xlabel(r"$k\delta$"); a.set_ylabel(r"$\sigma\delta/U_0$"); a.legend(fontsize=8)
    a.set_title("primary (2D) mode")
    j0 = d["MMm"] // 2
    for a, i, ttl in [(ax[1, 0], int(np.argmax(E2D)), "E2D max"), (ax[1, 1], ip, "E3D max")]:
        pc = a.pcolormesh(x, zr, dye[i][:, j0, :], cmap="RdBu_r", vmin=0, vmax=1, shading="auto")
        a.set_aspect("equal"); a.set_xlabel(r"$x/\delta$"); a.set_ylabel(r"$z/\delta$")
        a.set_title(f"dye, x-z at y=Ly/2, {ttl} ($tU_0/\\delta$={tn[i]:.0f})")
    a = ax[1, 2]
    km = d["N"] // 2
    wp = (w[ip, km] - wy[ip, km])
    lim = np.abs(wp).max()
    pc = a.pcolormesh(x, y, wp, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
    a.set_aspect("equal"); a.set_xlabel(r"$x/\delta$ (cross-shore)"); a.set_ylabel(r"$y/\delta$ (alongshore)")
    a.set_title(f"w - <w>_y at mid-depth, E3D max; $\\lambda_y$={lam_y/dl:.1f}$\\delta$")
    fig.colorbar(pc, ax=a, shrink=0.7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs", f"{name}.png"), dpi=110)
    plt.close(fig)

    # surface signature over time: u - <u>_y at the top level
    sel = np.linspace(0, len(t) - 1, 4).astype(int)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, i in zip(ax, sel):
        us = u[i, -1] - uy[i, -1]
        lim = max(np.abs(us).max(), 1e-12)
        a.pcolormesh(x, y, us, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        a.set_aspect("equal"); a.set_title(f"surface u-<u>_y, $tU_0/\\delta$={tn[i]:.0f}\nmax {lim:.1e} m/s",
                                            fontsize=9)
        a.set_xlabel(r"$x/\delta$")
    ax[0].set_ylabel(r"$y/\delta$")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs", f"{name}_surface.png"), dpi=110)
    plt.close(fig)
    print(json.dumps({k_: v_ for k_, v_ in res.items() if not isinstance(v_, list)}, indent=1))
    return res


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, "*")))
    for n in names:
        if "MAIN: DONE" in open(os.path.join(RUNS, n, "croco.log")).read():
            analyse(n)
        else:
            print(f"{n}: not finished")
