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


def read_reduced(his, N, MMm, LLm):
    """Read his.nc one record at a time (a fine 3D run does not fit in memory)
    and keep only the reduced fields the analysis needs."""
    with Dataset(his) as nc:
        t = np.array(nc["time"][:])
        nt = len(t)
        sel = np.linspace(0, nt - 1, 4).astype(int)         # times of the surface figure
        j0, km = MMm // 2, N // 2
        r = dict(t=t, sel=sel, E2D=np.zeros(nt), E3D=np.zeros(nt),
                 wy=np.zeros((nt, N + 1, LLm)),               # <w>_y
                 wymax=np.zeros(nt),                          # max |<w>_y|
                 spec=np.zeros((nt, MMm // 2 + 1)),           # spanwise spectrum of 3D energy
                 wmid=np.zeros((nt, MMm, LLm)),               # w - <w>_y at mid-depth
                 dye=np.zeros((nt, N, LLm)),                  # dye in the x-z plane y = Ly/2
                 usurf={}, max_w_surf=0.0, max_w=0.0)
        for i in range(nt):
            u = np.array(nc["u"][i, :, 1:-1, :-1])          # (N, MMm, LLm)
            v = np.array(nc["v"][i, :, :-1, 1:-1])          # (N, MMm, LLm)
            w = np.array(nc["w"][i, :, 1:-1, 1:-1])         # (N+1, MMm, LLm)
            uy, vy, wy = u.mean(1, keepdims=True), v.mean(1, keepdims=True), w.mean(1, keepdims=True)
            uxy = uy.mean(2, keepdims=True)
            r["E2D"][i] = 0.5 * (((uy - uxy) ** 2).mean() + (wy ** 2).mean())
            r["E3D"][i] = 0.5 * (((u - uy) ** 2).mean() + ((v - vy) ** 2).mean()
                                 + ((w - wy) ** 2).mean())
            r["wy"][i] = wy[:, 0, :]
            r["wymax"][i] = np.abs(wy).max()
            for q, qy in [(u, uy), (v, vy), (w, wy)]:
                r["spec"][i] += (np.abs(np.fft.rfft(q - qy, axis=1)) ** 2).mean((0, 2))
            r["wmid"][i] = w[km] - wy[km]
            r["dye"][i] = np.array(nc["temp"][i, :, 1 + j0, 1:-1])
            if i in sel:
                r["usurf"][i] = u[-1] - uy[-1]
            r["max_w_surf"] = max(r["max_w_surf"], float(np.abs(w[-1]).max()))
            r["max_w"] = max(r["max_w"], float(np.abs(w).max()))
    return r


def analyse(name, runs=RUNS, out=OUT):
    rd = os.path.join(runs, name)
    meta = json.load(open(os.path.join(rd, "case.json")))
    c, d = meta["case"], meta["derived"]
    R = read_reduced(os.path.join(rd, "his.nc"), d["N"], d["MMm"], d["LLm"])
    t, E2D, E3D = R["t"], R["E2D"], R["E3D"]
    U0, dl = c["U0"], c["delta"]
    tn = t * U0 / dl
    rate2 = 0.5 * np.gradient(np.log(E2D), t)
    rate3 = 0.5 * np.gradient(np.log(E3D), t)

    # primary 2D mode: modal amplitudes of <w>_y vs LSA
    zw = np.linspace(-c["h"], 0.0, d["N"] + 1)
    A, k = modal_amplitudes(R["wy"], zw, d["Lx"])
    _, prof, _, _, _ = case_profile(c)
    visc = croco_viscosity(d["nu"], c["nbq_wdif"])
    lsa = ShearLSA(c["h"], 120, prof)
    ms = [m for m in range(1, len(k)) if k[m] * dl <= 1.1]
    sig_lsa = np.array([lsa.most_unstable(k[m], **visc)[0] for m in ms])
    mask = (t >= 1.5 / sig_lsa.max()) & (R["wymax"] <= 0.01 * U0)
    sig_sim = fit_growth(t, A, mask)[ms]

    # spanwise spectrum of the 3D energy when E3D peaks
    ip = int(np.argmax(E3D))
    spec = R["spec"][ip]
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
               max_w_surf=R["max_w_surf"], max_w=R["max_w"])
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    json.dump(res, open(os.path.join(out, f"{name}.json"), "w"), indent=1)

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
    for a, i, ttl in [(ax[1, 0], int(np.argmax(E2D)), "E2D max"), (ax[1, 1], ip, "E3D max")]:
        pc = a.pcolormesh(x, zr, R["dye"][i], cmap="RdBu_r", vmin=0, vmax=1, shading="auto")
        a.set_aspect("equal"); a.set_xlabel(r"$x/\delta$"); a.set_ylabel(r"$z/\delta$")
        a.set_title(f"dye, x-z at y=Ly/2, {ttl} ($tU_0/\\delta$={tn[i]:.0f})")
    a = ax[1, 2]
    wp = R["wmid"][ip]
    lim = np.abs(wp).max()
    pc = a.pcolormesh(x, y, wp, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
    a.set_aspect("equal"); a.set_xlabel(r"$x/\delta$ (cross-shore)"); a.set_ylabel(r"$y/\delta$ (alongshore)")
    a.set_title(f"w - <w>_y at mid-depth, E3D max; $\\lambda_y$={lam_y/dl:.1f}$\\delta$")
    fig.colorbar(pc, ax=a, shrink=0.7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", f"{name}.png"), dpi=110)
    plt.close(fig)

    # surface signature over time: u - <u>_y at the top level
    sel = R["sel"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, i in zip(ax, sel):
        us = R["usurf"][i]
        lim = max(np.abs(us).max(), 1e-12)
        a.pcolormesh(x, y, us, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        a.set_aspect("equal"); a.set_title(f"surface u-<u>_y, $tU_0/\\delta$={tn[i]:.0f}\nmax {lim:.1e} m/s",
                                            fontsize=9)
        a.set_xlabel(r"$x/\delta$")
    ax[0].set_ylabel(r"$y/\delta$")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", f"{name}_surface.png"), dpi=110)
    plt.close(fig)
    print(json.dumps({k_: v_ for k_, v_ in res.items() if not isinstance(v_, list)}, indent=1))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    names = a.names or sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.runs, "*")))
    for n in names:
        log = os.path.join(a.runs, n, "croco.log")
        if os.path.exists(log) and "MAIN: DONE" in open(log).read():
            analyse(n, a.runs, a.out)
        else:
            print(f"{n}: not finished")
