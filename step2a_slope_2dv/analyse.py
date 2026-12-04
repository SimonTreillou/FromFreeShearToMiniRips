"""Step-2a analysis. DRAFT diagnostic, to be agreed: local growth rates of the
primary instability along the slope, compared with a local LSA.

  python3 analyse.py [case ...] [--runs DIR --out DIR]

At stations x_c (every 0.5 m from 2.5 to 8.5 m):
  sim       w on a window of width W = 2 lambda_KH centred at x_c
            (lambda_KH = 2 pi delta / 0.4446), window mean removed,
            Hann-tapered, Fourier-transformed along x at each w level;
            A(x_c, k, t) = sqrt(sum_z |w_k|^2 dz). sim = slope of ln A over the
            linear window: t >= 1.5 / sigma_max(lsa_t0) and max |w_hp| <=
            0.01 U0 in the window (w_hp = w minus its running mean over
            lambda_KH, i.e. without the base-flow w over the slope).
  lsa_t0    LSA (rigid lid, CROCO viscous operator, common/lsa.py) of the
            column profile at x_c, local water depth: initial profile
  lsa_mean  same, profile averaged over the fit window
            (profiles: u averaged over x_c +- lambda_KH/2 along sigma levels)
Non-dimensional with the global delta and U0 (not the local shear).
Assumes a locally parallel flow: over one KH wavelength the 1/15 slope
changes h by lambda/15 (0.04 m, 10 % of the offshore depth).
Writes results/step2a/<case>.json, summary.csv (one row per station) and
figures. Numbers and figures only.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "step1_free_shear_2dv"))
from lsa import croco_viscosity                          # noqa: E402
from diagnostics import fit_growth                       # noqa: E402
from analyse import sampled_lsa, lsa_grid                # noqa: E402  (step-1 helpers)

RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "..", "results", "step2a")
K_MAX = 0.4446
STATIONS = np.arange(2.5, 8.51, 0.5)
N_WIN = 2           # window width in KH wavelengths
T_SKIP, LIN_FRAC = 1.5, 0.01
N_LSA_T = 6         # profiles sampled in the fit window for lsa_mean


def load(rd, N):
    """t, x, h, w (t, N+1, LLm), u at rho (t, N, LLm), dye, z_w, z_r (t, N(+1), LLm)."""
    with Dataset(os.path.join(rd, "grd.nc")) as g:
        h = np.array(g["h"][1, 1:-1])
        x = np.array(g["x_rho"][1, 1:-1])
    with Dataset(os.path.join(rd, "his.nc")) as nc:
        t = np.array(nc["time"][:])
        w = np.array(nc["w"][:, :, 1, 1:-1])
        uu = np.array(nc["u"][:, :, 1, :])
        dye = np.array(nc["temp"][:, :, 1, 1:-1])
        zeta = np.array(nc["zeta"][:, 1, 1:-1])
    u = 0.5 * (uu[..., 1:] + uu[..., :-1])
    s_w = np.linspace(-1.0, 0.0, N + 1)
    zw = zeta[:, None] + (zeta + h)[:, None] * s_w[None, :, None]
    zr = 0.5 * (zw[:, 1:] + zw[:, :-1])
    return dict(t=t, x=x, h=h, w=w, u=u, dye=dye, zw=zw, zr=zr, zeta=zeta)


def column_lsa(Dt, it, ic, half, k, visc, delta):
    """Most unstable sigma(k) for the column profile at index ic, record it
    (u averaged over ic +- half along sigma levels)."""
    sl = slice(max(ic - half, 0), ic + half + 1)
    ub = Dt["u"][it, :, sl].mean(1)
    zr = Dt["zr"][it, :, ic]
    D = Dt["zw"][it, -1, ic] - Dt["zw"][it, 0, ic]
    zc = zr - Dt["zw"][it, -1, ic]                     # z relative to the surface: [-D, 0]
    lsa = sampled_lsa(D, zc, ub, lsa_grid(D, delta))
    return np.array([lsa.most_unstable(kk, **visc)[0] for kk in k]), D


def analyse(name, runs=RUNS, out=OUT):
    rd = os.path.join(runs, name)
    meta = json.load(open(os.path.join(rd, "case.json")))
    c, d = meta["case"], meta["derived"]
    U0, dl, dx = c["U0"], c["delta"], d["dx"]
    Dt = load(rd, d["N"])
    t, x = Dt["t"], Dt["x"]
    lam = 2 * np.pi * dl / K_MAX
    nlam = max(3, int(round(lam / dx)))
    whp = Dt["w"] - uniform_filter1d(Dt["w"], nlam, axis=2, mode="nearest")
    visc = croco_viscosity(d["nu"], c["nbq_wdif"])
    rows, curves = [], {}
    for xc in STATIONS:
        ic = int(np.argmin(abs(x - xc)))
        sel = np.where(abs(x - xc) <= 0.5 * N_WIN * lam)[0]
        nw = len(sel)
        k = 2 * np.pi * np.arange(nw // 2 + 1) / (nw * dx)
        ms = [m for m in range(1, len(k)) if 0.1 <= k[m] * dl <= 1.1]
        hann = np.hanning(nw)
        ww = Dt["w"][:, :, sel]
        ww = ww - ww.mean(2, keepdims=True)
        F = np.abs(np.fft.rfft(ww * hann, axis=2)) ** 2           # (t, N+1, nk)
        dz = np.gradient(Dt["zw"][:, :, ic], axis=1)              # (t, N+1)
        A = np.sqrt((F * dz[:, :, None]).sum(1))                  # (t, nk)
        s0, D0 = column_lsa(Dt, 0, ic, nlam // 2, k[ms], visc, dl)
        wmax = np.abs(whp[:, :, sel]).max(axis=(1, 2))
        t_skip = T_SKIP / s0.max() if s0.max() > 0 else 0.1 * t[-1]
        mask = (t >= t_skip) & (wmax <= LIN_FRAC * U0)
        ss = fit_growth(t, A, mask)[ms]
        if mask.sum() >= 3:
            its = np.where(mask)[0][np.linspace(0, mask.sum() - 1, N_LSA_T).astype(int)]
            sm = np.mean([column_lsa(Dt, it, ic, nlam // 2, k[ms], visc, dl)[0] for it in its], axis=0)
        else:
            sm = np.full(len(ms), np.nan)
        i = int(np.nanargmax(ss)) if np.isfinite(ss).any() else int(np.argmax(s0))
        nd = dl / U0
        rows.append(dict(name=name, x=float(xc), h=float(Dt["h"][ic]), D=float(D0),
                         delta_over_D=float(dl / D0) if D0 > 0 else np.nan,
                         kdelta=float(k[ms][i] * dl), sigma_sim_nd=float(ss[i] * nd),
                         sigma_lsa_t0_nd=float(s0[i] * nd), sigma_lsa_mean_nd=float(sm[i] * nd),
                         sigma_lsa_t0_max_nd=float(s0.max() * nd),
                         fit_t0=float(t[mask][0]) if mask.any() else np.nan,
                         fit_t1=float(t[mask][-1]) if mask.any() else np.nan,
                         n_fit=int(mask.sum())))
        curves[xc] = (A[:, ms[i]], mask)
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    json.dump(dict(case=name, stations=rows, window_lambda=N_WIN, lambda_KH=lam),
              open(os.path.join(out, f"{name}.json"), "w"), indent=1, default=float)
    _figure(name, c, Dt, rows, curves, os.path.join(out, "figs", f"{name}.png"))
    for r in rows:
        print(f"{name} x={r['x']:.1f} D={r['D']:.3f} kd={r['kdelta']:.3f} "
              f"sim={r['sigma_sim_nd']:.4f} t0={r['sigma_lsa_t0_nd']:.4f} mean={r['sigma_lsa_mean_nd']:.4f} n={r['n_fit']}")
    return rows


def _figure(name, c, Dt, rows, curves, path):
    U0, dl = c["U0"], c["delta"]
    t, x = Dt["t"], Dt["x"]
    fig = plt.figure(figsize=(15, 8))
    a = fig.add_subplot(2, 2, 1)
    xs = [r["x"] for r in rows]
    a.plot(xs, [r["sigma_lsa_t0_nd"] for r in rows], "k-", label="LSA, initial column")
    a.plot(xs, [r["sigma_lsa_mean_nd"] for r in rows], "k--", label="LSA, window-mean column")
    a.plot(xs, [r["sigma_sim_nd"] for r in rows], "o", color="C3", label="CROCO (windowed FFT)")
    a.axhline(0, color="0.7", lw=0.8)
    a.set_xlabel("x [m]"); a.set_ylabel(r"$\sigma\delta/U_0$"); a.legend(fontsize=8)
    a.set_title(f"{name}: local growth rate at the k of largest simulated rate")
    b = a.twinx(); b.plot(x, -Dt["h"], color="0.6", lw=1); b.set_ylabel("bed z [m]", color="0.5")
    a = fig.add_subplot(2, 2, 2)
    for j, (xc, (A, mask)) in enumerate(curves.items()):
        col = plt.cm.viridis(j / max(1, len(curves) - 1))
        a.semilogy(t * U0 / dl, A, color=col, lw=1, label=f"x={xc:.1f}")
        a.semilogy(t[mask] * U0 / dl, A[mask], color=col, lw=3, alpha=0.5)
    a.set_xlabel(r"$tU_0/\delta$"); a.set_ylabel("A (windowed, thick: fit window)")
    a.legend(fontsize=6, ncol=2)
    for p, it in [(3, len(t) // 2), (4, len(t) - 1)]:
        a = fig.add_subplot(2, 2, p)
        X = np.broadcast_to(x, Dt["zr"][it].shape)
        pc = a.pcolormesh(X, Dt["zr"][it], Dt["dye"][it], cmap="RdBu_r", vmin=0, vmax=1, shading="auto")
        a.fill_between(x, -Dt["h"], -0.45, color="0.8")
        a.set_ylim(-0.42, 0.02); a.set_xlim(0, c["Lbasin"])
        a.set_xlabel("x [m]"); a.set_ylabel("z [m]")
        a.set_title(f"dye, $tU_0/\\delta$={t[it] * U0 / dl:.0f}")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    names = a.names or sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.runs, "*")))
    allrows = []
    for n in names:
        log = os.path.join(a.runs, n, "croco.log")
        if os.path.exists(log) and "MAIN: DONE" in open(log).read():
            allrows += analyse(n, a.runs, a.out)
        else:
            print(f"{n}: not finished")
    if allrows:
        p = os.path.join(a.out, "summary.csv")
        old = [r for r in csv.DictReader(open(p))] if os.path.exists(p) else []
        done = {r["name"] for r in allrows}
        rows = [r for r in old if r["name"] not in done] + allrows
        with open(p, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(allrows[0]))
            wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
