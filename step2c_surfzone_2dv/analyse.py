"""Step-2c analysis. DRAFT diagnostic, to be defined: growth of the primary
(KH) mode at stations across the forced surf zone, compared with the LSA
of the instantaneous local profile. The forced base flow is not steady
(the velocity jump grows in time), so growth is compared as integrated
amplification over the linear window rather than as one rate.

  python3 analyse.py [case ...] [--runs DIR --out DIR]

0. Forcing constant in time: force_var = max_t |I(t)/I(0) - 1|, I = column
   integral of the force at the station, from the output zeta (whole run);
   force_var_lin: the same up to the end of the linear window.
1. Base-flow check (forcing implementation). At each station, the column
   profile u(z, t) (averaged over x_c +- lambda/2 along sigma levels) is
   compared with a 1D column model: u_t = F0 T(D) phi(z) - G + nu u_zz,
   u_z = 0 at bed and surface, phi the tanh layer shape of the forcing;
   G = depth mean of the forcing (setup established instantly) for the
   closed basin, G = 0 for the periodic flat control. err_base = max |u_sim
   - u_1D| / max |u_1D| at t = 4 and 8 s; err_shape: the same with the depth
   mean removed from both; ubar: depth mean of the CROCO column profile.
2. Growth. At each station x_c (local depth D, delta = beta D, local KH
   wavelength lambda = 2 pi delta / 0.4446):
     A(k, t)   w on a window of width 2 lambda centred at x_c, a quadratic in
               x removed at each level (DETREND: the basin-scale long wave
               otherwise leaks into the KH bin), Hann-tapered,
               Fourier-transformed along x at each w level;
               A = sqrt(sum_z |w_k|^2 dz)
     sigma_LSA(k, t)  LSA (rigid lid, CROCO viscous operator) of the column
               profile (u averaged over x_c +- lambda/2 along sigma levels),
               sampled every LSA_DT s and interpolated (0 at t = 0, flow at rest)
     t_peak    time of the largest windowed energy sum_k A^2 (0.1 <= k delta <= 1.1)
     k         imposed: the Fourier bin with the largest predicted
               amplification, integral of sigma_LSA(k, t) dt from 0 to t_peak,
               sigma_LSA here from the 1D column-model profile (no billows)
     t0        fixed, T_START = 4 s (the seed is a single wavelength)
     t1        last time after t0 with max |w_hp| <= 0.01 dU(t) in the window
               (w_hp = w minus its running mean over lambda; dU(t) = velocity
               jump of the column profile at that time)
     G_sim     ln A(t1) - ln A(t0)
     G_lsa     integral of sigma_LSA(k, t) dt from t0 to t1
   s2c_flat: the same window at 4 positions across the periodic domain
   (rows x = window centre), plus G_glob from the global Fourier modes
   (no window) at the same k.
Numbers and figures only.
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
from diagnostics import modal_amplitudes                 # noqa: E402
from analyse import sampled_lsa                          # noqa: E402  (step-1 helper)

RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "..", "results", "step2c")
K_MAX = 0.4446
N_WIN = 2            # window width in local KH wavelengths
T_START = 4.0        # [s] start of the linear window (fixed)
LIN_FRAC = 0.01      # end of the linear window: max |w_hp| <= LIN_FRAC dU(t)
N_FLAT_WIN = 4       # s2c_flat: window positions across the periodic domain
DETREND = 2          # polynomial (degree) removed from w in each window before the
                     # FFT: removes the leakage of the basin-scale long wave (seiche)
                     # into the KH bin (0 = window mean only)
LSA_DT = 1.0         # [s] LSA sampling interval
N_LSA = 100          # Chebyshev points


def load(rd, N, x_off):
    with Dataset(os.path.join(rd, "grd.nc")) as g:
        h = np.array(g["h"][1, 1:-1])
        x = np.array(g["x_rho"][1, 1:-1]) + x_off         # basin coordinate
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


def forcing_shape(c, z_rel, D):
    """phi(z) T(D): z_rel = z - zeta (<= 0)."""
    al, be = c["bf_alpha"], c["bf_beta"]
    return 0.5 * (1 + np.tanh((z_rel + al * D) / (be * D))) * (1 - np.exp(-(D / c["bf_Dtaper"]) ** 2))


def column_model(c, D, nu, t_out, setup, nz=400):
    """1D column: u_t = F0 phi - G + nu u_zz (implicit diffusion)."""
    dz = D / nz
    z = -D + (np.arange(nz) + 0.5) * dz
    phi = c["bf_F0"] * forcing_shape(c, z, D)
    if setup:
        phi = phi - phi.mean()
    dt = 0.01
    # implicit diffusion matrix, u_z = 0 at both ends
    main = np.full(nz, 2.0); main[0] = main[-1] = 1.0
    A = np.diag(1 + dt * nu / dz ** 2 * main) - dt * nu / dz ** 2 * (np.eye(nz, k=1) + np.eye(nz, k=-1))
    Ainv = np.linalg.inv(A)
    u, t, out, j = np.zeros(nz), 0.0, [], 0
    t_out = np.sort(np.asarray(t_out))
    while j < len(t_out):
        if t + 1e-9 >= t_out[j]:
            out.append(u.copy()); j += 1; continue
        u = Ainv @ (u + dt * phi)
        t += dt
    return z, np.array(out)


def column_profile(Dt, it, ic, half, periodic=False):
    idx = np.arange(ic - half, ic + half + 1)
    ub = np.take(Dt["u"][it], idx, axis=-1, mode="wrap" if periodic else "clip").mean(1)
    zs = Dt["zw"][it, -1, ic]
    D = zs - Dt["zw"][it, 0, ic]
    return Dt["zr"][it, :, ic] - zs, ub, D


def _zub(Dt, it, ic, half, periodic):
    zrel, ub, D = column_profile(Dt, it, ic, half, periodic)
    return D, zrel, ub


def analyse(name, runs=RUNS, out=OUT):
    rd = os.path.join(runs, name)
    meta = json.load(open(os.path.join(rd, "case.json")))
    c, d = meta["case"], meta["derived"]
    U0, be, nu = c["U0"], c["bf_beta"], d["nu"]
    Dt = load(rd, d["N"], d["x_off"])
    t, x, dx = Dt["t"], Dt["x"], d["dx"]
    visc = croco_viscosity(nu, c["nbq_wdif"])
    t_lsa = np.arange(LSA_DT, t[-1] + 1e-6, LSA_DT)
    i_lsa = [int(np.argmin(abs(t - tl))) for tl in t_lsa]
    rows, curves, prof = [], {}, {}
    stations = c["stations"]
    if c["flat"]:                         # same window at several positions
        stations = [float(x[0] + d["Lx"] * (j + 0.5) / N_FLAT_WIN) for j in range(N_FLAT_WIN)]
    for xc in stations:
        ic = int(np.argmin(abs(x - xc)))
        D0 = float(Dt["h"][ic])
        dl = be * D0
        lam = 2 * np.pi * dl / K_MAX
        nlam = max(3, int(round(lam / dx)))
        half = nlam // 2
        # 0. forcing constant in time? Column-integrated force from the
        #    output zeta (D = h + zeta changes the layer depth and T(D))
        Dt_c = Dt["zw"][:, -1, ic] - Dt["zw"][:, 0, ic]
        If = np.array([(forcing_shape(c, Dt["zr"][it, :, ic] - Dt["zw"][it, -1, ic], Dt_c[it])
                        * np.diff(Dt["zw"][it, :, ic])).sum() for it in range(len(t))])
        force_var = float(np.abs(If / If[0] - 1).max())
        # 1. base-flow check
        tchk = [4.0, 8.0]
        zm, um = column_model(c, D0, nu, tchk, setup=not c["flat"])
        err, err_sh, ubar = [], [], []
        for tc, umod in zip(tchk, um):
            it = int(np.argmin(abs(t - tc)))
            zrel, ub, D = column_profile(Dt, it, ic, half, bool(c["flat"]))
            ui = np.interp(zrel, zm, umod)                      # zm: z - zeta in [-D0, 0]
            err.append(float(np.abs(ub - ui).max() / np.abs(umod).max()))
            # shape only: depth means removed from both (uniform sigma levels)
            err_sh.append(float(np.abs((ub - ub.mean()) - (ui - ui.mean())).max() / np.abs(umod).max()))
            ubar.append(float(ub.mean()))
            prof[(xc, tc)] = (zrel / D, ub, zm / D0, umod)
        # 2. growth
        per = bool(c["flat"])
        hw = int(round(0.5 * N_WIN * lam / dx))
        idx = np.arange(ic - hw, ic + hw + 1)                  # window, 2 lambda wide
        nw = len(idx)
        take = lambda a: np.take(a, idx, axis=-1, mode="wrap" if per else "clip")
        w_all = Dt["w"]
        whp = take(w_all - uniform_filter1d(w_all, nlam, axis=2, mode="wrap" if per else "nearest"))
        ww = take(w_all)
        xw = (np.arange(nw) - nw // 2) * dx
        V = np.vander(xw, DETREND + 1)
        coef = np.linalg.lstsq(V, ww.reshape(-1, nw).T, rcond=None)[0]
        ww = ww - (V @ coef).T.reshape(ww.shape)
        F = np.abs(np.fft.rfft(ww * np.hanning(nw), axis=2)) ** 2
        k = 2 * np.pi * np.arange(nw // 2 + 1) / (nw * dx)
        ms = [m for m in range(1, len(k)) if 0.1 <= k[m] * dl <= 1.1]
        dz = np.gradient(Dt["zw"][:, :, ic], axis=1)
        A = np.sqrt((F * dz[:, :, None]).sum(1))
        wmax = np.abs(whp).max(axis=(1, 2))
        dU = np.array([np.ptp(column_profile(Dt, it, ic, half, per)[1]) for it in range(len(t))])
        i_pk = int(np.argmax((A[:, ms] ** 2).sum(1)))
        # LSA of the column profile for every bin, sampled every LSA_DT
        S = np.array([[sampled_lsa(*_zub(Dt, it, ic, half, per), N_LSA).most_unstable(k[m], **visc)[0]
                       for m in ms] for it in i_lsa])           # (n_lsa, n_bins)
        S_t = np.array([np.interp(t, np.concatenate([[0.0], t[i_lsa]]),
                                  np.concatenate([[0.0], S[:, j]])) for j in range(len(ms))]).T
        # imposed k: largest predicted amplification up to t_peak for the 1D
        # column-model profile (base flow without the instability)
        t_m = np.concatenate([[0.0], t[i_lsa]])
        t_m = t_m[t_m <= t[i_pk]]
        zm1, um1 = column_model(c, D0, nu, t_m[1:], setup=not c["flat"])
        S1 = np.array([[0.0] * len(ms)] + [[sampled_lsa(D0, zm1, u1, N_LSA).most_unstable(k[mm], **visc)[0]
                                             for mm in ms] for u1 in um1])
        amp_pred = np.trapezoid(S1, t_m, axis=0) if len(t_m) > 1 else S1[0]
        jm = int(np.argmax(amp_pred))
        m = ms[jm]
        s_l, s_lt = S[:, jm], S_t[:, jm]
        i0 = int(np.argmin(abs(t - T_START)))
        lin = wmax <= LIN_FRAC * dU
        i1 = i0 - 1
        while i1 + 1 < len(t) and lin[i1 + 1]:
            i1 += 1
        if i1 > i0:
            G_sim = float(np.log(A[i1, m] / A[i0, m]))
            G_lsa = float(np.trapezoid(s_lt[i0:i1 + 1], t[i0:i1 + 1]))
        else:
            G_sim = G_lsa = np.nan
        if per:                                                  # global modes (no window)
            Ag, kg = modal_amplitudes(Dt["w"], np.linspace(-D0, 0, d["N"] + 1), d["Lx"])
            mg = int(np.argmin(abs(kg - k[m])))
            G_glob = float(np.log(Ag[i1, mg] / Ag[i0, mg])) if i1 > i0 else np.nan
        else:
            G_glob = np.nan
        ssim = np.gradient(np.log(np.maximum(A[:, m], 1e-300)), t)
        ssim = uniform_filter1d(ssim, 5, mode="nearest")
        rows.append(dict(name=name, x=float(x[ic] if not per else xc), D=D0, delta=dl,
                         kdelta=float(k[m] * dl),
                         t_peak=float(t[i_pk]), t0=float(t[i0]),
                         t1=float(t[i1]) if i1 > i0 else np.nan, n_fit=int(max(i1 - i0 + 1, 0)),
                         dU_t1=float(dU[i1]) if i1 > i0 else np.nan,
                         G_sim=G_sim, G_lsa=G_lsa, G_glob=G_glob,
                         err_base_4s=err[0], err_base_8s=err[1],
                         err_shape_4s=err_sh[0], err_shape_8s=err_sh[1], force_var=force_var,
                         force_var_lin=float(np.abs(If[:i1 + 1] / If[0] - 1).max()) if i1 > i0 else np.nan,
                         ubar_4s=ubar[0], ubar_8s=ubar[1]))
        curves[xc] = dict(A=A[:, m], ssim=ssim, slsa=s_l, i0=i0, i1=i1)
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    json.dump(dict(case=name, stations=rows, window_lambda=N_WIN, lin_frac=LIN_FRAC,
                   curves={str(k_): dict(A=v["A"].tolist(), sigma_sim=v["ssim"].tolist(),
                                         sigma_lsa=v["slsa"].tolist()) for k_, v in curves.items()},
                   t=t.tolist(), t_lsa=t[i_lsa].tolist()),
              open(os.path.join(out, f"{name}.json"), "w"), default=float)
    _figure(name, c, Dt, rows, curves, prof, t[i_lsa], os.path.join(out, "figs", f"{name}.png"))
    for r in rows:
        print(f"{name} x={r['x']:.2f} D={r['D']:.3f} kd={r['kdelta']:.3f} t_peak={r['t_peak']:.1f} "
              f"win=[{r['t0']:.1f},{r['t1']:.1f}]s "
              f"dU={r['dU_t1']:.3f} G_sim={r['G_sim']:.2f} G_lsa={r['G_lsa']:.2f} G_glob={r['G_glob']:.2f} "
              f"err={r['err_base_4s']:.3f},{r['err_base_8s']:.3f} "
              f"shape={r['err_shape_4s']:.3f},{r['err_shape_8s']:.3f} ubar={r['ubar_4s']:+.4f},{r['ubar_8s']:+.4f}")
    return rows


def _figure(name, c, Dt, rows, curves, prof, t_lsa, path):
    t, x = Dt["t"], Dt["x"]
    fig = plt.figure(figsize=(16, 10))
    a = fig.add_subplot(2, 3, 1)
    xs = [r["x"] for r in rows]
    a.plot(xs, [r["G_lsa"] for r in rows], "k-o", ms=3, label=r"$\int\sigma_{LSA}dt$")
    a.plot(xs, [r["G_sim"] for r in rows], "o", color="C3", label=r"CROCO $\Delta\ln A$ (window)")
    if c["flat"]:
        a.plot(xs, [r["G_glob"] for r in rows], "s", mfc="none", color="C0", label="CROCO, global modes")
    a.set_xlabel("x [m]"); a.set_ylabel("amplification over the linear window"); a.legend(fontsize=8)
    a.set_title(f"{name}: integrated growth")
    a = fig.add_subplot(2, 3, 2)
    for j, (xc, cv) in enumerate(curves.items()):
        col = plt.cm.viridis(j / max(1, len(curves) - 1))
        a.semilogy(t, cv["A"], color=col, lw=1, label=f"x={xc:.2f}")
        if cv["i1"] > cv["i0"]:
            a.semilogy(t[cv["i0"]:cv["i1"] + 1], cv["A"][cv["i0"]:cv["i1"] + 1], color=col, lw=3, alpha=0.5)
    a.set_xlabel("t [s]"); a.set_ylabel("A (thick: linear window)"); a.legend(fontsize=7, ncol=2)
    a = fig.add_subplot(2, 3, 3)
    for j, (xc, cv) in enumerate(curves.items()):
        col = plt.cm.viridis(j / max(1, len(curves) - 1))
        a.plot(t, cv["ssim"], color=col, lw=1)
        a.plot(t_lsa, cv["slsa"], "--", color=col, lw=1)
    a.set_ylim(-1, 4); a.axhline(0, color="0.7", lw=0.8)
    a.set_xlabel("t [s]"); a.set_ylabel(r"$\sigma$ [1/s]  (solid: d ln A/dt, dashed: LSA)")
    a = fig.add_subplot(2, 3, 4)
    for j, ((xc, tc), (zs, us, zm, um)) in enumerate(prof.items()):
        col = plt.cm.viridis(list(curves).index(xc) / max(1, len(curves) - 1))
        ls = "-" if tc < 6 else "-."
        a.plot(us, zs, ls, color=col, lw=1)
        a.plot(um, zm, ":", color="k", lw=0.8)
    a.set_xlabel("u [m/s] (colour: CROCO, dotted: 1D model)"); a.set_ylabel("z / D")
    a.set_title("column profiles at t = 4 s (solid) and 8 s (dash-dot)")
    its = [int(np.argmin(abs(t - tt))) for tt in (10.0, 14.0, t[-1])]
    for p, it in zip((5, 6), its[1:]):
        a = fig.add_subplot(2, 3, p)
        X = np.broadcast_to(x, Dt["zr"][it].shape)
        a.pcolormesh(X, Dt["zr"][it], Dt["dye"][it], cmap="RdBu_r", vmin=0, vmax=1, shading="auto")
        a.fill_between(x, -Dt["h"], -Dt["h"].max() - 0.01, color="0.8")
        if not c["flat"]:
            a.set_xlim(5.5, 9.0)
        a.set_ylim(-0.25 if not c["flat"] else -Dt["h"].max(), 0.01)
        a.set_xlabel("x [m]"); a.set_ylabel("z [m]"); a.set_title(f"dye, t = {t[it]:.1f} s")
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
            wr = csv.DictWriter(f, fieldnames=list(allrows[0]), extrasaction="ignore", restval="")
            wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
