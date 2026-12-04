"""Step-1 analysis: growth rates sigma(k) from CROCO vs linear stability.

  python3 analyse.py [case ...] [--runs DIR --out DIR]
  (default: every finished case in runs/, results in ../results/step1)

For each case:
  sim       : least-squares slope of ln A_m(t) (see common/diagnostics.py) over
              the linear window  t >= T_SKIP / sigma_max  and  max|w| <= LIN_FRAC U0
  lsa_t0    : LSA of the initial profile with CROCO's viscous operator
  lsa_mean  : LSA of the simulated x-mean profile u_bar(z, t), averaged over
              the same window (accounts for viscous thickening of the base flow)
Writes results/step1/<case>.json, results/step1/summary.csv and figures.
Numbers only: interpretation is left to the user.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from lsa import ShearLSA, croco_viscosity                     # noqa: E402
from profiles import case_profile                             # noqa: E402
from diagnostics import load_2dv, modal_amplitudes, fit_growth  # noqa: E402

RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "..", "results", "step1")
T_SKIP = 1.5        # e-folding times of the fastest LSA mode skipped at start
LIN_FRAC = 0.01     # end of linear window: max|w| = LIN_FRAC * U0
N_CHEB = 96


def lsa_grid(h, delta):
    """Chebyshev resolution: enough points inside the shear layer."""
    return int(max(N_CHEB, min(160, 12 * h / delta)))


def sampled_lsa(h, zr, ubar, n):
    """LSA object from a sampled profile, mirrored about z = -h and z = 0
    (free slip: dU/dz = 0 there) so the spline is well behaved at the ends."""
    z = np.concatenate([-2 * h - zr[::-1], zr, -zr[::-1]])
    u = np.concatenate([ubar[::-1], ubar, ubar[::-1]])
    return ShearLSA(h, n, z_data=z, u_data=u)


def analyse(name):
    rd = os.path.join(RUNS, name)
    meta = json.load(open(os.path.join(rd, "case.json")))
    c, d = meta["case"], meta["derived"]
    log = open(os.path.join(rd, "croco.log")).read()
    if "MAIN: DONE" not in log:
        print(f"{name}: not finished, skipped")
        return None
    D = load_2dv(os.path.join(rd, "his.nc"), c["h"], d["N"])
    t = D["t"]
    _, prof, _, _, (U0, dl) = case_profile(c)      # velocity, length scales
    A, k = modal_amplitudes(D["w"], D["zw"], d["Lx"])
    visc = croco_viscosity(d["nu"], c["nbq_wdif"])

    # modes in the band k*L <= k_band (tanh: inviscid unstable band k delta < 1)
    k_band = c.get("k_band", 1.1 if c.get("profile", "tanh") == "tanh" else 16.0)
    ms = [m for m in range(1, len(k)) if k[m] * dl <= k_band]
    n = lsa_grid(c["h"], c["delta"])
    lsa0 = ShearLSA(c["h"], n, prof)
    sig0 = np.array([lsa0.most_unstable(k[m], **visc)[0] for m in ms])
    smax = sig0.max()

    wmax = np.abs(D["w"]).max(axis=(1, 2))
    t_skip = T_SKIP / smax if smax > 0 else 0.1 * t[-1]
    mask = (t >= t_skip) & (wmax <= LIN_FRAC * U0)
    sig_sim = fit_growth(t, A, mask)[ms]

    # frozen-time LSA on the simulated mean profile, over the window
    idx = np.where(mask)[0]
    idx = idx[:: max(1, len(idx) // 6)]
    sig_mean = np.zeros(len(ms))
    for i in idx:
        ubar = D["u"][i].mean(axis=-1)
        lsa_t = sampled_lsa(c["h"], D["zr"], ubar, n)
        sig_mean += np.array([lsa_t.most_unstable(k[m], **visc)[0] for m in ms])
    sig_mean /= max(1, len(idx))

    imax = int(np.nanargmax(sig_sim))
    res = dict(name=name, profile=c.get("profile", "tanh"), L_scale=dl,
               Re_h=U0 * c["h"] / d["nu"] if d["nu"] > 0 else None,
               Re=d["Re_eff"], conf=d["conf"], dz_per_delta=c["dz_per_delta"],
               adv=c["adv"], csound=c["csound"], bulk_beta=c["bulk_beta"],
               nbq_wdif=c["nbq_wdif"], U0=U0, delta=dl, h=c["h"], nu=d["nu"],
               Fr=d["Fr"], Ma=d["Ma"],
               window=[float(t[mask].min()), float(t[mask].max())] if mask.any() else None,
               kdelta=[float(k[m] * dl) for m in ms],
               sigma_sim=[float(s) for s in sig_sim],
               sigma_lsa_t0=[float(s) for s in sig0],
               sigma_lsa_mean=[float(s) for s in sig_mean],
               kdelta_max_sim=float(k[ms[imax]] * dl),
               sigma_max_sim_nd=float(sig_sim[imax] * dl / U0),
               sigma_max_lsa_t0_nd=float(sig0[imax] * dl / U0),
               sigma_max_lsa_mean_nd=float(sig_mean[imax] * dl / U0))
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    plot_case(name, res, t, A, k, ms, mask, D, c, d)
    print(f"{name}: window {res['window']}, at k*delta={res['kdelta_max_sim']:.3f}: "
          f"sigma*delta/U0 sim={res['sigma_max_sim_nd']:.4f} "
          f"lsa_t0={res['sigma_max_lsa_t0_nd']:.4f} lsa_mean={res['sigma_max_lsa_mean_nd']:.4f}")
    return res


def plot_case(name, res, t, A, k, ms, mask, D, c, d):
    U0, dl = res["U0"], res["L_scale"]
    L = r"\delta" if res["profile"] == "tanh" else "h"
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    # (a) dispersion relation
    kd = np.array(res["kdelta"])
    ax[0].plot(kd, np.array(res["sigma_lsa_t0"]) * dl / U0, "k-", label="LSA, initial profile")
    ax[0].plot(kd, np.array(res["sigma_lsa_mean"]) * dl / U0, "k--", label="LSA, simulated mean profile")
    ax[0].plot(kd, np.array(res["sigma_sim"]) * dl / U0, "o", color="C3", label="CROCO")
    ax[0].axhline(0, color="0.7", lw=0.8)
    ax[0].set_xlabel(f"$k{L}$"); ax[0].set_ylabel(f"$\\sigma {L}/U$")
    ax[0].set_title(f"{name}: $\\nu$={res['nu']:.2e} m$^2$/s")
    ax[0].legend(fontsize=8)
    # (b) modal amplitudes
    tn = t * U0 / dl
    for m in ms[:10]:
        ax[1].semilogy(tn, A[:, m], label=f"$k{L}$={k[m]*dl:.2f}")
    if mask.any():
        ax[1].axvspan(tn[mask].min(), tn[mask].max(), color="0.9", zorder=0)
    ax[1].set_xlabel(f"$tU/{L}$"); ax[1].set_ylabel(r"$A_m$ [m$^{3/2}$ s$^{-1}$]")
    ax[1].set_title("modal amplitude of w (grey: fit window)")
    ax[1].legend(fontsize=6, ncol=2)
    # (c) dye at the end of the linear window and at the end of the run
    x = (np.arange(d["LLm"]) + 0.5) * d["dx"]
    i_end = len(t) - 1
    i_lin = np.where(mask)[0][-1] if mask.any() else i_end
    pc = ax[2].pcolormesh(x / dl, D["zr"] / dl, D["dye"][i_end], cmap="RdBu_r",
                          vmin=0, vmax=1, shading="auto")
    ax[2].set_aspect("equal"); ax[2].set_xlabel(r"$x/\delta$"); ax[2].set_ylabel(r"$z/\delta$")
    ax[2].set_title(f"dye at $tU/{L}$={tn[i_end]:.0f}")
    fig.colorbar(pc, ax=ax[2], shrink=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figs", f"{name}.png"), dpi=110)
    plt.close(fig)


def summary(results):
    keys = ["name", "profile", "Re", "Re_h", "conf", "dz_per_delta", "adv", "csound", "bulk_beta",
            "nbq_wdif", "U0", "nu", "Fr", "Ma", "kdelta_max_sim", "sigma_max_sim_nd",
            "sigma_max_lsa_t0_nd", "sigma_max_lsa_mean_nd"]
    with open(os.path.join(OUT, "summary.csv"), "w") as f:
        f.write(",".join(keys + ["err_vs_lsa_mean_pct"]) + "\n")
        for r in results:
            err = 100 * (r["sigma_max_sim_nd"] / r["sigma_max_lsa_mean_nd"] - 1)
            f.write(",".join(str(r[k]) if not isinstance(r[k], float) else f"{r[k]:.5g}"
                             for k in keys) + f",{err:.2f}\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    RUNS, OUT = a.runs, a.out
    names = a.names or sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, "*")))
    os.makedirs(OUT, exist_ok=True)
    results = [r for r in (analyse(n) for n in names) if r]
    old = {}
    for p in glob.glob(os.path.join(OUT, "*.json")):
        r = json.load(open(p)); old[r["name"]] = r
    for r in results:
        old[r["name"]] = r
    summary([old[k] for k in sorted(old)])
