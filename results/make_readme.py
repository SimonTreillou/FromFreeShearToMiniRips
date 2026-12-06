"""Build results/README.md from the per-step summaries (numbers and figure
links only; no interpretation).

  python3 results/make_readme.py
"""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def table(rows, cols, fmt):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(c, r[c]) for c in cols) + " |")
    return "\n".join(out)


def f(c, v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if c in ("Re", "Re_h", "csound", "dz_per_delta"):
        return f"{x:g}"
    return f"{x:.4g}"


def step_csv(step, title, cols, note):
    p = os.path.join(HERE, step, "summary.csv")
    if not os.path.exists(p):
        return f"## {title}\n\nNo finished case yet.\n"
    rows = list(csv.DictReader(open(p)))
    figs = "\n".join(f"- [{r['name']}]({step}/figs/{r['name']}.png)" for r in rows)
    return f"## {title}\n\n{note}\n\n{table(rows, cols, f)}\n\nFigures:\n{figs}\n"


NOTES = """## Method notes

- Run length: 70 delta/U0 (step 1), 160 delta/U0 for Re <= 20, 500 h/Us (step 1b),
  100 delta/U0 (step 2b).
- Fit window: t >= 1.5 / sigma_max (LSA of the initial profile) and
  max|w| <= 0.01 U0. If the LSA predicts no growth: t >= 0.1 t_end.
- The base flow is not forced and thickens by viscosity. At Re <= 10 this
  happens on the same time scale as the mode evolution, so ln A_m(t) is not a
  straight line. The single-slope fit and the window-averaged LSA are then not
  strictly comparable.
- When both rates are close to zero (e.g. conf40), the relative error `err`
  is ill-conditioned: compare the absolute values.
- `weno5_nu0`: nu = 0, so its LSA is inviscid.
- Steps 1b and 2b use delta/dz = 5 (step 1 base: 10) and ndtfast = 5
  (slow dt = 1.5e-3 s) because of a surface mode at larger dt: see the
  numerical notes in the top-level README and `dt_tests.csv`. Flagged for
  review: `step1b_ndtfast20/` holds the first step-1b runs (ndtfast = 20), in
  which max |w| at the surface reached about 1.5 m/s.
- Step 1b reruns (ndtfast = 5): max |w| at the surface stays at or below 4.6e-7 m/s
  over each run. max |w| stays below 0.01 Us, so the fit window runs to
  t_end. The base flow is unforced: the mean surface current drops from
  0.29 to 0.23 m/s (par_Re1e4) and from 0.28 to 0.11 m/s (bl10_Re1e3)
  over the run, and ln A_m(t) is curved (e.g. bl10_Re1e4): the
  single-slope fit and the window-averaged LSA are not strictly comparable.
- Step 2b (s2b_Re500), flagged for review: E3D is still growing at t_end
  (its maximum is the last output), and the dominant spanwise wavelength is
  the lowest resolved one (lambda_y = Ly), so both are limited by the run
  length and the box width. The primary-mode comparison uses the LSA of
  the initial profile only. max |w| at the surface: 4.5e-4 m/s
  (max |w|: 0.14 m/s).
- Step 1 (ndtfast = 20): surface w at the end of each fit window is at most
  1e-5 m/s (U050: 6.4e-5), at most 1.5 % of max |w|. Flagged for review:
  late in their runs, res05 and cs10 (dt = 6e-3 s) reach 0.54 and 0.026 m/s
  at the surface.
- Step 2c, flagged for review (draft diagnostic, not yet defined). Forcing
  constant in time from t = 0 (runs of Dec 6; the earlier runs with a 5 s
  ramp were replaced).
  - Forcing constant in time: column-integrated force at the stations varies
    by at most 0.9 % up to the end of the linear windows (s2c_flat: 4e-5),
    and by up to 3.7 % over the whole run (s2c_flat: 2.5 %), once the
    billows deform the free surface.
  - Forcing check, s2c_flat: column profile within 0.04 % of the 1D forced
    column model at 4 and 8 s.
  - s2c_flat (stands for D = 0.1 m, x = 7.5 m): Delta ln A = 6.10 (window),
    5.99 (global modes), integral of sigma_LSA = 6.14 over [4.0, 10.0] s;
    2.50 vs 2.49 over [4, 7] s; 3.59 vs 3.65 over [7, 10] s.
  - s2c_base, column profiles: depth mean of the CROCO columns +0.0000 to
    +0.0022 m/s at 4 s and -0.0033 to -0.0048 m/s at 8 s (zero in the 1D
    model). With depth means removed, the profiles differ from the 1D model
    by 2.8 to 9.2 % at 4 s and 4.2 to 30 % at 8 s (largest shoreward).
  - s2c_base, A(t): a spike in the first second after the forcing starts,
    then irregular values (1e-4 to 1e-3) until about 5 s at x >= 6.5 m,
    inside the default window (start 4 s). G_*_8s start at 8 s. At x = 6.0
    and 6.25 m the linear window ends at 6.8 s.
  - s2c_base: at x = 6.0, 6.25, 6.5 and 7.25 m the selected k is the lowest
    resolved bin (k delta about 0.22). The windows at 6.0 and 6.25 m reach
    into the forcing ramp (x = 5 to 6 m).
  - s2c_base dye (figure): at 14 s, billows between x of about 7.0 and 8.1 m,
    and a large overturned structure at x of about 6.0 to 6.4 m (onshore end
    of the forcing ramp). Stations beyond 7.5 m are not analysed
    (delta/dx < 5 there).
- All runs: NBQ. Unless the case changes it: bulk viscosity beta = 0.3 (summed over horizontal directions),
  c_s = 20 m/s, rigid-lid LSA.
"""


def step2c():
    """One table per case (one row per station across the surf zone)."""
    p = os.path.join(HERE, "step2c", "summary.csv")
    s = ("## Step 2c: forced surf zone, 2DV (DRAFT diagnostic)\n\n"
         "Flow from rest forced by a body force in an upper layer "
         "(alpha = 0.4, beta = 0.1 of the local depth D; see "
         "`step2c_surfzone_2dv/cases.py`). Per station: delta = beta D; "
         "linear window [t0, t1] in s; dU_t1: velocity jump of the column "
         "profile at t1 [m/s]; G_sim = ln A(t1) - ln A(t0) (windowed FFT, "
         "width 2 local KH wavelengths); G_lsa = integral of the LSA growth "
         "rate of the instantaneous column profile over the same window; "
         "G_glob: global Fourier modes (periodic flat control only); "
         "err_base_*: max |u_CROCO - u_1D| / max |u_1D| of the column profile "
         "against a 1D forced column model at 4 and 8 s; err_shape_*: the same "
         "with depth means removed; ubar_*: depth mean of the CROCO column [m/s]; "
         "G_*_8s: G_sim and G_lsa with the window starting at 8 s; "
         "force_var(_lin): max relative change of the column-integrated force "
         "over the run (up to the end of the linear window).\n\n")
    if not os.path.exists(p):
        return s + "No finished case yet.\n"
    rows = list(csv.DictReader(open(p)))
    cols = ["x", "D", "delta", "kdelta", "t0", "t1", "n_fit", "dU_t1", "G_sim", "G_lsa",
            "G_glob", "G_sim_8s", "G_lsa_8s", "err_base_4s", "err_base_8s",
            "err_shape_4s", "err_shape_8s", "ubar_4s", "ubar_8s", "force_var_lin", "force_var"]
    for n in dict.fromkeys(r["name"] for r in rows):
        rr = [r for r in rows if r["name"] == n]
        s += f"### {n}\n\n{table(rr, cols, f)}\n\nFigure: [{n}](step2c/figs/{n}.png)\n\n"
    return s


def main():
    parts = ["# Results\n",
             "Generated by `results/make_readme.py` from the per-case JSON files. "
             "Numbers only: interpretation is left to the reader.\n",
             "sigma: growth rate of the least stable mode at the wavenumber where the "
             "simulated rate is largest. `sim`: fit of ln A_m(t) over the linear window. "
             "`lsa_t0`: LSA of the initial profile. `lsa_mean`: LSA of the simulated "
             "x-mean profile, averaged over the same window. err = sim / lsa_mean - 1.\n"]
    cols1 = ["name", "Re", "conf", "dz_per_delta", "adv", "csound", "bulk_beta", "nbq_wdif",
             "U0", "nu", "kdelta_max_sim", "sigma_max_sim_nd", "sigma_max_lsa_t0_nd",
             "sigma_max_lsa_mean_nd", "err_vs_lsa_mean_pct"]
    parts.append(step_csv("step1", "Step 1: tanh shear layer, 2DV, flat bottom", cols1,
                          "Non-dimensional: sigma delta / U0, k delta. Re = U0 delta / nu, "
                          "conf = delta / h."))
    cols1b = ["name", "profile", "Re_h", "nu", "kdelta_max_sim", "sigma_max_sim_nd",
              "sigma_max_lsa_t0_nd", "sigma_max_lsa_mean_nd", "err_vs_lsa_mean_pct"]
    parts.append(step_csv("step1b", "Step 1b: undertow-like profiles, 2DV, flat bottom", cols1b,
                          "Non-dimensional with the surface velocity Us and depth h: "
                          "sigma h / Us, k h (columns named *kdelta*/*_nd* as in step 1). "
                          "Re_h = Us h / nu. Negative rates: least damped mode."))
    parts.append(step2c())
    p2 = sorted(glob.glob(os.path.join(HERE, "step2b", "*.json")))
    s = "## Step 2b: 3D tanh shear layer (preliminary, coarse)\n\n"
    if not p2:
        s += "No finished case yet.\n"
    for p in p2:
        r = json.load(open(p))
        keys = [k for k, v in r.items() if not isinstance(v, list)]
        s += table([r], keys, f) + "\n\n"
        s += f"Figures: [{r['name']}](step2b/figs/{r['name']}.png), " \
             f"[surface]({'step2b/figs/' + r['name'] + '_surface.png'})\n\n"
    parts.append(s)
    parts.append(NOTES)
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(parts))


if __name__ == "__main__":
    main()
