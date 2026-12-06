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
- Step 2c, flagged for review (draft diagnostic). Forcing constant in time
  from t = 0; single-wavelength seed at the local KH wavelength; window
  rules as in the section header. s2c_base_flatstart is the local base run
  with a flat initial surface; the cases run on Sherlock (s2c_base, the
  sweep, s2c_hr) start from the steady setup (init_setup, default).
  - Flat control s2c_flat (same 2-wavelength window at 4 positions): k delta
    = 0.441, window [4.0, 8.8] s; G_sim = 4.48 at all 4 positions, equal to
    the global mode (4.48); G_lsa = 4.56. Earlier flat-control checks (up to
    commit 996cadc) used the whole periodic domain as window and a random
    multi-wavelength seed.
  - Forcing constant in time: the column-integrated force varies by at most
    0.9 % up to t1 (s2c_flat: 8e-5), and by up to 3.7 % over the whole run
    (s2c_flat: 0.5 %), once the billows deform the free surface.
  - s2c_base_flatstart: k delta = 0.44 at all stations. With a quadratic removed from
    w in each window (DETREND, see below): G_sim / G_lsa = 1.26, 0.99, 1.02,
    1.04, 1.02, 1.08, 1.04 at x = 6.0 to 7.5 m. With only the window mean
    removed: 0.89, 0.95, 0.75, 0.88, 0.89, 0.94, 0.91.
  - s2c_base_flatstart, early disturbance: switching the forcing on at t = 0 excites
    the basin seiche (top-level README, numerical notes). Its basin-scale w
    leaked into the KH bin and made A(t) irregular before about 5 s at
    x >= 6.5 m; with DETREND, A stays at the seed level until about 4 s. At
    x = 6.0 and 6.25 m, A reaches 1e-3 to 1e-2 by 4 s and the window ends at
    7.4 and 7.6 s; these windows reach into the forcing ramp (x = 5 to 6 m).
  - s2c_dbg_setup (6 s test, initial free surface = steady setup of the
    forcing): free-surface change at x = 5 m at most 0.03 mm (s2c_base_flatstart: up to
    1.8 mm), depth-mean u at most 0.9 mm/s at x = 7 m and 2.6 mm/s at
    x = 8.5 m (s2c_base_flatstart: about 10 and 22 mm/s).
  - s2c_base_flatstart, column profiles: depth mean of the CROCO columns (the seiche
    velocity) +0.0000 to +0.0022 m/s at 4 s and -0.0033 to -0.0048 m/s at
    8 s (zero in the 1D model). With depth means removed, the profiles
    differ from the 1D model by 2.8 to 9.2 % at 4 s and 4.2 to 30 % at 8 s
    (largest shoreward).
  - s2c_base_flatstart dye (figure): at 14 s, a regular train of billows between x of
    about 6.6 and 7.9 m, and a large overturned structure at x of about 6.0
    to 6.4 m (onshore end of the forcing ramp). Stations beyond 7.5 m are not
    analysed (delta/dx < 5 there).
- All runs: NBQ. Unless the case changes it: bulk viscosity beta = 0.3 (summed over horizontal directions),
  c_s = 20 m/s, rigid-lid LSA.
"""


def step2c():
    """One table per case (one row per station across the surf zone)."""
    p = os.path.join(HERE, "step2c", "summary.csv")
    s = ("## Step 2c: forced surf zone, 2DV (DRAFT diagnostic)\n\n"
         "Flow from rest forced by a body force in an upper layer, constant in "
         "time (alpha = 0.4, beta = 0.1 of the local depth D; see "
         "`step2c_surfzone_2dv/cases.py`). Seed: a single wavelength at the "
         "local KH wavelength (k delta = 0.4446, delta = beta D). Per station: "
         "k imposed (Fourier bin with the largest predicted amplification for "
         "the 1D column-model profile up to t_peak, the time of the largest "
         "windowed energy); linear window from t0 = 4 s to t1, the last time with "
         "max |w_hp| <= 1 % of the current velocity jump; dU_t1: velocity jump "
         "of the column profile at t1 [m/s]; G_sim = ln A(t1) - ln A(t0) "
         "(windowed FFT, width 2 local KH wavelengths, a quadratic in x removed "
         "from w in each window); G_lsa = integral of the "
         "LSA growth rate of the instantaneous column profile over the same "
         "window; G_glob: global Fourier modes (periodic flat control only; its "
         "rows are 4 positions of the same window); err_base_*: max |u_CROCO - "
         "u_1D| / max |u_1D| of the column profile against a 1D forced column "
         "model at 4 and 8 s; err_shape_*: the same with depth means removed; "
         "ubar_*: depth mean of the CROCO column [m/s]; force_var(_lin): max "
         "relative change of the column-integrated force over the run (up to "
         "t1). Times in s.\n\n")
    if not os.path.exists(p):
        return s + "No finished case yet.\n"
    rows = list(csv.DictReader(open(p)))
    cols = ["x", "D", "delta", "kdelta", "t_peak", "t0", "t1", "n_fit", "dU_t1", "G_sim", "G_lsa",
            "G_glob", "err_base_4s", "err_base_8s",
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
