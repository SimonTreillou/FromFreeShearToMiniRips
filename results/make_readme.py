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
- Step 2a, flagged for review (draft diagnostic, not yet defined):
  - Window W = 2 lambda_KH: the resolved wavenumbers are spaced by about
    0.22 / delta, so only two or three of them fall in 0.1 <= k delta <= 1.1.
  - The base flow is not forced and the basin is closed. The dye interface
    (dye = 0.5) near the offshore wall rises from z = -0.10 m to -0.036 m by
    35 delta/U0 and to -0.028 m by 69 delta/U0, at x = 1 and 2 m. This is the
    same in s2a_tanh and in the flat-bottom control s2a_flat_tanh. By
    69 delta/U0 the raised interface reaches x = 3 m (both cases) and x = 4 m
    (z = -0.011 m, both cases).
  - s2a_tanh: the fixed-depth layer (z0 = -0.1 m) meets the bed at x = 7.5 m.
    At 35 and 69 delta/U0 there is no dye = 0.5 crossing at x = 6 and 7 m.
    No fit window (n_fit = 0) at x = 2.5, 3.0, 3.5 and 7.0 m.
  - s2a_flat_tanh: sigma_sim ranges from -0.046 (x = 2.5 m) to 0.138, and
    sigma_lsa_mean from 0.082 to 0.133, over a flat bottom.
  - Stations x = 2.5, 3.0 and 3.5 m have the toe (slope break at x = 3 m) in
    their window. There max |w_hp| at t = 0 is 1.6e-3 m/s (s2a_tanh) and
    1.4e-3 m/s (s2a_ut), above the 0.01 U0 threshold of the fit window, so
    their fit windows are empty or short.
  - s2a_ut (500 delta/U0): max |w| goes from 6.0e-3 m/s at t = 0 to 4.7e-2 m/s
    at 250 delta/U0; max |u| from 0.093 to about 0.117 m/s. The dye at
    x < 4 m is overturned by 250 delta/U0 (figure). A dye front 2 to 4 cells
    wide in the lower half of the column sits at x = 2.66 m (250 delta/U0)
    and x = 1.16 m (495 delta/U0); u and w are smooth across it.
- Step 2c, flagged for review (draft diagnostic, not yet defined):
  - Forcing check, flat periodic control (s2c_flat): column profile within
    0.1 % of the 1D forced column model at 4 and 8 s.
  - s2c_flat (x = 7.5 m stands for D = 0.1 m): Delta ln A = 6.29 (window),
    6.32 (global modes), integral of sigma_LSA = 7.04 over [4.0, 12.4] s;
    0.65 vs 1.38 over [4, 7] s; 5.64 vs 5.66 over [7, 12.4] s.
  - s2c_base, column profiles: CROCO columns have a depth mean that the 1D
    model (setup established instantly) does not have: +0.0035 to
    +0.0082 m/s at 4 s, -0.0019 to -0.0053 m/s at 8 s. With the depth
    means removed, the profiles differ from the 1D model by 0.5 to 2.9 % at
    4 s and 2.6 to 16 % at 8 s (largest shoreward).
  - s2c_base, A(t) has an early maximum (t of about 1 to 4 s) and a minimum
    near 6.5 to 7 s at x >= 6.5 m, inside the default window (start 4 s).
    The G_*_8s columns start the window at 8 s instead.
  - s2c_base: at x = 6.0, 6.25, 6.5 and 7.25 m the selected k is the lowest
    resolved bin (k delta about 0.22). The windows at 6.0 and 6.25 m reach
    into the forcing ramp (x = 5 to 6 m), where the largest |w| sits at
    early times (x = 5.45 m).
  - s2c_base dye (figure): billows between x of about 7.3 and 8.3 m at 14 s.
    Stations beyond 7.5 m are not analysed (delta/dx < 5 there).
- All runs: NBQ. Unless the case changes it: bulk viscosity beta = 0.3 (summed over horizontal directions),
  c_s = 20 m/s, rigid-lid LSA.
"""


def step2a():
    """One table per case (one row per station along the slope)."""
    p = os.path.join(HERE, "step2a", "summary.csv")
    s = ("## Step 2a: shear layer on the 1/15 planar slope, 2DV (DRAFT diagnostic)\n\n"
         "Local growth rates at stations along x (windowed FFT of w, width 2 lambda_KH), "
         "compared with the LSA of the local column profile at the local depth D. "
         "The diagnostic is a draft, to be defined: see `step2a_slope_2dv/analyse.py` "
         "and the method notes. Non-dimensional with the global delta and U0; fit_t0 and fit_t1 in s.\n\n")
    if not os.path.exists(p):
        return s + "No finished case yet.\n"
    rows = list(csv.DictReader(open(p)))
    cols = ["x", "D", "delta_over_D", "kdelta", "sigma_sim_nd", "sigma_lsa_t0_nd",
            "sigma_lsa_mean_nd", "sigma_lsa_t0_max_nd", "fit_t0", "fit_t1", "n_fit"]
    for n in dict.fromkeys(r["name"] for r in rows):
        rr = [r for r in rows if r["name"] == n]
        s += f"### {n}\n\n{table(rr, cols, f)}\n\nFigure: [{n}](step2a/figs/{n}.png)\n\n"
    return s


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
         "G_*_8s: G_sim and G_lsa with the window starting at 8 s.\n\n")
    if not os.path.exists(p):
        return s + "No finished case yet.\n"
    rows = list(csv.DictReader(open(p)))
    cols = ["x", "D", "delta", "kdelta", "t0", "t1", "n_fit", "dU_t1", "G_sim", "G_lsa",
            "G_glob", "G_sim_8s", "G_lsa_8s", "err_base_4s", "err_base_8s",
            "err_shape_4s", "err_shape_8s", "ubar_4s", "ubar_8s"]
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
    parts.append(step2a())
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
