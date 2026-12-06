# From free shear to mini-rips

A ladder of CROCO simulations from a classical free shear layer to a planar
beach with possible mini-rips.

| Step | Configuration | Status |
|------|---------------|--------|
| 1  | 2DV, flat bottom, no waves, tanh shear layer, initial-value problem. Validation against linear stability analysis (LSA); sensitivity to Re (5 to 2000), shear, confinement, numerics | done: 23 cases (see results/README.md) |
| 1b | as 1, undertow-like profiles: parabolic (no inflection point) and parabolic with a bed layer (inflection point) | done: 5 cases, ndtfast = 5 (see numerical notes) |
| 2a | as 1 over the WaveBasin_CROCO beach, unforced | dropped (Dec 2026), replaced by 2c (forced base flow). Code and results are in the git history (commit 9a71558) |
| 2b | as 1, 3D: secondary instability, i.e. the "mini-rips" of this project (see below) | preliminary coarse run done (delta/dz = 5, ndtfast = 5); 3D phase not finished at t_end. `s2b_hr` (delta/dz = 10, 2 x 2 wavelengths, 200 delta/U0) ready for Sherlock |
| 2c | 2DV, surf zone of the WaveBasin_CROCO beach only (wall at x = 4.5 m, shoreline at 9 m, wet/dry), flow from rest forced by a body force in an upper layer, constant in time (a roller-like momentum input, `SURF_BODYFORCE`); primary (KH) billows at the base of the forced layer | coarse local runs done (s2c_base_flatstart, flat control s2c_flat, diagnostic tests); forcing checked against a 1D column model; early disturbance identified as the basin seiche. Ready for Sherlock: s2c_base (initial setup), a 7-case sweep (Re, forcing, layer depth and thickness) and s2c_hr (delta/dz = 10); growth diagnostic is a draft |
| 3  | 3D + sloping bottom, no waves; onshore surface stress drives a pseudo-undertow (setup plus return flow) | waits for the basin geometry |
| 4a | as 3, undertow-shaped wave-averaged forcing **without** vortex force | not started |
| 4b | as 4a **with** vortex force (Stokes drift x vorticity, Craik-Leibovich) | not started |
| 5  | wave-resolving, monochromatic, shore-normal, long-crested waves (target: the wave basin) | not started |

All steps use CROCO's non-hydrostatic kernel (`NBQ`). Current focus: 2DV
runs and the primary billows (step 2c).

**Mini-rips (definition used here).** The secondary, three-dimensional
instability of the shear-instability billows: the streamwise filaments and rib
structures seen in the model, aligned cross-shore and alternating alongshore.
They are much smaller than rip currents, about 5-10 m alongshore in the field.

**Lift-up (hypothesis to test in 1b/2b).** The undertow is bounded by the bed,
spans the whole depth and is roughly parabolic. A parabola has no inflection
point, so by Rayleigh's criterion it has no inviscid modal (KH-type)
instability. Any modal instability must come from the near-bed layer or from the
near-surface region (see step 1b). Wall-bounded shear flows without an
inflection point can still amplify perturbations strongly through non-modal
transient growth, the lift-up mechanism (Ellingsen & Palm 1975; Landahl 1980;
Butler & Farrell 1992). Weak streamwise (here cross-shore) vortices move slow
and fast fluid vertically and create streaks: alongshore-alternating bands of
stronger and weaker offshore flow, with spacing set by the depth. These would
look like small, alongshore-periodic offshore jets, which makes lift-up a
candidate for mini-rips alongside the secondary instability of KH billows. It
needs a non-modal LSA (optimal transient growth, 3D Orr-Sommerfeld-Squire)
and 3D runs. Neither is implemented yet: step 1b is 2DV with a modal LSA.

## Layout

```
common/
  lsa.py           linear stability solver (Chebyshev, CROCO's viscous operator)
  profiles.py      base profiles: tanh, parabolic undertow, undertow with bed layer
  crocoio.py       CROCO grid / initial netCDF writer (divergence-free seed)
  diagnostics.py   Fourier-mode amplitudes and growth-rate fits
step1_free_shear_2dv/
  templates/       cppdefs.h, param.h, croco.nml with ${placeholders}
  cases.py         base case and sweeps (one parameter changed per case)
  run_cases.py     setup / compile / run (runs/<case>/, not versioned)
  analyse.py       sigma(k) from CROCO vs LSA, figures, summary table
  templates/jobsub SLURM script for Sherlock (run_cases.py sherlock <case>)
step1b_undertow_2dv/   cases.py + run_cases.py (uses step-1 templates and runner),
                       dt_tests.py (time-step tests of the surface mode)
step2b_free_shear_3d/  cases.py + run_cases.py (3D, periodic in x and y), analyse.py
step2c_surfzone_2dv/   cases.py, run_cases.py (surf-zone domain, body force), analyse.py
                       (1D column check of the forcing, draft growth diagnostic)
results/<step>/    per-case JSON, summary.csv, figures (versioned, small)
```

## Model

CROCO from [SimonTreillou/my_croco](https://github.com/SimonTreillou/my_croco)
(`dev` branch). The commit used is stored in each `runs/<case>/case.json`. All
steps use a non-analytical configuration (`testcase_name = ''`), with grid and
initial state written by `common/crocoio.py`. Steps 1 to 2b use unmodified
CROCO. Step 2c adds the `SURF_BODYFORCE` key, kept in this repository as a
patch of CROCO's `rhs3d.F` (`common/croco_patches/surf_bodyforce.patch`,
against my_croco `dev` d5a190f). `run_cases.py setup` writes the patched
`rhs3d.F` and the case's `surf_bodyforce.h` into the run directory; jobcomp
compiles these local files instead of the CROCO ones, so CROCO itself is not
modified. The patch hash is stored in `case.json`.
The step-2c bathymetry follows
[SimonTreillou/WaveBasin_CROCO](https://github.com/SimonTreillou/WaveBasin_CROCO)
(`base/ana_grid.F`: h = h0 - slope max(x - xtoe, 0)); the wave maker is
replaced by a closed wall.

## Running step 1

Needs gfortran, netCDF-Fortran and OpenMPI, plus Python with numpy, scipy,
matplotlib, netCDF4.

```bash
cd step1_free_shear_2dv
export CROCO_SRC=/path/to/my_croco/OCEAN
python3 run_cases.py list            # cases, grid sizes, cost
python3 run_cases.py setup all       # inputs + compile each case
python3 run_cases.py run all --cores 4
python3 analyse.py                   # results/step1/
```

Steps 1b and 2b reuse the step-1 templates and runner:

```bash
cd step1b_undertow_2dv && python3 run_cases.py setup all && python3 run_cases.py run all
python3 ../step1_free_shear_2dv/analyse.py --runs runs --out ../results/step1b
cd ../step2b_free_shear_3d && python3 run_cases.py setup all && python3 run_cases.py run all
python3 analyse.py                   # results/step2b/
```

Step 2c (setup applies `common/croco_patches/surf_bodyforce.patch`; needs `patch`):

```bash
cd step2c_surfzone_2dv && python3 run_cases.py setup s2c_flat s2c_base && python3 run_cases.py run s2c_flat s2c_base
python3 analyse.py                   # results/step2c/
```

Cost: about 1e-6 core-seconds per cell and time step with ndtfast = 5
(measured on the 4-core s2b_Re500 run).

## Running on Sherlock

The cases ending in `_hr` (s2b_hr, s2c_hr), and the step-2c base case and
sweep, are meant for Sherlock. On a login node, with the modules of
`step1_free_shear_2dv/templates/jobsub` loaded (gcc, openmpi, netcdf, hdf5,
netcdf-c, netcdf-fortran) and Python with numpy, scipy, matplotlib, netCDF4:

```bash
export CROCO_SRC=$HOME/my_croco/OCEAN
cd step2b_free_shear_3d
python3 run_cases.py setup s2b_hr                       # inputs + compile (login node)
python3 run_cases.py sherlock s2b_hr --time 12:00:00    # writes runs/s2b_hr/jobsub
cd runs/s2b_hr && sbatch jobsub
```

```bash
cd ../.. && python3 analyse.py s2b_hr   # after the run: results/step2b/
```

The job runs CROCO in `$SCRATCH/FromFreeShearToMiniRips/<step>/<case>`,
links `his.nc` back into `runs/<case>/` and writes `croco.log` there, so the
analysis scripts work unchanged (the 2b analysis reads `his.nc` one record at
a time). The partition (`serc`), node constraint and modules are those of
WaveBasin_CROCO's `base/jobsub`; change them with `--partition` or in the
template.

| case | cells | steps | MPI ranks | estimate | his.nc |
|---|---|---|---|---|---|
| s2b_hr | 280 x 280 x 100 | 105 680 | 64 (8 x 8) | about 250 core-h | about 10 GB |
| s2c_hr | 4800 x 100 | 266 700 | 16 | about 30 core-h | about 1.8 GB |
| s2c_base, s2c_Re250, s2c_Re1000, s2c_a03, s2c_a05 | 2400 x 50 | 134 633 | 8 | about 4 core-h each | about 0.45 GB each |
| s2c_F001 (t_end 30 s) | 2400 x 50 | 200 000 | 8 | about 6 core-h | about 0.7 GB |
| s2c_F004 (t_end 15 s) | 2400 x 50 | 100 000 | 8 | about 3 core-h | about 0.35 GB |
| s2c_b015 | 1600 x 33 | 88 900 | 8 | about 1 core-h | about 0.2 GB |

The estimates use the cost measured here; Sherlock nodes may differ.
s2c_base_flatstart (2400 x 50, 134 633 steps) took 3515 s on 4 cores.

Step 2c, all Sherlock cases (about 60 core-h in total):

```bash
cd step2c_surfzone_2dv
CASES="s2c_base s2c_Re250 s2c_Re1000 s2c_F001 s2c_F004 s2c_a03 s2c_a05 s2c_b015 s2c_hr"
python3 run_cases.py setup $CASES                       # inputs, patch, compile (login node)
python3 run_cases.py sherlock $CASES --time 02:00:00
python3 run_cases.py sherlock s2c_hr --time 06:00:00    # longer wall time for the fine case
for c in $CASES; do (cd runs/$c && sbatch jobsub); done
```

After the runs (the LSA takes a few minutes per case; use an interactive
node, e.g. `sh_dev`):

```bash
python3 analyse.py $CASES && python3 ../results/make_readme.py
```

Step-2c sweep (one parameter changed from s2c_base, base resolution
delta/dz = 5): Re = 250 and 1000; F0 = 0.01 and 0.04 m/s2 (run length
scaled as F0^-1/2: 30 and 15 s); alpha = 0.3 and 0.5; beta = 0.15 (Re kept
at 500, so nu = 4.0e-6 m2/s; dx = 3 mm, N = 33).

## Numerical notes

- Non-hydrostatic (`NBQ`) is required. KH billows have aspect ratio O(1), and
  hydrostatic KH growth rates increase without bound with k.
- CROCO NBQ applies no horizontal viscosity to `w`, and vertical viscosity only
  with `NBQ_WDIF`. The LSA (`common/lsa.py`) uses this same anisotropic
  operator, so the comparison is with the equations CROCO actually solves.
- The NBQ bulk viscosity `visc2_nbq` must be > 0 when there is a mean current.
  With `visc2_nbq = 0`, a uniform current with no shear and no perturbation
  structure blows up through a free-surface mode within a few seconds. The
  setting used is beta = visc2_nbq dt_fast * sum_i 1/dx_i^2 = 0.3, summed
  over the horizontal directions, close to the stock `KH_INST` test case.
  Linear KH growth rates were identical for beta = 0.075 and 0.3 (case
  `bulk01` checks beta = 0.1). It is an explicit diffusion, so beta must stay
  below 1/2: a 3D run with 0.3 per direction (total 0.6) blew up at step 4.
- **Surface mode and slow time step.** With a surface current, w at the top
  level can grow from round-off at short wavelengths, and the mean surface
  current then drifts. It depends on the slow time step dt and on the grid.
  Bulk viscosity (beta = 0.45) and the seed have no effect on it. WENO5 and a
  larger viscosity reduce it, and `NBQ_PRECISE` blows up sooner. Small 2DV
  tests (Lx = 1.41 m, delta/dz = 5; `step1b_undertow_2dv/dt_tests.py`, full
  table in `results/dt_tests.csv`), max |w| at the surface:

  | test | dt [s] | at 60 s [m/s] | at 167 s [m/s] |
  |---|---|---|---|
  | parabolic undertow, ndtfast 20 | 5.9e-3 | 0.97 | |
  | parabolic undertow, ndtfast 10 | 2.9e-3 | 3.9e-6 | 2.6e-3 |
  | parabolic undertow, ndtfast 5 | 1.5e-3 | 2.6e-7 | 5.7e-8 |
  | parabolic undertow, delta/dz = 10, ndtfast 20 | 2.9e-3 | 0.20 | |
  | bed-layer undertow, ndtfast 20 / 10 | 5.9e-3 / 2.9e-3 | 1.3 / 2.7e-6 | |
  | tanh, U0 = 0.3 m/s, ndtfast 20 / 10 | 5.9e-3 / 2.9e-3 | 1.3 / 1.1e-5 | |

  Steps 1b and 2b therefore use ndtfast = 5. Step 1 used ndtfast = 20
  (dt = 3e-3 s at delta/dz = 10). At the end of each step-1 fit window,
  surface w is at most 1e-5 m/s (U050: 6.4e-5), i.e. at most 1.5 % of
  max |w|. Late in their runs, res05 and cs10 (dt = 6e-3 s) reach 0.54 and
  0.026 m/s at the surface. The first step-1b runs (ndtfast = 20) are kept in
  `results/step1b_ndtfast20/` for reference.
- The LSA assumes a rigid lid, so it has no free-surface modes.
  Fr = U0/sqrt(gh) is below 0.16 in all cases. CROCO has no rigid-lid option
  (NBQ always solves the free surface), so the runs keep it; it is also the
  configuration of steps 3 to 5 and gives a surface signature.
- **Sloping bed (step 2c).** Without `NBQ_FREESLIP`, NBQ sets w = 0 at the bed
  (`step3d_w.F`, `step3d_fast.F`). Over a slope with near-bed flow this
  contradicts the free-slip bed: a first sloping-bed test (dropped step 2a)
  grew a bottom-level jet of 0.5 m/s at the beach toe within 0.5 s. `NBQ_FREESLIP` (w = u dz_b/dx
  at the bed) is defined for sloping cases, after `cppdefs_dev.h`, which
  undefines it. On a flat bed the two are identical.
- **Sloping-bed initial state.** The seed comes from a streamfunction on the
  sigma grid (`write_initial_slope`): zero net flux in every column,
  discrete flux divergence about 1e-17.
- The shear layer is not forced (steps 1 to 2b): it thickens by viscous
  diffusion. The analysis therefore also runs the LSA on the simulated mean
  profile over the fit window.
- **Step-2c forcing.** A surface stress alone (constant nu, free-slip bed)
  gives forced profiles without an inflection point. The LSA (h = 0.2 m,
  nu = 8e-6 m2/s) gives a largest growth rate of -0.027 1/s for the steady
  profile (stress balanced by the setup) and -0.005 to -0.015 1/s during
  spin-up from rest (diffusive layer 0.02 to 0.08 m). A force spread over an
  upper 0.05 m layer with a tanh-shaped base gives +1.75 1/s. Step 2c uses
  such a layer force (`SURF_BODYFORCE`), with base and thickness scaled
  with the local depth.
- **CROCO time.** CROCO's `time` is in seconds since a reference date (from
  the units of the initial file), not since the start of the run. Code that
  needs the elapsed time must use `time - time_start`.
- **Step-2c forcing in time.** The forcing is constant from t = 0 (no ramp).
  An earlier version ramped it up over 5 s; those runs were replaced.
  `analyse.py` checks that the column-integrated force at each station stays
  constant (it depends on the local depth h + zeta): `force_var` in the
  results, at most 0.9 % up to the end of the linear windows.
- **Seeds (step 2c onward, standing choice).** Local growth diagnostics use
  a single-wavelength seed at the local KH wavelength (k delta = 0.4446 with
  the local delta; chirped along the slope). With a random multi-wavelength
  seed, the 2-wavelength analysis window of the flat control gave Delta ln A
  from 5.07 to 6.62 at 8 positions (global mode 5.99, same 4-10 s window);
  with the single-wavelength seed all positions give the global value
  (5.98). A single-wavelength seed in 2DV does not seed subharmonics
  (pairing).
- **Step-2c early disturbance: basin seiche.** Switching the forcing on at
  t = 0 in the closed basin excites long-wave (seiche) modes (periods 8.6 and
  4.7 s for modes 1 and 2 of the wall-to-shoreline basin). A 1D linear
  long-wave model with the depth-mean forcing reproduces CROCO's free surface
  and depth-mean velocity over the first 4 to 5 s (e.g. zeta at x = 5 m:
  -1.218 vs -1.227 mm at 2 s; depth-mean u at x = 7 m: 9.88 vs 9.98 mm/s).
  The depth-mean velocity reaches about 2 cm/s near the shore (x = 8.5 m). A
  forcing-only run without seed has the same early signal; a seed-only run
  without forcing has none. The seiche's w is basin-scale and close to linear
  in depth; it leaked into the KH Fourier bin of the 2-wavelength windows and
  made A(t) irregular before about 5 s. `analyse.py` therefore removes a
  quadratic in x from w in each window before the FFT (flat control
  unchanged: 4.46 vs 4.48). The depth means of the column profiles (`ubar`)
  are the seiche velocity. Option `init_setup` (test case s2c_dbg_setup)
  starts from the steady setup of the forcing instead of a flat surface; the
  forcing stays constant from t = 0 and the seiche is about 10 to 50 times
  smaller over the first 6 s.
- **Step-2c forcing check.** On the flat periodic control, the column profile
  matches a 1D forced diffusion model to 0.04 % of its maximum at 4 and 8 s.

## References

Cited from memory: check each one before reuse.

- Butler, K. M. & Farrell, B. F. (1992). Three-dimensional optimal perturbations in viscous shear flow. *Phys. Fluids A* 4, 1637.
- Ellingsen, T. & Palm, E. (1975). Stability of linear flow. *Phys. Fluids* 18, 487.
- Landahl, M. T. (1980). A note on an algebraic instability of inviscid parallel shear flows. *J. Fluid Mech.* 98, 243.
- Michalke, A. (1964). On the inviscid instability of the hyperbolic-tangent velocity profile. *J. Fluid Mech.* 19, 543.
- Trefethen, L. N. (2000). *Spectral Methods in MATLAB*. SIAM.
