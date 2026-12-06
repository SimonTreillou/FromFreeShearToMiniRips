"""Step 2c case definitions: primary (KH) billows in the surf zone, 2DV,
forced by a body force in an upper layer (a roller-like momentum input).

Domain: the shoreward part of the WaveBasin_CROCO profile
  h = h0 - slope (x - xtoe), h0 = 0.4 m, xtoe = 3 m, slope 1/15, shoreline
  at x = 9 m. Closed wall at x_wall = 4.5 m (h = 0.3 m), dry beach up to
  x_end = 9.3 m (wet/dry). x below is the basin coordinate; the CROCO grid
  starts at 0 at the wall (x_grid = x - x_wall).

Forcing (SURF_BODYFORCE: common/croco_patches/surf_bodyforce.patch, applied
to CROCO's rhs3d.F at setup), x direction only, constant in time from t = 0:
  F = F0 X(x) T(D) 0.5 (1 + tanh((z - zeta + alpha D) / (beta D)))
  D local water depth. The layer base and its thickness scale with D, so
  the forced profile has the same shape (in z/D) at every x:
    alpha = 0.4   base of the forced layer at 0.4 D below the surface
    beta  = 0.1   tanh half-thickness of the base = 0.1 D
                  (as step 1 base: delta/h = 0.1, layer near mid-depth)
  X(x): 0 for x <= 5 m, raised cosine to 1 at x = 6 m (surf zone x >= 6 m,
        3 m from the shoreline); the ramp sets where the forced upper flow
        turns (w ~ U alpha D / 1 m).
  T(D) = 1 - exp(-(D / 0.02 m)^2).
  F0 = 0.02 m/s2 per unit mass in the layer (depth mean about 0.4 F0,
  balanced by the setup once it forms; equivalent surface stress
  0.4 F0 D, about 1.6e-3 m2/s2 at D = 0.2 m). The flow starts from rest
  and is not steady: the velocity jump across the layer base grows by
  about F0 per second (1D column estimate, D = 0.133 m: 0.08, 0.16 and
  0.24 m/s at 4, 8 and 12 s) until the layer goes unstable.
Viscosity: Re = U0 delta_ref / nu = 500 with U0 = 0.1 m/s and
  delta_ref = beta D(x = 7 m) = 13.3 mm, so nu = 2.67e-6 m2/s.
Resolution: uniform sigma levels, so delta/dz = beta N everywhere;
  dx = delta(x_res) / dz_per_delta with x_res = 7.5 m (D = 0.1 m), the
  shallowest analysis station.
Seed: a single wavelength at the local KH wavelength, k delta = 0.4446 with
  delta = beta D(x), so its wavelength follows the local depth along the
  slope (capped where it would be shorter than 10 dx); vertical shape
  sin(pi (z - z_b) / D); max |w'| = 1e-5 m/s. (Standing choice: always a
  single-wavelength seed for local growth diagnostics.)
Control s2c_flat: flat bottom D = D(7.5 m) = 0.1 m, periodic in x (8 local KH
  wavelengths), the same forcing with X = 1 everywhere and no setup (the
  depth mean accelerates). Checks the local diagnostic on a parallel flow.
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "step1_free_shear_2dv"))
from cases import BASE, K_MAX_INVISCID   # noqa: E402  (step-1 defaults: csound, cfl_ac, bulk_beta, adv)

BASE2C = copy.deepcopy(BASE)
BASE2C.update(
    h=0.4, xtoe=3.0, slope=1.0 / 15.0,  # WaveBasin_CROCO profile (h = h at the toe)
    x_wall=4.5, x_end=9.3,              # domain [m, basin coordinate]
    closed_x=True, wet_dry=True, D_wetdry=0.001,
    bf_F0=0.02, bf_alpha=0.4, bf_beta=0.1,
    bf_x0_basin=5.0, bf_x1_basin=6.0,   # X(x) ramp [m, basin coordinate]
    bf_Dtaper=0.02,
    U0=0.1, Re=500.0, x_ref=7.0,        # nu = U0 beta D(x_ref) / Re
    dz_per_delta=5, x_res=7.5,          # delta/dz; dx from delta at x_res
    dx_over_dz=1.0, ndtfast=5,
    t_end=20.0, out_dt=0.2,             # [s]
    amp_w=1e-5,                         # seed: max|w'| [m/s]
    K_SEED=K_MAX_INVISCID,              # seed: single wavelength, k delta = K_SEED with the
                                        # local delta = beta D(x) (see run_cases.make_inputs)
    L_seed_wall=0.2,                    # seed tapered to 0 at the wall over this length
    init_setup=True,                    # initial free surface = steady setup of the forcing
                                        # (no seiche at the start; README numerical notes)
    stations=[6.0, 6.25, 6.5, 6.75, 7.0, 7.25, 7.5],
    np_xi=8, flat=False)


def depth(c, x):
    """h at basin coordinate x (negative on the dry beach)."""
    if c["flat"]:
        return np.full_like(np.asarray(x, float), c["h_flat"])
    return c["h"] - c["slope"] * np.maximum(np.asarray(x, float) - c["xtoe"], 0.0)


def derived2c(c):
    d = {}
    # reference depths from the sloping WaveBasin profile, also for s2c_flat
    # (same nu and grid spacing as s2c_base)
    D = lambda xb: c["h"] - c["slope"] * max(xb - c["xtoe"], 0.0)
    d["N"] = int(round(c["dz_per_delta"] / c["bf_beta"]))
    d["delta_ref"] = c["bf_beta"] * D(c["x_ref"])
    d["nu"] = c["U0"] * d["delta_ref"] / c["Re"]
    delta_res = c["bf_beta"] * D(c["x_res"])
    dx = c["dx_over_dz"] * delta_res / c["dz_per_delta"]
    if c["flat"]:
        Lx = 8 * 2 * np.pi * delta_res / K_MAX_INVISCID
        x_off = c["x_res"]                       # the flat case stands for this station
        d.update(bf_x0=-2.0, bf_x1=-1.0)         # X = 1 everywhere
    else:
        Lx = c["x_end"] - c["x_wall"]
        x_off = c["x_wall"]
        d.update(bf_x0=c["bf_x0_basin"] - x_off, bf_x1=c["bf_x1_basin"] - x_off)
    LLm = int(8 * round(Lx / dx / 8))
    d.update(Lx=Lx, LLm=LLm, dx=Lx / LLm, dy=Lx / LLm, MMm=1, x_off=x_off,
             dz_res=D(c["x_res"]) / d["N"], delta_res=delta_res)
    dtfast = c["cfl_ac"] * d["dx"] / c["csound"]
    d.update(dtfast=dtfast, dt=c["ndtfast"] * dtfast)
    d["visc2_nbq"] = c["bulk_beta"] / (dtfast / d["dx"] ** 2)
    d["nwrt"] = max(1, int(round(c["out_dt"] / d["dt"])))
    d["out_dt"] = d["nwrt"] * d["dt"]
    d["nsteps"] = int(np.ceil(c["t_end"] / d["out_dt"])) * d["nwrt"]
    d["t_end"] = d["nsteps"] * d["dt"]
    d["x_shore"] = c["xtoe"] + c["h"] / c["slope"] if c["slope"] > 0 else None
    # step-1 runner listing fields
    d["Re_eff"] = c["Re"]
    d["conf"] = c["bf_beta"]
    d["Fr"] = 0.25 / np.sqrt(9.81 * D(c["x_ref"]))     # jump about 0.25 m/s
    d["Ma"] = 0.25 / c["csound"]
    d["tau_equiv_ref"] = c["bf_alpha"] * c["bf_F0"] * D(c["x_ref"])
    return d


def make_cases():
    cases = {}

    def add(name, **kw):
        c = copy.deepcopy(BASE2C)
        c.update(kw)
        c["name"] = name
        cases[name] = c

    add("s2c_base")
    # same CROCO options as s2c_base except periodic in x and no wet/dry
    add("s2c_flat", flat=True, h_flat=float(depth(BASE2C, BASE2C["x_res"])),
        closed_x=False, wet_dry=False, np_xi=4, stations=[7.5])
    # Sherlock: delta/dz = 10 (N = 100), dx halved
    add("s2c_hr", dz_per_delta=10, np_xi=16)
    # Sweep at base resolution (delta/dz = 5), one parameter at a time. The
    # run length scales with the forcing time scale, t_end ~ F0^-1/2.
    add("s2c_Re250", Re=250.0)
    add("s2c_Re1000", Re=1000.0)
    add("s2c_F001", bf_F0=0.01, t_end=30.0)
    add("s2c_F004", bf_F0=0.04, t_end=15.0)
    add("s2c_a03", bf_alpha=0.3)
    add("s2c_a05", bf_alpha=0.5)
    add("s2c_b015", bf_beta=0.15)
    # Earlier local run of the base case with a flat initial surface (the
    # seiche is excited at the start); kept for the diagnosis in the README
    add("s2c_base_flatstart", init_setup=False, np_xi=4)
    # Diagnostic tests of the early disturbance (first 6 s, flat initial
    # surface, output every 0.02 s): forcing without seed, seed without forcing
    dbg = dict(t_end=6.0, out_dt=0.02, np_xi=2, init_setup=False)
    add("s2c_dbg_noseed", amp_w=0.0, **dbg)
    add("s2c_dbg_noforce", bf_F0=0.0, **dbg)
    # initial free surface = steady setup of the forcing (no seiche at start)
    add("s2c_dbg_setup", init_setup=True, t_end=6.0, out_dt=0.2, np_xi=4)
    return cases


CASES = make_cases()
