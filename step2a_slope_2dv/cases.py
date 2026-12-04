"""Step 2a case definitions: as step 1 (2DV, initial-value problem, no
forcing) over the WaveBasin_CROCO bathymetry:

  flat bottom h0 = 0.4 m from the offshore wall (x = 0, where the wave maker
  is in the basin) to the beach toe at x = 3 m, planar 1/15 beach crossing
  still water at x = 9 m, dry beach up to the closed wall at x = 11 m
  (wet/dry, D_wetdry = 1 mm). h = h0 - slope max(x - xtoe, 0), as in
  WaveBasin_CROCO base/ana_grid.F.

Initial profiles U(z, D), D = local water depth, zero net flux per column
(common/crocoio.py: write_initial_slope):
  tanh_fixed    step-1 tanh, fixed delta, centred at a fixed depth z0 below
                still water (upper part of the column). Where the bed rises
                into the layer the confinement grows; where the whole column
                is on one side of the layer, U - mean -> 0.
  undertow_local  step-1b bed-layer undertow scaled with the local depth
                (delta_b = 0.1 D), amplitude tapered to 0 at the shoreline:
                Us(D) = U0 (1 - exp(-(D/D_taper)^2)).
Both are tapered to 0 near the offshore wall over L_wall = 1 m, where the
zero-flux base flow has to turn (a recirculation cell; w ~ 0.1 U0 there).
Scales: step-1 base transposed, delta = 0.04 m (delta/h0 = 0.1),
U0 = 0.1 m/s, Re = U0 delta / nu = 500. ndtfast = 5 (README numerical notes).
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "step1_free_shear_2dv"))
from cases import BASE, K_MAX_INVISCID, derived   # noqa: E402  (step-1 definitions)

BASE2A = copy.deepcopy(BASE)
BASE2A.update(profile="tanh_fixed", h=0.4, U0=0.1, delta=0.04, Re=500.0,
              z0=-0.1,               # tanh centre [m] below still water
              xtoe=3.0, slope=1.0 / 15.0, Lbasin=11.0,
              closed_x=True, wet_dry=True, D_wetdry=0.001,
              L_wall=1.0,            # taper length at the offshore wall [m]: the zero-flux
                                     # base flow turns there (w ~ U h / L_wall)
              D_taper=0.05,          # undertow_local: shoreline taper depth [m]
              delta_b_over_D=0.1,    # undertow_local: bed-layer thickness / D
              dz_per_delta=5,        # offshore delta/dz (sigma: dz shrinks shoreward)
              ndtfast=5, kseed_delta=1.5,
              t_end_nd=70.0, out_dt_nd=1.25, np_xi=4)


def derived2a(c):
    """Step-1 derived quantities with Lx = basin length (n_lambda chosen so)."""
    c1 = dict(c, n_lambda=c["Lbasin"] * K_MAX_INVISCID / (2 * np.pi * c["delta"]))
    d = derived(c1)
    d["x_shore"] = c["xtoe"] + c["h"] / c["slope"] if c["slope"] > 0 else None
    d["Re_h0"] = c["U0"] * c["h"] / d["nu"]
    return d


def make_cases():
    cases = {}

    def add(name, **kw):
        c = copy.deepcopy(BASE2A)
        c.update(kw)
        c["name"] = name
        cases[name] = c

    ut = dict(profile="undertow_local", kseed_delta=3.0,   # k h0 <= 30
              t_end_nd=500.0, out_dt_nd=5.0)
    add("s2a_tanh")
    add("s2a_ut", **ut)
    # flat-bottom control (same walls, no beach): checks the local diagnostic
    add("s2a_flat_tanh", slope=0.0)
    # Sherlock: delta/dz = 10
    add("s2a_tanh_hr", dz_per_delta=10, np_xi=16)
    add("s2a_ut_hr", dz_per_delta=10, np_xi=16, **ut)
    return cases


CASES = make_cases()
