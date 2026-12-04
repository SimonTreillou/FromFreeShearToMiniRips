"""Step 1b case definitions: as step 1 (2DV, flat bottom, periodic in x,
initial-value problem) but with undertow-like profiles (common/profiles.py):

  undertow     parabola, onshore Us at the surface, -Us/2 at the bed, zero net
               flux, no inflection point (Rayleigh-stable)
  undertow_bl  same with a bed layer of thickness delta_b (U = U' = 0 at the
               bed): offshore jet above the bed, inflection point

Re_h = Us h / nu. 'delta' only sets the grid (delta/dz) and the time unit
delta/Us used by t_end_nd and out_dt_nd (step-1 conventions).
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "step1_free_shear_2dv"))
from cases import BASE, derived   # noqa: E402,F401

BASE1B = copy.deepcopy(BASE)
BASE1B.update(profile="undertow_bl", h=1.0, U0=0.3, delta=0.1, delta_b=0.1,
              n_lambda=3,            # Lx = 3 * 14.1 delta = 4.2 h
              dz_per_delta=5,        # dz = h/50 (delta_b/dz = 5; tanh at 5: sigma within 2% of LSA)
              kseed_delta=30.0,      # seed all modes with k h <= 30
              t_end_nd=500.0, out_dt_nd=5.0,
              ndtfast=5)             # slow dt = 1.5e-3 s: with 20 or 10 a surface mode blows up
                                     # before t_end (dt_tests.py, README numerical notes)


def make_cases():
    cases = {}

    def add(name, Re_h, **kw):
        c = copy.deepcopy(BASE1B)
        c.update(kw)
        c["nu_override"] = c["U0"] * c["h"] / Re_h
        c["Re_h"] = Re_h
        c["name"] = name
        cases[name] = c

    add("par_Re1e4", 1e4, profile="undertow")
    add("bl10_Re1e4", 1e4)
    add("bl10_Re3e3", 3e3)
    add("bl10_Re1e3", 1e3)
    add("bl20_Re1e4", 1e4, delta_b=0.2)
    return cases


CASES = make_cases()
