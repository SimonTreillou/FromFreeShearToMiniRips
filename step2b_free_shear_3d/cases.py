"""Step 2b case definitions: as step 1 (tanh shear layer, flat bottom), in 3D,
periodic in x and y, to look for the secondary (3D) instability.

Same parameters as the step-1 base case except:
  n_lambda_y   spanwise extent in units of the primary KH wavelength
  lseed_delta  seed spanwise modes with |l| delta <= this
  dz_per_delta coarser than step 1 (cost)
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "step1_free_shear_2dv"))
from cases import BASE, derived   # noqa: E402,F401  (step-1 definitions)

BASE3D = copy.deepcopy(BASE)
BASE3D.update(n_lambda=2, n_lambda_y=1, lseed_delta=1.5, dz_per_delta=5,
              t_end_nd=100.0, out_dt_nd=2.5, np_xi=2, np_eta=2,
              ndtfast=5)   # as step 1b: smaller slow dt against the surface mode (README)


def make_cases():
    cases = {}

    def add(name, **kw):
        c = copy.deepcopy(BASE3D)
        c.update(kw)
        c["name"] = name
        cases[name] = c

    add("s2b_Re500")
    # Sherlock (see README): finer, wider in y, longer. 64 MPI ranks.
    add("s2b_hr", dz_per_delta=10, n_lambda_y=2, t_end_nd=200.0,
        np_xi=8, np_eta=8)
    return cases


CASES = make_cases()
