"""Step 2a runner: the step-1 runner with the step-2a cases, the basin length
(derived2a) and the sloping-bottom inputs (make_inputs below).
  python3 run_cases.py list | setup <case> | run <case> --cores 4 | sherlock <case>
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step1_free_shear_2dv"))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import run_cases as rc                              # noqa: E402  (step-1 runner)
from crocoio import write_grid, write_initial_slope  # noqa: E402
from profiles import undertow_bl                     # noqa: E402

spec = importlib.util.spec_from_file_location("cases2a", os.path.join(HERE, "cases.py"))
cases2a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases2a)


def bathymetry(c, x):
    """WaveBasin_CROCO: h = h0 - slope max(x - xtoe, 0) (negative = dry)."""
    return c["h"] - c["slope"] * np.maximum(x - c["xtoe"], 0.0)


def profile_2a(c):
    """U(z, D), envelope(z, zb, D), dye(z, zb, D), taper(D, x) for a case."""
    U0, dl, L = c["U0"], c["delta"], c["Lbasin"]

    def wall(x):            # 0 at both walls, 1 away from them
        return (1 - np.exp(-(x / c["L_wall"]) ** 2)) * (1 - np.exp(-((L - x) / c["L_wall"]) ** 2))

    if c["profile"] == "tanh_fixed":
        z0 = c["z0"]

        def U(z, D):
            return U0 * np.tanh((z - z0) / dl)

        def env(z, zb, D):
            return np.exp(-((z - z0) / (2 * dl)) ** 2) * np.sin(np.pi * (z - zb) / D)

        def dye(z, zb, D):
            return 0.5 * (1.0 + np.tanh((z - z0) / dl))

        def taper(D, x):
            return wall(x)
    elif c["profile"] == "undertow_local":
        f = undertow_bl(1.0, 1.0, c["delta_b_over_D"])     # on s = z/D in [-1, 0]

        def U(z, D):
            return U0 * f(z / D)[0]

        def env(z, zb, D):
            return np.sin(np.pi * (z - zb) / D)

        def dye(z, zb, D):
            return (z - zb) / D

        def taper(D, x):
            return wall(x) * (1 - np.exp(-(D / c["D_taper"]) ** 2))
    else:
        raise ValueError(c["profile"])
    return U, env, dye, taper


def make_inputs(c, d, rd):
    LLm, N, dx = d["LLm"], d["N"], d["dx"]
    xr = (np.arange(LLm + 2) - 0.5) * dx
    h = np.repeat(bathymetry(c, xr)[None], 3, axis=0)
    write_grid(os.path.join(rd, "grd.nc"), LLm, 1, dx, dx, h)
    U, env, dye, taper = profile_2a(c)
    return write_initial_slope(os.path.join(rd, "ini.nc"), LLm, N, dx, h, c["D_wetdry"],
                               U, env, amp_w=c["amp_w_nd"] * c["U0"],
                               kmax=c["kseed_delta"] / c["delta"], seed=c["seed"],
                               dye_of_z=dye, taper=taper)


if __name__ == "__main__":
    rc.CASES = cases2a.CASES
    rc.RUNS = os.path.join(HERE, "runs")
    rc.derived = cases2a.derived2a
    rc.make_inputs = make_inputs
    rc.main()
