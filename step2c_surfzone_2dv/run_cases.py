"""Step 2c runner: the step-1 runner with the step-2c cases (derived2c) and
inputs (make_inputs below). The flow starts from rest; only a small seed
perturbation and the dye are set. The body force (SURF_BODYFORCE) is
compiled in from runs/<case>/surf_bodyforce.h, written by setup.
  python3 run_cases.py list | setup <case> | run <case> --cores 4 | sherlock <case>
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step1_free_shear_2dv"))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import run_cases as rc                                            # noqa: E402  (step-1 runner)
from crocoio import write_grid, write_initial, write_initial_slope  # noqa: E402

spec = importlib.util.spec_from_file_location("cases2c", os.path.join(HERE, "cases.py"))
cases2c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases2c)


def setup_eta(c, d, xr, h):
    """Steady setup of the forcing at rho points: g d(eta)/dx = depth-mean
    force per unit mass, zero mean over the wet cells (volume unchanged)."""
    dx = d["dx"]
    xu = 0.5 * (xr[1:] + xr[:-1]) + d["x_off"]
    Du = 0.5 * (h[1:] + h[:-1])
    X = np.clip((xu - c["bf_x0_basin"]) / (c["bf_x1_basin"] - c["bf_x0_basin"]), 0, 1)
    X = 0.5 * (1 - np.cos(np.pi * X))
    s = np.linspace(-1, 0, 401)
    Fbar = np.array([c["bf_F0"] * Xi * (1 - np.exp(-(D / c["bf_Dtaper"]) ** 2)) * np.trapezoid(
        0.5 * (1 + np.tanh((s * D + c["bf_alpha"] * D) / (c["bf_beta"] * D))), s)
        if D > 2 * c["D_wetdry"] else 0.0 for Xi, D in zip(X, Du)])
    eta = np.concatenate([[0.0], np.cumsum(Fbar * dx / 9.81)])
    wet = h > 2 * c["D_wetdry"]
    eta -= eta[wet].mean()
    return eta


def make_inputs(c, d, rd):
    LLm, N, dx = d["LLm"], d["N"], d["dx"]
    al, be = c["bf_alpha"], c["bf_beta"]
    xr = (np.arange(LLm + 2) - 0.5) * dx                  # grid coordinate (0 at the wall)
    h = np.repeat(cases2c.depth(c, xr + d["x_off"])[None], 3, axis=0)
    write_grid(os.path.join(rd, "grd.nc"), LLm, 1, dx, dx, h)
    # single-wavelength seed at the local KH wavelength, k delta = K_SEED with
    # delta = beta D(x) (chirped along the slope), capped where lambda < 10 dx
    if c["flat"]:
        k0 = c["K_SEED"] / d["delta_res"]
        return write_initial(os.path.join(rd, "ini.nc"), LLm, 1, N, dx, dx, h,
                             lambda z, hl: np.zeros_like(z),
                             lambda z, hl: np.sin(np.pi * (z + hl) / hl),
                             amp_w=c["amp_w"], kmax=k0, seed=c["seed"],
                             phase=lambda xx: k0 * xx,
                             dye_of_z=lambda z, hl: 0.5 * (1 + np.tanh((z + al * hl) / (be * hl))))

    def taper(D, x):        # seed: 0 at the wall and at the shoreline
        return (1 - np.exp(-(x / c["L_seed_wall"]) ** 2)) * (1 - np.exp(-(D / c["bf_Dtaper"]) ** 2))

    xu = np.arange(LLm + 1) * dx
    Du = np.maximum(cases2c.depth(c, xu + d["x_off"]), 1e-6)
    ku = np.minimum(c["K_SEED"] / (c["bf_beta"] * Du), 2 * np.pi / (10 * dx))
    phi_u = np.concatenate([[0.0], np.cumsum(0.5 * (ku[1:] + ku[:-1]) * dx)])

    return write_initial_slope(
        os.path.join(rd, "ini.nc"), LLm, N, dx, h, c["D_wetdry"],
        lambda z, D: np.zeros_like(z),
        lambda z, zb, D: np.sin(np.pi * (z - zb) / D),
        amp_w=c["amp_w"], kmax=0.0, seed=c["seed"],
        phase=lambda xx: np.interp(xx, xu, phi_u),
        zeta0=setup_eta(c, d, xr, h[1]) if c.get("init_setup") else None,
        # dye: 1 in the forced layer, 0 below (same tanh as the force)
        dye_of_z=lambda z, zb, D: 0.5 * (1 + np.tanh((z - zb - D + al * D) / (be * D))),
        taper=taper)


if __name__ == "__main__":
    rc.CASES = cases2c.CASES
    rc.RUNS = os.path.join(HERE, "runs")
    rc.derived = cases2c.derived2c
    rc.make_inputs = make_inputs
    rc.main()
