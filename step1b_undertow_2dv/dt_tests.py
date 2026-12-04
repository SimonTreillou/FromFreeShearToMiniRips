"""Time-step tests for the surface mode found in the first step-1b runs.

2DV, flat bottom, small domain (Lx = 1.41 m), delta/dz = 5, as step 1b
otherwise. Each test changes one setting from its reference. Diagnostic:
max |w| at the surface w-level over time.

  python3 dt_tests.py list | setup all | run all --cores 4 | summary

Runs go to runs_dt/ (not versioned). 'summary' writes ../results/dt_tests.csv.
Names: profile (par = parabolic undertow Re_h = 1e4, bl10 = with bed layer,
tanh = step-1 profile with U0 = 0.3 m/s), then the changed setting, then
ndtfast (slow dt = ndtfast * dtfast, dtfast = 2.9e-4 s unless cfl/cs change).
"""
import copy
import csv
import glob
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step1_free_shear_2dv"))
import run_cases as rc           # noqa: E402  (step-1 runner)
from cases import BASE           # noqa: E402

spec = importlib.util.spec_from_file_location("cases1b", os.path.join(HERE, "cases.py"))
cases1b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases1b)

SHORT = dict(n_lambda=1, t_end_nd=180.0, out_dt_nd=2.5)    # 60 s
LONG = dict(n_lambda=1, t_end_nd=500.0, out_dt_nd=5.0)     # 167 s
PAR = cases1b.CASES["par_Re1e4"]
BL10 = cases1b.CASES["bl10_Re1e4"]
TANH = dict(copy.deepcopy(BASE), U0=0.3, dz_per_delta=5)

TESTS = {}


def add(name, base, length, **kw):
    c = copy.deepcopy(base)
    c.update(length)
    c.update(kw)
    c["name"] = name
    TESTS[name] = c


add("par_ndt20", PAR, SHORT, ndtfast=20)
add("par_weno_ndt20", PAR, SHORT, ndtfast=20, adv="WENO5")
add("par_dz10_ndt20", PAR, SHORT, ndtfast=20, dz_per_delta=10)
add("par_b045_ndt20", PAR, SHORT, ndtfast=20, bulk_beta=0.45)
add("par_seedlow_ndt20", PAR, SHORT, ndtfast=20, kseed_delta=6.0)
add("par_precise_ndt20", PAR, SHORT, ndtfast=20, nbq_precise=True)
add("par_cfl015_ndt20", PAR, SHORT, ndtfast=20, cfl_ac=0.15)
add("par_cs40_ndt20", PAR, SHORT, ndtfast=20, csound=40.0)
add("tanh_ndt20", TANH, SHORT, ndtfast=20)
add("tanh_ndt10", TANH, SHORT, ndtfast=10)
add("bl10_ndt20", BL10, SHORT, ndtfast=20)
add("bl10_ndt10", BL10, SHORT, ndtfast=10)
add("par_ndt10", PAR, LONG, ndtfast=10, out_dt_nd=2.5)
add("par_ndt05", PAR, LONG, ndtfast=5)
add("par_cs40_ndt10", PAR, LONG, ndtfast=10, csound=40.0)
add("par_weno_ndt10", PAR, LONG, ndtfast=10, adv="WENO5")
add("par_Re3e3_ndt10", PAR, LONG, ndtfast=10, nu_override=PAR["U0"] * PAR["h"] / 3e3)

_fill = rc.fill


def fill(template, out, values):
    """Step-1 template filling, plus NBQ_PRECISE for the test that asks for it."""
    _fill(template, out, values)
    if template == "cppdefs.h" and TESTS.get(values["name"], {}).get("nbq_precise"):
        s = open(out).read().replace("#define NBQ ", "#define NBQ_PRECISE\n#define NBQ ", 1)
        open(out, "w").write(s)


def summary(runs, out):
    from netCDF4 import Dataset
    times = (20, 40, 60, 100, 167)
    rows = []
    for rd in sorted(glob.glob(os.path.join(runs, "*/"))):
        name = os.path.basename(rd[:-1])
        meta = __import__("json").load(open(os.path.join(rd, "case.json")))
        with Dataset(os.path.join(rd, "his.nc")) as nc:
            t = np.array(nc["time"][:])
            ws = np.abs(np.array(nc["w"][:, -1, 1, 1:-1])).max(1)
            us = np.array(nc["u"][:, -1, 1, :-1]).mean(1)
        done = "MAIN: DONE" in open(os.path.join(rd, "croco.log")).read()
        r = dict(name=name, dt=meta["derived"]["dt"], dtfast=meta["derived"]["dtfast"],
                 t_last=float(t[-1]), finished=done)
        for s in times:
            r[f"wsurf_{s}s"] = float(ws[np.argmin(abs(t - s))]) if s <= t[-1] + 1 else ""
        r.update(usurf_t0=float(us[0]), usurf_last=float(us[-1]))
        rows.append(r)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    rc.CASES = TESTS
    rc.RUNS = os.path.join(HERE, "runs_dt")
    rc.fill = fill
    if sys.argv[1:2] == ["summary"]:
        summary(rc.RUNS, os.path.join(HERE, "..", "results", "dt_tests.csv"))
    else:
        rc.main()
