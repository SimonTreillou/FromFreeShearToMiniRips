"""Set up, compile and run step-1 cases.

  python3 run_cases.py list
  python3 run_cases.py setup base Re0100 ...     (or 'all')
  python3 run_cases.py run   base Re0100 ...     (or 'all'; --cores 4)
  python3 run_cases.py sherlock <case> [--time 12:00:00 --partition serc]
                                   (writes runs/<case>/jobsub; then sbatch it)

Each case lives in runs/<name>/ (not versioned): filled templates, grd.nc,
ini.nc, the croco executable, his.nc, croco.log and case.json (parameters,
derived quantities, CROCO commit).
"""
import argparse
import json
import os
import string
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from crocoio import write_grid, write_initial          # noqa: E402
from profiles import case_profile                      # noqa: E402
from cases import CASES, derived                       # noqa: E402

CROCO_SRC = os.environ.get("CROCO_SRC", "/home/user/my_croco/OCEAN")
RUNS = os.path.join(HERE, "runs")

ADV = {"C4": dict(uv_hadv="C4", uv_vadv="C2", w_hadv="C4", w_vadv="C2"),
       "WENO5": dict(uv_hadv="WENO5", uv_vadv="WENO5",
                     w_hadv="WENO5", w_vadv="WENO5")}


def fill(template, out, values):
    with open(os.path.join(HERE, "templates", template)) as f:
        txt = string.Template(f.read()).substitute(values)
    with open(out, "w") as f:
        f.write(txt)


def patch_id():
    """sha1 of the SURF_BODYFORCE patch (step 2c), stored in case.json."""
    import hashlib
    p = os.path.join(HERE, "..", "common", "croco_patches", "surf_bodyforce.patch")
    return "surf_bodyforce.patch sha1 " + hashlib.sha1(open(p, "rb").read()).hexdigest()


def git_commit(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def renml(name):
    """Rewrite croco.nml and case.json from the current case definition,
    without regenerating inputs or recompiling (run-length changes only)."""
    c = CASES[name]
    d = derived(c)
    rd = os.path.join(RUNS, name)
    fill("croco.nml", os.path.join(rd, "croco.nml"), template_values(c, d))
    meta = json.load(open(os.path.join(rd, "case.json")))
    meta.update(case=c, derived=d)
    with open(os.path.join(rd, "case.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    print(f"{name}: t_end={d['t_end']:.1f}s steps={d['nsteps']}")


def template_values(c, d):
    vals = dict(name=c["name"], mpi="define" if ncores(c["name"]) > 1 else "undef",
                ns_periodic="define" if d["MMm"] > 1 else "undef", nbq_wdif="define" if c["nbq_wdif"] else "undef",
                ew_periodic="undef" if c.get("closed_x") else "define",     # step 2c: walls in x
                wet_dry="define" if c.get("wet_dry") else "undef",
                D_wetdry=f"{c.get('D_wetdry', 0.001):g}",
                pgf_flat="undef" if c.get("slope") else "define",
                nbq_freeslip="define" if c.get("slope") else "undef",
                surf_bodyforce="define" if c.get("bf_F0") else "undef",   # step 2c
                LLm=d["LLm"], MMm=d["MMm"], N=d["N"],
                np_xi=c["np_xi"], np_eta=c.get("np_eta", 1), dt=f"{d['dt']:.6e}",
                ndtfast=c["ndtfast"], ninfo=max(1, d["nwrt"]),
                end_date=time.strftime("%Y-%m-%d %H:%M:%S",
                                       time.gmtime(946684800 + d["t_end"])),
                csound=c["csound"], visc2_nbq=f"{d['visc2_nbq']:.6e}", nwrt=d["nwrt"], nrst=d["nsteps"],
                nu=f"{d['nu']:.6e}", out_v=".true." if d["MMm"] > 1 else ".false.")
    vals.update(ADV[c["adv"]])
    return vals


def make_inputs(c, d, rd):
    """grd.nc and ini.nc for a flat bottom, periodic in x (steps 1, 1b, 2b).
    Step 2c replaces this function (sloping bottom, walls)."""
    LLm, MMm, N = d["LLm"], d["MMm"], d["N"]
    h = np.full((MMm + 2, LLm + 2), c["h"])
    write_grid(os.path.join(rd, "grd.nc"), LLm, MMm, d["dx"], d["dy"], h)
    U_of_z, _, envelope, dye, (Uscale, Lscale) = case_profile(c)
    kseed = c["kseed_delta"] / (c["delta"] if c.get("profile", "tanh") == "tanh" else c["h"])
    return write_initial(os.path.join(rd, "ini.nc"), LLm, MMm, N, d["dx"], d["dy"], h,
                         U_of_z, envelope, amp_w=c["amp_w_nd"] * c["U0"],
                         kmax=kseed, lmax=c.get("lseed_delta", 0.0) / c["delta"],
                         seed=c["seed"], dye_of_z=dye)


def setup(name):
    c = CASES[name]
    d = derived(c)
    rd = os.path.join(RUNS, name)
    os.makedirs(rd, exist_ok=True)

    vals = template_values(c, d)
    fill("cppdefs.h", os.path.join(rd, "cppdefs.h"), vals)
    fill("param.h", os.path.join(rd, "param.h"), vals)
    fill("croco.nml", os.path.join(rd, "croco.nml"), vals)
    if c.get("bf_F0"):                                   # step 2c: body-force parameters
        fill("surf_bodyforce.h", os.path.join(rd, "surf_bodyforce.h"),
             {k: f"{d[k] if k in d else c[k]:.6e}" for k in
              ("bf_F0", "bf_alpha", "bf_beta", "bf_x0", "bf_x1", "bf_Dtaper")})
        # CROCO's rhs3d.F with the SURF_BODYFORCE patch, compiled instead of
        # the CROCO one (jobcomp copies local *.F over the sources)
        subprocess.run(["patch", "-s", "-o", os.path.join(rd, "rhs3d.F"),
                        os.path.join(CROCO_SRC, "rhs3d.F"),
                        os.path.join(HERE, "..", "common", "croco_patches", "surf_bodyforce.patch")],
                       check=True)

    info = make_inputs(c, d, rd)

    # --- compile (jobcomp builds in ./Compile)
    log = open(os.path.join(rd, "build.log"), "w")
    subprocess.run(["cp", os.path.join(CROCO_SRC, "jobcomp"), rd], check=True)
    r = subprocess.run(["./jobcomp", "--src", CROCO_SRC, "--jobs", "4"], cwd=rd,
                       stdout=log, stderr=subprocess.STDOUT)
    ok = os.path.exists(os.path.join(rd, "croco")) and r.returncode == 0
    meta = dict(case=c, derived=d, init=info, croco_src=CROCO_SRC,
                croco_commit=git_commit(CROCO_SRC), repo_commit=git_commit(HERE),
                build_ok=ok)
    if c.get("bf_F0"):
        meta["croco_patch"] = patch_id()
    with open(os.path.join(rd, "case.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    # keep the run directory light: remove build tree and croco helper files
    subprocess.run("rm -rf Compile namelist_* kRGB61.txt* ncjoin partit",
                   shell=True, cwd=rd)
    print(f"{name}: LLm={d['LLm']} N={d['N']} dt={d['dt']:.2e} steps={d['nsteps']} "
          f"Re={d['Re_eff']:.0f} build={'ok' if ok else 'FAILED'}", flush=True)
    return ok


def sherlock(name, walltime, partition):
    """Write a SLURM script for Sherlock in runs/<name>/ (templates/jobsub)."""
    rd = os.path.join(RUNS, name)
    if not os.path.exists(os.path.join(rd, "croco")):
        print(f"{name}: no croco executable yet, run setup first")
    step = os.path.basename(os.path.dirname(os.path.abspath(RUNS)))
    fill("jobsub", os.path.join(rd, "jobsub"),
         dict(name=name, ntasks=ncores(name), walltime=walltime,
              partition=partition, step=step))
    print(f"{name}: wrote {os.path.join(rd, 'jobsub')} ({ncores(name)} tasks, {walltime})")


def ncores(name):
    return CASES[name]["np_xi"] * CASES[name].get("np_eta", 1)


def cmd(name):
    np_ = ncores(name)
    if np_ > 1:
        return ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(np_),
                "./croco", "croco.nml"]
    return ["./croco", "croco.nml"]


def run_all(names, cores):
    """Simple scheduler: start cases while the number of busy cores <= cores."""
    names = [n for n in names if os.path.exists(os.path.join(RUNS, n, "croco"))]
    queue = sorted(names, key=lambda n: -ncores(n))  # big jobs first
    running = {}
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT="1",
               OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", OMP_NUM_THREADS="1")
    while queue or running:
        for n, (p, t0, f) in list(running.items()):
            if p.poll() is not None:
                f.close()
                status = "ok" if "MAIN: DONE" in open(os.path.join(RUNS, n, "croco.log")).read() \
                    else f"FAILED ({p.returncode})"
                print(f"{time.strftime('%H:%M:%S')} done {n} in {time.time()-t0:.0f}s: {status}",
                      flush=True)
                del running[n]
        busy = sum(ncores(n) for n in running)
        for n in list(queue):
            if busy + ncores(n) <= cores:
                rd = os.path.join(RUNS, n)
                f = open(os.path.join(rd, "croco.log"), "w")
                p = subprocess.Popen(cmd(n), cwd=rd, stdout=f, stderr=subprocess.STDOUT, env=env)
                running[n] = (p, time.time(), f)
                busy += ncores(n)
                queue.remove(n)
                print(f"{time.strftime('%H:%M:%S')} start {n} ({ncores(n)} cores)", flush=True)
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "setup", "renml", "run", "sherlock"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--time", default="12:00:00", help="Sherlock wall time")
    ap.add_argument("--partition", default="serc", help="Sherlock partition")
    a = ap.parse_args()
    names = list(CASES) if (not a.names or a.names == ["all"]) else a.names
    if a.action == "list":
        for n in names:
            d = derived(CASES[n])
            print(f"{n:10s} LLm={d['LLm']:5d} MMm={d['MMm']:4d} N={d['N']:4d} dt={d['dt']:.2e} "
                  f"steps={d['nsteps']:6d} cells*steps={d['LLm']*d['MMm']*d['N']*d['nsteps']:.2e} "
                  f"Re={d['Re_eff']:.0f} conf={d['conf']:.2f} Fr={d['Fr']:.3f} Ma={d['Ma']:.3f}")
    elif a.action == "setup":
        for n in names:
            setup(n)
    elif a.action == "renml":
        for n in names:
            renml(n)
    elif a.action == "sherlock":
        for n in names:
            sherlock(n, a.time, a.partition)
    else:
        run_all(names, a.cores)


if __name__ == "__main__":
    main()
