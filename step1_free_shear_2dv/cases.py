"""Step 1 case definitions: 2DV tanh shear layer, flat bottom, periodic in x.

Base flow  U(z) = U0 tanh((z - z0)/delta), z0 = -h/2, depth mean removed.
Non-dimensional groups:
  Re  = U0 delta / nu         (viscosity)
  conf = delta / h            (confinement by bottom and surface)
  Fr  = U0 / sqrt(g h)        (free surface; LSA assumes rigid lid)
  Ma  = U0 / c_s              (NBQ pseudo-compressibility)
  delta/dz, dx/dz             (resolution)
Every sweep changes one parameter from BASE.
"""
import copy
import numpy as np

K_MAX_INVISCID = 0.4446     # Michalke (1964): most unstable k*delta, unbounded tanh

BASE = dict(
    h=1.0,              # depth [m]
    U0=0.25,            # half velocity jump [m/s] (Delta U = 0.5 m/s)
    delta=0.1,          # tanh half-thickness [m]
    Re=500.0,           # U0*delta/nu
    n_lambda=4,         # Lx in units of 2*pi*delta/K_MAX_INVISCID
    dz_per_delta=10,    # delta/dz
    dx_over_dz=1.0,
    csound=20.0,        # NBQ sound speed [m/s]
    cfl_ac=0.3,         # c_s * dtfast / dx
    bulk_beta=0.3,      # NBQ bulk viscosity visc2_nbq * dtfast * sum(1/dx_i^2). Needed:
                        # with visc2_nbq = 0 any mean current (even uniform,
                        # unsheared) blows up through a surface mode; linear
                        # KH growth is unchanged between beta = 0.075 and 0.3.
    ndtfast=20,
    t_end_nd=70.0,      # run length in delta/U0 (linear phase ends near 45)
    out_dt_nd=1.25,     # output interval in delta/U0
    amp_w_nd=1e-4,      # seed max|w'| / U0
    kseed_delta=1.5,    # seed all x-modes with k*delta <= this
    adv="C4",           # "C4": centred (UV_HADV_C4/UV_VADV_C2/W_HADV_C4/W_VADV_C2)
                        # "WENO5": WENO5 everywhere (implicitly dissipative)
    nbq_wdif=True,      # vertical viscosity on w
    nu_override=None,   # set nu [m2/s] directly (e.g. 0 for WENO-only ILES)
    np_xi=1,            # MPI ranks along x (1 = serial)
    seed=1,
)


def derived(c):
    """Grid, time step and output settings from the physical parameters."""
    d = {}
    d["nu"] = c["U0"] * c["delta"] / c["Re"] if c["nu_override"] is None else c["nu_override"]
    d["N"] = int(round(c["dz_per_delta"] * c["h"] / c["delta"]))
    dz = c["h"] / d["N"]
    Lx = c["n_lambda"] * 2 * np.pi * c["delta"] / K_MAX_INVISCID
    LLm = int(8 * round(Lx / (c["dx_over_dz"] * dz) / 8))   # multiple of 8 (MPI)
    d.update(Lx=Lx, LLm=LLm, dx=Lx / LLm, dz=dz, MMm=1, dy=Lx / LLm)
    if c.get("n_lambda_y", 0) > 0:                         # 3D (step 2b)
        Ly = c["n_lambda_y"] * 2 * np.pi * c["delta"] / K_MAX_INVISCID
        MMm = int(4 * round(Ly / d["dx"] / 4))
        d.update(Ly=Ly, MMm=MMm, dy=Ly / MMm)
    dtfast = c["cfl_ac"] * d["dx"] / c["csound"]
    d["dt"] = c["ndtfast"] * dtfast
    d["dtfast"] = dtfast
    # bulk_beta = visc2_nbq * dtfast * sum over horizontal directions of 1/dx^2
    # (explicit diffusion: must stay below 1/2; in 3D both directions count)
    inv2 = 1.0 / d["dx"] ** 2 + (1.0 / d["dy"] ** 2 if d["MMm"] > 1 else 0.0)
    d["visc2_nbq"] = c["bulk_beta"] / (dtfast * inv2)
    tU = c["delta"] / c["U0"]
    d["nwrt"] = max(1, int(round(c["out_dt_nd"] * tU / d["dt"])))
    d["out_dt"] = d["nwrt"] * d["dt"]
    d["nsteps"] = int(np.ceil(c["t_end_nd"] * tU / d["out_dt"])) * d["nwrt"]
    d["t_end"] = d["nsteps"] * d["dt"]
    d["cfl_adv"] = 2 * c["U0"] * d["dt"] / d["dx"]
    d["Fr"] = c["U0"] / np.sqrt(9.81 * c["h"])
    d["Ma"] = c["U0"] / c["csound"]
    d["conf"] = c["delta"] / c["h"]
    d["Re_eff"] = c["U0"] * c["delta"] / d["nu"] if d["nu"] > 0 else np.inf
    return d


def make_cases():
    cases = {}

    def add(name, **kw):
        c = copy.deepcopy(BASE)
        c.update(kw)
        c["name"] = name
        cases[name] = c

    add("base")
    # resolution (delta/dz); finest one in parallel
    add("res05", dz_per_delta=5)
    add("res20", dz_per_delta=20, np_xi=4)
    # viscosity (Re = U0 delta / nu)
    for Re in (50, 100, 250, 1000, 2000):
        add(f"Re{Re:04d}", Re=float(Re))
    # low Re (surf-zone eddy viscosity range): slower growth, longer runs
    for Re in (5, 10, 20):
        add(f"Re{Re:04d}", Re=float(Re), t_end_nd=160.0, out_dt_nd=2.5)
    # confinement delta/h, by changing the depth at fixed delta
    for conf in (0.05, 0.2, 0.3, 0.4):
        add(f"conf{int(round(conf*100)):02d}", h=BASE["delta"] / conf,
            np_xi=2 if conf < 0.1 else 1)
    # shear strength at fixed nu (nu of the base case): Re and Fr change
    nu_base = BASE["U0"] * BASE["delta"] / BASE["Re"]
    for U0 in (0.1, 0.5):
        add(f"U{int(round(U0*100)):03d}", U0=U0, Re=U0 * BASE["delta"] / nu_base)
    # advection scheme: implicit numerical dissipation of WENO5
    add("weno5", adv="WENO5")
    add("weno5_nu0", adv="WENO5", nu_override=0.0)
    # NBQ numerics
    add("cs10", csound=10.0)
    add("cs40", csound=40.0)
    add("nowdif", nbq_wdif=False)
    add("bulk01", bulk_beta=0.1)
    return cases


CASES = make_cases()
