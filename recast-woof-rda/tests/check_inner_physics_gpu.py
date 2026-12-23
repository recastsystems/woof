"""Check full-size inner physics on cut.nc, excluding dynamics and TEMPO.

Run with a radiation stride in steps. Append "local" for six isolated
directions or "control" for a 13-block control-space direction and Jb.
Use "control solver" to check the L-BFGS driver's raw gradient at zero.
Append "stations" to include direct station observations and take a step.
Use "control cadence MODE" for the nine-size column test. MODE lists
radiation (R), land (L) and boundary layer (P), in that order. Use
RLP_freeze_mom or RLP_freeze_all to test the optional reverse holds.
The default uses a state-space direction. All columns are manufactured.
"""

import hashlib
import inspect
import json
import sys
import time
from collections import defaultdict
from types import SimpleNamespace as NS

import cupy as cp
import netCDF4 as nc
import numpy as np
from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D
from woof_rda.engines.fdcheck import direction
from woof_rda.engines.fourdvar.inner_physics_control_and_obs import (
    eval_all7_inner_physics_extra_obs as extra,
)
from woof_rda.engines.fourdvar.inner_physics_model import (
    InnerPhysicsCompiledHrrrv5Model as Model,
)
from woof_rda.engines.fourdvar.obs_and_b_gpu import (
    eval_prog_state_obs_and_cotangent as core,
)
from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import (
    PblSfclayF32Adjoint as Surface,
)
from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import (
    RadiationF32Adjoint,
    RucLsmF32Adjoint,
)

with nc.Dataset("cut.nc") as f:
    f.set_auto_mask(False)
    a, eoc, coe, neoc, lat, lon = [
        f[k][:]
        for k in (
            "angleEdge",
            "edgesOnCell",
            "cellsOnEdge",
            "nEdgesOnCell",
            "latCell",
            "lonCell",
        )
    ]
n, e, k = len(lat), len(a), 59
assert (n, e) == (94592, 284904)
print(
    cp.cuda.runtime.getDeviceProperties(0)["name"], cp.__version__, n, e, k, flush=True
)
# Exercise just these cost kernels without creating a whole forecast trajectory.
m = Model.__new__(Model)
m.n_cells, m.nz, m.n_edges = n, k, e
m.n_cells_pad, m.n_edges_pad = n + 1, e + 1
m.max_edges = eoc.shape[1]
m.lat_cell, m.lon_cell = lat, lon
m.mesh = NS(arrays={"angleEdge": a})
# Least squares at each cell in the tangent plane, followed by a Cartesian rotation.
angles = a[np.maximum(eoc - 1, 0)]
uv = np.stack((np.cos(angles), np.sin(angles)), axis=2) * (eoc > 0)[:, :, None]
local = np.linalg.pinv(uv).transpose(0, 2, 1)
east = np.stack((-np.sin(lon), np.cos(lon), np.zeros(n)), axis=1)
north = np.stack(
    (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=1
)
rec = local[:, :, 0:1] * east[:, None, :] + local[:, :, 1:2] * north[:, None, :]
m._build_wind_projection_gpu(rec, eoc.astype("i"), neoc, coe.astype("i"), None)
m.pbl_mod = Surface(k, n, n + 1, 25.0)
m.zz_d = cp.ones((k, n), "f")
m.zm_d = m.zz_d * 150
m.fzm_d, m.fzp_d = cp.full(k + 1, 0.45, "f"), cp.full(k + 1, 0.55, "f")
m.rho_edge_pad_d = cp.ones((k, e + 1), "f")
m.rho_edge0_d = m.rho_edge_pad_d[:, :e]
o = cp.ones(n, "f")
m.tskin0_d, m.smois0_d, m.vegfra_d, m.landmask_d, m.z0_d = (
    o * 295,
    o * 0.30,
    o * 0.5,
    o * 0,
    o * 0.1,
)
ix = cp.arange(n, dtype="i")
ip = GpuObsInterp3D(
    n,
    k,
    ix,
    (ix + 13) % n,
    (ix + 2) % n,
    o * 0.5,
    o * 0.3,
    o * 0.2,
    ix * 0 + 20,
    ix * 0 + 21,
    o * 0.6,
    o * 0.4,
)
clear = (ix % 5) == 0
obs = NS(
    cell_idx=ix,
    lev_idx=ix * 0 + 20,
    n_obs=n,
    interp=ip,
    valid_t=o,
    valid_qv=o,
    valid_uv=o,
    t_obs=o * 280,
    qv_obs=o * 0.001,
    u_obs=o * 3,
    v_obs=o * 1,
    w_t=o,
    w_qv=o,
    w_uv=o,
    inv_sig_uv=o * 0.5,
    inv_sig_t=o * 0.6,
    inv_sig_qv=o * 500,
    tb_c08=o * 245,
    tb_c09=o * 250,
    tb_c10=o * 255,
    bias_c08=0.0,
    bias_c09=0.0,
    bias_c10=0.0,
    fed=o * 8,
    inv_sigma=o * 0.5,
    weight=o,
    z_obs=cp.where(clear, 0 * o, o * 38),
    is_clear_air=clear,
    vr_obs=o * 8,
    sin_az_cos_el=o * 0.6,
    cos_az_cos_el=o * 0.78,
    sin_el=o * 0.18,
    rh_target=o * 0.93,
)
z = cp.ones((n, k), "f")
args = {
    "z_slot": obs,
    "vr_slot": obs,
    "rh_slot": obs,
    "asos_slot": obs,
    "n0r_cnz": z * 8e6,
    "n0g_cnz": z * 4e6,
    "rhog_cnz": z * 400,
    "hail_cnz": z * 0.5,
}


def new():
    return {
        key: cp.zeros(sh, "f")
        for key, sh in {
            "rho": (k, n + 1),
            "rho_theta": (k, n + 1),
            "rho_u": (k, e + 1),
            "rho_w": (k + 1, n + 1),
            "scalars": (8 if "control" in sys.argv else 6, k, n + 1),
            "tskin": (n + 1,),
        }.items()
    }


x, d = new(), new()
x["rho"][:] = 1
x["rho_theta"][:] = 269
x["rho_theta"][0] = 300
x["tskin"][:] = 295
x["rho_w"][:] = 0.45
x["rho_u"][:, :e] = cp.asarray(8 * np.cos(a) + 2 * np.sin(a), dtype="f")
x["scalars"][0] = 0.00018
x["scalars"][0, 0] = 0.005
x["scalars"][2] = 0.0002
x["scalars"][4] = 0.0004
x["scalars"][5] = 0.0001
d["rho_theta"][:] = 1.0
d["rho"][:] = -0.001
d["rho_w"][:] = 0.1
d["rho_u"][:, :e] = x["rho_u"][:, :e] * 0.05
d["tskin"][:] = 0.7
for j, v in [(0, 0.00008), (2, 0.00002), (4, 0.00003), (5, 0.00001)]:
    d["scalars"][j] = v
steps = 36
cadence = sys.argv[2:4] == ["control", "cadence"]
mode = "RLP"
if cadence:
    modes = ("RLP", "RP", "RL", "R", "LP", "P", "L", "RLP_freeze_mom", "RLP_freeze_all")
    if len(sys.argv) != 5 or sys.argv[-1] not in modes:
        raise ValueError(f"Expected one of {modes}")
    mode = sys.argv[-1]
m.enable_rad, m.enable_lsm, m.enable_pbl = (key in mode for key in "RLP")
m._k_pbl = 28
m.dt = 25.0
m.rad_step_interval = int(sys.argv[1])
m._pbl_mod_k = Surface(28, n, n + 1, m.dt)
m.lsm_mod = RucLsmF32Adjoint(n, n + 1, m.dt)
m.rad_mod = RadiationF32Adjoint(k, n, n + 1, m.dt * m.rad_step_interval)
m.prof = defaultdict(float)
m.freeze_pbl_diff_coeff_ad = False
m.freeze_pbl_mom_diff_coeff_ad = (
    inspect.signature(Model.__init__).parameters["freeze_pbl_mom_diff_coeff_ad"].default
)
if cadence:
    m.freeze_pbl_diff_coeff_ad = mode == "RLP_freeze_all"
    m.freeze_pbl_mom_diff_coeff_ad = mode == "RLP_freeze_mom"
    print("suite", mode, "RLP", m.enable_rad, m.enable_lsm, m.enable_pbl, flush=True)
plane = cp.ones(n + 1, "f")
m.cell_keep_d = plane.copy()
m.edge_keep_d = cp.asarray(np.r_[(coe > 0).all(axis=1), False], "f")
m.smois0_d, m.vegfra_d, m.landmask_d, m.z0_d = (
    plane * 0.3,
    plane * 0.5,
    plane.copy(),
    plane * 0.1,
)
m.albedo_d, m.tdeep_d = plane * 0.18, plane * 292
m._cosz_cache = {s: plane * 0.65 for s in range(4)}
m.zz_pad_d = cp.ones((k, n + 1), "f")
m.zm_d = (cp.arange(k, dtype="f")[:, None] + 0.5) * 300 * m.zz_pad_d
m.dz_d = m.zz_pad_d * 300
x["tsoil"] = plane * 292
d["tsoil"] = plane * 0.4
x["rho_theta"][0] = 304.0
x["tskin"][:] = 299.0
x["scalars"][0, 0] = 0.004
d["rho_theta"][0] = 2.0
x["rho_theta"][1:8] = 304.0
x["scalars"][0, 1:8] = 0.004
m.cell_keep_d[-1] = 0.0
for val in d.values():
    val[..., -1] = 0.0
print(
    "dt",
    m.dt,
    "steps",
    steps,
    "rad interval",
    m.rad_step_interval,
    "freeze momentum coefficients",
    m.freeze_pbl_mom_diff_coeff_ad,
)


def check_local():
    # The cost for the wind direction is a projection onto the input wind.
    # Use both checkpoint formats. All other prognostic variables are fixed.
    m.rad_step_interval = 2
    m.rad_mod = RadiationF32Adjoint(k, n, n + 1, 2 * m.dt)
    x["tskin"] = cp.linspace(295.0, 304.0, n + 1, dtype="f")
    wind = x["rho_u"][0].copy()

    def sample(j, key, h, reverse):
        y = {name: v.copy() for name, v in x.items()}
        y[key][..., :n] += h
        m.dycore = NS(atmosphere=NS(state=NS(**y)))
        m.tskin_d, m.tsoil_d = y["tskin"], y["tsoil"]
        m._sw_dn_held, m._lw_dn_held = plane * 500, plane * 350
        if reverse:
            snap = m._snapshot_phys_cpu(is_rad=(j == 0))
        m._phase3_forward(j)
        if key == "tskin":
            cost = float(cp.sum(y["rho_u"][0, :e] * wind[:e], dtype="d"))
        else:
            cost = float(m.tskin_d[:n].sum(dtype="d"))
        if not reverse:
            return cost
        g = new()
        if key == "tskin":
            g["rho_u"][0] = wind
        else:
            g["tskin"][:n] = 1
        result = m._phase3_ad_step(snap, j, g)
        return cost, float(result[key][..., :n].sum(dtype="d"))

    ok = True
    for j in (1, 0):
        for key, h in [("tskin", 0.05), ("rho", 0.002), ("rho_theta", 0.25)]:
            cost, ad = sample(j, key, 0.0, True)
            jp, jm = sample(j, key, h, False), sample(j, key, -h, False)
            fd = (jp - jm) / (2 * h)
            err = abs(fd - ad) / max(abs(fd), abs(ad), 1.0e-15)
            print(
                json.dumps(
                    {
                        "direction": key,
                        "rad": j == 0,
                        "h": h,
                        "cost": cost,
                        "plus": jp,
                        "minus": jm,
                        "ad": ad,
                        "fd": fd,
                        "relative": err,
                        "pool": cp.get_default_memory_pool().total_bytes(),
                    }
                ),
                flush=True,
            )
            ok &= fd != 0 and err < 0.005
    assert ok


if "local" in sys.argv:
    check_local()
    sys.exit(0)


def controls():
    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
    from woof_rda.engines.fourdvar.inner_physics_control_and_obs import (
        InnerPhysicsControlTransform,
    )
    from woof_rda.engines.fourdvar.obs_and_b_gpu import ControlConfig

    geom = MpasGpuGeometry.from_mpas_nc("cut.nc")
    m.n_scalars = 8
    m.state0_host = {
        key: cp.asnumpy(v[..., :-1])
        for key, v in x.items()
        if key not in {"tskin", "tsoil"}
    }
    m.tskin0_d, m.tsoil0_d = x["tskin"].copy(), x["tsoil"].copy()
    m.rho_if0_d = cp.ones((k + 1, n), "f")
    m.state0_host["scalars"][7] = 1.0e4
    tr = InnerPhysicsControlTransform(m, geom, ControlConfig())
    args.update(
        n0r_cnz=tr.base.n0r_cnz, n0g_cnz=tr.base.n0g_cnz, rhog_cnz=tr.base.rhog_cnz, hail_cnz=tr.base.hail_cnz
    )
    coeffs = [0.3, -0.1, 0.4, 0.5, 0.04, 0.15, 0.2, 0.05, 0.1, 0.06, 0.1, 0.03, 0.4]
    assert len(tr.block_slices) == len(coeffs) == 13
    dv = cp.empty(tr.total_size, "f")
    for (start, end), alpha in zip(tr.block_slices, coeffs):
        dv[start:end] = cp.linspace(0.7 * alpha, 1.3 * alpha, end - start, dtype="f")
    print("controls", tr.mesh_topology, tr.total_size, tr.block_slices, flush=True)
    return tr, dv


controlled = "control" in sys.argv
if controlled:
    tr, dv = controls()


class ColumnWindow:
    """Drive only the surface, PBL and radiation stages of the forecast."""

    inner_window_differentiated_physics = ("pbl", "lsm", "radiation")
    inner_window_omitted_physics = ("dynamics", "microphysics")
    metrics = {}

    def __getattr__(self, key):
        return getattr(m, key)

    def forward_trajectory(self, state, n_steps, *, on_step, store_for_adjoint):
        m.dycore = NS(atmosphere=NS(state=NS(**state)))
        m.tskin_d, m.tsoil_d = state["tskin"], state["tsoil"]
        m._sw_dn_held, m._lw_dn_held = plane * 0, plane * 350
        snaps = []
        on_step(0, state)
        for j in range(n_steps):
            if store_for_adjoint:
                snaps.append(m._snapshot_phys_cpu(is_rad=j % m.rad_step_interval == 0))
            m._phase3_forward(j)
            state["tskin"], state["tsoil"] = m.tskin_d, m.tsoil_d
            on_step(j + 1, state)
        return {"endpoint": state, "snaps": snaps}

    def adjoint_trajectory(self, traj, grads):
        snaps = traj["snaps"]
        acc = grads[len(snaps)]
        sw, lw = plane * 0, plane * 0
        for j in range(len(snaps) - 1, -1, -1):
            acc = m._phase3_ad_step(snaps[j], j, acc, sw, lw)
            if j in grads:
                for name, v in grads[j].items():
                    acc[name] += v
        return acc


if "solver" in sys.argv:
    from woof_rda.engines.fourdvar.lbfgs_solver import run_preconditioned_lbfgs_window

    obs_map = {
        j: dict.fromkeys(("z", "vr", "rh", "upper", "sfc", "abi", "glm", "asos"), obs)
        for j in range(0, steps + 1, 12)
    }
    stations = "stations" in sys.argv
    _, increment, report, _ = run_preconditioned_lbfgs_window(
        ColumnWindow(),
        tr,
        obs_map,
        steps,
        max_iters=int(stations),
        **({"w_asos": 25.0} if stations else {}),
        check_direction=dv,
        w_upper_tq=1.0,
    )
    print(json.dumps(report), flush=True)
    assert (
        sum(
            v > 0 for name, v in report["breakdown_0"].items() if name.startswith("Jo_")
        )
        == 9 + int(stations)
    )
    judged_rows = [row["relative"] for row in report["grad_check"] if row["judged"]]   # equal costs judge nothing
    assert judged_rows and min(judged_rows) < 0.005, report["grad_check"]
    if stations:
        assert report["breakdown_0"]["Jo_asos"] > 0
        assert report["J_final"] < report["J0"]
        assert bool(cp.any(increment))
    else:
        assert "Jo_asos" not in report["breakdown_0"]
    sys.exit(0)


def evaluate(h, reverse=False):
    if controlled:
        control = dv * cp.float32(h + 0.02)
        state, cache = tr.forward(control)
    else:
        state = {k: v + d[k] * cp.float32(h) for k, v in x.items()}
    m.dycore = NS(atmosphere=NS(state=NS(**state)))
    m.tskin_d = state["tskin"]
    m.tsoil_d = state["tsoil"]
    m._sw_dn_held, m._lw_dn_held = plane * 0, plane * 350
    costs = defaultdict(float)
    grads = {}
    snaps = []
    nt = 0
    for j in range(steps + 1):
        if j:
            if reverse:
                snaps.append(
                    m._snapshot_phys_cpu(
                        is_rad=m.enable_rad and (j - 1) % m.rad_step_interval == 0
                    )
                )
            m._phase3_forward(j - 1)
            state["tskin"], state["tsoil"] = m.tskin_d, m.tsoil_d
        if j % 12 == 0:
            c, g = core(m, state, **args)
            c.update(
                extra(
                    m, state, g, upper_air=obs, dense_sfc=obs, abi_wv=obs, glm_slot=obs
                )
            )
            if reverse:
                print(j, c, flush=True)
            assert sum(v > 0 for v in c.values()) == 10, c
            for name, v in c.items():
                costs[name] += v
            if reverse:
                grads[j] = g
            nt += 1
    cost = sum(costs.values())
    if controlled:
        cost += 0.5 * float(cp.sum(cp.multiply(control, control, dtype="d"), dtype="d"))
    if not reverse:
        return cost
    print(
        "slots",
        nt,
        "J",
        cost,
        "hash skin",
        hashlib.sha256(m.tskin_d.get().tobytes()).hexdigest(),
        flush=True,
    )
    acc = grads[steps]
    sw, lw = plane * 0, plane * 0
    for j in range(steps - 1, -1, -1):
        acc = m._phase3_ad_step(snaps[j], j, acc, sw, lw)
        if j in grads:
            for name, v in grads[j].items():
                acc[name] += v
    if controlled:
        grad = tr.adjoint(acc, cache) + control
        blocks = [
            float(cp.sum(cp.multiply(grad[a:b], dv[a:b], dtype="d"), dtype="d"))
            for a, b in tr.block_slices
        ]
        print(
            "control gradient",
            blocks,
            "pool",
            cp.get_default_memory_pool().total_bytes(),
            flush=True,
        )
        assert np.isfinite(blocks).all()
        return cost, sum(blocks)
    pieces = {
        name: float(cp.sum(cp.multiply(acc[name], v, dtype="d"), dtype="d"))
        for name, v in d.items()
    }
    print(
        "gradient",
        pieces,
        "max pool so far",
        cp.get_default_memory_pool().total_bytes(),
        flush=True,
    )
    return cost, sum(pieces.values())


t = time.time()
j, ad = evaluate(0.0, True)
errors = []
sizes = (0.1, 0.03, 0.01, 0.001, 0.0001)
if cadence:
    sizes = (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 0.00003, 0.00001)
for h in sizes:
    jp, jm = evaluate(h), evaluate(-h)
    row = direction(ad, jp, jm, h)                    # jp == jm judges nothing
    fd, err = row["fd"], row["relative"]
    print(
        json.dumps(
            {
                **({"mode": mode} if cadence else {}),
                "step": h,
                "cost": j,
                "plus": jp,
                "minus": jm,
                "ad": ad,
                "fd": fd,
                "relative": err,
                "judged": row["judged"],
                "residual": abs(jp - j - h * ad),
                "pool": cp.get_default_memory_pool().total_bytes(),
                "seconds": time.time() - t,
            }
        ),
        flush=True,
    )
    if row["judged"]:
        errors.append(err)
assert errors and min(errors) < 0.005, errors
