"""All fast cost terms, a real 15 km horizontal mesh with manufactured observations and state."""

from types import SimpleNamespace as NS
import cupy as cp, numpy as np, sys, hashlib, json
from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D
from woof_rda.engines.fast.nl4dvar_solver_gpu import solve_nl4dvar_window, NL4DVarConfig

geom = MpasGpuGeometry.from_mpas_nc("cut.nc")
n, k = geom.nCells, geom.nVert
steps = int(sys.argv[1])
cfg = NL4DVarConfig(n_steps=steps, dt_sec=12, max_iters=1, w_core_dyn=0.35)
print(
    cp.cuda.runtime.getDeviceProperties(0)["name"],
    cp.__version__,
    n,
    k,
    cfg,
    flush=True,
)
z = geom.z_agl
a = cp.ones_like(z)
ci = cp.arange(n, dtype="i")
o = cp.ones(n, dtype="f")
t = 290.0 - 0.005 * z
bg = NS(
    theta=290.0 + 0.003 * z,
    dth_dz=a * 0.003,
    dqv_dz=-a * 1.0e-7,
    u=a * 4,
    v=a * 2,
    w=a * 0.05,
    rho=cp.exp(-z / 8500.0),
    temp=t,
    qvs=a * 0.009,
    qv=a * 0.004,
    sr=a * 0.011,
    ss=a * 0.014,
    sg=a * 0.008,
    n0r=a * 8e6,
    n0g=a * 4e6,
    rhog=a * 400,
    hail=a * 0.5,
    z_bg_3d=a * 22,
    exner_sfc=o,
    t2m=None,
    q2=None,
    u10=None,
    v10=None,
)
interp = GpuObsInterp3D(
    n,
    k,
    ci,
    (ci + 1) % n,
    (ci + 2) % n,
    o * 0.6,
    o * 0.3,
    o * 0.1,
    ci * 0 + 12,
    ci * 0 + 13,
    o * 0.4,
    o * 0.6,
)
zs = NS(interp=interp, z_obs=o * 37, inv_sigma=o / 3, weight=o * 0.30)
vs = NS(
    interp=interp,
    vr_obs=o * 7,
    inv_sigma=o * 0.5,
    weight=o * 0.85,
    sin_az_cos_el=o * 0.6,
    cos_az_cos_el=o * 0.78,
    sin_el=o * 0.18,
)
cold = ci % 9 == 0
obs = cp.where(
    cold[:, None], cp.float32(0), cp.where(z >= 5500, cp.float32(30), cp.float32(40))
)
dense = NS(
    valid_mask=(z < 9500).astype("f"),
    clear_mask=(obs == 0).astype("f"),
    echo_mask=(obs > 0).astype("f"),
    z_obs_3d=obs,
    comp_obs_2d=np.where(np.arange(n) % 9 == 0, 0.0, 40.0).astype("f"),
)
asos = NS(
    cell_idx=ci,
    n_obs=n,
    t_obs=o * 291,
    qv_obs=o * 0.0043,
    u_obs=o * 3,
    v_obs=o * 1,
    valid_t=o,
    valid_qv=o,
    valid_uv=o,
)
assert (n, k) == (94592, 59)
assert sys.argv[2] in ("qv", "mixed")
slots = (
    [0, steps // 2, steps]
    if "five" not in sys.argv
    else [0, steps // 4, steps // 2, 3 * steps // 4, steps]
)
direction = cp.zeros((8, n, k), "f")
if sys.argv[2] == "qv":
    direction[4] = 1
else:
    for i, s in enumerate([0.2, 0.2, 0.1, 0.1, 1, 0.1, 0.03, 0.04]):
        direction[i] = s
an, diag = solve_nl4dvar_window(
    geom,
    bg,
    [zs] * len(slots),
    [vs] * len(slots),
    slots,
    dense,
    asos,
    cfg,
    check_direction=direction.ravel(),
    checkpoint_stride=int(sys.argv[3]),
)
diag.update(
    steps=steps,
    seconds=steps * cfg.dt_sec,
    slots=slots,
    direction=sys.argv[2],
    pooled_bytes=cp.get_default_memory_pool().total_bytes(),
)
diag["dqv_hash"] = hashlib.sha256(an["dqv"].tobytes()).hexdigest()
diag["dqv_rms"] = float(np.mean(an["dqv"].astype("d") ** 2) ** 0.5)
diag["stride"] = int(sys.argv[3])
diag["hashes"] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in an.items()}
print(json.dumps(diag), flush=True)
assert np.isfinite(diag["grad_check"]["ad_dir"]) and all(
    np.isfinite(v).all() for v in an.values()
)
parts = diag["J0_breakdown"]
for name in (
    "Jo_nexrad_z",
    "Jo_nexrad_vr",
    "Jo_gridded_nexrad_z",
    "Jo_cloud_rh",
    "Jo_asos",
):
    assert parts[name] > 0, parts
first = diag["grad_check"]["samples"][0]
assert first["judged"] and first["rel_err"] < 0.005, first      # equal costs judge nothing
