"""MYNN transport keeps the column's water (3.0.16, correct-mode MY2, ``mynn_column_mass``).

THE BREAKAGE.  GSD MYNN 4.1 (``bl_mynn_version = "gsd_41"``, the HRRR recipes') diffuses and lifts
per unit volume with no air density, so the moisture a layer gives up arrives above as less mass:
on 8,192 real afternoon columns of a 3 km Oklahoma forecast one call lost 16% of the surface
evaporation.  WRF 4.7.1's and 4.8.0's wrapper returns cloud water to mixing ratio as
``s*(1 + sqv)`` where it divided by ``1/(1 - sqv)``: every call loses sqv**2 of it with no mixing.

The columns here are a sheared, evaporating convective boundary layer under a dry free
atmosphere, run through the same wrapper a forecast calls.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

F = np.float32
NZ = 50
NCOL = 256
DT = 20.0


def _columns(seed=11):
    """NCOL hydrostatic columns, level first: a 0.6 to 1.8 km mixed layer, moist below, dry above."""
    rng = np.random.default_rng(seed)
    dz = 40.0 * 1.085 ** np.arange(NZ)
    dz = np.minimum(dz, 600.0)[:, None] * np.ones((1, NCOL))
    z = np.cumsum(dz, 0) - 0.5 * dz
    zi = rng.uniform(600.0, 1800.0, NCOL)[None]
    th = rng.uniform(296.0, 304.0, NCOL)[None] + np.where(z < zi, 0.0, 2.0 + 0.005 * (z - zi)) \
        + 0.5 * np.exp(-z / 80.0)
    qv = np.where(z < zi, rng.uniform(0.008, 0.016, NCOL)[None] * (1 - 0.05 * z / zi),
                  0.004 * np.exp(-(z - zi) / 2500.0))
    p = np.empty_like(z)
    ps = np.full(NCOL, 98000.0)
    below = ps.copy()
    for k in range(NZ):
        pk = below * np.exp(-0.5 * dz[k] * 9.81 / (287.0 * th[k] * (below / 1e5) ** 0.2857))
        p[k] = pk
        below = pk * np.exp(-0.5 * dz[k] * 9.81 / (287.0 * th[k] * (pk / 1e5) ** 0.2857))
    ex = (p / 1e5) ** (287.0 / 1004.5)
    t = th * ex
    u = 3.0 + 9.0 * (1 - np.exp(-z / 600.0)) + 0.002 * z
    atm = dict(dz=dz, u=u, v=0.3 * u, theta=th, pressure=p, exner=ex,
               rho=p * (1 + qv) / (287.0 * t * (1 + 461.6 / 287.0 * qv)), temperature=t, qv=qv,
               qc=np.zeros_like(z), qi=np.zeros_like(z), qs=np.zeros_like(z))
    sfc = dict(xland=np.ones(NCOL), tsk=t[0] + 4.0, psfc=ps, ust=rng.uniform(0.3, 0.6, NCOL),
               hfx=rng.uniform(80.0, 260.0, NCOL), qfx=rng.uniform(5e-5, 1.6e-4, NCOL),
               wspd=np.hypot(u[0], 0.3 * u[0]), pblh=zi[0], rmol=np.full(NCOL, -0.02))
    return atm, sfc


def _run(version, calls=12, **options):
    """The wrapper's last call on ``_columns``: water and momentum budgets, and the fields."""
    import cupy as cp
    from woof.core.mynn_pbl_runtime import (MYNN_PBL_DIAGNOSTICS_2D, MYNN_PBL_DIAGNOSTICS_INT_2D,
                                             mynn_pbl_step)
    atm, sfc = _columns()
    atm = {k: cp.asarray(v.astype(F).reshape(NZ, 1, NCOL)) for k, v in atm.items()}
    f = {k: cp.asarray(v.astype(F).reshape(1, NCOL)) for k, v in sfc.items()}
    for k in ("qke", "tsq", "qsq", "cov", "el_pbl", "sh3d", "sm3d", "qc_bl", "qi_bl", "cldfra_bl",
              "exch_h", "exch_m"):
        f[k] = cp.zeros((NZ, 1, NCOL), F)
    f["kpbl"] = cp.ones((1, NCOL), cp.int32)
    for k in MYNN_PBL_DIAGNOSTICS_2D:
        f.setdefault(k, cp.zeros((1, NCOL), F))
    for k in MYNN_PBL_DIAGNOSTICS_INT_2D:
        f.setdefault(k, cp.zeros((1, NCOL), cp.int32))
    for it in range(1, calls + 1):
        out = mynn_pbl_step(atm, f, w=cp.zeros((NZ, 1, NCOL), F), dx=3000.0, delt=DT, itimestep=it,
                            mp_physics=28, closure=2.6, bl_mynn_cloudpdf=2,
                            bl_mynn_mixlength=2 if version == "gsd_41" else 1, bl_mynn_version=version,
                            **options)
    get = lambda a: cp.asnumpy(a).astype(np.float64)[:, 0] if a.ndim == 3 else cp.asnumpy(a).astype(np.float64)[0]
    a = {k: get(v) for k, v in atm.items()}
    o = {k: get(v) for k, v in out.items()}
    g = {k: get(f[k]) for k in ("qfx", "ust", "wspd", "qke", "maxmf")}
    mass = a["rho"] / (1 + a["qv"]) * a["dz"]
    moist = a["rho"] * a["dz"]
    flux = g["qfx"] * DT
    water = (mass * (o["dqv"] + o["dqc"] + o["dqi"])).sum(0) * DT - flux
    drag = a["rho"][0] * g["ust"] ** 2 / g["wspd"] * DT
    stress = drag * (a["u"][0] + DT * o["du"][0])
    momentum = (moist * o["du"]).sum(0) * DT + stress
    return dict(water=water, flux=flux, momentum=momentum, stress=stress, fields=g, out=o)


@requires_gpu
def test_gsd41_default_transport_keeps_the_columns_water_and_momentum():
    """Fails on 3.0.15: the fork's per-volume transport loses water and momentum as it lifts them."""
    from woof.config import RunConfig
    from woof import correct_mode
    if correct_mode.STRICT:
        pytest.skip("strict process; the fork's own transport is forced there")
    on = _run("gsd_41", mynn_column_mass=RunConfig.__dataclass_fields__["mynn_column_mass"].default)
    assert on["fields"]["qke"].max() > 0.5, "the columns must mix"
    assert (on["fields"]["maxmf"] != 0).mean() > 0.5, "the plumes must run"
    assert np.abs(on["water"]).mean() < 0.01 * on["flux"].mean()
    assert np.abs(on["momentum"]).mean() < 0.01 * on["stress"].mean()


@requires_gpu
def test_gsd41_source_form_is_still_selectable_and_shows_the_loss():
    """Off is the fork's arithmetic (exact mode): the loss the key removes is there."""
    off = _run("gsd_41")
    assert off["water"].mean() < -0.04 * off["flux"].mean()


@requires_gpu
@pytest.mark.parametrize("fast_libm", ["0", "1"])
def test_fast_numerics_keep_it_too(fast_libm):
    """This test process is strict; a forecast runs fast numerics, with the ordinary unit by default
    and kernels/fast/mynn_pbl.cu.diff's form under WOOF_REGIONAL_FAST_LIBM=1."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    code = (
        "import json, sys; sys.path.insert(0, 'tests')\n"
        "import numpy as np\n"
        "from test_mynn_column_mass_gpu import _run\n"
        "import os; os.environ['GPUWM_NUMERICS'] = 'fast'\n"      # conftest.py makes test processes strict
        "from woof import numerics; numerics._mode = 'fast'\n"
        "r = _run('gsd_41', mynn_column_mass=True)\n"
        "print(json.dumps(dict(water=float(np.abs(r['water']).mean() / r['flux'].mean()),\n"
        "                      momentum=float(np.abs(r['momentum']).mean() / r['stress'].mean()))))\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.update(GPUWM_NUMERICS="fast", WOOF_REGIONAL_FAST_LIBM=fast_libm)
    run = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], env=env,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.splitlines()[-1])
    assert got["water"] < 0.01 and got["momentum"] < 0.01, got


@requires_gpu
def test_wrf461_closes_as_it_is():
    """The generation that does not read the key: density weighted as WRF 4.6.1 wrote it."""
    off = _run("wrf_461", mynn_fixes_v61=True)
    assert np.abs(off["water"]).mean() < 0.01 * off["flux"].mean()


def _tke_mass_change(**options):
    """Relative change of the column's rho*qke under the predictor's mixing alone: no shear or
    buoyancy production, no surface source, a length so long nothing dissipates."""
    import cupy as cp
    from woof.core.mynn_pbl_gpu import mynn_predict_default_cuda
    atm, _ = _columns()
    dz, rho = atm["dz"].T, atm["rho"].T
    z = np.cumsum(dz, 1) - 0.5 * dz
    qke = 0.01 + 3.0 * np.exp(-((z - 500.0) / 250.0) ** 2)
    face = np.r_["1", np.ones((NCOL, 1)), 0.5 * (dz[:, 1:] + dz[:, :-1])]
    dfq = np.where(z < 2500.0, 40.0, 0.0) / face
    dfq[:, 0] = 0.0
    f32 = lambda v: cp.asfortranarray(cp.asarray(np.asarray(v).astype(F)))
    zero = np.zeros((NCOL, NZ))
    values = dict(dz=f32(dz), rho=f32(rho), dfq=f32(dfq), qke=f32(qke), el=f32(np.full_like(dz, 1e9)),
                  **{k: f32(zero) for k in ("pdk", "pdt", "pdq", "pdc", "tsq", "qsq", "cov")},
                  **{k: f32(np.zeros((NCOL, NZ + 1))) for k in ("s_aw", "s_awqke")},
                  **{k: f32(np.zeros(NCOL)) for k in ("ust", "flt", "flq")},
                  pmz=f32(np.ones(NCOL)), phh=f32(np.ones(NCOL)), delt=f32(np.full(NCOL, DT)))
    out = cp.asnumpy(mynn_predict_default_cuda(values, bl_mynn_version="gsd_41", **options).qke).astype(np.float64)
    mass = rho * dz
    return ((mass * out).sum(1) - (mass * qke).sum(1)) / (mass * np.abs(out - qke)).sum(1)


@requires_gpu
def test_gsd41_tke_mixing_moves_tke_mass_and_makes_none():
    """Fails on 3.0.15: the fork mixes qke per unit volume, so TKE lifted into thinner air loses mass."""
    assert np.abs(_tke_mass_change(mynn_column_mass=True)).max() < 1e-5
    assert _tke_mass_change().max() < -1e-4


def _post_inputs(cp):
    rng = np.random.default_rng(5)
    qv = rng.uniform(0.0, 0.024, (NZ, 64)).astype(F)
    qc = rng.uniform(0.0, 1.5e-3, (NZ, 64)).astype(F)
    stage = {"qv": cp.asfortranarray(cp.asarray(qv.T)), "qc": cp.asfortranarray(cp.asarray(qc.T)),
             "qi": cp.asfortranarray(cp.asarray((0.2 * qc).T))}
    return stage, qv.T.astype(np.float64), qc.T.astype(np.float64)


@requires_gpu
@pytest.mark.parametrize("version", ["wrf_471", "wrf_480"])
def test_generated_post_conversion_returns_no_tendency_for_no_mixing(version):
    """WRF's conversion takes sqv**2 of the cloud water out of every call; MY2's takes nothing."""
    import importlib
    import cupy as cp
    route = importlib.import_module("woof.core." + version.replace("wrf_", "mynn") + "_gpu")
    stage, qv, qc = _post_inputs(cp)
    sqv = cp.asfortranarray(cp.asarray((qv / (1 + qv)).astype(F)))

    def zeros():
        z = {k: cp.zeros_like(sqv) for k in ("rqvblten", "rqcblten", "rqiblten", "qc_bl", "qi_bl")}
        return {**z, "sqv": sqv}
    # The source's kernel, compiled on its own: the prebuilt solver image is not needed for it.
    out = zeros()
    name = version.replace("wrf_", "mynn") + "_post"
    kernel = cp.RawModule(code=route.POST_SOURCE, options=("-std=c++17",)).get_function(name)
    n, nz = stage["qv"].shape
    strides = (*(np.int32(s // 4) for s in stage["qv"].strides), *(np.int32(s // 4) for s in sqv.strides))
    cloud = (np.int32(1),) if version == "wrf_471" else ()
    kernel(((n * nz + 127) // 128,), (128,),
           (np.int32(n * nz), np.int32(nz), *strides, np.float32(DT), *cloud, stage["qv"], stage["qc"],
            stage["qi"], sqv, *(out[k] for k in ("rqvblten", "rqcblten", "rqiblten", "qc_bl", "qi_bl"))))
    lost = cp.asnumpy(out["rqcblten"]).astype(np.float64) * DT
    want = -qc * (qv / (1 + qv)) ** 2
    wet = (qv > 0.01) & (qc > 1e-4)
    assert np.allclose(lost[wet], want[wet], rtol=0.02)
    # MY2's.
    out = zeros()
    route.post_run(stage, out, np.float32(DT), **({"icloud": 1} if version == "wrf_471" else {}), column_mass=True)
    for k in ("rqvblten", "rqcblten", "rqiblten"):
        assert not cp.any(out[k]), k


@requires_gpu
def test_generated_post_conversion_keeps_the_water_the_solve_moved():
    """rho*sqx moved at fixed rho is dry mass times the mixing-ratio rate, for vapour and cloud."""
    import cupy as cp
    from woof.core.mynn471_gpu import post_run
    stage, qv, _ = _post_inputs(cp)
    rng = np.random.default_rng(6)
    ds = {k: (rng.normal(0, 3e-7, qv.shape)).astype(F) for k in ("rqvblten", "rqcblten", "rqiblten")}
    sv = qv / (1 + qv)
    out = {k: cp.asfortranarray(cp.asarray(v)) for k, v in ds.items()}
    out.update(qc_bl=cp.asfortranarray(cp.full(qv.shape, 1e-4, F)), qi_bl=cp.asfortranarray(cp.zeros(qv.shape, F)),
               sqv=cp.asfortranarray(cp.asarray((sv + ds["rqvblten"] * DT).astype(F))))
    post_run(stage, out, np.float32(DT), icloud=1, column_mass=True)
    for k, v in ds.items():
        got = cp.asnumpy(out[k]).astype(np.float64) / (1 + qv)   # dry mass over total mass
        assert np.allclose(got, v, rtol=3e-7, atol=0), k


def test_the_key_is_refused_where_nothing_reads_it():
    from woof import correct_mode
    for version, read in (("wrf_461", False), ("gsd_41", True), ("wrf_471", True), ("wrf_480", True)):
        values = {"bl_pbl_physics": 5, "bl_mynn_version": version}
        assert correct_mode.key_in_scope("mynn_column_mass", values) is read, version
    assert not correct_mode.key_in_scope("mynn_column_mass", {"bl_pbl_physics": 1, "bl_mynn_version": "gsd_41"})
    assert correct_mode.resolve("exact").settings["mynn_column_mass"] is False
    assert correct_mode.resolve("correct").settings["mynn_column_mass"] is True
    from woof.core.mynn_pbl_gpu import mynn_pbl_kernel
    with pytest.raises(ValueError, match="gsd_41"):
        mynn_pbl_kernel("mynn_tendencies_columns", "wrf_461", mynn_column_mass=True)
