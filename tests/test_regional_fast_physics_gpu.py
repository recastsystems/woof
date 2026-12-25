"""The 3.0.12 fast physics on a card.

THE BREAKAGE THIS PREVENTS
--------------------------
* A fast form that does not compile or lacks its kernel: every unit the fast switches compose
  (WOOF_REGIONAL_FAST_LIBM's MYNN in three generations, WSM6, Grell-Freitas,
  Tiedtke, YSU, Noah, P3 and the newly listed units; WOOF_THOMPSON_F32's aerosol units;
  GPUWM_RRTMG_FAST's RRTMGP units) compiles here and hands out its kernels.
* A fast WSM6 call that is wrong rather than rounded differently: on 1,024 real columns of the
  plain 3 km case (tests/fixtures/fast_physics_columns.npz, tools/fast_physics_columns.py) the
  fast call's temperature, vapour, condensate and surface rain stay close to the ordinary
  call's, every word finite.
* A graph replaying a stale step or stale memory: the fast WSM6 call captured at one step and
  replayed at another equals the eager call at the second step word for word; a
  :class:`woof.core.physics_graph.StepGraph` replay equals the eager call, its temporaries
  come from the graph's own pool, a health site recorded under capture is re-registered on
  every replay (a fault on a replayed step is refused at the drain), and a call that must read
  the card is refused capture and still runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _N = cp.cuda.runtime.getDeviceCount()
except Exception:                                     # pragma: no cover
    _N = 0
if not _N:
    pytest.skip("no CUDA device", allow_module_level=True)

pytestmark = pytest.mark.gpu

from woof.core import kernels  # noqa: E402
from woof.core import regional_speed as rs  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fast_physics_columns.npz"

_ENVS = (rs.MASTER_ENV, *rs.ALL_SUBSWITCH_ENVS, rs.ALL_FAST_ENV, "WOOF_THOMPSON_F32",
         "GPUWM_RRTMG_FAST", "GPUWM_WRF_EXACT", "WOOF_PHYSICS_CUDA_GRAPH")


def _fast(monkeypatch, **env):
    from woof import numerics
    import woof.wrf_exact as exact
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(exact, "ENABLED", False)
    for var in _ENVS:
        monkeypatch.delenv(var, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


#: (loader, unit, defines, a kernel the fast form must hand out)
UNITS = (
    ("fast", "gf", (("GF_FAST_MATH", 1),), "gf_deep_stage"),
    ("fast", "tiedtke", (("TIEDTKE_FAST_MATH", 1),), "tiedtke_column"),
    ("fast", "wsm6", (("WSM6_FAST_F32", 1), ("WSM6_MIN_BLOCKS", 5)), "wsm6_column_fast_dtptr"),
    ("int", "mynn_pbl", (("MYNN_FAST_MATH", 1),), "mynn_dmp_mf_columns"),
    ("int", "mynn_pbl", (("MYNN_GSD41", 1), ("MYNN_FAST_MATH", 1)), "mynn_condensation_default_columns"),
    ("int", "mynn_pbl_v61", (("MYNN_FAST_MATH", 1),), "mynn_condensation_default_columns"),
    ("plain", "mynn_dmp_sibling", (), "mynn_dmp_mf_columns"),
    ("plain", "ysu", (), None),
    ("plain", "noah", (), None),
    ("plain", "kf_old", (), "kf_old_column"),
    ("plain", "dudhia_sw", (), "dudhia_sw_column"),
)


@pytest.mark.parametrize("loader,unit,defines,func", UNITS)
def test_every_fast_libm_unit_compiles(monkeypatch, loader, unit, defines, func):
    _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
    from woof.core import physics_fast
    if loader == "fast":
        module = physics_fast.load_module(unit, defines)
    elif loader == "int":
        module = kernels.load_module_int_defines(unit, defines)
    else:
        module = kernels.load_module(unit)
    if func is not None:
        assert module.get_function(func) is not None


def test_the_fast_p3_and_rrtmgp_units_compile(monkeypatch):
    _fast(monkeypatch, GPUWM_RRTMG_FAST="1")
    from woof.core import p3_device, physics_fast
    options = tuple(o for o in p3_device.DEFAULT_OPTIONS if o != "--fmad=false") + (
        "-DP3_FAST_2CAT=1", p3_device.FAST_F32_OPTION)
    assert p3_device.p3_module(options) is not None
    physics_fast.get_kernel("rrtmgp_mcica", "rrtmgp_mcica_maxran_bits",
                            (("RRTMGP_FAST_MATH", 1),))
    physics_fast.get_kernel("rrtmgp_rte", "rrtmgp_fused_lw_pair",
                            (("RRTMGP_MAX_LAYERS", 50), ("RRTMGP_FAST_MATH", 1)))


@pytest.mark.parametrize("unit", ("warm", "cold", "sat", "sed", "state"))
def test_every_binary32_aerosol_unit_compiles(monkeypatch, unit):
    _fast(monkeypatch, WOOF_THOMPSON_F32="1")
    from woof.core import thompson_f32
    module = thompson_f32.aerosol_module(f"thompson_aerosol_{unit}")
    assert module.get_function("thompson_set_graph_dt") is not None


@pytest.mark.parametrize("fast_pow", ("0", "1"))
def test_the_binary32_classic_unit_compiles_with_the_closed_limiter_on_this_card(monkeypatch, fast_pow):
    # The closed limiter's compute 12.0 bound picks are inline PTX on binary64 words; the binary32 unit
    # takes their portable branch (woof.core.thompson_f32._SM120_PICKS), so it compiles on every card.
    _fast(monkeypatch, WOOF_THOMPSON_F32="1", WOOF_THOMPSON_FAST_POW=fast_pow)
    from woof.core import thompson_closed, thompson_f32, thompson_fast_pow
    assert thompson_closed.enabled()
    if fast_pow == "1":
        kernel = thompson_fast_pow.get_kernel("thompson_set_graph_dt", thompson_fast_pow.F32_UNIT)
    else:
        kernel = thompson_f32.get_kernel("thompson_set_graph_dt")
    assert kernel is not None


# --- WSM6 on real columns ---------------------------------------------------------------------


def _wsm6_fields():
    data = np.load(FIXTURE)
    fields = {name: cp.asarray(np.ascontiguousarray(data[name])) for name in
              ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "rho", "pii", "pressure", "dz")}
    _, ny, nx = fields["theta"].shape
    for name in ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr"):
        fields[name] = cp.zeros((ny, nx), cp.float32)
    for name in ("effc", "effi", "effs"):
        fields[name] = cp.zeros_like(fields["theta"])
    return fields


def _wsm6(fields, dt):
    from woof.core.wsm6 import launch_wsm6
    f = fields
    launch_wsm6(f["theta"], f["qv"], f["qc"], f["qr"], f["qi"], f["qs"], f["qg"], f["rho"],
                f["pii"], f["pressure"], f["dz"], f["rainnc"], f["rainncv"], f["snownc"],
                f["snowncv"], f["graupelnc"], f["graupelncv"], f["sr"], dt,
                effc=f["effc"], effi=f["effi"], effs=f["effs"])
    cp.cuda.get_current_stream().synchronize()
    return {k: cp.asnumpy(v) for k, v in f.items()}


def test_fast_wsm6_stays_near_the_ordinary_call_on_real_columns(monkeypatch):
    _fast(monkeypatch)
    ordinary = _wsm6(_wsm6_fields(), 18.0)
    _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
    fast = _wsm6(_wsm6_fields(), 18.0)
    for name in ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "rainncv"):
        assert np.isfinite(fast[name]).all(), name
        scale = max(float(np.abs(ordinary[name]).max()), 1e-12)
        err = float(np.abs(fast[name] - ordinary[name]).max()) / scale
        print(name, "largest difference / largest value", err)
        assert err < 2e-2, (name, err)
    assert float(np.abs(fast["theta"] - ordinary["theta"]).max()) < 0.05


def test_wsm6_graph_replayed_at_another_step_is_the_eager_call(monkeypatch):
    from woof.core import wsm6
    _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
    wsm6._WSM6_DT_CACHE.clear()
    wsm6._WSM6_GRAPH_CACHE.clear()
    graph = _wsm6_fields()
    _wsm6(graph, 18.0)                  # captures, then launches
    replayed = _wsm6(graph, 12.0)       # the same field set: replays at the new step
    dev_id = int(cp.cuda.Device().id)
    stream = cp.cuda.get_current_stream()
    dt_dev, last_dt = wsm6._WSM6_DT_CACHE[(dev_id, int(stream.ptr))]
    assert float(cp.asnumpy(dt_dev)[0]) == 12.0 and last_dt == 12.0

    # Clear both caches before the eager arm so a stale dt word in _WSM6_DT_CACHE
    # cannot be shared between the graph and eager arms.
    wsm6._WSM6_DT_CACHE.clear()
    wsm6._WSM6_GRAPH_CACHE.clear()
    _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1", WOOF_PHYSICS_CUDA_GRAPH="0")
    eager = _wsm6_fields()
    _wsm6(eager, 18.0)
    eager = _wsm6(eager, 12.0)
    for name, value in replayed.items():
        assert value.tobytes() == eager[name].tobytes(), name


# --- StepGraph ----------------------------------------------------------------------------------

_AXPY = None


def _axpy():
    global _AXPY
    if _AXPY is None:
        _AXPY = cp.ElementwiseKernel("float32 x, raw float32 dt", "float32 y",
                                     "y = x * dt[0] + sqrtf(x)", "step_graph_test_axpy")
    return _AXPY


def test_step_graph_replays_the_eager_call(monkeypatch):
    from woof.core.physics_graph import StepGraph
    _fast(monkeypatch)
    x = cp.arange(1, 4097, dtype=cp.float32)
    out = cp.empty_like(x)
    dt = cp.empty(1, cp.float32)

    def body():
        doubled = x * 2.0              # a temporary of the call
        _axpy()(doubled, dt, out)

    graph = StepGraph("test replay")
    ways = []
    for step in (1.0, 2.5, 4.0, 0.5):
        dt.fill(step)
        ways.append(graph.run(("axpy",), body))
        expect = cp.empty_like(x)
        _axpy()(x * 2.0, dt, expect)
        assert cp.asnumpy(out).tobytes() == cp.asnumpy(expect).tobytes(), step
    assert ways == ["warm", "captured", "replayed", "replayed"]
    assert graph.captures == 1 and graph.replays == 2


def test_step_graph_refuses_a_call_that_reads_the_card(monkeypatch, capsys):
    from woof.core.physics_graph import StepGraph
    _fast(monkeypatch)
    x = cp.arange(1, 65, dtype=cp.float32)
    seen = []

    def body():
        seen.append(float(x.sum()))     # a host read: cannot be captured

    graph = StepGraph("test refusal")
    assert graph.run(("read",), body) == "warm"
    assert graph.run(("read",), body) == "refused"
    err = capsys.readouterr().err
    assert "Traceback (most recent call last):" in err
    assert "x.sum()" in err
    assert graph.last_refusal is not None and "x.sum()" in graph.last_refusal[1]
    assert graph.run(("read",), body) == "eager"
    assert len(seen) == 3 and set(seen) == {float(x.sum())}


def test_a_replayed_health_site_is_refused_at_the_drain(monkeypatch):
    from woof.core import health_ledger
    from woof.core.physics_graph import StepGraph
    _fast(monkeypatch)
    field = cp.ones(256, cp.float32)

    def body():
        status = cp.zeros(1, cp.uint32)
        status |= (~cp.isfinite(field)).any().astype(cp.uint32)

        def describe(bits):
            raise FloatingPointError("replayed field is not finite")
        health_ledger.read_status(status, site="step-graph-test", describe=describe)

    graph = StepGraph("test health")
    ledger = health_ledger.HealthLedger(label="step-graph-test")
    with health_ledger.deferring(ledger):
        for _ in range(3):              # warm, capture, replay: all finite
            graph.run(("health",), body)
            ledger.drain()
        field[7] = cp.nan               # the next replay must flag it
        assert graph.run(("health",), body) == "replayed"
        with pytest.raises(FloatingPointError, match="replayed field is not finite"):
            ledger.drain()


def _sample_rrtmgp_inputs():
    from types import SimpleNamespace
    data = np.load(FIXTURE)
    nz = data["theta"].shape[0]
    ny, nx = 4, 4
    sl = (slice(None), slice(0, ny), slice(0, nx))
    theta = cp.asarray(np.ascontiguousarray(data["theta"][sl], dtype=np.float32))
    pressure = cp.asarray(np.ascontiguousarray(data["pressure"][sl], dtype=np.float32))
    exner = cp.asarray(np.ascontiguousarray(data["pii"][sl], dtype=np.float32))
    qv = cp.asarray(np.ascontiguousarray(data["qv"][sl], dtype=np.float32))
    qc = cp.asarray(np.ascontiguousarray(data["qc"][sl], dtype=np.float32))
    qr = cp.asarray(np.ascontiguousarray(data["qr"][sl], dtype=np.float32))
    qi = cp.asarray(np.ascontiguousarray(data["qi"][sl], dtype=np.float32))
    qs = cp.asarray(np.ascontiguousarray(data["qs"][sl], dtype=np.float32))
    dz = cp.asarray(np.ascontiguousarray(data["dz"][sl], dtype=np.float32))
    rho = cp.asarray(np.ascontiguousarray(data["rho"][sl], dtype=np.float32))
    p_mid = np.ascontiguousarray(data["pressure"][sl], dtype=np.float32)
    p8w = np.empty((nz + 1, ny, nx), dtype=np.float32)
    p8w[1:nz] = 0.5 * (p_mid[:-1] + p_mid[1:])
    p8w[0] = np.minimum(105000.0, p_mid[0] + 0.5 * (p_mid[0] - p_mid[1]))
    p8w[nz] = np.maximum(5000.0, p_mid[-1] - 0.5 * (p_mid[-2] - p_mid[-1]))
    tsk = cp.ascontiguousarray(theta[0] * exner[0])
    atmosphere = {
        "pressure": pressure, "p_interface": cp.asarray(p8w), "theta": theta, "exner": exner,
        "temperature": theta * exner, "qv": qv, "qc": qc, "qr": qr, "qi": qi, "qs": qs,
        "dz": dz, "rho": rho,
    }
    fields = {
        "tsk": tsk,
        "emiss": cp.full((ny, nx), 0.97, dtype=cp.float32),
        "albedo": cp.full((ny, nx), 0.20, dtype=cp.float32),
        "cldfra": cp.where((qc + qi) > 1e-6, cp.float32(0.5), cp.float32(0.0)),
        "coszen": cp.full((ny, nx), 0.75, dtype=cp.float32),
        "xland": cp.ones((ny, nx), dtype=cp.float32),
    }
    state = SimpleNamespace(
        p=pressure, p_top=5000.0, elapsed_seconds=0.0,
        qv=qv, qc=qc, qr=qr, qi=qi, qs=qs,
        effc=cp.full_like(qc, 10.0), effi=cp.full_like(qi, 25.0), effs=cp.full_like(qs, 50.0),
    )
    cfg = SimpleNamespace(
        mp_physics=8, ra_lw_physics=4, ra_sw_physics=4,
        ra_rrtmg_variant="rte-rrtmgp", radt=12.0, dt=18.0,
        solar_generation="wrf_480", icloud=1,
        o3input=0, aer_opt=0, cu_physics=0, bl_pbl_physics=1,
        sf_surface_physics=2, nx=nx, ny=ny, nz=nz,
    )
    lat = np.full((ny, nx), 39.0, dtype=np.float32)
    lon = np.full((ny, nx), -98.0, dtype=np.float32)
    return atmosphere, fields, state, cfg, lat, lon, nz


def test_rrtmgp_fused_path_reaches_resident_workspace_route(monkeypatch):
    from datetime import datetime
    from woof.core import rrtmgp
    from woof.core.model import SharedRRTMGPChunkWorkspace
    from woof.core.radiation_composition import attach_modern_workspace

    _fast(monkeypatch, GPUWM_RRTMG_FAST="1")
    atmosphere, fields, state, cfg, lat, lon, nz = _sample_rrtmgp_inputs()
    adapter = rrtmgp.RRTMGPRadiation(
        start_time=datetime(2024, 5, 21, 18, 0, 0),
        latitude_deg=lat, longitude_deg=lon,
    )
    workspace = SharedRRTMGPChunkWorkspace(
        nz=nz, column_chunk=rrtmgp.DEFAULT_COLUMN_CHUNK, p_top=5000.0)
    attach_modern_workspace(adapter, workspace)
    assert adapter.chunk_workspace is workspace
    assert adapter.column_chunk == rrtmgp.DEFAULT_COLUMN_CHUNK

    rrtmgp.reset_fused_path_counters()
    out = adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    c = rrtmgp.fused_path_counters()
    assert c["fused_lw_launches"] == 1
    assert c["fused_sw_launches"] == 1
    assert c["mcica_bits_lw_launches"] == 1
    assert c["mcica_bits_sw_launches"] == 1
    assert c["workspace_attached_fused_lw_calls"] == 1
    assert c["workspace_attached_fused_sw_calls"] == 1
    assert c["lw_max_chunk_cap"] == rrtmgp.FUSED_FAST_COLUMN_CHUNK == 50000
    assert c["sw_max_chunk_cap"] == rrtmgp.FUSED_FAST_COLUMN_CHUNK == 50000
    for name in ("rthratenlw", "rthratensw", "glw", "swdown"):
        assert np.isfinite(cp.asnumpy(getattr(out, name))).all(), name


def test_rrtmgp_fused_path_restores_validation_and_table_keyed_cache(monkeypatch):
    from datetime import datetime
    from woof.core import rrtmgp

    _fast(monkeypatch, GPUWM_RRTMG_FAST="1")
    atmosphere, fields, state, cfg, lat, lon, nz = _sample_rrtmgp_inputs()
    lw_tables = rrtmgp.load_gas_tables("lw")
    ft = rrtmgp._get_fused_tables(lw_tables, True)
    dev_id = cp.cuda.runtime.getDevice()
    assert (dev_id, True) in lw_tables._fused_device
    assert lw_tables._fused_device[(dev_id, True)] is ft
    assert not hasattr(rrtmgp, "_FUSED_TABLE_CACHE")

    adapter = rrtmgp.RRTMGPRadiation(
        start_time=datetime(2024, 5, 21, 18, 0, 0),
        latitude_deg=lat, longitude_deg=lon,
        validation_mode="full",
    )
    bad_atmo = dict(atmosphere)
    bad_atmo["theta"] = atmosphere["theta"] * cp.float32(10.0)
    bad_atmo["temperature"] = atmosphere["temperature"] * cp.float32(10.0)
    with pytest.raises(ValueError):
        adapter(atmosphere=bad_atmo, fields=fields, state=state, cfg=cfg)

    # Direct fused helpers must also enforce _gas_optics/_planck_sources range checks when validate=True
    play = cp.full((2, nz), 50000.0, dtype=cp.float32)
    plev = cp.full((2, nz + 1), 50000.0, dtype=cp.float32)
    tlay_bad = cp.full((2, nz), 5000.0, dtype=cp.float32)
    tlev = cp.full((2, nz + 1), 250.0, dtype=cp.float32)
    tsfc = cp.full((2,), 280.0, dtype=cp.float32)
    vmr_lw = cp.zeros((2, nz, lw_tables.ngas + 1), dtype=cp.float32)
    with pytest.raises(ValueError, match="tlay"):
        rrtmgp._fused_lw_gas_rte(
            lw_tables, play, plev, tlay_bad, tlev, tsfc, vmr_lw,
            None, None, None, None, validate=True)
    sw_tables = rrtmgp.load_gas_tables("sw")
    vmr_sw = cp.zeros((2, nz, sw_tables.ngas + 1), dtype=cp.float32)
    with pytest.raises(ValueError, match="tlay"):
        rrtmgp._fused_sw_gas_rte(
            sw_tables, play, plev, tlay_bad, vmr_sw, None,
            None, None, None, None, None, None, validate=True)


def _mp28_state_and_cfg():
    from woof.config import RunConfig
    from woof.core.state import DomainState
    data = np.load(FIXTURE)
    nz, ny, nx = data["theta"].shape
    cfg = RunConfig(
        nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, dt=18.0, ztop=20000.0, run_seconds=3600.0,
        moist=True, mp_physics=28, bl_pbl_physics=5, sf_sfclay_physics=5,
        sf_surface_physics=3, ra_lw_physics=4, ra_sw_physics=4,
        ra_rrtmg_variant="rrtmg_legacy",
    )
    state = DomainState(cfg)
    state.p[...] = cp.asarray(np.ascontiguousarray(data["pressure"], dtype=np.float32))
    state.thb[...] = cp.float32(300.0)
    state.thp[...] = cp.asarray(np.ascontiguousarray(data["theta"], dtype=np.float32)) - cp.float32(300.0)
    state.qv[...] = cp.asarray(np.ascontiguousarray(data["qv"], dtype=np.float32))
    state.qc[...] = cp.asarray(np.ascontiguousarray(data["qc"], dtype=np.float32))
    state.qr[...] = cp.asarray(np.ascontiguousarray(data["qr"], dtype=np.float32))
    state.qi[...] = cp.asarray(np.ascontiguousarray(data["qi"], dtype=np.float32))
    state.qs[...] = cp.asarray(np.ascontiguousarray(data["qs"], dtype=np.float32))
    state.qg[...] = cp.asarray(np.ascontiguousarray(data["qg"], dtype=np.float32))
    state.nc[...] = cp.where(state.qc > cp.float32(1e-12), cp.float32(1.0e8), cp.float32(0.0))
    state.ni[...] = cp.where(state.qi > cp.float32(1e-12), cp.float32(1.0e5), cp.float32(0.0))
    state.nr[...] = cp.where(state.qr > cp.float32(1e-12), cp.float32(1.0e4), cp.float32(0.0))
    state.nwfa[...] = cp.float32(1.0e8)
    state.nifa[...] = cp.float32(1.0e5)
    state.nwfa2d[...] = cp.float32(1.0e5)
    state.nifa2d[...] = cp.float32(1.0e2)
    # Build monotonic geopotential phb from dz so dz = (phb[k+1]-phb[k])/g matches fixture
    dz_np = np.ascontiguousarray(data["dz"], dtype=np.float32)
    z8w = np.zeros((nz + 1, ny, nx), dtype=np.float32)
    z8w[1:] = np.cumsum(dz_np, axis=0)
    state.phb[...] = cp.float32(0.0)
    state.php[...] = cp.asarray(z8w * np.float32(9.81))
    state.w[...] = cp.float32(0.0)
    return state, cfg


def _mp28_call(state, cfg, dt, refl_due):
    from types import SimpleNamespace
    from woof.core import microphysics_aerosol as ma
    if refl_due:
        state.physics = SimpleNamespace(refl_10cm=None)
    out = ma._apply_thompson_aerosol(state, cfg, dt, refl_10cm_due=refl_due)
    return out, (state.physics.refl_10cm.copy() if refl_due else None)


@pytest.mark.parametrize("version", ("wrf_461", "wrf_39_noaa"))
@pytest.mark.parametrize("refl_due", (False, True))
def test_mp28_graph_captures_and_replays_at_changed_step_word_for_word(monkeypatch, refl_due, version):
    """``refl_due``: the hourly maximum reflectivity asks for the diagnostic at every call, and a call that asked for it
    was never replayed; it is launched after the replay now and must give the eager call's words."""
    from woof.core import microphysics_aerosol as ma, thompson_f32
    if version == "wrf_39_noaa":
        try:
            ma._wrf39_table_root()
        except Exception as e:      # the fork's lookup tables are built once per machine
            pytest.skip(f"no NOAA fork tables here: {str(e)[:120]}")
    _fast(monkeypatch, WOOF_THOMPSON_F32="1")
    ma._MP28_GRAPH.clear()
    ma._MP28_GRAPH.captures = 0
    ma._MP28_GRAPH.replays = 0
    ma._MP28_GRAPH.last_refusal = None
    thompson_f32.release_tables()

    def three(steps):
        import dataclasses
        state, cfg = _mp28_state_and_cfg()
        cfg = dataclasses.replace(cfg, thompson_version=version)
        for dt in steps:
            out, refl = _mp28_call(state, cfg, dt, refl_due)
        cp.cuda.get_current_stream().synchronize()
        return state, out, refl

    s_graph, d_graph, r_graph = three((18.0, 18.0, 12.0))       # warm, capture, replay at a changed step
    assert ma._MP28_GRAPH.captures == 1, ma._MP28_GRAPH.last_refusal
    assert ma._MP28_GRAPH.replays == 1
    assert ma._MP28_GRAPH.last_refusal is None

    _fast(monkeypatch, WOOF_THOMPSON_F32="1", WOOF_PHYSICS_CUDA_GRAPH="0")
    s_eager, d_eager, r_eager = three((18.0, 18.0, 12.0))

    for attr in ("thp", "qv", "qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "nwfa", "nifa"):
        assert cp.asnumpy(getattr(s_graph, attr)).tobytes() == cp.asnumpy(getattr(s_eager, attr)).tobytes(), attr
    for attr in ("rainnc", "rainncv", "snowncv", "graupelncv"):
        assert cp.asnumpy(getattr(d_graph, attr)).tobytes() == cp.asnumpy(getattr(d_eager, attr)).tobytes(), attr
    if refl_due:
        assert float(r_eager.max()) > 20.0
        assert cp.asnumpy(r_graph).tobytes() == cp.asnumpy(r_eager).tobytes()


# --- Kernel-against-reference value tests for all fast forms (Item 4) ---------------------------


@pytest.mark.parametrize("version,fixes_v61", (
    ("wrf_461", False),
    ("gsd_41", False),
    ("wrf_461", True),
))
def test_fast_mynn_stays_near_ordinary_all_three_generations(monkeypatch, version, fixes_v61):
    from woof.core.mynn_pbl_gpu import mynn_bl_driver_cuda

    data = np.load(FIXTURE)
    nz = data["theta"].shape[0]
    ny, nx = 4, 4
    ncol = ny * nx
    sl = (slice(None), slice(0, ny), slice(0, nx))
    def col2d(name):
        return np.ascontiguousarray(data[name][sl].transpose(1, 2, 0).reshape(ncol, nz), dtype=np.float32)

    th = col2d("theta")
    ex = col2d("pii")
    qv = col2d("qv")
    qc = col2d("qc")
    qi = col2d("qi")
    qs = col2d("qs")
    inv1 = 1.0 / (1.0 + qv)
    k_frac = np.linspace(0.0, 1.0, nz, dtype=np.float32)[None, :]
    base = {
        "dz": col2d("dz"),
        "u": np.broadcast_to((5.0 + 15.0 * k_frac), (ncol, nz)).astype(np.float32).copy(),
        "v": np.broadcast_to((2.0 + 8.0 * k_frac), (ncol, nz)).astype(np.float32).copy(),
        "w": np.zeros((ncol, nz), dtype=np.float32),
        "th": th,
        "sqv": (qv * inv1).astype(np.float32),
        "sqc": (qc * inv1).astype(np.float32),
        "sqi": (qi * inv1).astype(np.float32),
        "sqs": (qs * inv1).astype(np.float32),
        "qv": qv, "qc": qc, "qi": qi,
        "p": col2d("pressure"),
        "exner": ex,
        "rho": col2d("rho"),
        "tk": (th * ex).astype(np.float32),
        "qke": np.broadcast_to(np.maximum(0.05, 1.5 * (1.0 - k_frac)), (ncol, nz)).astype(np.float32).copy(),
        "tsq": np.full((ncol, nz), 0.1, dtype=np.float32),
        "qsq": np.full((ncol, nz), 1.0e-7, dtype=np.float32),
        "cov": np.full((ncol, nz), 1.0e-4, dtype=np.float32),
        "el": np.full((ncol, nz), 20.0, dtype=np.float32),
        "sh": np.full((ncol, nz), 0.5, dtype=np.float32),
        "sm": np.full((ncol, nz), 0.4, dtype=np.float32),
        "qc_bl": np.zeros((ncol, nz), dtype=np.float32),
        "qi_bl": np.zeros((ncol, nz), dtype=np.float32),
        "cldfra_bl": np.zeros((ncol, nz), dtype=np.float32),
        "dx": np.full((ncol,), 3000.0, dtype=np.float32),
        "hfx": np.full((ncol,), 150.0, dtype=np.float32),
        "qfx": np.full((ncol,), 8.0e-5, dtype=np.float32),
        "kpbl": np.full((ncol,), 8, dtype=np.int32),
        "pblh": np.full((ncol,), 1000.0, dtype=np.float32),
        "ps": col2d("pressure")[:, 0].copy(),
        "rmol": np.full((ncol,), -0.01, dtype=np.float32),
        "ts": (th[:, 0] * ex[:, 0] + 1.0).astype(np.float32),
        "uoce": np.zeros((ncol,), dtype=np.float32),
        "voce": np.zeros((ncol,), dtype=np.float32),
        "ust": np.full((ncol,), 0.35, dtype=np.float32),
        "wspd": np.full((ncol,), 6.0, dtype=np.float32),
        "xland": np.ones((ncol,), dtype=np.float32),
    }

    def run_once(fast_on: bool):
        if fast_on:
            _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
        else:
            _fast(monkeypatch)
        dev = {k: cp.asarray(v.copy()) for k, v in base.items()}
        out = mynn_bl_driver_cuda(
            dev, initflag=0, delt=60.0, flag_qs=True,
            bl_mynn_version=version, mynn_fixes_v61=fixes_v61,
        )
        cp.cuda.get_current_stream().synchronize()
        return {k: cp.asnumpy(out[k]).copy() for k in ("qke", "rthblten", "rqvblten", "exch_h", "exch_m")}

    ordinary = run_once(False)
    fast = run_once(True)
    # Tolerances calibrated from measured clean rounding spread (qke/exch ~1e-6..1e-5, rthblten ~4e-4)
    limits = {"qke": 1e-4, "exch_h": 1e-4, "exch_m": 1e-4, "rqvblten": 2e-4, "rthblten": 1e-3}
    for name, tol in limits.items():
        assert np.isfinite(fast[name]).all(), (version, fixes_v61, name)
        scale = max(float(np.abs(ordinary[name]).max()), 1e-12)
        err = float(np.abs(fast[name] - ordinary[name]).max()) / scale
        assert err < tol, (version, fixes_v61, name, err)


@pytest.fixture
def wrfs_plume_cloud(monkeypatch):
    """The fused plume kernel with WRF's own words for how buoyant a plume's cloud is: the repair of that sentence
    (woof.core.mynn_plume_heat, 3.1) moves every plume with cloud away from what native WRF 4.6.1 wrote."""
    from woof.core import mynn_plume_heat

    def forget():
        for name in ("load_module", "load_module_int_defines", "get_kernel", "get_kernel_int_defines"):
            getattr(kernels, name).cache_clear()

    monkeypatch.setitem(mynn_plume_heat.REPAIRS, "mynn_pbl", ())
    forget()
    yield
    monkeypatch.undo()
    forget()


def test_fast_mynn_mass_flux_is_wrfs_on_wrfs_own_columns(monkeypatch, wrfs_plume_cloud):
    """The fused plume kernel against the columns native WRF's DMP_mf wrote.

    THE BREAKAGE THIS PREVENTS (3.0.20 before its release): the fused kernel never gave a plume that stays dry its
    negative mass flux and weighed the buoyancy functions with the cloud fraction instead of 1.5 plume areas, so a
    default MYNN run had a deeper boundary layer and up to 8 W m-2 more sun at the ground on average after an hour."""
    from woof.core.mynn_pbl_gpu import mynn_dmp_mf_cuda
    from test_mynn_pbl import DMP_MF_CASES, _dmp_mf_case, _dmp_mf_expected, _dmp_mf_inputs, _dmp_mf_oracle

    _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
    rows = _dmp_mf_oracle()
    wrong, cloudy, dry = {}, 0, 0
    for case in DMP_MF_CASES:
        wrf = _dmp_mf_case(rows, case)
        actual = mynn_dmp_mf_cuda({k: cp.asarray(v) for k, v in _dmp_mf_inputs(wrf).items()})
        wanted = _dmp_mf_expected(wrf)
        cloudy += float(np.max(wanted["maxmf"])) > 0
        dry += float(np.min(wanted["maxmf"])) < 0
        for name, expected in wanted.items():
            got = cp.asnumpy(getattr(actual, name)).reshape(np.shape(expected)).astype(np.float64)
            scale = max(float(np.abs(expected).max()), 1e-30)
            error = float(np.abs(got - np.asarray(expected, dtype=np.float64)).max()) / scale
            if not error < 2e-3:
                wrong[case, name] = error
    assert cloudy and dry
    assert not wrong


def test_fast_rrtmgp_stays_near_ordinary_on_real_columns(monkeypatch):
    from datetime import datetime
    from woof.core import rrtmgp

    atmosphere, fields, state, cfg, lat, lon, _ = _sample_rrtmgp_inputs()

    def run_once(fast_on: bool):
        if fast_on:
            _fast(monkeypatch, GPUWM_RRTMG_FAST="1")
        else:
            _fast(monkeypatch)
        adapter = rrtmgp.RRTMGPRadiation(
            start_time=datetime(2024, 5, 21, 18, 0, 0),
            latitude_deg=lat, longitude_deg=lon,
        )
        out = adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
        cp.cuda.get_current_stream().synchronize()
        return {k: cp.asnumpy(getattr(out, k)).copy()
                for k in ("rthratenlw", "rthratensw", "glw", "swdown")}

    ordinary = run_once(False)
    fast = run_once(True)
    for name, tol in (("glw", 2e-3), ("swdown", 2e-3), ("rthratenlw", 5e-3), ("rthratensw", 5e-3)):
        assert np.isfinite(fast[name]).all(), name
        scale = max(float(np.abs(ordinary[name]).max()), 1e-12)
        assert scale > 0.0, name
        err = float(np.abs(fast[name] - ordinary[name]).max()) / scale
        assert err < tol, (name, err)


def test_fast_rrtmgp_mcica_bits_match_ordinary_masks(monkeypatch):
    from woof.core import rrtmgp

    data = np.load(FIXTURE)
    nz = data["theta"].shape[0]
    play_np = np.ascontiguousarray(data["pressure"][:, :4, :4].transpose(1, 2, 0).reshape(-1, nz), dtype=np.float32)
    ncol = play_np.shape[0]
    # Rich fractional cloud profile across layers so 1 - cf vs 1 - 0.9*cf diverges strongly
    rng = np.random.default_rng(123)
    cldfra_np = np.zeros((ncol, nz), dtype=np.float32)
    cldfra_np[:, 5:35] = rng.uniform(0.15, 0.85, size=(ncol, 30)).astype(np.float32)

    _fast(monkeypatch)
    play_d = cp.asarray(play_np)
    cf_d = cp.asarray(cldfra_np)
    for ngpt, seed in ((256, rrtmgp.MCICA_PERMUTESEED_LW), (224, rrtmgp.MCICA_PERMUTESEED_SW)):
        _fast(monkeypatch)
        ref = cp.asnumpy(rrtmgp.mcica_cloud_masks(play_d, cf_d, ngpt, seed)).astype(bool)
        _fast(monkeypatch, GPUWM_RRTMG_FAST="1")
        bits = cp.asnumpy(rrtmgp._mcica_cloud_masks_bits(play_d, cf_d, ngpt, seed))
        unpacked = np.zeros((ncol, nz, ngpt), dtype=bool)
        for g in range(ngpt):
            unpacked[:, :, g] = ((bits[:, :, g >> 5] >> (g & 31)) & 1) != 0
        agree = float(np.mean(ref == unpacked))
        assert agree > 0.999, (ngpt, agree)


def test_fast_thompson_aerosol_stays_near_ordinary_and_uses_column_fallout(monkeypatch):
    from woof.core import microphysics_aerosol as ma, thompson_aerosol_sed as sed, thompson_f32
    # Both sides run the default limiter (the closed one, woof.core.thompson_closed): the binary32 units
    # are rewritten from the closed form, so only the rounding differs.
    _fast(monkeypatch)
    s_ord, cfg_ord = _mp28_state_and_cfg()
    d_ord = ma._apply_thompson_aerosol(s_ord, cfg_ord, 18.0, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()

    assert sed.LEVEL_PARALLEL_FALLOUT is False
    # Force LEVEL_PARALLEL_FALLOUT=True while verifying WOOF_THOMPSON_F32=1
    # still selects the column fallout route independently of the default toggle.
    monkeypatch.setattr(sed, "LEVEL_PARALLEL_FALLOUT", True)
    _fast(monkeypatch, WOOF_THOMPSON_F32="1", WOOF_PHYSICS_CUDA_GRAPH="0")
    thompson_f32.release_tables()
    seen_sed_kernels = []
    orig_ak = sed.aerosol_kernel

    def spy_ak(module, name, *deep):
        seen_sed_kernels.append(name)
        return orig_ak(module, name, *deep)

    monkeypatch.setattr(sed, "aerosol_kernel", spy_ak)
    s_fast, cfg_fast = _mp28_state_and_cfg()
    d_fast = ma._apply_thompson_aerosol(s_fast, cfg_fast, 18.0, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()

    # Verify one-thread-per-column snow & graupel fallout route ran (not _levels_64)
    assert "thompson_aa_snow_sediment_64" in seen_sed_kernels
    assert "thompson_aa_graupel_sediment_64" in seen_sed_kernels
    assert "thompson_aa_snow_sediment_levels_64" not in seen_sed_kernels
    assert "thompson_aa_graupel_sediment_levels_64" not in seen_sed_kernels

    for attr in ("thp", "qv", "qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni"):
        a = cp.asnumpy(getattr(s_ord, attr))
        b = cp.asnumpy(getattr(s_fast, attr))
        assert np.isfinite(b).all(), attr
        scale = max(float(np.abs(a).max()), 1e-12)
        err = float(np.abs(b - a).max()) / scale
        assert err < 2e-2, (attr, err)
    assert float(np.abs(cp.asnumpy(s_fast.thp) - cp.asnumpy(s_ord.thp)).max()) < 0.05
    r_ord, r_fast = cp.asnumpy(d_ord.rainncv), cp.asnumpy(d_fast.rainncv)
    assert np.isfinite(r_fast).all()
    assert float(np.abs(r_fast - r_ord).max()) / max(float(np.abs(r_ord).max()), 1e-12) < 2e-2


def test_fast_cloud_booking_stays_near_ordinary(monkeypatch):
    from woof.config import RunConfig
    from woof.core import thompson_cloud_booking as cb
    from woof.core.state import DomainState

    data = np.load(FIXTURE)
    nz, ny, nx = data["theta"].shape
    cfg = RunConfig(
        nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, dt=18.0,
        ztop=20000.0, run_seconds=3600.0, moist=True, mp_physics=28,
    )
    qc = cp.asarray(np.ascontiguousarray(data["qc"], dtype=np.float32))
    temperature = cp.asarray(np.ascontiguousarray(data["theta"] * data["pii"], dtype=np.float32))
    pressure = cp.asarray(np.ascontiguousarray(data["pressure"], dtype=np.float32))
    qv = cp.asarray(np.ascontiguousarray(data["qv"], dtype=np.float32))
    dz = cp.asarray(np.ascontiguousarray(data["dz"], dtype=np.float32))
    qc_after = qc * cp.float32(0.95)
    qcten_before = qc * cp.float32(0.01)
    qcten_after = qc * cp.float32(0.008)

    _fast(monkeypatch)
    s_ord = DomainState(cfg)
    w_ord = cp.asnumpy(cb.cloud_column_water(qc, temperature, pressure, qv, dz))
    cnc_ord, cncv_ord = cb.book_settled_cloud(
        s_ord, cfg, cp.asarray(w_ord), qc_after, temperature, pressure, qv, dz)
    b_t_ord = cb.cloud_column_water(qcten_before, temperature, pressure, qv, dz)
    t_cnc_ord, t_cncv_ord = cb.book_settled_cloud_tendency(
        s_ord, cfg, b_t_ord, qcten_after, 18.0, temperature, pressure, qv, dz)

    _fast(monkeypatch, WOOF_THOMPSON_F32="1")
    s_fast = DomainState(cfg)
    w_fast = cp.asnumpy(cb.cloud_column_water(qc, temperature, pressure, qv, dz))
    cnc_fast, cncv_fast = cb.book_settled_cloud(
        s_fast, cfg, cp.asarray(w_fast), qc_after, temperature, pressure, qv, dz)
    b_t_fast = cb.cloud_column_water(qcten_before, temperature, pressure, qv, dz)
    t_cnc_fast, t_cncv_fast = cb.book_settled_cloud_tendency(
        s_fast, cfg, b_t_fast, qcten_after, 18.0, temperature, pressure, qv, dz)

    for label, a, b in (
        ("ccw", w_ord, w_fast),
        ("cloudncv", cp.asnumpy(cncv_ord), cp.asnumpy(cncv_fast)),
        ("tend_cloudncv", cp.asnumpy(t_cncv_ord), cp.asnumpy(t_cncv_fast)),
    ):
        assert np.isfinite(b).all(), label
        scale = max(float(np.abs(a).max()), 1e-12)
        assert scale > 0.0, label
        err = float(np.abs(b - a).max()) / scale
        assert err < 1e-4, (label, err)


def test_fast_p3_uses_fast_option_and_stays_near_ordinary(monkeypatch):
    from woof.config import RunConfig
    from woof.core import p3, p3_device
    from woof.core.state import DomainState

    data = np.load(FIXTURE)
    nz, ny, nx = data["theta"].shape
    ny, nx = 4, 4
    sl = (slice(None), slice(0, ny), slice(0, nx))

    def make_state():
        cfg = RunConfig(
            nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, dt=18.0,
            ztop=20000.0, run_seconds=3600.0, moist=True, mp_physics=50,
        )
        s = DomainState(cfg)
        s.p[...] = cp.asarray(np.ascontiguousarray(data["pressure"][sl], dtype=np.float32))
        s.thb[...] = cp.float32(300.0)
        s.thp[...] = cp.asarray(np.ascontiguousarray(data["theta"][sl], dtype=np.float32)) - cp.float32(300.0)
        s.qv[...] = cp.asarray(np.ascontiguousarray(data["qv"][sl], dtype=np.float32))
        s.qc[...] = cp.asarray(np.ascontiguousarray(data["qc"][sl], dtype=np.float32))
        s.qr[...] = cp.asarray(np.ascontiguousarray(data["qr"][sl], dtype=np.float32))
        s.qi[...] = cp.asarray(np.ascontiguousarray(data["qi"][sl], dtype=np.float32))
        s.nr[...] = cp.where(s.qr > cp.float32(1e-12), cp.float32(1e4), cp.float32(0.0))
        s.ni[...] = cp.where(s.qi > cp.float32(1e-12), cp.float32(1e5), cp.float32(0.0))
        if getattr(s, "qir", None) is not None:
            s.qir[...] = s.qi * cp.float32(0.2)
        if getattr(s, "qib", None) is not None:
            s.qib[...] = s.qi * cp.float32(1e-3)
        z8w = np.zeros((nz + 1, ny, nx), dtype=np.float32)
        z8w[1:] = np.cumsum(data["dz"][sl], axis=0)
        s.phb[...] = cp.float32(0.0)
        s.php[...] = cp.asarray(z8w * np.float32(9.81))
        return s, cfg

    _fast(monkeypatch)
    s_ord, cfg_ord = make_state()
    p3.apply(s_ord, cfg_ord, 18.0, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()

    _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
    seen_options = []
    orig_mod = p3_device.p3_module

    def spy_mod(options=p3_device.DEFAULT_OPTIONS, **kw):
        seen_options.append(tuple(options))
        return orig_mod(options, **kw)

    monkeypatch.setattr(p3_device, "p3_module", spy_mod)
    s_fast, cfg_fast = make_state()
    p3.apply(s_fast, cfg_fast, 18.0, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()

    assert seen_options and any(p3_device.FAST_F32_OPTION in opts for opts in seen_options), seen_options
    for attr in ("thp", "qv", "qc", "qr", "qi"):
        a = cp.asnumpy(getattr(s_ord, attr))
        b = cp.asnumpy(getattr(s_fast, attr))
        assert np.isfinite(b).all(), attr
        scale = max(float(np.abs(a).max()), 1e-12)
        err = float(np.abs(b - a).max()) / scale
        assert err < 2e-2, (attr, err)


def test_fast_gf_stays_near_ordinary_on_convective_columns(monkeypatch):
    from woof.config import RunConfig
    from woof.core import gf
    from woof.core.state import DomainState
    from test_tiedtke_cu6_gpu import _columns

    nz = 30
    ny, nx = 4, 4
    ncol = ny * nx
    cols = _columns(["convective"] * ncol, nz=nz)
    cfg = RunConfig(
        nx=nx, ny=ny, nz=nz, dx=12000.0, dy=12000.0, dt=60.0,
        ztop=16000.0, run_seconds=3600.0, moist=True, mp_physics=8,
        cu_physics=3, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2,
    )
    def to3(name):
        return np.ascontiguousarray(cp.asnumpy(cols[name]).reshape(nz, ny, nx), dtype=np.float32)
    p_np = to3("pcps")
    t_np = to3("t3d")
    ex_np = to3("pi3d")
    th_np = (t_np / ex_np).astype(np.float32)
    qv_np = to3("qv3d")
    rho_np = to3("rho3d")
    dz_np = to3("dz8w")
    p8w = np.ascontiguousarray(cp.asnumpy(cols["p8w"]).reshape(nz + 1, ny, nx), dtype=np.float32)
    z8w = np.zeros((nz + 1, ny, nx), dtype=np.float32)
    z8w[1:] = np.cumsum(dz_np, axis=0)

    def run_once(fast_on: bool):
        if fast_on:
            _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
        else:
            _fast(monkeypatch)
        s = DomainState(cfg)
        s.p[...] = cp.asarray(p_np)
        s.thb[...] = cp.float32(300.0)
        s.thp[...] = cp.asarray(th_np - 300.0)
        s.qv[...] = cp.asarray(qv_np)
        s.phb[...] = cp.float32(0.0)
        s.php[...] = cp.asarray(z8w * np.float32(9.81))
        s.w[...] = cp.float32(0.25)
        atmo = {
            "pressure": cp.asarray(p_np), "p_interface": cp.asarray(p8w),
            "temperature": cp.asarray(t_np), "exner": cp.asarray(ex_np),
            "theta": cp.asarray(th_np), "qv": cp.asarray(qv_np),
            "rho": cp.asarray(rho_np), "dz": cp.asarray(dz_np),
            "u": cp.full((nz, ny, nx), 5.0, dtype=cp.float32),
            "v": cp.full((nz, ny, nx), 2.0, dtype=cp.float32),
            "w": cp.full((nz + 1, ny, nx), 0.25, dtype=cp.float32),
        }
        fields = {
            "xland": cp.ones((ny, nx), dtype=cp.float32),
            "hfx": cp.full((ny, nx), 250.0, dtype=cp.float32),
            "qfx": cp.full((ny, nx), 1.5e-4, dtype=cp.float32),
            "pblh": cp.full((ny, nx), 1500.0, dtype=cp.float32),
            "kpbl": cp.full((ny, nx), 8, dtype=cp.int32),
            "ht": cp.zeros((ny, nx), dtype=cp.float32),
            "rthblten": cp.zeros((nz, ny, nx), dtype=cp.float32),
            "rqvblten": cp.zeros((nz, ny, nx), dtype=cp.float32),
            "rthraten": cp.zeros((nz, ny, nx), dtype=cp.float32),
            "rthften": cp.zeros((nz, ny, nx), dtype=cp.float32),
            "rqvften": cp.full((nz, ny, nx), 2.0e-6, dtype=cp.float32),
        }
        adapter = gf.GrellFreitas()
        res = adapter(atmosphere=atmo, fields=fields, state=s, cfg=cfg)
        cp.cuda.get_current_stream().synchronize()
        return {k: cp.asnumpy(getattr(res, k)).copy() for k in ("rthcuten", "rqvcuten", "rqccuten") if getattr(res, k, None) is not None}

    ordinary = run_once(False)
    fast = run_once(True)
    assert float(np.abs(ordinary["rthcuten"]).max()) > 1e-6, "GF did not activate on convective columns"
    for name in ordinary:
        assert np.isfinite(fast[name]).all(), name
        scale = max(float(np.abs(ordinary[name]).max()), 1e-12)
        err = float(np.abs(fast[name] - ordinary[name]).max()) / scale
        assert err < 5e-3, (name, err)


def test_fast_tiedtke_stays_near_ordinary_on_convective_columns(monkeypatch):
    from woof.core import tiedtke
    from test_tiedtke_cu6_gpu import _columns

    cols = _columns(["convective"] * 16 + ["stable"] * 16, nz=30)

    def run_once(fast_on: bool):
        if fast_on:
            _fast(monkeypatch, WOOF_REGIONAL_FAST_LIBM="1")
        else:
            _fast(monkeypatch)
        res = tiedtke.column_step(cols, dt=18.0, itimestep=2, stepcu=1, row_width=32)
        cp.cuda.get_current_stream().synchronize()
        return {k: cp.asnumpy(res[k]).copy() for k in ("rthcuten", "rqvcuten", "raincv")}

    ordinary = run_once(False)
    fast = run_once(True)
    assert float(np.abs(ordinary["rthcuten"]).max()) > 1e-6, "Tiedtke did not activate"
    # Tolerances calibrated from measured clean spread (raincv 7e-6, rqvcuten 3.5e-5, rthcuten 1.3e-4)
    for name, tol in (("rthcuten", 5e-4), ("rqvcuten", 2e-4), ("raincv", 1e-4)):
        assert np.isfinite(fast[name]).all(), name
        scale = max(float(np.abs(ordinary[name]).max()), 1e-12)
        err = float(np.abs(fast[name] - ordinary[name]).max()) / scale
        assert err < tol, (name, err)


def test_rrtmg_legacy_prep_effective_radii_device_matches_numpy_with_redo_cells():
    from woof.core import rrtmg_legacy_prep as prep

    ncol, nlay = 16, 49
    rng = np.random.default_rng(7)
    t3d = np.linspace(190.0, 290.0, ncol * nlay, dtype=np.float32).reshape(ncol, nlay)
    cldfra = np.where(rng.random((ncol, nlay)) > 0.3, np.float32(0.6), np.float32(0.0))
    xland = np.where(np.arange(ncol) % 2 == 0, np.float32(1.0), np.float32(2.0))
    re_cloud = np.full((ncol, nlay), 2.0e-6, dtype=np.float32)
    # Half the cloudy cells have re_ice <= 5 um -> triggers `redo` ice-radius interpolation!
    re_ice = np.where(rng.random((ncol, nlay)) > 0.5, np.float32(2.0e-6), np.float32(30.0e-6))
    re_snow = np.full((ncol, nlay), 40.0e-6, dtype=np.float32)
    qi3d = np.full((ncol, nlay), 1.0e-5, dtype=np.float32)
    qs1d = np.full((ncol, nlay), 2.0e-5, dtype=np.float32)
    qi1d = qi3d.copy()

    ref = prep._effective_radii_b(
        np, 1, 1, 1, 1, t3d, cldfra, xland, re_cloud, re_ice, re_snow, qi3d, qs1d, qi1d)
    dev = prep._effective_radii_b(
        cp, 1, 1, 1, 1,
        cp.asarray(t3d), cp.asarray(cldfra), cp.asarray(xland),
        cp.asarray(re_cloud), cp.asarray(re_ice), cp.asarray(re_snow),
        cp.asarray(qi3d), cp.asarray(qs1d), cp.asarray(qi1d),
    )
    assert ref[:2] == dev[:2]
    # Confirm redo interpolation actually changed values above the 5.0 um floor
    redo_mask = (np.maximum(5.0, re_ice * 1e6) <= 5.0) & (cldfra > 0.0)
    assert redo_mask.any()
    assert float(ref[3][redo_mask].max()) > 10.0
    for i in range(2, len(ref)):
        assert cp.asnumpy(dev[i]).tobytes() == np.ascontiguousarray(ref[i]).tobytes(), i


@pytest.fixture(scope="module", autouse=True)
def _isolate_fast_physics_module_caches():
    """Keep fast-numerics modules compiled by this file out of later strict tests in the same process.

    ``woof.core.kernels`` caches compiled modules/kernels per device without keying on
    ``numerics.mode()`` (one production process runs one numerics mode), and CuPy's
    ``_get_raw_module`` memoizes ``RawModule`` builds by un-rewritten caller options before
    ``numerics.effective_options`` runs.  Clearing both on module teardown ensures a strict
    parity file run in the same pytest process (e.g. ``tests/test_wsm6_wrf461_gpu_parity.py``)
    recompiles under strict numerics instead of reusing the fast-mode WSM6 module.

    P3 compiles through its own per-option caches (``woof.core.p3_device._p3_module`` and
    ``_p3_reflectivity_module``), keyed by the caller's options and not by the numerics mode:
    the ordinary arm of test_fast_p3_uses_fast_option_and_stays_near_ordinary compiled P3's
    DEFAULT_OPTIONS module under fast numerics, and tests/test_p3_wrf461_3mom_oracle_gpu.py,
    later in the same pytest process, reused it and missed every WRF word.
    """
    yield
    from woof import numerics
    from woof.core import p3_device
    numerics._mode = None
    p3_device._p3_module.cache_clear()
    p3_device._p3_reflectivity_module.cache_clear()
    for fn in (
        kernels.load_module,
        kernels.load_module_int_defines,
        kernels.load_module_unflushed,
        kernels.load_module_no_ftz,
        kernels.get_kernel,
        kernels.get_kernel_int_defines,
        kernels.get_kernel_unflushed,
    ):
        fn.cache_clear()
    cp.clear_memo()
