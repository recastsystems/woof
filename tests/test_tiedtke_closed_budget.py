"""The original Tiedtke (cu 6) rains what it takes from the column, and the water it hands over is on dry mass (TK1, WB4).

THE BREAKAGE THIS PREVENTS (22 December 2026): on 27,308 real columns of a 120 km globe the scheme rained 3.5 % more water
than the columns lost, all of it in a few deep clouds whose downdrafts evaporated more rain than the cloud made, and the
freezing of its lifted cloud water cooled the deep columns by 2.2 W/m2 where it should have warmed them.  Its rates, booked
on the moist layer's mass, were added to mixing ratios on dry mass: another 1 % of the rain.

The composed kernel text, as WRF writes it and with the key, pinned and fast, runs on the processor over built columns from
tropical to cool, moist to dry aloft, still to rising."""
from __future__ import annotations

import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.core import kernels, physics_fast, tiedtke, tiedtke_budget

NZ, N, DAY = 55, 640, 86400.0
G, RD, CP = 9.81, 287.0, 1004.5
ALV, ALS = float.fromhex("0x1.312d000000000p+21"), float.fromhex("0x1.5be6800000000p+21")      # module_cu_tiedtke.F
ROOT = Path(__file__).resolve().parents[1]


def _columns():
    rng = np.random.default_rng(1222)
    u = lambda lo, hi: rng.uniform(lo, hi, N)
    zi = 25000.0 * np.linspace(0, 1, NZ + 1) ** 1.7
    z, dz = 0.5 * (zi[1:] + zi[:-1])[:, None], np.broadcast_to(np.diff(zi)[:, None], (NZ, N))
    ground, lapse, dry_top = u(283, 305), u(5.5, 7.8) * 1e-3, u(900, 3000)
    t = np.maximum(ground - lapse * z, 200.0)
    rh = np.where(z < dry_top, u(0.7, 0.97), u(0.15, 0.95) - 0.2 * z / 12000.0)
    rh = np.where(z < 12000.0, np.clip(rh, 0.05, 0.98), 0.05)
    p8, qv, p = np.empty((NZ + 1, N)), np.empty((NZ, N)), np.empty((NZ, N))
    p8[0] = u(9.0e4, 1.02e5)
    for k in range(NZ):
        pk = p8[k].copy()
        for _ in range(8):
            es = 611.2 * np.exp(17.67 * (t[k] - 273.15) / (t[k] - 29.65))
            qv[k] = 0.622 * rh[k] * es / np.maximum(pk - es, 1.0)
            pk = p8[k] * np.exp(-0.5 * G * dz[k] / (RD * t[k] * (1 + 0.608 * qv[k])))
        p[k], p8[k + 1] = pk, 2 * pk - p8[k]
    p8 = p8.astype(np.float32).astype(float)
    mass = (p8[:-1] - p8[1:]) / G                                  # the scheme's layer mass, moist air
    lift = np.sin(np.pi * np.clip(zi / 14000.0, 0, 1))[:, None] * u(-0.01, 0.06)
    f = lambda a: np.ascontiguousarray(a, np.float32)
    return dict(t=f(t), qv=f(qv), p=f(p), p8=f(p8), pi=f((p / 1e5) ** (RD / CP)), rho=f(mass / dz), dz=f(dz), w=f(lift),
                u=f(5.0 + 10.0 * z / 12000.0 * u(0, 2)), mass=mass, dry=mass / (1.0 + f(qv).astype(float)),
                winds=f(10 ** u(-10, -6.5) * np.exp(-z / 3000.0)), qfx=f(u(0, 1.5e-4)))


def _text(closed, fast):
    if closed:
        return tiedtke_budget.unit_source(fast)
    return physics_fast.unit_source("tiedtke", (("TIEDTKE_FAST_MATH", 1),)) if fast else kernels.module_source("tiedtke")


def _run(work, closed, fast):
    compiler = shutil.which("g++") or pytest.skip("host C++ compiler unavailable")
    shim = (ROOT / "tools/tiedtke_wrf461_oracle/host.cpp").read_text().split('#include "../../gpuwm', 1)[0]
    text = _text(closed, fast)
    for statement, tap in (("    raincv[c] = tk_div(", "    tk_type[c] = ktype(1);\n"),
                           ("        pssfc(jl) = psfl(jl);", "        tk_snow[threadIdx.x] = psfl(jl);\n")):
        assert text.count(statement) == 1
        text = text.replace(statement, tap + statement, 1)
    source, library = work / "cu6.cpp", work / "cu6.so"
    source.write_text(shim + """
#define __constant__
#define __launch_bounds__(...)
struct HostIndex { int x; };
static HostIndex blockIdx{0}, blockDim{1}, threadIdx{0};
static int* tk_type; static float* tk_snow;
extern "C" void tk_out(int* t, float* s) { tk_type = t; tk_snow = s; }
extern "C" void tk_column(int c) { threadIdx.x = c; }
""" + text)
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", str(source), "-o",
                    str(library)], check=True)
    unit, p = ct.CDLL(str(library)), lambda a: a.ctypes.data_as(ct.c_void_p)
    c = _columns()
    znu = ((c["p"] - c["p8"][-1]) / (c["p8"][0] - c["p8"][-1])).astype(np.float32)[:, 0].copy()
    zero, boundary_layer = np.zeros((NZ, N), np.float32), np.zeros((NZ, N), np.float32)
    boundary_layer[:8] = c["qfx"] / c["mass"][:8].sum(0)
    supply = [np.ascontiguousarray(tiedtke.supply_per_moist_air(a, c["qv"]), np.float32) for a in (c["winds"], boundary_layer)]
    inputs = [c["u"], zero, c["w"], c["t"], c["qv"], zero, zero, c["pi"], c["rho"], *supply, c["dz"], c["p"], c["p8"],
              np.full(N, 2.0, np.float32), c["qfx"], znu]
    out = [np.zeros((NZ, N), np.float32) for _ in tiedtke.LEVEL_OUTPUTS] + [np.zeros(N, np.float32) for _ in range(2)] + [
        np.zeros(N, np.int32)]
    space = [np.zeros(s, d) for s, d in zip(tiedtke.workspace_shapes(NZ, N), (np.float32, np.int32, np.bool_))]
    kind, snow = np.zeros(N, np.int32), np.zeros(N, np.float32)
    unit.tk_out(p(kind), p(snow))
    for column in range(N):
        unit.tk_column(column)
        unit.tiedtke_column(*map(p, inputs + out + space), ct.c_float(600.0), ct.c_int(2), ct.c_int(1), ct.c_int(NZ),
                            ct.c_int(N), ct.c_int(1), ct.c_int(1), ct.c_int(1), ct.c_int(0), ct.c_int(0))
    rates = dict(zip(tiedtke.LEVEL_OUTPUTS, out))
    rain = out[len(tiedtke.LEVEL_OUTPUTS) + tiedtke.SURFACE_OUTPUTS.index("pratec")].astype(float)
    return c, rates, rain, kind, snow.astype(float)


@pytest.fixture(scope="module", params=[False, True], ids=["pinned", "fast"])
def runs(request, tmp_path_factory):
    return {closed: _run(tmp_path_factory.mktemp("cu6"), closed, request.param) for closed in (False, True)}


def _own(c, rates):
    """The scheme's own rate of vapour per moist air: what it returns is q/(1-q) with the new q."""
    r0, r1 = c["qv"].astype(float), c["qv"] + rates["rqvcuten"].astype(float) * 600.0
    return (r1 / (1 + r1) - r0 / (1 + r0)) / 600.0


def test_it_makes_no_rain_from_nothing(runs):
    gap = {}
    for closed, (c, rates, rain, kind, _) in runs.items():
        gap[closed] = (c["mass"] * (_own(c, rates) + rates["rqccuten"] + rates["rqicuten"])).sum(0) + rain
        assert (kind == 1).sum() > 40 and rain.sum() * DAY > 100.0
    assert (gap[False] * DAY > 0.1).sum() >= 3 and gap[False].sum() * DAY > 1.0      # if WRF's closes, retire the key
    assert np.abs(gap[True]).max() * DAY < 2e-3


def test_its_rain_and_snow_warm_the_air_by_their_latent_heat(runs):
    heat = {}
    for closed, (c, rates, rain, kind, snow) in runs.items():
        layer = c["mass"] * (CP * c["pi"] * rates["rthcuten"].astype(float) + ALV * _own(c, rates)
                             - (ALS - ALV) * rates["rqicuten"])
        heat[closed] = layer.sum(0) - (ALS - ALV) * snow
    deep = runs[False][3] == 1
    assert heat[False][deep].mean() < -0.5 and np.abs(heat[False]).max() > 20.0      # W/m2
    assert np.abs(heat[True]).max() < 0.3


def test_the_model_columns_dry_mass_loses_what_rains(runs):
    c, rates, rain, _, _ = runs[True]
    gap = lambda r: (c["dry"] * sum(r[k].astype(float) for k in ("rqvcuten", "rqccuten", "rqicuten"))).sum(0) + rain
    wet, handed = rain * DAY > 1.0, {k: v.copy() for k, v in rates.items()}
    tiedtke.rates_per_dry_air(handed, c["qv"], 600.0)
    assert wet.sum() > 20 and (gap(rates)[wet] / rain[wet]).mean() < -0.005         # as WRF adds them
    assert np.abs(gap(handed)).max() * DAY < 2e-3
    for name in ("rthcuten", "rucuten", "rvcuten"):
        assert handed[name].tobytes() == rates[name].tobytes()


def test_the_closed_text_is_wrfs_but_for_the_named_statements():
    source = kernels.module_source("tiedtke")
    assert tiedtke_budget.corrected(source) != source == kernels.module_source("tiedtke")
    trace = re.compile(r"TK_TRACE\([0-9]+, ")
    moved = trace.sub("TK_TRACE(1, ", source)                  # another line numbering is the same text
    assert trace.sub("TK_TRACE(1, ", tiedtke_budget.corrected(source)) == tiedtke_budget.corrected(moved)
    with pytest.raises(ValueError, match="found it 0 times"):
        tiedtke_budget.corrected(source.replace("zdpevap", "zdpevaq"))


def test_the_key_is_on_in_a_plain_run_and_off_under_strict():
    from woof.config import RunConfig
    shape = dict(nx=8, ny=3, nz=50, dx=12000.0, dy=12000.0, ztop=16000.0, dt=60.0, run_seconds=180.0, cu_physics=6)
    assert RunConfig(**shape).tiedtke_closed_budget is correct_mode.CORRECT_KEYS_DEFAULT
    assert correct_mode.resolve("exact").settings["tiedtke_closed_budget"] is False
    applied = correct_mode.run_receipt({1: RunConfig(**shape, **correct_mode.resolve("correct").settings)}) if (
        correct_mode.CORRECT_KEYS_DEFAULT) else None
    if applied:
        block = applied["domains"]["1"]
        assert {"WB4", "TK1"} <= set(block["in_effect"]["findings"]) and "TK1" not in block["uncorrected"]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp_physics", [8, 1, 3], ids=["thompson", "kessler", "wsm3"])
def test_a_run_adds_closed_rates_to_the_model(mp_physics):
    """The driver's own call, WRF's arithmetic and the default: what the model's dry columns lose against the rain.  Beside a
    cloud scheme without ice the detrained ice is cloud (woof.core.cumulus_ice); WRF drops it."""
    if not correct_mode.CORRECT_KEYS_DEFAULT:
        pytest.skip("a strict process keeps WRF's arithmetic")
    import cupy as cp
    from woof.config import RunConfig, validate_run_config
    from woof.core.physics import initialize_physics
    from woof.core.state import DomainState
    c, nx = _columns(), 32
    ny = N // nx
    field = lambda a: cp.asarray(np.ascontiguousarray(np.reshape(a, (len(a), ny, nx)), np.float32))
    gap = {}
    for own in (False, True):
        cfg = validate_run_config(RunConfig(
            nx=nx, ny=ny, nz=NZ, dx=12000.0, dy=12000.0, ztop=25000.0, run_seconds=0.0, moist=True, dt=60.0, cu_physics=6,
            cudt_minutes=0.0, mp_physics=mp_physics, tiedtke_closed_budget=own, cumulus_dry_mass_coupling=own))
        state = DomainState(cfg)
        driver = initialize_physics(state, cfg, xland=np.full((ny, nx), 2.0, np.float32), glw=0.0)
        zero, boundary_layer = np.zeros((NZ, N), np.float32), np.zeros((NZ, N), np.float32)
        boundary_layer[:8] = c["qfx"] / c["mass"][:8].sum(0)
        driver.gf_rqvdynten, driver.gf_rqvblten = field(c["winds"]), field(boundary_layer)
        driver.fields["qfx"][...] = field(c["qfx"][None])[0]
        state.w[...] = field(c["w"])
        state.elapsed_seconds = 60.0                            # the first step has no supply (F:360)
        faces = np.concatenate([np.zeros((1, N)), np.cumsum(c["dz"].astype(float), axis=0)])
        driver._run_cumulus(dict(
            u=field(c["u"]), v=field(zero), temperature=field(c["t"]), theta=field(c["t"] / c["pi"]), qv=field(c["qv"]),
            qc=field(zero), qi=field(zero), rho=field(c["rho"]), pressure=field(c["p"]), exner=field(c["pi"]),
            p_interface=field(c["p8"]), dz=field(c["dz"]), z_interface=field(faces)), state, cfg)
        lost = -sum((cp.asnumpy(driver.cu_rates[k]).astype(float).reshape(NZ, N) * c["dry"]).sum(0)
                    for k in ("rqvcuten", "rqccuten", "rqicuten"))
        rain = cp.asnumpy(driver.rainc).astype(float).reshape(N) / 60.0
        assert rain.sum() * DAY > 50.0
        gap[own] = (rain - lost) * DAY
    assert np.abs(gap[False]).max() > 0.1 and np.abs(gap[True]).max() < 5e-3


def test_ice_becomes_cloud_with_its_heat_where_the_cloud_scheme_has_none(runs):
    """What the column gives is what it keeps and rains, and the heat is that of cloud the scheme can hold: ice below 0 C with
    WSM3, water with Kessler."""
    from types import SimpleNamespace
    from woof.core.cumulus_ice import into_cloud
    c, rates, rain, _, _ = runs[True]
    water = lambda r: (c["mass"] * sum(r[k].astype(float) for k in ("rqccuten", "rqicuten") if k in r)).sum(0)
    ice = rates["rqicuten"] > 0
    assert (c["mass"] * rates["rqicuten"]).sum(0).max() * DAY > 1.0             # mm of water a day that WRF drops
    for mp in (1, 3):
        got = dict(rates)
        into_cloud(got, temperature=c["t"], exner=c["pi"], qv=c["qv"], cfg=SimpleNamespace(cu_physics=6, mp_physics=mp, cumulus_dry_mass_coupling=True))
        assert "rqicuten" not in got and np.allclose(water(got), water(rates), rtol=1e-6, atol=1e-12)
        given = (got["rthcuten"] - rates["rthcuten"]) * c["pi"] * 1005.7 * (1.0 + 0.887 * c["qv"]) / 3.339e5
        cold = c["t"] < 273.15
        want = np.where(cold, rates["rqccuten"], -rates["rqicuten"]) if mp == 3 else -rates["rqicuten"]
        assert np.abs(given - want).max() < 1e-3 * np.abs(want).max() and (given[ice] < 0).any() == (mp == 1)
    exact = dict(rates)
    into_cloud(exact, temperature=c["t"], exner=c["pi"], qv=c["qv"], cfg=SimpleNamespace(cu_physics=6, mp_physics=3, cumulus_dry_mass_coupling=False))
    assert "rqicuten" not in exact and all(exact[k] is rates[k] for k in exact)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("cu_physics", [6, 7, 16], ids=["tiedtke", "zhang-mcfarlane", "new-tiedtke"])
def test_convections_ice_is_not_lost_beside_a_cloud_scheme_without_ice(cu_physics):
    """The same columns beside Thompson and beside Kessler and WSM3: the cloud water handed over is the water and the ice."""
    if not correct_mode.CORRECT_KEYS_DEFAULT:
        pytest.skip("a strict process keeps WRF's arithmetic")
    import cupy as cp
    from woof.config import RunConfig, validate_run_config
    from woof.core.physics import initialize_physics
    from woof.core.state import DomainState
    c, nx = _columns(), 32
    ny = N // nx
    field = lambda a: cp.asarray(np.ascontiguousarray(np.reshape(a, (len(a), ny, nx)), np.float32))
    layers = dict(bl_pbl_physics=2, sf_sfclay_physics=2) if cu_physics == 7 else dict(bl_pbl_physics=1, sf_sfclay_physics=91)
    cloud = {}
    for mp in (8, 1, 3):
        cfg = validate_run_config(RunConfig(
            nx=nx, ny=ny, nz=NZ, dx=12000.0, dy=12000.0, ztop=25000.0, run_seconds=0.0, moist=True, dt=60.0, bldt=0.0,
            cu_physics=cu_physics, cudt_minutes=0.0, mp_physics=mp, **layers))
        state = DomainState(cfg)
        driver = initialize_physics(state, cfg, xland=np.full((ny, nx), 2.0, np.float32), glw=0.0)
        zero, boundary_layer = np.zeros((NZ, N), np.float32), np.zeros((NZ, N), np.float32)
        boundary_layer[:8] = c["qfx"] / c["mass"][:8].sum(0)
        driver.gf_rqvdynten, driver.gf_rqvblten = field(c["winds"]), field(boundary_layer)
        driver.fields["qfx"][...], driver.fields["pblh"][...] = field(c["qfx"][None])[0], cp.float32(900.0)
        driver.fields["tsk"][...], driver.fields["kpbl"][...] = field(c["t"][:1] + 1.0)[0], 8
        state.w[...] = field(c["w"])
        state.elapsed_seconds = 60.0
        faces = np.concatenate([np.zeros((1, N)), np.cumsum(c["dz"].astype(float), axis=0)])
        driver._run_cumulus(dict(
            u=field(c["u"]), v=field(zero), temperature=field(c["t"]), theta=field(c["t"] / c["pi"]), qv=field(c["qv"]),
            qc=field(zero), qi=field(zero), rho=field(c["rho"]), pressure=field(c["p"]), exner=field(c["pi"]),
            p_interface=field(c["p8"]), dz=field(c["dz"]), z_interface=field(faces)), state, cfg)
        cloud[mp] = {k: cp.asnumpy(driver.cu_rates[k]).astype(float) for k in ("rqccuten", "rqicuten", "rqvcuten", "rthcuten")}
    ice, both = cloud[8]["rqicuten"], cloud[8]["rqccuten"] + cloud[8]["rqicuten"]
    print(cu_physics, "ice's share of the detrained cloud:", ice.sum() / both.sum())
    assert ice.sum() > 0.05 * both.sum() > 0
    for mp in (1, 3):
        assert np.array_equal(cloud[mp]["rqvcuten"], cloud[8]["rqvcuten"])
        assert np.abs(cloud[mp]["rqccuten"] - both).max() < 1e-5 * both.max()
        assert not cloud[mp]["rqicuten"].any() and (cloud[mp]["rthcuten"] != cloud[8]["rthcuten"]).any()
