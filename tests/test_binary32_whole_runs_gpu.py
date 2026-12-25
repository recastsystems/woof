"""A global run, an ocean-wave run and a coupled run in the default's kernel widths, against the same run in WRF's widths.

THE BREAKAGE THIS PREVENTS (3.0.20 before its cut): the default run rewrites kernels to binary32, and no test ran either
of these whole.  The polar filter read the host's binary64 pairs as binary32 pairs and the global case was not finite
after its first step; the wave model's clock, seconds since 1970, moved in steps of 128 s and stood still.

Each run is a process of its own: the numerics of a process are chosen when its first kernel is compiled.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]

GLOBAL = '''
import json, cupy as cp, numpy as np
from woof import fp32
from woof.config import RunConfig
from woof.core.dycore import step
from woof.core.global_ideal_init import initialize
from woof.core.global_state import bind, build_stepper
from woof.core.state import DomainState
nx, ny, nz, dt = 128, 64, 20, 300.0
noise = cp.asarray(np.random.default_rng(3).random((nz, ny, nx)), cp.float32)
raw = initialize(nx, ny, nz, hybrid_opt=0, random_samples=noise)
scalars = cp.asnumpy(raw["scalars"])
cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=float(scalars[1]), dy=float(scalars[2]), ztop=120000, dt=dt,
                run_seconds=86400, polar=True, ra_lw_physics=31, ra_sw_physics=0, diff_opt=1)
state = bind(DomainState(cfg), cfg, raw)
build_stepper(state, cfg)
for _ in range(288):
    step(state, cfg)
fields = {n: cp.asnumpy(getattr(state, n)).astype(float) for n in ("u", "v", "w", "thp")}
print("RESULT", json.dumps({"binary32": fp32.active(), **{n: [bool(np.isfinite(a).all()), float(a.min()), float(a.max())]
                            for n, a in fields.items()}}))
'''

WAVES = '''
import datetime, json, cupy as cp
from types import SimpleNamespace
from woof import fp32
from woof.ocean.waves import create_solver
shape, dt = (20, 24), 60.0
lat, lon = cp.meshgrid(cp.linspace(20, 24.75, 20, dtype=cp.float32), cp.linspace(-96, -90.25, 24, dtype=cp.float32),
                       indexing="ij")
start = datetime.datetime(2026, 12, 21, 6, tzinfo=datetime.timezone.utc).timestamp()
solver = create_solver(SimpleNamespace(ny=20, nx=24, latitude=lat, longitude=lon),
                       SimpleNamespace(depth=cp.full(shape, 1000, cp.float32), wet=cp.ones(shape, cp.float32)),
                       config={"time_seconds": start})
calm, gale, zero = cp.full(shape, 5, cp.float32), cp.full(shape, 25, cp.float32), cp.zeros(shape, cp.float32)
solver.set_forcing(SimpleNamespace(u10=calm, v10=zero, rho_air=cp.full(shape, 1.225, cp.float32)))
solver.set_wind_bracket(calm, zero, gale, zero, time0=start, time1=start + 10800.0)
for _ in range(120):
    solver.step(dt)
ran = solver.collect()["time_seconds"] - start
print("RESULT", json.dumps({"binary32": fp32.active(), "seconds": ran, "wind": float(solver.u.max()),
                            "height": float(cp.nanmax(solver.outputs.hs))}))
'''


COUPLED = '''
import datetime, json, cupy as cp, numpy as np
from woof import fp32
from woof.config import RunConfig
from woof.core.dycore import step
from woof.core.grid import make_base_state, make_vertical_coord
from woof.core.moist import init_moist_balanced
from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, initialize_physics
from woof.ocean.coupling import DeviceCoupler
from woof.ocean.exchange import BlockExchange
from woof.ocean.interface import Bathymetry, OceanGrid
from woof.ocean.waves import create_solver
ny, nx = shape = (20, 24)
start = datetime.datetime(2026, 12, 21, 6, tzinfo=datetime.timezone.utc)
cfg = RunConfig(nx=nx, ny=ny, nz=30, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=0.0, time_step_sound=4,
                moist=True, mp_physics=6, sf_sfclay_physics=5, sf_surface_physics=2, bl_pbl_physics=5, bldt=0.0)
coord = make_vertical_coord(cfg.nz, stretch=3.2)
base = make_base_state(coord, lambda z: 298.0 + 0.004 * np.asarray(z), p_surf=cfg.p_surf, ztop=cfg.ztop)
state = init_moist_balanced(cfg, coord, base, lambda z: np.maximum(0.013 - 5e-6 * np.asarray(z), 1e-5))
state.u[...], state.v[...] = cp.float32(24.0), cp.float32(4.0)
land = np.zeros(shape); land[:, -4:] = 1.0
sea = land == 0.0
tsk = np.where(sea, 300.0, 298.0)
soil_m = np.where(sea, 1.0, 0.3) * np.ones((4,) + shape)
driver = initialize_physics(state, cfg, landmask=land, tsk=tsk, soil_temperature=np.stack([tsk - k for k in range(4)]),
                            soil_moisture=soil_m, liquid_moisture=soil_m, tmn=290.0, pblh=500.0, vegfra=55.0, swdown=0.0,
                            ivgtyp=np.where(sea, 17, 10), isltyp=np.where(sea, 14, 6), glw=DECLARED_CONSTANT_GLW_WM2)
full = lambda x: cp.full(shape, x, cp.float32)
lat, lon = cp.meshgrid(cp.linspace(25, 25.5, ny, dtype=cp.float32), cp.linspace(-90, -89.4, nx, dtype=cp.float32), indexing="ij")
lat, lon = cp.ascontiguousarray(lat), cp.ascontiguousarray(lon)
wet = cp.ascontiguousarray(cp.asarray(sea, cp.float32))
grid = OceanGrid(nx, ny, 3000.0, 3000.0, lat, lon, full(1), full(0))
bed = Bathymetry(full(-200), full(200) * wet, wet, full(0), "EGM2008", "test")
waves = create_solver(grid, bed, config={"time_seconds": start.timestamp()})
ocean = driver.ocean = DeviceCoupler(grid, bed, waves=waves, interval=60.0, roughness_feedback=True)
ocean.exchange = BlockExchange(shape, grid, factor=1, cosalpha=full(1), sinalpha=full(0), area_weight=full(1),
                               xland=driver.fields["xland"])
for _ in range(100):
    step(state, cfg)
water = cp.asarray(sea)
row = lambda a: [float(cp.nanmin(a[water])), float(cp.nanmax(a[water]))]
print("RESULT", json.dumps({"binary32": fp32.active(), "couplings": ocean.steps,
    "seconds": waves.collect()["time_seconds"] - start.timestamp(),
    "finite": all(bool(cp.isfinite(getattr(state, k)).all()) for k in ("u", "v", "w", "thp")),
    "land": float(cp.abs(ocean.exchange.roughness[~water]).max()),
    "height": row(waves.outputs.hs), "roughness": row(ocean.exchange.roughness), "znt": row(driver.fields["znt"]),
    "ust": row(driver.fields["ust"]), "u10": row(driver.fields["u10"]), "hfx": row(driver.fields["hfx"])}))
'''


def _run(program, binary32, units=None):
    env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    env.update(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1", PYTHONPATH=str(ROOT))
    env.pop("WOOF_BINARY32", None)
    if units or not binary32:
        env["WOOF_BINARY32"] = units or "0"
    done = subprocess.run([sys.executable, "-c", program], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    line = [row for row in done.stdout.splitlines() if row.startswith("RESULT ")]
    assert done.returncode == 0 and line, done.stderr[-2000:]
    got = json.loads(line[-1][len("RESULT "):])
    assert got.pop("binary32") is binary32
    return got


@requires_gpu
@pytest.mark.gpu
def test_a_global_day_stays_whole_and_keeps_its_winds():
    wide, default = _run(GLOBAL, False), _run(GLOBAL, True)
    for name, (finite, low, high) in default.items():
        assert finite, f"{name} is not finite: {default}"
        size = max(abs(wide[name][1]), abs(wide[name][2]))
        assert abs(low - wide[name][1]) < 0.02 * size and abs(high - wide[name][2]) < 0.02 * size, (name, wide, default)


@requires_gpu
@pytest.mark.gpu
def test_a_wave_run_keeps_the_time_the_wind_and_the_wave_height():
    wide, default = _run(WAVES, False), _run(WAVES, True)
    assert wide["seconds"] == default["seconds"] == 7200.0
    assert default["wind"] == pytest.approx(wide["wind"], rel=1e-4)
    assert default["wind"] > 18.0
    assert default["height"] == pytest.approx(wide["height"], rel=1e-3)


@requires_gpu
@pytest.mark.gpu
def test_a_coupled_run_gives_wind_to_the_waves_and_their_roughness_back():
    """Atmosphere and waves together, 20 couplings on a real date: the wind raises the sea, the sea's roughness slows it.

    A default run keeps WRF's widths in the dynamics and the waves (their kernels are not on fp32_named's list), so the
    third run asks for 32 bits in every unit; on an RTX 3080 it differed from the first by 1e-4 of each number at most.
    """
    wide, default, narrow = _run(COUPLED, False), _run(COUPLED, True), _run(COUPLED, True, "all")
    for got in (wide, default, narrow):
        assert got["couplings"] == 20 and got["seconds"] == 1200.0 and got["finite"], got
        assert got["land"] == 0.0 and got["roughness"][0] > 0.0 and got["height"][1] > 0.1, got
        assert got["znt"] == pytest.approx(got["roughness"], rel=1e-5)         # what the surface layer used
    assert narrow != wide, "WOOF_BINARY32=all changed nothing: the comparison is of a run with itself"
    for got in (default, narrow):
        for name in ("height", "roughness", "ust", "u10", "hfx"):
            assert got[name] == pytest.approx(wide[name], rel=1e-3), (name, wide, got)
