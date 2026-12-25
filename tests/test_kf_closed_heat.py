"""The Kain-Fritsch schemes (cu 1, 10, 11, 99) keep the heat of their column (KF2, RunConfig.kf_closed_heat).

THE BREAKAGE THIS PREVENTS (22 December 2026): the schemes check their column's water and never its heat.  On 2,672 raining
columns of a real 120 km globe Kain-Fritsch lost 4.7 W/m2 of 937 on average and 29 W/m2 or more in one of twenty, all of it in
the cold air its downdrafts leave near the ground.

Each kernel's composed text, as WRF writes it and with the key, runs on the processor over built columns from tropical to
cool, moist to dry aloft."""
from __future__ import annotations

import ctypes as ct
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.core import kernels, kf
from test_tiedtke_closed_budget import CP, DAY, N, NZ, _columns

ROOT = Path(__file__).resolve().parents[1]
RATES = ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "rqrcuten", "rqscuten")
SCHEMES = {1: "kf", 10: "kfcup", 11: "mskf", 99: "kf_old"}
LIFT = 10.0                                        # the four triggers ask for more lift than the original Tiedtke
_HOST = """
#define __shared__ static
#define __launch_bounds__(...)
#define __syncthreads()
#define __ballot_sync(mask, p) ((p) ? 1u : 0u)
#define __popc __builtin_popcount
#define __clzll __builtin_clzll
#define __noinline__
#define __dsqrt_rn std::sqrt
#include <algorithm>
using std::isfinite; using std::max; using std::min;
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned __int128)a * b >> 64; }
static inline unsigned atomicOr(unsigned* a, unsigned v) { unsigned o = *a; *a = o | v; return o; }
"""


def _library(work, name, closed):
    compiler = shutil.which("g++") or pytest.skip("host C++ compiler unavailable")
    shim = (ROOT / "woof/verify/kfcup_host.cpp").read_text().split('#include "kfcup_module_source.cuh"', 1)[0]
    defines = {"mskf": "#define GPUWM_MSKF_NO_AEROSOL 1\n"}.get(name, "")
    defines += "#define %s %d\n" % kf.KF_CLOSED_HEAT if closed else ""
    source, library = work / f"{name}{closed:d}.cpp", work / f"{name}{closed:d}.so"
    source.write_text(shim + _HOST + defines + kernels.module_source(name))
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", str(source), "-o",
                    str(library)], check=True)
    return ct.CDLL(str(library))


_p = lambda a: a.ctypes.data_as(ct.c_void_p)
_f = lambda x: ct.c_float(float(np.float32(x)))


def _case(scheme):
    c = _columns()
    c["w"] = np.float32(LIFT) * np.abs(c["w"])
    if scheme == 10:      # it draws its parcels from a mixed layer that is heated, and stops past its table (theta-e of 400 K)
        mixed = np.cumsum(c["dz"].astype(float), axis=0) < 1200.0
        top = mixed.sum(0)
        c["t"] = np.where(mixed, np.take_along_axis(c["t"] / c["pi"], top[None], 0) * c["pi"], c["t"]).astype(np.float32)
        es = 611.2 * np.exp(17.67 * (c["t"] - 273.15) / (c["t"] - 29.65))
        mean = np.where(mixed, c["qv"], 0).sum(0) / top
        c["qv"] = np.where(mixed, np.minimum(np.minimum(mean, 0.022), 0.98 * 0.622 * es / np.maximum(c["p"] - es, 1.0)), c["qv"]).astype(np.float32)
    return c


def _run(work, scheme, closed, phase=kf.KFPhaseMode.SEPARATE_ICE_SNOW):
    """The scheme's six rates and its rain (mm s-1), one call over every column."""
    c, name = _case(scheme), SCHEMES[scheme]
    table = kf.load_kf_table()
    beyond = lambda a: np.append(np.ascontiguousarray(a, np.float32).ravel(), np.full(4000, np.nan, np.float32))     # a look-up past its table shows
    lookup = [beyond(a) for a in (table.temperature.T, table.qsat.T, table.thetae_base, table.log_ratio)]
    lookup_scalars = [_f(table.pressure_top), _f(table.pressure_reciprocal), _f(table.thetae_reciprocal)]
    mean_w = np.ascontiguousarray(0.5 * (c["w"][1:] + c["w"][:-1]), np.float32)
    zero = np.zeros((NZ, N), np.float32)
    volume = lambda n: [np.zeros((NZ, N), np.float32) for _ in range(n)]
    surface = lambda n: [np.zeros(N, np.float32) for _ in range(n)]
    warm, ice, snow = phase is kf.KFPhaseMode.WARM_RAIN, phase is kf.KFPhaseMode.SEPARATE_ICE_SNOW, phase in (
        kf.KFPhaseMode.SEPARATE_SNOW, kf.KFPhaseMode.SEPARATE_ICE_SNOW)
    if scheme == 10:
        from woof.core.kfcup_contract import KFCUP_HELD_INTS, KFCUP_HELD_SCALARS, KFCUP_LEVEL_OUTPUTS
        from woof.verify import kfcup_host
        faces = np.concatenate([np.zeros((1, N)), np.cumsum(c["dz"].astype(float), axis=0)])
        top = (faces[1:] < 1200.0).sum(0)
        fields = dict(u=c["u"], v=zero, th=c["t"] / c["pi"], t=c["t"], dz8w=c["dz"], p=c["p"], pi=c["pi"], rho=c["rho"],
                      qv=c["qv"], z=0.5 * (faces[1:] + faces[:-1]), z_at_w=faces[:-1], w0avg=mean_w)
        ground = dict(ht=0 * c["qfx"], hfx=0 * c["qfx"] + 150.0, qfx=c["qfx"] + 2e-5, xland=0 * c["qfx"] + 1.0,
                      pblh=0 * c["qfx"] + 1200.0)
        held = np.zeros((len(KFCUP_HELD_SCALARS), N), np.float32)
        held[0], held[4] = -100.0, 2.0
        buffers = dict(lev_in=np.stack([np.asarray(fields[k], np.float32) for k in kf.KFCUP_LEVEL_INPUTS]),
                       sca_in=np.stack([np.asarray(ground[k], np.float32) for k in kf.KFCUP_SURFACE_INPUTS]),
                       kpbl=top.astype(np.int32), held=held,
                       iheld=np.zeros((len(KFCUP_HELD_INTS), N), np.int32),
                       lev_out=np.zeros((len(KFCUP_LEVEL_OUTPUTS), NZ, N), np.float32))
        kfcup_host.run_columns(buffers, dt=60.0, dx=12000.0, ntst=1, table=table, numbins=21, thbinsize=0.1, rbinsize=1e-4,
                               mindeepfreq=0.333, minshallowfreq=0.01, flags=warm * 1 + 2 + ice * 4 + snow * 8 + closed * kf.KFCUP_CLOSED_HEAT_FLAG)
        rates = {k: buffers["lev_out"][KFCUP_LEVEL_OUTPUTS.index(k)] for k in RATES}
        return c, rates, buffers["held"][1].astype(float) / 60.0
    unit = _library(work, name, closed)
    if scheme == 1:
        out, flat = volume(6), surface(9)
        fluxes_and_cloud, space = volume(6), np.zeros(kf.kf_workspace_floats(NZ, 256), np.float32)
        inputs = [c["u"], zero, c["t"], c["qv"], c["p"], c["rho"], c["pi"], c["dz"], mean_w]
        arguments = [*map(_p, inputs + lookup + out + flat + fluxes_and_cloud + [space]), *lookup_scalars, _f(12000.0), _f(60.0), _f(0.0),
                     int(phase), 1, 0, NZ, 1, N, 0]
        names, rain = RATES, flat[1]
        kernel = unit.kf_column
    elif scheme == 99:
        species = kf.KFOldSpecies(warm_rain=warm, f_qi=ice or snow, f_qs=snow, f_qr=True)
        out, flat, edge = volume(6), surface(3), volume(5)
        flags = [np.zeros(N, np.int32), np.zeros(N, np.int32)]
        space = np.zeros(kf.kf_old_workspace_floats(NZ, 256), np.float32)
        inputs = [c["u"], zero, c["w"], c["t"], c["qv"], c["p"], c["rho"], c["dz"], c["pi"], mean_w.copy(),
                  np.full(N, -100.0, np.float32)]
        arguments = [*map(_p, inputs + out + flat + flags + edge + [space]), _f(60.0), _f(12000.0), _f(0.0), 0, 1,
                     int(species.warm_rain), int(species.f_qi), int(species.f_qs), 1, 0, NZ, 1, N, 0]
        names, rain = ("rthcuten", "rqvcuten", "rqccuten", "rqrcuten", "rqicuten", "rqscuten"), flat[1]
        kernel = unit.kf_old_column
    else:
        from woof.core import mskf
        lookup[:2] = [beyond(a) for a in (table.temperature, table.qsat)]      # its own order
        out, flat = volume(26), surface(7)
        flat[2][:] = -100.0
        status = [np.zeros(N, np.int32), np.zeros(1, np.int32)]
        ground = [np.full(N, v, np.float32) for v in (150.0, 0.4, 1200.0, 0.0)]
        inputs = [c["u"], zero, c["t"], c["qv"], c["p"], c["rho"], c["pi"], c["dz"], mean_w]
        space = [np.zeros(mskf.workspace_floats(NZ, 256), np.float32), np.zeros(mskf.workspace_doubles(NZ, 256)), np.zeros(1)]
        arguments = [*map(_p, inputs + ground + [np.zeros(1, np.float32)] + out + flat + status + lookup), *lookup_scalars,
                     *map(_p, space), _f(60.0), _f(12000.0), _f(0.0), _f(1.0), int(warm), 1, int(ice), int(snow), 0, 1, NZ, N, 0, N]
        names, rain = ("rthcuten", "rqvcuten", "rqccuten", "rqrcuten", "rqicuten", "rqscuten"), flat[1]
        kernel = unit.mskf_column
    for column in range(N):
        arguments[-2 if scheme == 11 else -1] = column
        kernel(*arguments)
    assert all(np.isfinite(a).all() for a in (*out[:6], rain))
    return c, dict(zip(names, out)), rain.astype(float)


def _heat(c, rates, melting=None):
    """W/m2 that a column is given beyond the latent heat of the water it loses."""
    t, qv = c["t"].astype(float), c["qv"].astype(float)
    vapour = 3.15e6 - 2370.0 * t
    fusion = (2.905e6 - 259.532 * t) - vapour
    ice = rates["rqicuten"].astype(float) + rates["rqscuten"] if melting is None else np.where(
        melting, 0.0, rates["rqccuten"].astype(float) + rates["rqrcuten"])
    return (c["mass"] * (CP * (1 + 0.887 * qv) * c["pi"] * rates["rthcuten"].astype(float)
                         + vapour * rates["rqvcuten"] - fusion * ice)).sum(0)


@pytest.fixture(scope="module", params=sorted(SCHEMES))
def runs(request, tmp_path_factory):
    work = tmp_path_factory.mktemp("kf")
    return request.param, {closed: _run(work, request.param, closed) for closed in (False, True)}


def test_the_column_keeps_its_heat(runs):
    _, by = runs
    c, wrf, rain = by[False]
    before, after, wet = _heat(c, wrf), _heat(c, by[True][1]), rain * DAY > 1.0
    assert wet.sum() > 20 and np.abs(before[wet]).mean() > 1.0
    assert (np.abs(after) < 0.02 + 3e-5 * 2.5e6 * rain).all()   # KF-CuP is the mean of 441 parcels, added up in binary32


def test_its_water_and_its_rain_are_wrfs(runs):
    _, by = runs
    (c, wrf, rain), (_, closed, rain_closed) = by[False], by[True]
    assert np.array_equal(rain, rain_closed) and all(np.array_equal(wrf[k], closed[k]) for k in RATES[1:])
    water = (c["mass"] * sum(closed[k].astype(float) for k in RATES[1:])).sum(0) + rain
    assert np.abs(water).max() * DAY < 5e-3


def test_ice_that_the_microphysics_does_not_know_is_counted_as_it_is_handed_over(tmp_path):
    """One condensate field each for cloud and rain, frozen above the melting level (WSM3), and none that freezes (Kessler)."""
    for phase in (kf.KFPhaseMode.WARM_RAIN, kf.KFPhaseMode.NO_SEPARATE_SNOW):
        c, rates, rain = _run(tmp_path, 1, True, phase)
        warm = c["t"] > 273.16
        top = NZ - np.argmax(warm[::-1], axis=0)               # the highest layer above freezing, Fortran's ML
        melting = np.arange(1, NZ + 1)[:, None] <= top if phase is kf.KFPhaseMode.NO_SEPARATE_SNOW else np.ones_like(warm)
        assert (rain * DAY > 1.0).sum() > 20 and np.abs(_heat(c, rates, melting)).max() < 0.05


def test_the_key_is_on_in_a_plain_run_and_off_in_exact_mode():
    from woof.config import RunConfig
    shape = dict(nx=8, ny=3, nz=50, dx=12000.0, dy=12000.0, ztop=16000.0, dt=60.0, run_seconds=180.0)
    assert RunConfig(**shape).kf_closed_heat is correct_mode.CORRECT_KEYS_DEFAULT
    assert correct_mode.resolve("exact").settings["kf_closed_heat"] is False
    if correct_mode.CORRECT_KEYS_DEFAULT:
        for scheme in SCHEMES:
            cfg = RunConfig(**shape, cu_physics=scheme, **correct_mode.resolve("correct").settings)
            assert "KF2" in correct_mode.run_receipt({1: cfg})["domains"]["1"]["in_effect"]["findings"]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("scheme", (1, 10, 11))
def test_a_run_adds_rates_that_keep_the_heat(scheme):
    """The driver's own call on the card (99 has the same launcher as 1): the rates it holds, WRF's and the default."""
    if not correct_mode.CORRECT_KEYS_DEFAULT:
        pytest.skip("a strict process keeps WRF's arithmetic")
    import cupy as cp
    from woof.config import RunConfig, validate_run_config
    from woof.core.physics import initialize_physics
    from woof.core.state import DomainState
    c, nx = _case(scheme), 32
    ny = N // nx
    field = lambda a: cp.asarray(np.ascontiguousarray(np.reshape(a, (len(a), ny, nx)), np.float32))
    gap = {}
    for own in (False, True):
        cfg = validate_run_config(RunConfig(
            nx=nx, ny=ny, nz=NZ, dx=12000.0, dy=12000.0, ztop=25000.0, run_seconds=0.0, moist=True, dt=60.0, cu_physics=scheme,
            cudt_minutes=0.0, mp_physics=8, bl_pbl_physics=1, sf_sfclay_physics=1, kf_closed_heat=own))
        state = DomainState(cfg)
        driver = initialize_physics(state, cfg, xland=np.full((ny, nx), 2.0, np.float32), glw=0.0)
        zero, w = np.zeros((NZ, N), np.float32), LIFT * c["w"]
        for name, value in (("pblh", 1200.0), ("hfx", 120.0), ("qfx", 1e-4), ("lh", 250.0), ("ust", 0.3)):
            if name in driver.fields:
                driver.fields[name][...] = value
        state.w[...] = field(w)
        history = driver.cumulus_callable
        if hasattr(history, "ensure_trigger_history"):
            history.ensure_trigger_history(state)
            history._history_time = float(state.elapsed_seconds)
            history.w0avg[...] = field(0.5 * (w[1:] + w[:-1]))
        faces = np.concatenate([np.zeros((1, N)), np.cumsum(c["dz"].astype(float), axis=0)])
        if "kpbl" in driver.fields:                       # KF-CuP draws its parcels below it
            driver.fields["kpbl"][...] = cp.asarray((faces[1:] < 1200.0).sum(0).reshape(ny, nx))
        driver._run_cumulus(dict(
            u=field(c["u"]), v=field(zero), temperature=field(c["t"]), theta=field(c["t"] / c["pi"]), qv=field(c["qv"]),
            qc=field(zero), qi=field(zero), qr=field(zero), qs=field(zero), qg=field(zero), rho=field(c["rho"]),
            pressure=field(c["p"]), exner=field(c["pi"]), p_interface=field(c["p8"]), dz=field(c["dz"]),
            z_interface=field(faces), z=field(0.5 * (faces[1:] + faces[:-1]))), state, cfg)
        rates = {k: cp.asnumpy(driver.cu_rates[k]).astype(float).reshape(NZ, N) / (1.0 if k == "rthcuten" else 1.0 + c["qv"])
                 for k in RATES if driver.cu_rates.get(k) is not None}
        rates.update({k: np.zeros((NZ, N)) for k in RATES if k not in rates})
        gap[own] = _heat(c, rates)
    assert np.abs(gap[False]).max() > 5.0 and np.abs(gap[True]).max() < 0.05 * np.abs(gap[False]).max() + 0.1, (
        np.abs(gap[False]).max(), np.abs(gap[True]).max())
