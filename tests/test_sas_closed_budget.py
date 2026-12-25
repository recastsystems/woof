"""The Arakawa-Schubert schemes (cu 14, 94, 95, 96, shcu 4) keep the water and the heat of their column (SA1, WB4).

THE BREAKAGE THIS PREVENTS (22 December 2026): on 27,308 real columns of a 120 km globe New SAS took 6 % more water out of the
column than it rained, GFS 2015 4 to 5 %, NCEP's shallow convection 10 %: the condensate in the air a plume gives up on its way
was handed to nobody.  Ice left at the cloud top came without the heat that froze it, 24 W/m2 of the 2,200 the deep columns of
GFS 2015 make.  UW, GRIMS and NCEP shallow convection's water went to the model on another mass than the dry air's.

Each kernel's composed text, as WRF writes it and with the budget's bit, runs on the processor over built columns from tropical
to cool, moist to dry aloft."""
from __future__ import annotations

import ctypes as ct
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.core import kernels, sas_budget
from test_tiedtke_closed_budget import DAY, N, NZ, _columns

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = {"shcu4": "shcu_nscv", 14: "sas", 94: "gfs_sas", 95: "cu_osas", 96: "nsas"}
RATES = ("rtheta", "rqv", "rqc", "rqi")
STEP = 60.0
LV, LF = 2.5e6, 3.3358e5
_HOST = """
#define __shared__ static
#define __launch_bounds__(...)
#define __syncthreads()
#define __noinline__
#define __dsqrt_rn std::sqrt
#define __fmaf_rn std::fmaf
#define __double2ll_rn(x) std::llrint(x)
#define __clzll(x) ((x) ? __builtin_clzll(x) : 64)
#define __clz(x) ((x) ? __builtin_clz(x) : 32)
#include <algorithm>
using std::isfinite; using std::max; using std::min;
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned __int128)a * b >> 64; }
static inline unsigned atomicOr(unsigned* a, unsigned v) { unsigned o = *a; *a = o | v; return o; }
extern "C" void at(int column, int level) { threadIdx.x = column; blockIdx.y = level; }
"""
_p = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p)
_f = lambda x: ct.c_float(float(np.float32(x)))
_d, _l = ct.c_double, ct.c_longlong


def _library(work, name, defines=""):
    compiler = shutil.which("g++") or pytest.skip("host C++ compiler unavailable")
    shim = (ROOT / "woof/verify/kfcup_host.cpp").read_text().split('#include "kfcup_module_source.cuh"', 1)[0]
    source, library = work / f"{name}.cpp", work / f"{name}.so"
    source.write_text(shim + _HOST + defines + kernels.module_source(name))
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", str(source), "-o",
                    str(library)], check=True)
    return ct.CDLL(str(library))


def _case():
    c = _columns()
    rng = np.random.default_rng(7)
    flat = lambda a: np.ascontiguousarray(np.broadcast_to(a, (N,)), np.float32)
    zero = np.zeros((NZ, N), np.float32)
    c.update(v=zero, qc=zero, qi=zero, w=np.float32(4.0) * c["w"], xland=flat(np.where(rng.uniform(size=N) < 0.7, 2.0, 1.0)),
             hpbl=flat(rng.uniform(400, 1500, N)), hfx=flat(rng.uniform(5, 250, N)))
    c["znu"] = np.ascontiguousarray(((c["p"] - c["p8"][-1]) / (c["p8"][0] - c["p8"][-1])).mean(1), np.float32)
    return c


def _run(unit, scheme, bit, has_ice=True):
    """The scheme's rates of heat, vapour, cloud water and ice, and its rain (mm s-1), one call over every column."""
    c = _case()
    level = lambda n: [np.zeros((NZ, N), np.float32) for _ in range(n)]
    surface = lambda n: [np.zeros(N, np.float32) for _ in range(n)]
    take = lambda names: [c[k] for k in names.split()]
    if scheme == "shcu4":
        from woof.core.shcu_nscv import NSCV_SLOTS, nscv_constants
        k, out, flat = nscv_constants(), level(6), surface(3)
        arguments = [*map(_p, take("t qv qc qi p p8 pi rho u v dz w") + [np.zeros(N, np.float32)] + take("xland hpbl hfx qfx")
                          + out + flat + [np.zeros(4, np.uint32), np.zeros(NSCV_SLOTS * NZ * 32, np.float32)]), _f(STEP), _f(0.55),
                     sas_budget.condensate_classes(2, bit, has_ice), 1, int(has_ice),
                     *[_f(k[x]) for x in ("cp", "cliq", "cpv", "g", "xlv", "r_d", "r_v", "ep_1", "cice", "xls", "psat")], NZ, N, 0,
                     None, None]
        for column in range(N):
            arguments[-3] = column
            unit.shcu_nscv_column(*arguments)
        rain = flat[0]
    elif scheme == 96:
        from woof.core.column_cumulus import COLUMN_CUMULUS_SCHEMES, IC_FIELDS, SC_FIELDS
        out, flat = level(6), np.zeros((4, N), np.float32)
        floats, ints = np.zeros((N, len(SC_FIELDS)), np.float32), np.zeros((N, len(IC_FIELDS)), np.int32)
        for j, a in enumerate((*take("xland hpbl hfx qfx"), 12000.0, STEP, 0.55)):
            floats[:, j] = a
        ints[:] = (1, sas_budget.condensate_classes(2, bit, has_ice), 1)
        space, limits = np.zeros(COLUMN_CUMULUS_SCHEMES[96].workspace_slots * (NZ + 2), np.float32), np.zeros((N, 3), np.int32)
        for column in range(N):
            unit.at(column, 0)
            unit.nsas_row_limits(_p(c["p"]), _p(c["p8"]), _p(limits), N, NZ, 1)
        unit.at(0, 0)
        for column in range(N):
            unit.nsas_column(*map(_p, take("t qv qc qi p pi rho dz u v p8 w") + [floats, ints] + out[:3]
                                  + [out[3] if has_ice else None] + out[4:] + [flat]), None, _p(space), column, 1, N, NZ, _p(limits), 1)
        rain = flat[1]
    elif scheme == 14:
        from woof.core.sas import CONSTANT_ORDER, WRF_MODEL_CONSTANTS, SAS_VARIANTS
        out, flat = level(6), surface(4)
        arguments = [*map(_p, take("t qv qc qi p pi rho dz u v w znu xland hpbl hpbl") + out + flat
                          + [np.zeros(SAS_VARIANTS[14].workspace_slots * (NZ + 1), np.float32)]), _f(STEP), _f(12000.0), 1,
                     sas_budget.condensate_classes(2, bit, has_ice), 1, int(has_ice), NZ, 0, 1, N,
                     *[_f(WRF_MODEL_CONSTANTS[x]) for x in CONSTANT_ORDER]]
        for column in range(N):
            arguments[33] = column
            unit.sas_ksas_column(*arguments)
        rain = flat[1]
    elif scheme == 94:
        from woof.core import sas
        out, flat, tables = level(4), surface(4), np.zeros(sas.TB_TOTAL)
        for i in range(sas.NXPVS + 1 + sas.NXTHE * sas.NYTHE + sas.NYMA + sas.NXTLCL * sas.NYTLCL):
            unit.at(i, 0)
            unit.sas_tables(_p(tables), *map(_d, sas.TABLE_BOUNDS))
        space, no_ice = np.zeros(sas.SAS_SLOTS * (NZ + 1)), None if has_ice else 0
        for column in range(N):
            arguments = [_p(tables), _p(space), NZ + 1, 1, column, _l(N), NZ, None, *map(_p, take("t qv qc qi u v w p pi rho dz p8 xland")),
                         None, None, None, _f(STEP), 1, _f(0.55), sas_budget.option_word(1, bit, has_ice), 1, int(has_ice),
                         *map(_p, out[:3] + [out[3] if has_ice else None] + flat), None, None, None, None]
            for entry, levels in (("sas_prepare_fields", NZ), ("sas_prepare_columns", 1), ("sas_deep_prepare", NZ), ("sas_column", 1),
                                  ("sas_finish", NZ)):
                for k in range(levels):
                    unit.at(0, k)
                    getattr(unit, entry)(*arguments)
        rain = flat[1]
    else:
        from woof.core import column_cumulus_r8 as r8
        out, flat, tables = level(4), surface(4), np.zeros(r8.GFS_FUNCPHYS_WORDS)
        bounds = r8.gfs_funcphys_limits()
        for entry, words, more in (("osas_gpvs", 7501, ()), ("osas_gtdp", 256, ()), ("osas_gthe", 241 * 151, bounds["the"]),
                                   ("osas_gtma", 121, bounds["ma"]), ("osas_gtlcl", 151 * 61, ())):
            for i in range(words):
                unit.at(i, 0)
                getattr(unit, entry)(_p(tables), *map(_d, more))
        row = r8.COLUMN_CUMULUS_SCHEMES[95]
        size, fault = row.r8_per_level * NZ + row.r8_extra, np.zeros(1, np.int32)
        arguments = [*map(_p, take("t qv qc qi u v w p p8 pi rho dz xland") + [np.full(N, 0.5)] + out[:3]
                          + [out[3] if has_ice else None] + flat + [tables]), _l(N), _l(0), N, NZ, _f(STEP), 1,
                     sas_budget.option_word(row.flags, bit, has_ice), _p(np.zeros(size * N)), size, _p(fault), None]
        for column in range(N):
            unit.at(column, 0)
            unit.cu_osas_columns(*arguments)
        assert not fault[0]
        rain = flat[1]
    assert all(np.isfinite(a).all() for a in (*out, rain))
    return c, dict(zip(RATES, out)), rain.astype(float)


def _handed_over(c, scheme, rates, scale=True):
    """The model's water that leaves each column besides the rain (mm/day), and the heat it gains beyond that of its water (W/m2)."""
    rates = dict(rates, ru=None, rv=None)
    if scale:
        atmosphere = dict(pressure=c["p"], temperature=c["t"], rho=c["rho"], qv=c["qv"])
        rates = dict(zip((*RATES, "ru", "rv"), sas_budget.to_model_layers(
            atmosphere, gas_constant=sas_budget.LAYER_GAS_CONSTANT.get(scheme, 287.0), **rates,
            change_of_ratio_over=STEP if scheme in sas_budget.SPECIFIC_HUMIDITY_SCHEMES else None)))
    r = {k: rates[k].astype(float) for k in RATES}
    moist = c["rho"].astype(float) * c["dz"]
    dry = moist / (1.0 + c["qv"].astype(float))
    cp = 1004.6 if scheme in (94, 95) else 1004.5
    return ((dry * (r["rqv"] + r["rqc"] + r["rqi"])).sum(0),
            (moist * cp * c["pi"] * r["rtheta"]).sum(0) + (dry * (LV * r["rqv"] - LF * r["rqi"])).sum(0))


@pytest.fixture(scope="module", params=list(SCHEMES))
def runs(request, tmp_path_factory):
    scheme = request.param
    unit = _library(tmp_path_factory.mktemp("sas"), SCHEMES[scheme], "#define OSAS_TABLE_BUILD 1\n" if scheme == 95 else "")
    return scheme, {bit: _run(unit, scheme, bit) for bit in (False, True)}, unit


def test_the_column_loses_the_water_it_rains(runs):
    scheme, by, _ = runs
    gap = {bit: _handed_over(c, scheme, rates)[0] + rain for bit, (c, rates, rain) in by.items()}
    rain, wet = by[True][2], by[True][2] * DAY > 1.0
    assert wet.sum() > 20
    assert (np.abs(gap[True]) * DAY < 5e-3 + 1e-4 * rain * DAY).all()
    if scheme != 95:                                       # the old GFS scheme's plumes close as WRF has them
        assert -gap[False][wet].sum() > 0.02 * rain[wet].sum(), "WRF's text no longer loses water: retire the key"
    c, rates, _ = by[True]
    unscaled = _handed_over(c, scheme, rates, scale=False)[0] + rain
    assert np.abs(unscaled[wet]).sum() > 0.005 * rain[wet].sum(), "the driver's factor changes nothing: retire it"


def test_the_column_keeps_its_heat(runs):
    scheme, by, _ = runs
    heat = {bit: _handed_over(c, scheme, rates)[1] for bit, (c, rates, _) in by.items()}
    assert (np.abs(heat[True]) < 0.5 + 1e-3 * LV * by[True][2]).all()
    c, wrf, _ = by[False]
    fusion = (c["mass"] * LF * wrf["rqi"].astype(float)).sum(0).max()
    if fusion > 5.0:                                       # no shallow cloud of these columns carries that much ice
        assert np.abs(heat[False]).max() > 0.5 * fusion, "the ice comes with its heat in WRF's text: retire the statement"


def test_condensate_stays_liquid_where_the_microphysics_has_no_ice(runs):
    scheme, by, unit = runs
    c, rates, rain = _run(unit, scheme, True, has_ice=False)
    water, heat = _handed_over(c, scheme, rates)
    assert not rates["rqi"].any() and (rates["rqc"] > 0).any()
    assert (np.abs(water + rain) * DAY < 5e-3 + 1e-4 * rain * DAY).all() and (np.abs(heat) < 0.5 + 1e-3 * LV * rain).all()


def test_the_keys_are_on_in_a_plain_run_and_off_in_exact_mode():
    from woof.config import RunConfig
    shape = dict(nx=8, ny=3, nz=50, dx=12000.0, dy=12000.0, ztop=16000.0, dt=60.0, run_seconds=180.0)
    keys = ("sas_closed_budget", "nscv_closed_budget", "shallow_dry_mass_coupling", "uwshcu_surface_rain")
    exact = correct_mode.resolve("exact").settings
    assert all(getattr(RunConfig(**shape), k) is correct_mode.CORRECT_KEYS_DEFAULT and exact[k] is False for k in keys)
    if not correct_mode.CORRECT_KEYS_DEFAULT:
        return
    settings = correct_mode.resolve("correct").settings
    for schemes, findings in (({"cu_physics": 14}, {"SA1", "WB4"}), ({"cu_physics": 94}, {"SA1", "WB4"}), ({"cu_physics": 95}, {"SA1", "WB4"}),
                              ({"cu_physics": 96}, {"SA1", "WB4"}), ({"shcu_physics": 4}, {"SA1", "WB4"}), ({"shcu_physics": 3}, {"WB4"}),
                              ({"shcu_physics": 2}, {"UW1", "WB4"})):
        block = correct_mode.run_receipt({1: RunConfig(**shape, **schemes, **settings)})["domains"]["1"]
        assert set(block["in_effect"]["findings"]) == findings and block["uncorrected"] == [], schemes
