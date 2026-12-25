"""A trace of one water species must not change what the others do: WSM5/6/7, WDM5/6/7, UDM and SBU-YLin on the processor.

``python trace_check.py MP SPECIES`` runs one step of 12,288 cells through the production adapter and the kernel text a
plain run compiles, once with 3e-45 to 1e-20 kg/kg of SPECIES and once with none, and prints one JSON line: how far
temperature (K), vapour, snow and ice (kg/kg) are apart, and in how many cells.  SPECIES: ``qi``, ``qs``, ``qr`` (rain without
drops) or ``melt`` (UDM: snow melts under a cloud, once with the cloud and once without).
``TRACE_NUMERICS=strict`` runs WRF's words; ``TRACE_FUSED=1`` the fused WSM6; ``TRACE_WITHOUT=MACRO`` leaves one
correction out.
"""
from functools import lru_cache
import inspect
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
for name in [k for k in os.environ if k.startswith(("ARWEN_", "GPUWM_WRF_EXACT", "WOOF_FAST", "GPUWM_FAST"))]:
    del os.environ[name]
os.environ.update(GPUWM_NUMERICS=os.environ.get("TRACE_NUMERICS", "fast"), WOOF_BINARY32="0",
                  WOOF_REGIONAL_FAST_LIBM="0")
import host_backend
import numpy as np

host_backend.install()
import cupy
from woof.config import RunConfig
from woof.core import kernels, microphysics, physics_fast, udm, wdm6, wsm6, wsm_family
from woof.core.state import DomainState

FUSED, WITHOUT = os.environ.get("TRACE_FUSED") == "1", os.environ.get("TRACE_WITHOUT", "")
SHIM = """static inline unsigned atomicOr(unsigned* a, unsigned b) { unsigned o = *a; *a = o | b; return o; }
static inline int __double2int_ru(double x) { return (int)ceil(x); }
static inline int __float2int_ru(float x) { return (int)ceilf(x); }
#define __logf logf
#define __expf expf
"""


def _host(label, text):
    for option in kernels.module_options(label.split("-")[0]):
        if option.startswith("-D"):                  # the host compiler is given the text alone
            text = "#define " + option[2:].replace("=", " ", 1) + "\n" + text
    text = re.sub(r"__launch_bounds__\([^)]*\)", "", text.replace("#pragma once", ""))
    if WITHOUT:
        text = text.replace(f"#define {WITHOUT} 1\n", "")
    module = host_backend.HostModule(label, SHIM + text)
    host_backend._POINTER_DTYPES["address"] = np.uint64
    for parameter in (p for params in module.kernels.values() for p in params):
        if "**" in parameter.text.replace(" ", ""):
            parameter.base = "address"
    return module


@lru_cache(maxsize=None)
def _unit(name, defines=()):
    if name == "wsm6" and FUSED:
        return _host("wsm6-fused", physics_fast.unit_source("wsm6", defines + (("WSM6_FAST_F32", 1),)))
    return _host(name, kernels.module_source_int_defines(name, defines) if defines else kernels.module_source(name))


def _family_unit(unit, kmax, tier, device, extra="", fast_f32=False):
    return _unit(unit, ((kmax, int(tier)),) + (((extra, 1),) if extra else ()))


def _install():
    cupy.cuda.runtime = SimpleNamespace(getDevice=lambda: 0)
    loaders = {"get_kernel": lambda n, f: _unit(n).get_function(f),
               "get_kernel_int_defines": lambda n, f, d: _unit(n, tuple(d)).get_function(f),
               "get_kernel_unflushed": lambda n, f, d=(): _unit(n, tuple(d)).get_function(f),
               "load_module": _unit, "load_module_int_defines": lambda n, d: _unit(n, tuple(d)),
               "load_module_unflushed": lambda n, d=(): _unit(n, tuple(d))}
    for module in (kernels, microphysics, wdm6, wsm6, wsm_family, udm):
        for name, loader in loaders.items():
            if hasattr(module, name):
                setattr(module, name, loader)
    wsm_family._module = _family_unit
    wsm6.wsm6_tile_columns = lambda kernel, columns: columns
    for function in [f for f in vars(udm).values() if callable(f) and getattr(f, "__module__", "") == udm.__name__]:
        text = inspect.getsource(function)
        if ".data.ptr" in text:                      # a device address; the host's is ctypes.data
            exec(text.replace(".data.ptr", ".ctypes.data"), udm.__dict__)
    udm.module = lru_cache(maxsize=None)(
        lambda capacity, version=udm.DEFAULT_GENERATION: _host("udm", udm.module_source(capacity, version)))


NX, NY, NZ = 64, 8, 24
_rng = np.random.default_rng(3)
LEVEL = np.linspace(0, 1, NZ)[:, None, None] * np.ones((1, NY, NX))
P = 60000.0 * (25000 / 60000) ** LEVEL
TRACE = (10 ** _rng.uniform(-44.5, -20, P.shape)).astype(np.float32)


def step(mp, t, humidity, **water):
    """One 18 s call over ``t`` (K), ``humidity`` over ice (or over water above freezing) and the given species."""
    es = np.where(t < 273.16, 611.2 * np.exp(21.8745584 * (t - 273.16) / (t - 7.66)),
                  611.2 * np.exp(17.67 * (t - 273.16) / (t - 29.65)))
    qv = humidity * 0.622 * es / P
    cfg = RunConfig(nx=NX, ny=NY, nz=NZ, dx=3000.0, dy=3000.0, dt=18.0, ztop=15000.0, run_seconds=3600.0, moist=True,
                    mp_physics=mp)
    state = DomainState(cfg)
    exner = (P / 1e5) ** 0.2857143
    state.p[...], state.thb[...], state.phb[...], state.w[...] = P, 300.0, 0.0, 0.0
    state.thp[...], state.qv[...] = t / exner - 300.0, qv
    state.alt[...] = 287.0 * t * (1 + 1.608 * qv) / P
    state.php[...] = (np.arange(NZ + 1) * 300.0 * 9.81)[:, None, None]
    water.setdefault("nn", 1.0e8)
    for name in ("qc", "qr", "qi", "qs", "qg", "qh", "nr", "nc", "nn"):
        if getattr(state, name, None) is not None:
            getattr(state, name)[...] = water.get(name, 0.0)
    flat = np.ones((NY, NX), np.float32)
    state.physics = SimpleNamespace(refl_10cm=None, microphysics_updates=1, fields={"xland": flat, "xice": 0 * flat})
    microphysics.apply(state, cfg, 18.0)
    out = {n: np.asarray(getattr(state, n), float).copy() for n in ("qv", "qs", "qi", "qr")}
    return dict(out, t=(np.asarray(state.thp, float) + 300.0) * exner)


def compare(mp, species):
    t = 268.0 - 45.0 * LEVEL + _rng.uniform(-2, 2, P.shape)
    humidity, snow = _rng.uniform(0.1, 0.95, P.shape), 10 ** _rng.uniform(-5, -3, P.shape)
    if species == "ordinary ice":
        a = step(mp, t, humidity * 1.2, qs=snow, qi=10 ** _rng.uniform(-9, -4, P.shape), qr=0.0)
        return {n: float(np.abs(v).sum()) for n, v in a.items()}
    if species == "melt":
        t, cloud = 280.0 - 5.0 * LEVEL, np.where(LEVEL > 0.8, 1e-4, 0.0)
        a, b = step(mp, t, 0.9, qs=snow), step(mp, t, 0.9, qs=snow, qc=cloud, nc=1e8 * (cloud > 0))
        clear = LEVEL < 0.5                          # far below the cloud: it can change nothing there
        a, b = ({n: v[clear] for n, v in x.items()} for x in (a, b))
    elif species == "qs":                            # air from dry to 5 percent above ice saturation
        others = {"qi": 1e-5}
        a, b = (step(mp, t, humidity + 0.1, **others, **x) for x in ({}, {"qs": TRACE}))
    else:
        others = {"qs": snow} if species == "qi" else {"qs": snow, "qi": 1e-5}
        a, b = step(mp, t, humidity, **others), step(mp, t, humidity, **others, **{species: TRACE})
    out = {n: float(np.abs(b[n] - a[n]).max()) for n in a}
    return dict(out, cells=int((np.abs(b["t"] - a["t"]) > 1e-4).sum()), kept=float((b["qs"] - a["qs"]).max()))


if __name__ == "__main__":
    _install()
    print(json.dumps(compare(int(sys.argv[1]), sys.argv[2])))
