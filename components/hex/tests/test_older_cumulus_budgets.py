# SPDX-License-Identifier: Apache-2.0
"""Kain-Fritsch and the older Tiedtke rain what they take from the air (WB6, TK1), Kain-Fritsch keeps its column's heat (KF2),
and every scheme that reads what the winds bring is given it (CF1).

THE BREAKAGE THIS PREVENTS: MPAS adds the water rates of both schemes, per unit of moist air, to mixing ratios on dry air,
so the column and the rain gauge part by 1 to 2 % of the convective rain.  The older Tiedtke also lets its downdrafts
evaporate more rain than its clouds make and sets the negative rain to zero, 3 to 4 % of its rain made from nothing, and
takes the heat of freezing from the air it should warm.  And MPAS never hands it, or Grell-Freitas-Li, the vapour the
winds bring, so its deep convection hardly ever starts.

The schemes' own kernel texts, compiled for the processor (cuda_on_host.h), run on built columns from tropical to cool,
moist to dry aloft, still to rising."""
from __future__ import annotations

import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import convection_forcing as F
from woof.hex.mpasphys import convection_water as W
from woof.hex.mpasphys import kain_fritsch_v842 as KF
from woof.hex.mpasphys.one_way_out import labelled
from woof.hex.mpasphys import tiedtke_budget as TB
from woof.hex.mpasphys import tiedtke_v842 as TK

NZ, N, DAY = 55, 640, 86400.0
G, RD, CP = 9.80616, 287.0, 1004.5
ALV, ALS = float.fromhex("0x1.312d000000000p+21"), float.fromhex("0x1.5be6800000000p+21")      # module_cu_tiedtke.F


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


def _library(text, work, name):
    compiler = shutil.which("c++") or pytest.skip("host C++ compiler unavailable")
    source, library = work / (name + ".cu"), work / (name + ".so")
    source.write_text(text)
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-include",
                    str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(source), "-o", str(library)], check=True)
    return ct.CDLL(str(library))


_p = lambda a: a.ctypes.data_as(ct.c_void_p)


def _every(library, kernel, count, *arguments):
    for i in range(count):
        library.hostcol(i)
        kernel(*arguments)


@pytest.fixture(scope="module")
def handover(tmp_path_factory):
    return _library(W.SOURCE, tmp_path_factory.mktemp("w"), "water")


# ---- Kain-Fritsch
def _kf_start(c):
    state = np.zeros((len(KF.STATE), NZ + 1, N), np.float32)
    state[0, :NZ] = 0.5 * (c["w"][1:] + c["w"][:-1])
    surface = np.zeros((len(KF.SURFACE), N), np.float32)
    surface[0], surface[1], surface[4], surface[6] = 25000.0, 6.25e8, -100.0, NZ + 1
    return surface, state


def _kf_call(library, fields, state, surface, stepcu, ktau, left=1e30):
    """`left` is what an earlier call left in the scheme's work space: nothing may depend on it."""
    params = np.array([60, stepcu, -1, 3.15e6, 2370, 2.905e6, 259.532, CP, RD, 9.80616, 461.6 / 287 - 1, 287 / 461.6, .6112,
                       17.67, 29.65, 273.15], np.float32)
    flags, active = np.array([stepcu, ktau, 0, 0, 1, 1, 1], np.int32), np.zeros(N, np.uint8)
    table, work = np.empty(KF.TABLE_WORDS, np.float32), np.full((KF.WORKSPACE_ARRAYS * NZ + 1, N), left, np.float32)
    library.kf_host_tables(_p(table), _p(params))
    library.kf_host_column(ct.c_int(NZ), ct.c_int(N), _p(fields), _p(state), _p(surface), _p(active), _p(params), _p(flags),
                           _p(table), _p(work))
    return active


@pytest.fixture(scope="module")
def kain_fritsch(tmp_path_factory):
    library = _library("#define KF_HOST_TEST 1\n" + KF.shared_math_source() + KF.CUDA_SOURCE, tmp_path_factory.mktemp("k"), "kf")
    c = _columns()
    fields = np.zeros((len(KF.FIELDS), NZ + 1, N), np.float32)
    for name, value in dict(u=c["u"], v=0 * c["u"], th=c["t"] / c["pi"], t=c["t"], dz8w=c["dz"], pcps=c["p"], pi=c["pi"],
                            rho=c["rho"], qv=c["qv"]).items():
        fields[KF.FIELDS.index(name), :NZ] = value
    fields[KF.FIELDS.index("w")] = c["w"]
    surface, state = _kf_start(c)
    active = _kf_call(library, fields, state, surface, stepcu=1, ktau=5)
    return c, fields, state, surface[KF.SURFACE.index("pratec")].astype(float), active, library


def _rescaled(handover, rates, qv, computed):
    out = rates.copy()
    _every(handover, handover.convection_rates_per_dry_air, NZ * N, ct.c_int(N), ct.c_int(NZ), ct.c_int(NZ + 1),
           ct.c_int(len(rates)), _p(computed), _p(qv), _p(out))
    return out


def test_kain_fritsch_takes_from_the_air_what_it_rains(kain_fritsch, handover):
    c, fields, state, rain, active, _ = kain_fritsch
    rates, qv = state[KF.STATE.index("rqvcuten"):].copy(), fields[KF.FIELDS.index("qv")].copy()
    wet = rain * DAY > 1.0
    assert active.all() and wet.sum() > 25
    gap = lambda r: (c["dry"] * r[:, :NZ].astype(float).sum(0)).sum(0) + rain
    before, after = gap(rates), gap(_rescaled(handover, rates, qv, active))
    assert (before[wet] / rain[wet]).mean() > 0.007            # as MPAS adds it: the column loses less than it rains
    assert np.abs(after[wet] / rain[wet]).max() < 2e-5
    assert np.abs(after[~wet]).max() * DAY < 2e-3 < np.abs(before[~wet]).max() * DAY


def test_kain_fritsch_columns_that_keep_their_rates_keep_them(kain_fritsch, handover):
    _, fields, state, _, _, _ = kain_fritsch
    rates, qv = state[KF.STATE.index("rqvcuten"):].copy(), fields[KF.FIELDS.index("qv")].copy()
    computed = np.zeros(N, np.uint8)
    computed[::2] = 1
    out = _rescaled(handover, rates, qv, computed)
    assert np.array_equal(out[:, :, 1::2], rates[:, :, 1::2]) and np.array_equal(out[:, NZ], rates[:, NZ])
    np.testing.assert_allclose(out[:, :NZ, ::2], rates[:, :NZ, ::2] * (1 + qv[:NZ, ::2].astype(float)), rtol=3e-7)


def test_a_kain_fritsch_column_keeps_its_heat(kain_fritsch, tmp_path_factory):
    """KF2: cp dT + Lv(T) dqv - Lf(T) dq(ice) is nothing over a column that rains liquid.  Water, rain and the cloud stay as they were."""
    c, fields, plain, rain, _, _ = kain_fritsch
    library = _library("#define KF_HOST_TEST 1\n" + KF.shared_math_source() + KF.cuda_text(("KF2",)), tmp_path_factory.mktemp("h"), "kf2")
    surface, closed = _kf_start(c)
    _kf_call(library, fields, closed, surface, stepcu=1, ktau=5)
    for left in (0.0, -1e30, np.nan):
        again_surface, again = _kf_start(c)
        _kf_call(library, fields, again, again_surface, stepcu=1, ktau=5, left=left)
        assert np.array_equal(again, closed) and np.array_equal(again_surface, surface), left
    t, qv = c["t"].astype(float), c["qv"].astype(float)
    vapour, fusion = 3.15e6 - 2370.0 * t, (2.905e6 - 259.532 * t) - (3.15e6 - 2370.0 * t)

    def heat(state):
        rate = {name: state[KF.STATE.index(name), :NZ].astype(float) for name in ("rthcuten", "rqvcuten", "rqicuten", "rqscuten")}
        return (c["mass"] * (CP * (1 + 0.887 * qv) * c["pi"] * rate["rthcuten"] + vapour * rate["rqvcuten"]
                             - fusion * (rate["rqicuten"] + rate["rqscuten"]))).sum(0)

    wet, before, after = rain * DAY > 1.0, heat(plain), heat(closed)
    assert before[wet].min() < -20.0 and np.abs(before[wet]).mean() > 3.0
    assert np.abs(after).max() < 0.05
    others = [i for i, name in enumerate(KF.STATE) if name != "rthcuten"]
    assert np.array_equal(plain[others], closed[others]) and np.array_equal(surface[KF.SURFACE.index("pratec")], rain.astype(np.float32))
    assert KF.cuda_text() == labelled(KF.CUDA_SOURCE) != KF.cuda_text(("KF2",))


def test_kain_fritsch_leaves_its_loops_one_way_with_the_words_of_its_jumps(kain_fritsch, tmp_path_factory):
    """The text the card compiles ends each search by the loop's own test; MPAS's jumps and returns give the same words."""
    c, fields, plain, _, active, jumps = kain_fritsch
    assert not re.search(r"\bgoto \w+_exit;", KF.cuda_text()) and re.search(r"\bgoto \w+_exit;", KF.CUDA_SOURCE)
    library = _library("#define KF_HOST_TEST 1\n" + KF.shared_math_source() + KF.cuda_text(), tmp_path_factory.mktemp("o"), "kf1")
    rng, seen = np.random.default_rng(3), set()
    for turn in range(40):
        moved = fields.copy()
        if turn:                                    # other buoyancy, moisture and lift: columns leave at other places
            moved[KF.FIELDS.index("qv")] *= rng.uniform(0.1, 1.3, (1, N)).astype(np.float32)
            moved[KF.FIELDS.index("w")] *= rng.uniform(-1.0, 3.0, (1, N)).astype(np.float32)
        words = []
        for each in (jumps, library):
            surface, state = _kf_start(c)
            words.append((_kf_call(each, moved, state, surface, stepcu=1, ktau=5), state, surface))
        for was, now in zip(*words):
            assert was.tobytes() == now.tobytes()
        seen |= {row.tobytes() for row in words[0][1].transpose(2, 0, 1)}
        if not turn:
            assert words[1][1].tobytes() == plain.tobytes()
    assert len(seen) > 10 * N


def test_kain_fritsch_works_whenever_mpas_calls_it(kain_fritsch):
    """An interval of five steps: MPAS calls the scheme at steps 1, 6, 11.  Its own clock said no at 6 and 11 (KF1)."""
    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    library = kain_fritsch[5]
    c, fields, _, _, _ = kain_fritsch[:5]
    for corrections, works in (((), [True, False, False]), ((KF.CADENCE,), [True, True, True])):
        ran = []
        for step in (1, 6, 11):
            steps = KF.called_every(5, corrections)
            surface, state = _kf_start(c)
            active = _kf_call(library, fields, state, surface, stepcu=steps, ktau=step if step == 1 else step + 1)
            ran.append(bool(active.any()))
        assert ran == works
    deck = "&physics\nconfig_physics_suite='mesoscale_reference'\nconfig_convection_scheme='cu_kain_fritsch'\n%s/"
    resolved = lambda extra: resolve_namelist(deck % extra, physics_mode="correct", default_backend="hex-cuda").corrections
    assert "KF1" not in resolved("") and "KF1" in resolved("config_conv_interval='00:05:00'\n")


# ---- the older Tiedtke
def _tiedtke(work, corrections, winds=True, supply=None):
    text = TK.cuda_source(corrections).replace("    raincv[c] = tk_div(", "    tk_type[c] = ktype(1);\n    raincv[c] = tk_div(", 1)
    text = text.replace("        pssfc(jl) = psfl(jl);", "        pssfc(jl) = tk_snow[blockIdx.x] = psfl(jl);", 1)
    text = 'static int* tk_type; static float* tk_snow;\nextern "C" void tk_out(int* t, float* s) { tk_type = t; tk_snow = s; }\n' + text
    library = _library(text, work, "tk%d%d" % (len(corrections), winds))
    c = _columns()
    znu = ((c["p"] - c["p8"][-1]) / (c["p8"][0] - c["p8"][-1])).astype(np.float32)
    zero, boundary_layer = np.zeros((NZ, N), np.float32), np.zeros((NZ, N), np.float32)
    boundary_layer[:8] = c["qfx"] / c["mass"][:8].sum(0)
    inputs = [c["u"], zero, c["w"], c["t"], c["qv"], zero, zero, c["pi"], c["rho"], c["winds"] if winds else zero,
              boundary_layer, c["dz"], c["p"], c["p8"], np.full(N, 2.0, np.float32), c["qfx"], znu]
    if supply:                                                     # the kernel the slot launches on both supplies
        for i in (9, 10):
            inputs[i] = inputs[i].copy()
            _every(supply, supply.convection_supply_per_moist_air, NZ * N, ct.c_int(N), ct.c_int(NZ), _p(c["qv"]),
                   ct.c_longlong(N), ct.c_longlong(1), _p(inputs[i]), ct.c_longlong(N), ct.c_longlong(1))
    out = [np.zeros((NZ, N), np.float32) for _ in range(6)] + [np.zeros(N, np.float32), np.zeros(N, np.float32),
                                                               np.zeros(N, np.int32)]
    shapes = TK.workspace_shapes(NZ, N)
    space = [np.zeros(s, d) for s, d in zip(shapes, (np.float32, np.int32, np.bool_))]
    kind, snow = np.zeros(N, np.int32), np.zeros(N, np.float32)
    library.tk_out(_p(kind), _p(snow))
    _every(library, library.tiedtke_column, N, *map(_p, inputs + out + space), ct.c_float(600.0), ct.c_int(0), ct.c_int(1),
           ct.c_int(NZ), ct.c_int(N), ct.c_int(1), ct.c_int(1), ct.c_int(0))
    return c, dict(zip(("rth", "rqv", "rqc", "rqi"), out)), out[7].astype(float), kind, snow.astype(float)


@pytest.fixture(scope="module")
def tiedtke(tmp_path_factory, handover):
    return {k: _tiedtke(tmp_path_factory.mktemp("t"), k, supply=handover) for k in ((), (TB.FINDING,))}


def _own(c, out):
    """The scheme's own rate of water per moist air: the vapour it returns is q/(1-q) with the new q."""
    r0, r1 = c["qv"].astype(float), c["qv"] + out["rqv"].astype(float) * 600.0
    return (r1 / (1 + r1) - r0 / (1 + r0)) / 600.0


def test_the_older_tiedtke_makes_no_rain_from_nothing(tiedtke):
    gap = {}
    for key, (c, out, rain, kind, _) in tiedtke.items():
        gap[key] = (c["mass"] * (_own(c, out) + out["rqc"] + out["rqi"])).sum(0) + rain
        assert (kind == 1).sum() > 40 and rain.sum() * DAY > 100.0
    made = gap[()] * DAY > 0.1                                 # its clouds rain less than their downdrafts evaporate
    assert made.sum() >= 3 and gap[()].sum() * DAY > 1.0
    assert np.abs(gap[(TB.FINDING,)]).max() * DAY < 2e-3


def test_the_older_tiedtke_warms_the_air_by_the_heat_of_its_rain_and_snow(tiedtke):
    heat = {}
    for key, (c, out, rain, kind, snow) in tiedtke.items():
        own = c["mass"] * (CP * c["pi"] * out["rth"].astype(float) + ALV * _own(c, out) - (ALS - ALV) * out["rqi"])
        heat[key] = own.sum(0) - (ALS - ALV) * snow
    deep = tiedtke[()][3] == 1
    assert heat[()][deep].mean() < -0.5 and np.abs(heat[()]).max() > 20.0        # W/m2
    assert np.abs(heat[(TB.FINDING,)]).max() < 0.3


def test_the_older_tiedtkes_water_is_handed_over_per_dry_air(tiedtke, handover):
    c, out, rain, kind, _ = tiedtke[(TB.FINDING,)]
    v, l, i = (out[k].copy() for k in ("rqv", "rqc", "rqi"))
    gap = lambda *q: (c["dry"] * sum(x.astype(float) for x in q)).sum(0) + rain
    wet = rain * DAY > 1.0
    before = gap(v, l, i)
    stride = (ct.c_longlong(N), ct.c_longlong(1))
    _every(handover, handover.convection_water_per_dry_air, NZ * N, ct.c_int(N), ct.c_int(NZ), ct.c_int(1), ct.c_float(600.0),
           _p(c["qv"]), *stride, _p(v), *stride, _p(l), *stride, _p(i), *stride)
    after = gap(v, l, i)
    assert wet.sum() > 20 and (before[wet] / rain[wet]).mean() < -0.005
    assert np.abs(after).max() * DAY < 2e-3


def test_the_older_tiedtke_needs_the_winds_vapour_for_deep_convection(tmp_path, tiedtke):
    without = _tiedtke(tmp_path, (TB.FINDING,), winds=False)[3]
    assert (without == 1).sum() < 0.2 * (tiedtke[(TB.FINDING,)][3] == 1).sum()


# ---- CF1
def _config(scheme, *corrections, mode="correct"):
    return SimpleNamespace(selectors={"convection": scheme}, corrections=frozenset(corrections), mode=mode)


def test_the_winds_rates_are_formed_for_every_scheme_that_reads_them():
    from woof.hex.mpasphys.driver_v842 import resolve_namelist, table_declarations
    from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist
    from woof.hex.physics_suites import load_table
    for scheme in ("cu_grell_freitas", "cu_ntiedtke"):                      # the reference's own two, in either mode
        assert F.resolved_forcing(_config(scheme)) and F.handoff_scheme(_config(scheme)) == scheme
    for scheme in ("cu_tiedtke", "cu_grell_freitas_li"):
        assert not F.resolved_forcing(_config(scheme)) and F.handoff_scheme(_config(scheme)) == scheme
        assert F.resolved_forcing(_config(scheme, "CF1")) and F.handoff_scheme(_config(scheme, "CF1")) == "cu_ntiedtke"
    assert not F.resolved_forcing(_config("cu_kain_fritsch", "CF1")) and not F.resolved_forcing(_config("off", "CF1"))
    deck = "&physics\nconfig_physics_suite='%s'\nconfig_convection_scheme='%s'\n/"
    old = resolve_namelist(deck % ("mesoscale_reference", "cu_tiedtke"), physics_mode="correct", default_backend="hex-cuda")
    assert {"CF1", "TK1", "WB6"} <= old.corrections and F.resolved_forcing(old)
    exact = resolve_namelist(deck % ("mesoscale_reference", "cu_tiedtke"), physics_mode="exact", default_backend="hex-cuda")
    assert not exact.corrections and not F.resolved_forcing(exact)
    assert {"CF1", "TK1", "WB6"} == set(table_declarations("convection", "cu_tiedtke", "hex-cuda"))
    li = route_namelist(deck % ("hrrrv5", "cu_grell_freitas_li"), physics_mode="correct")
    assert "CF1" in li.corrections and F.resolved_forcing(li)
    assert not F.resolved_forcing(route_namelist(deck % ("hrrrv5", "cu_grell_freitas_li"), physics_mode="exact"))
    for route in ("mpasphys_rrfs", "mpasphys_rrfs_44c0849"):
        rows = load_table()[route]["slots"]["convection"]["cuda_entries"]
        assert "CF1" in rows["cu_grell_freitas_li"]["corrections"]
        if "cu_tiedtke" in rows:
            assert list(rows["cu_tiedtke"]["corrections"]) == ["CF1", "TK1", "WB6"]
            assert list(rows["cu_kain_fritsch"]["corrections"]) == ["KF1", "KF2", "WB6"]


@pytest.mark.parametrize("scheme", ["cu_tiedtke", "cu_grell_freitas_li", "cu_kain_fritsch", "cu_ntiedtke"])
@pytest.mark.parametrize("applied", [True, False])
def test_the_step_hands_the_rates_over(monkeypatch, scheme, applied):
    """prepare_transport, with the card's kernels replaced: what reaches the scheme's pools."""
    from woof.hex import cuda_backend, cuda_physics_v841
    from woof.hex.mpasphys.runtime_v842 import ResidentNativeCoupling
    launched, stored = [], {}

    def kernel(**k):
        launched.append(k["convection_scheme"])
        native = k["convection_scheme"] in ("cu_grell_freitas", "cu_ntiedtke")
        k["rqvdynten"][...] = 2.0 if native else 0.0
        if native:
            k["rthdynten"][...] = 3.0

    monkeypatch.setattr(cuda_physics_v841, "prepare_mpas_post_transport_v842", kernel)
    monkeypatch.setattr(cuda_backend, "DeviceAtmosphere", lambda *a, **k: SimpleNamespace())
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    coupling = ResidentNativeCoupling.__new__(ResidentNativeCoupling)
    state = SimpleNamespace(rho=np.ones((2, 4), np.float32), scalars=np.zeros((1, 2, 4), np.float32))
    coupling.cp, coupling.names, coupling.physics_cache = np, ("qv",), None
    coupling.regional = SimpleNamespace(bdy_mask_cell=np.array([0, 0, 0, 7], np.int32))
    coupling.transport = (state, SimpleNamespace(theta_m=None), SimpleNamespace(scalars=state.scalars), np.full((2, 4), 9.0, np.float32))
    coupling.dycore = SimpleNamespace(halo_exchanger_v841=None, atmosphere=SimpleNamespace(
        mesh=None, vertical=None, reference=None, terrain=None, h2d=None), config=SimpleNamespace(
        config_scalar_advection=False, config_monotonic=True, config_positive_definite=False, config_dt=60.0))
    coupling.session = SimpleNamespace(
        config=_config(scheme, *(("CF1",) if applied else ())), layout=SimpleNamespace(dimensions={"nCellsSolve": 4}),
        native=SimpleNamespace(_fields={("tend_physics", "rqvdynten"): None}),
        put=lambda pool, name, value, **k: stored.__setitem__(name, np.array(value)))
    coupling._registry_rows = lambda a: a
    coupling.synchronize = lambda *a, **k: None
    coupling.prepare_transport(None)
    reads = scheme in ("cu_tiedtke", "cu_grell_freitas_li")
    assert launched == ["cu_ntiedtke" if (reads and applied) or scheme == "cu_ntiedtke" else scheme]
    if (reads and applied) or scheme == "cu_ntiedtke":
        assert stored["rqvdynten"].tolist() == [[2.0, 2.0, 2.0, 0.0]] * 2        # and quiet in the boundary zone (LB1)
        assert stored["rthdynten"].tolist() == [[3.0, 3.0, 3.0, 0.0]] * 2
    else:
        assert "rqvdynten" not in stored


@pytest.mark.parametrize("off", [False, True])
def test_the_limited_transports_baseline_holds_the_vapour_sources_without_microphysics_too(monkeypatch, off):
    """THE BREAKAGE THIS PREVENTS: with microphysics off and convection on, the driver still asks for the transport's rates
    (finish_step goes by moist_physics); a baseline without the physics sources gives them to convection a second time."""
    from woof.hex import cuda_physics_v841
    from woof.hex.mpasphys.runtime_v842 import ResidentNativeCoupling
    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    config = resolve_namelist("&physics\nconfig_physics_suite='mesoscale_reference'\nconfig_convection_scheme='cu_ntiedtke'\n"
                              + ("config_microp_scheme='off'\n" if off else "") + "/")
    assert config.moist_physics and config.active("convection") and config.active("microphysics") is not off
    monkeypatch.setattr(cuda_physics_v841, "prepare_mpas_transport_source_baseline_v842",
                        lambda *, before, source, **k: before + source)
    coupling, stored = ResidentNativeCoupling.__new__(ResidentNativeCoupling), {}
    outer = SimpleNamespace(scalars=np.ones((1, 2, 4), np.float32), rho=None)
    coupling.sources, coupling.physics_cache = SimpleNamespace(scalars=np.full((1, 2, 4), 0.5, np.float32)), None
    coupling.dycore = SimpleNamespace(halo_exchanger_v841=None, ncells=4, config=SimpleNamespace(
        config_scalar_advection=True, config_monotonic=True, config_positive_definite=False, config_dt=60.0))
    coupling.session = SimpleNamespace(config=config, layout=SimpleNamespace(dimensions={"nCellsSolve": 4}),
                                       put=lambda pool, name, value, **k: stored.__setitem__((pool, name, k["level"]), value))
    coupling._registry_rows = lambda a: a
    assert coupling.form_source_baseline(outer)
    assert (coupling._source_baseline == 1.5).all() and (stored["state", "scalars", 1] == 1.5).all()
