"""The Kain-Fritsch schemes and Deng's shallow clouds in air beyond the Kain-Fritsch table.  No card.

THE BREAKAGE THIS PREVENTS (23 December 2026): at 1000 hPa the table ends at an equivalent potential temperature of 399 K,
saturated air of 32 C.  KF-CuP (cu_physics = 10) stopped the run there: 37 C with 29 g/kg is enough.  The other schemes read on
into the next row, as WRF does, whose first word is 150 K, and their parcel came out tens of degrees too cold."""
from __future__ import annotations

import ctypes as ct
import shutil
import subprocess

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, kf
from test_kf_closed_heat import _HOST, ROOT, _p

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
CALLS = {
    "kf": ("KfLut t{a, b, c, d, ptop, rdp, rdt};", "kf_tpmix2(t, p[i], h[i], &tu, &qu, &l, &s, &nl, &ns, 2370.f, 3.15e6f);",
           "kf_tpmix2dd(t, p[i], h[i], &td, &qd);"),
    "mskf": ("MsLut t{a, b, c, d, ptop, rdp, rdt}; float qsu;",
             "ms_tpmix2(t, p[i], h[i], &tu, &qu, &l, &s, &nl, &ns, 2370.f, 3.15e6f, &qsu);", "ms_tpmix2dd(t, p[i], h[i], &td, &qd);"),
    "kfcup": ("KcTable t{a, b, c, d, ptop, rdp, rdt};", "kc_tpmix2(t, p[i], h[i], &tu, &qu, &l, &s, &nl, &ns, 2370.f, 3.15e6f);",
              "kc_tpmix2dd(t, p[i], h[i], &td, &qd);"),
    "deng": ("static float room[64]; int status = 0; DengColumn t; t.arena = {room, 1, 0, 64, &status}; t.rdpr = rdp; t.rdthk = rdt;"
             " t.plutop = ptop; t.ttab = {(float*)a, 1, 1, 250, 1, 220}; t.qstab = {(float*)b, 1, 1, 250, 1, 220};"
             " t.the0k = {(float*)c, 1, 1, 220}; t.alu = {(float*)d, 1, 1, 200};",
             "t.tpmix2(p[i], h[i], tu, qu, l, s, nl, ns, 2370.f, 3.15e6f, 0, 0, 0, 0, 0);", "t.tpmix2dd(p[i], h[i], td, qd, 0, 0, 0, 0);"),
}


def _parcels(work, name, pressure, heat):
    """Temperature of a saturated parcel as the updraft's and the downdraft's look-up give it."""
    shim = (ROOT / "woof/verify/kfcup_host.cpp").read_text().split('#include "kfcup_module_source.cuh"', 1)[0]
    table, up, down = CALLS[name]
    source, library = work / f"{name}.cpp", work / f"{name}{numerics.mode()}.so"
    source.write_text(shim + _HOST + "#define __syncwarp()\nstatic inline int atomicMax(int* a, int v) { int o = *a; *a = o > v ? o : v; return o; }\n"
                      + kernels.module_source(name).replace('asm("trap;")', "") + f"""
extern "C" void look(int n, const float* a, const float* b, const float* c, const float* d, float ptop, float rdp, float rdt,
                     const float* p, const float* h, float* tup, float* tdn) {{
    {table}
    for (int i = 0; i < n; ++i) {{
        float tu = 0, qu = 1.f, l = 0, s = 0, nl = 0, ns = 0, td = 0, qd = 0;
        {up}
        {down}
        tup[i] = tu; tdn[i] = td;
    }}
}}""")
    subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", str(source), "-o", str(library)], check=True)
    table = kf.load_kf_table()
    rows = (table.temperature, table.qsat) if name == "mskf" else (table.temperature.T, table.qsat.T)      # its own order
    words = [np.ascontiguousarray(a, np.float32) for a in (*rows, table.thetae_base, table.log_ratio)]
    numbers = [ct.c_float(float(x)) for x in (table.pressure_top, table.pressure_reciprocal, table.thetae_reciprocal)]
    given = [np.ascontiguousarray(a, np.float32) for a in (pressure, heat)]
    out = [np.zeros(len(given[0]), np.float32) for _ in range(2)]
    ct.CDLL(str(library)).look(len(given[0]), *map(_p, words), *numbers, *map(_p, given + out))
    return [a.astype(float) for a in out]


def _by_hand(pressure, heat):
    """The temperature at which saturated air has that equivalent potential temperature (Bolton's, as the table is made)."""
    lo, hi = np.full(len(heat), 180.0), np.full(len(heat), 330.0)
    for _ in range(60):
        t = 0.5 * (lo + hi)
        es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
        q = 0.622 * es / (pressure - es)
        less = t * (1e5 / pressure) ** (0.2854 * (1 - 0.28 * q)) * np.exp((3374.6525 / t - 2.5403) * q * (1 + 0.81 * q)) < heat
        lo, hi = np.where(less, t, lo), np.where(less, hi, t)
    return 0.5 * (lo + hi)


PRESSURE, HEAT = (a.ravel().astype(np.float32).astype(float) for a in np.meshgrid(np.linspace(8.2e4, 1.03e5, 12), np.linspace(330.0, 414.0, 85)))


@pytest.mark.parametrize("name", sorted(CALLS))
def test_a_parcel_beyond_the_table_has_the_temperature_of_its_heat(tmp_path, monkeypatch, name):
    monkeypatch.setattr(numerics, "_mode", "fast")
    want = _by_hand(PRESSURE, HEAT)
    assert (HEAT > 404.0).sum() > 100
    for got in _parcels(tmp_path, name, PRESSURE, HEAT):
        assert np.abs(got - want).max() < 0.2 and np.abs(got - want)[HEAT < 398.0].max() < 0.01


def test_strict_numerics_reads_the_word_wrf_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "strict")
    want = _by_hand(PRESSURE, HEAT)
    for name in ("kf", "kfcup", "deng"):
        up, down = _parcels(tmp_path, name, PRESSURE, HEAT)
        assert (want - up).max() > 50.0 and np.abs(up - want)[HEAT < 398.0].max() < 0.1


def test_kfcup_runs_in_very_hot_and_humid_air():
    """37 C with 29 g/kg at the ground: the run stopped with "temperature lookup outside the 250 by 220 KF table"."""
    from test_kf_closed_heat import _case, NZ, N
    from woof.core.kfcup_contract import KFCUP_HELD_INTS, KFCUP_HELD_SCALARS, KFCUP_LEVEL_OUTPUTS
    from woof.verify import kfcup_host
    c = _case(10)
    faces = np.concatenate([np.zeros((1, N)), np.cumsum(c["dz"].astype(float), axis=0)])
    mixed = faces[1:] < 1200.0
    theta = c["t"] / c["pi"]
    lift = 311.0 - theta[0]
    fields = dict(c, th=theta + lift * (faces[1:] < 6000.0), qv=np.where(mixed, 0.029, c["qv"]), v=0 * c["t"], dz8w=c["dz"],
                  z=0.5 * (faces[1:] + faces[:-1]), z_at_w=faces[:-1], w0avg=0.5 * (c["w"][1:] + c["w"][:-1]))
    fields["t"] = fields["th"] * c["pi"]
    ground = dict(ht=0.0, hfx=150.0, qfx=2e-4, xland=1.0, pblh=1200.0)
    held = np.zeros((len(KFCUP_HELD_SCALARS), N), np.float32)
    held[0], held[4] = -100.0, 2.0
    buffers = dict(lev_in=np.stack([np.asarray(fields[k], np.float32) for k in kf.KFCUP_LEVEL_INPUTS]),
                   sca_in=np.stack([np.full(N, ground[k], np.float32) for k in kf.KFCUP_SURFACE_INPUTS]),
                   kpbl=mixed.sum(0).astype(np.int32), held=held, iheld=np.zeros((len(KFCUP_HELD_INTS), N), np.int32),
                   lev_out=np.zeros((len(KFCUP_LEVEL_OUTPUTS), NZ, N), np.float32))
    stops = kfcup_host.run_columns(buffers, dt=60.0, dx=12000.0, ntst=1, numbins=21, thbinsize=0.1, rbinsize=1e-4, mindeepfreq=0.333,
                                   minshallowfreq=0.01, flags=14 + kf.KFCUP_CLOSED_HEAT_FLAG)
    assert stops == 0
    assert np.isfinite(buffers["lev_out"]).all() and np.isfinite(buffers["held"]).all()
    rain = buffers["held"][1]
    print("columns with rain", (rain > 0).sum(), "of", N)
    assert (rain > 0).any()
