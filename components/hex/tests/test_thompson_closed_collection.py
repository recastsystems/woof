"""Correct-mode WB8: hex's Thompson (mp_thompson_aerosols and mp_thompson) closes water and heat.

THE BREAKAGE THIS PREVENTS (0.7.15 cut, 21 Dec 2026): MPAS's Thompson, the default microphysics of hex runs finer than
10 km, scales one part of a collection when rain, snow or ice runs out and leaves the parts it feeds.  Below freezing
the rain-snow collection is three parts that sum to zero (prr_rcs, prs_rcs, prg_rcs) and the rain-ice graupel gain is
prg_rci = pri_rci + prr_rci, so one 20 s call made up to 10 g/kg of water, with its heat, in layers where the species
compete.  At or above 0 C cloud water collected by snow and graupel became ice without its heat of fusion.

The production kernel runs on random realistic mixes, layers 1e7 m deep so nothing falls out: every level's water must
be what it was, and its temperature change must be the latent heat of what changed phase.  Without WB8 both fail.
The host route compiles the kernel text the card gets with the host compiler (cuda_on_host.h).
"""
import ctypes as ct
import glob
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from woof.hex import numerics as hexnum
from woof.hex.mpasphys import resources_build as resources
from woof.hex.mpasphys import thompson_aero_v842 as aero, thompson_v842 as core

NZ, N = 50, 128
WATER = ("qv", "qc", "qr", "qi", "qs", "qg")


def _mixes():
    rng = np.random.default_rng(1221)
    u = lambda lo, hi: rng.uniform(lo, hi, (NZ, N))
    t = np.where(rng.random((NZ, N)) < 0.75, u(233, 288), u(200, 300))
    p = np.clip(1.0e5 * (t / 300) ** 5.2 * u(0.9, 1.05), 5000, 1.03e5)
    qvs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    mass = lambda prob, lo, hi, warm, cold: (np.where(rng.random((NZ, N)) < prob, 10 ** u(lo, hi), 0.0)
                                             * (t < warm) * (t > cold))
    pii = (p / 1e5) ** (287.0 / 1004.5)
    f = {"p": p, "pii": pii, "th": t / pii, "qv": np.clip(qvs * u(0.7, 1.02), 1e-7, 0.03),
         "qc": mass(0.6, -6, -2.5, 400, 235), "qr": mass(0.6, -7, -2.2, 400, 235),
         "qi": mass(0.5, -8, -3.2, 273.15, 0), "qs": mass(0.6, -7, -2.3, 280, 0), "qg": mass(0.6, -7, -2, 285, 0)}
    f["nr"] = f["qr"] / (np.pi / 6 * 1000 * (10 ** u(-3.9, -2.7)) ** 3)
    f["ni"] = f["qi"] / (np.pi / 6 * 890 * (10 ** u(-5, -3.6)) ** 3)
    f["nc"] = np.where(f["qc"] > 0, 10 ** u(7, 9), 0.0)
    f["nwfa"], f["nifa"] = 10 ** u(8, 9.5), 10 ** u(4.5, 7)
    f["w"], f["dz"] = u(-1, 10), np.full((NZ, N), 1.0e7)
    for name in ("rainprod", "evapprod", "re_cloud", "re_ice", "re_snow"):
        f[name] = np.zeros((NZ, N))
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in f.items()}


def _tables(device):
    """The certified table packet of this machine's physics resources (woof hex physics-resources build)."""
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    row = lambda path: {"path": str(path), "sha256": sha(path)}
    roots = [os.environ.get("HX11_PHYSICS_RESOURCES"), Path.home() / ".cache" / "woof hex" / "physics-resources"]
    for aux in [found for root in roots if root
                for found in glob.glob(str(Path(root) / "releases/*/v8.4.2/thompson-strict/**/auxiliary.bin"), recursive=True)]:
        strict = Path(aux.split("thompson-strict")[0])
        decoder = next(iter([*(strict / "decoders").rglob("liblookup_decode.so"),
                             *strict.parents[2].glob("cargo-target/release/liblookup_decode.so")]), Path("absent"))
        tables = list((strict / "thompson-strict").rglob("MP_THOMPSON_QRacrQG_DATA.DBL"))
        maths = [p for p in (strict / "maths").rglob("*") if p.is_file() and "thompson" in str(p).lower()]
        if decoder.is_file() and tables and maths and sha(aux) == aero.AUXILIARY_SHA256:
            return aero.load_resources({"rust_decoder": row(decoder), "table_directory": str(tables[0].parent),
                                        "auxiliary": aux, "device_math_source": row(maths[0])}, device)["tables"]
    pytest.skip("no Thompson aerosol table packet on this machine (woof hex physics-resources build)")


def _host(f, surface, numerics, corrections, work, dt=20.0):
    compiler = shutil.which("c++") or pytest.skip("host C++ compiler unavailable")
    text = aero.cuda_source(device_math_source=resources.thompson_maths(resources._vendored_maths()), max_levels=NZ,
                            numerics=numerics, corrections=corrections)
    source, library = work / "thompson.cu", work / f"thompson{'-'.join(corrections)}-{numerics}.so"
    source.write_text(text)
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-include",
                    str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(source), "-o", str(library)], check=True)
    tables = _tables(np)
    if numerics == "fast":
        tables = {k: np.asfortranarray(v, dtype=np.float32) for k, v in tables.items() if k in core.TABLE_ARGUMENTS}
    names = (*core.FIELD_ARGUMENTS, *aero.AEROSOL_FIELDS)
    p = lambda a: a.ctypes.data_as(ct.c_void_p)
    args = [p(f[k]) for k in names] + [p(surface[k]) for k in surface]
    args += [ct.c_int(NZ), ct.c_int(N), ct.c_float(dt), ct.c_int(1), ct.c_int(1), ct.c_int(1)]
    args += [p(tables[k]) for k in core.TABLE_ARGUMENTS]
    loaded = ct.CDLL(str(library))

    def columns():
        for i in range(N):
            loaded.hostcol(i)
            loaded.mpas_thompson_step(*args)
    size = threading.stack_size(256 << 20)          # the column's arrays are locals
    try:
        thread = threading.Thread(target=columns)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(size)


def _card(f, surface, numerics, corrections, work, dt=20.0):
    cp = pytest.importorskip("cupy")
    fields, ground = ({k: cp.asarray(v) for k, v in group.items()} for group in (f, surface))
    aero.launch_driver(fields, ground, _tables(cp), dt=dt,
                       device_math_source=resources.thompson_maths(resources._vendored_maths()), corrections=corrections)
    for host, card in ((f, fields), (surface, ground)):          # what reached the ground too
        for k in host:
            host[k][...] = cp.asnumpy(card[k])


def _closes(run, numerics, monkeypatch, tmp_path):
    monkeypatch.setattr(hexnum, "mode", lambda: numerics)
    off = {}
    for corrections in (("WB1",), ("WB1", "WB8")):
        if not set(corrections) <= {"WB1", *core.CORRECT_MODE_SOURCE}:
            corrections = ("WB1",)
        f = _mixes()
        surface = {k: np.zeros(N, np.float32) for k in (*core.SURFACE_ARGUMENTS, "nifa2d", "nwfa2d", "cloudncv")}
        surface["ntc"][...], surface["muc"][...] = 1.0e8, 12.0
        run(f, surface, numerics, corrections, tmp_path)
        a = {k: v.astype(np.float64) for k, v in _mixes().items()}
        b = {k: v.astype(np.float64) for k, v in f.items()}
        t0, t1 = a["th"] * a["pii"], b["th"] * b["pii"]
        water = sum(b[k] - a[k] for k in WATER)
        tc = t0 - 273.15
        lvap = 2.5e6 + (2106.0 - 4218.0) * tc
        lfus = np.where(tc < 0, 2.834e6 - lvap, 3.34e5)
        ice = sum(b[k] - a[k] for k in ("qi", "qs", "qg"))
        heat = t1 - t0 + (lvap * (b["qv"] - a["qv"]) - lfus * ice) / (1004.0 * (1.0 + 0.887 * a["qv"]))
        off[len(off)] = np.abs(water).max(), np.abs(heat).max()
        print("CLOSE", numerics, corrections, "water %.2e kg/kg, heat %.3f K" % off[len(off) - 1])
    assert off[0][0] > 1e-3 and off[0][1] > 0.5, off         # MPAS's own limiter
    assert off[1][0] < 5e-6 and off[1][1] < 0.05, off        # WB8


@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_water_and_heat_close_on_every_level(numerics, monkeypatch, tmp_path):
    _closes(_host, numerics, monkeypatch, tmp_path)


@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_water_and_heat_close_on_the_card(numerics, monkeypatch, tmp_path):
    _closes(_card, numerics, monkeypatch, tmp_path)
