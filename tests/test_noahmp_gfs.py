"""GFS v17 Noah-MP (ccpp-physics noahmpdrv_run) port: tables, fpvs table and the GPU kernel against the
Fortran reference (gfortran -O2 -fdefault-real-8, ccpp-physics 8b1a00854f) on real 60 km columns.

Fixtures (tests/fixtures/noahmp_gfs, made by tools/noahmp_gfs/make_fixture.py from the 2,048-column set):
  noahmp_tables.bin / fpvs_table.bin : the Fortran reader's own dump (dump_tables.F90)
  c55-h12-64col.in.nc / .ref1.nc     : 64 land columns (glacier, snow, deep convection, terrain, day, night,
                                       rain) of the c55 hour-12 set and the Fortran output after one call.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from woof.core import noahmp_gfs_tables as T

FIX = Path(__file__).resolve().parent / "fixtures" / "noahmp_gfs"
KDIR = Path(T.__file__).resolve().parent / "kernels" / "noahmp_gfs"


def _layout():
    return json.loads((KDIR / "noahmp_gfs_layout.json").read_text())


def test_tables_equal_fortran_reader_word_for_word():
    lay = _layout()
    tm = json.loads((KDIR / "noahmp_gfs_table_map.json").read_text())
    tabs = T.build_tables(KDIR / "noahmptable.tbl", lay, tm)
    raw = (FIX / "noahmp_tables.bin").read_bytes()
    off, bad = 0, []
    for t in lay["tables"]:
        if t["module"] != "noahmp_tables":
            continue
        fdt = np.int32 if t["ctype"] == "int" else np.float64
        ref = np.frombuffer(raw, fdt, t["count"], off)
        off += ref.nbytes
        mine = np.asarray(tabs[t["name"]]).reshape(-1, order="F").astype(fdt)
        if ref.tobytes() != mine.tobytes():
            bad.append(t["name"])
    assert off == len(raw)
    assert bad == []


def test_fpvs_table_equals_gpvs():
    ref = np.frombuffer((FIX / "fpvs_table.bin").read_bytes(), np.float64)
    mine = T.fpvs_table()
    assert mine["c1"][0] == ref[0] and mine["c2"][0] == ref[1]
    assert mine["tb"][0].tobytes() == ref[2:].tobytes()


def test_only_the_verified_option_set_is_accepted():
    cp = pytest.importorskip("cupy")
    from woof.core.noahmp_gfs import NoahmpGFS
    with pytest.raises(ValueError):
        NoahmpGFS(options={"sfc": 1})
    with pytest.raises(ValueError):
        NoahmpGFS(precision="f16")


def _device_or_skip():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _run_fixture(precision):
    cp = _device_or_skip()
    nc = pytest.importorskip("netCDF4")
    from woof.core.noahmp_gfs import NoahmpGFS
    m = NoahmpGFS(precision)
    I = nc.Dataset(FIX / "c55-h12-64col.in.nc")
    R = nc.Dataset(FIX / "c55-h12-64col.ref1.nc")
    ncol = I.dimensions["col"].size
    arrays, scalars, dev = {}, {}, {}
    for f in m.arg_specs():
        std = f.get("std")
        if f["kind"] == "array":
            want = {"real_t": m.rt, "double": np.float64, "int": np.int32, "bool": np.bool_}[f["ctype"]]
            if std and std in I.variables:
                arrays[f["name"]] = cp.asarray(np.ascontiguousarray(np.array(I[std][:]).astype(want)))
            elif f["intent"] == "out" and f["rank"] == 1:
                arrays[f["name"]] = cp.zeros(ncol, want)
            elif f["name"] in ("rmol1", "flhc1", "flqc1"):
                arrays[f["name"]] = cp.zeros(ncol, want)
        elif f["kind"] == "scalar" and std and std in I.variables:
            scalars[f["name"]] = np.array(I[std][:]).item()
    m.bind(arrays, scalars, ncol)
    m.launch()
    cp.cuda.Device().synchronize()
    return m, arrays, R


def test_kernel_reproduces_fortran_on_real_columns():
    cp = _device_or_skip()
    m, arrays, R = _run_fixture("f64")
    words = differ = 0
    worst = 0.0
    for f in m.arg_specs():
        std = f.get("std")
        if f["kind"] != "array" or f["intent"] not in ("out", "inout") or std not in R.variables:
            continue
        if f["name"] not in arrays:
            continue
        g = cp.asnumpy(arrays[f["name"]]).astype(np.float64)
        r = np.array(R[std][:], dtype=np.float64)
        words += g.size
        differ += int((g != r).sum())
        rel = np.abs(g - r) / np.maximum(np.abs(r), 1e-300)
        worst = max(worst, float(rel.max()))
    assert words > 5000
    assert differ <= 0.02 * words, (differ, words)
    assert worst < 1e-12, worst


def test_binary32_path_within_its_precision():
    cp = _device_or_skip()
    m, arrays, R = _run_fixture("f32")
    lim = {"tskin": ("surface_skin_temperature_over_land", 2e-3), "stc": ("soil_temperature", 1e-3),
           "smc": ("volume_fraction_of_condensed_water_in_soil", 1e-5),
           "hflx": ("kinematic_surface_upward_sensible_heat_flux_over_land", 5e-5),
           "evap": ("kinematic_surface_upward_latent_heat_flux_over_land", 2e-8)}
    for name, (std, tol) in lim.items():
        g = cp.asnumpy(arrays[name]).astype(np.float64)
        r = np.array(R[std][:], dtype=np.float64)
        assert float(np.abs(g - r).max()) < tol, (name, float(np.abs(g - r).max()))
