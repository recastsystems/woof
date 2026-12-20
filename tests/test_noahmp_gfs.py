"""GFS v17 Noah-MP (ccpp-physics noahmpdrv_run) port: tables, fpvs table and the GPU kernel against the
Fortran reference (gfortran -O2 -fdefault-real-8, ccpp-physics 8b1a00854f) on real 60 km columns.

Fixtures (tests/fixtures/noahmp_gfs, made by tools/noahmp_gfs/make_fixture.py from the 2,048-column set):
  noahmp_tables.bin / fpvs_table.bin : the Fortran reader's own dump (dump_tables.F90)
  c55-h12-64col.in.nc / .ref1.nc     : 64 land columns (glacier, snow, deep convection, terrain, day, night,
                                       rain) of the c55 hour-12 set and the Fortran output after one call.

The Fortran is the pinned source as written, so the comparisons with it run SOURCE_OPTIONS.  A forecast runs the
land heat correction (woof.core.noahmp_gfs, LAND HEAT); the tests below them show what it changes.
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


def test_another_option_set_runs_the_forward():
    """Up to 3.0.16 every option set but GFS v17's was refused here, naming no breakage of the forward (only the
    derivative is built for one set; it refuses the others, tests/test_noahmp_gfs_option_sets.py)."""
    cp = _device_or_skip()
    from woof.core.noahmp_gfs import GFS_V17_OPTIONS, NoahmpGFS
    with pytest.raises(ValueError):
        NoahmpGFS(precision="f16")
    with pytest.raises(ValueError, match="RUN=5 is refused"):
        NoahmpGFS(options={"run": 5})
    m, a, _ = _run_fixture("f64", dict(GFS_V17_OPTIONS, CRS=1, SFC=1))
    _, b, _ = _run_fixture("f64", GFS_V17_OPTIONS)
    assert (m.options["CRS"], m.options["SFC"]) == (1, 1)
    ta, tb = cp.asnumpy(a["tskin"]), cp.asnumpy(b["tskin"])
    assert np.isfinite(ta).all() and not np.array_equal(ta, tb)


def _device_or_skip():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _run_fixture(precision, options=None):
    cp = _device_or_skip()
    nc = pytest.importorskip("netCDF4")
    from woof.core.noahmp_gfs import NoahmpGFS, SOURCE_OPTIONS
    m = NoahmpGFS(precision, options or SOURCE_OPTIONS)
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


# ---- land heat (WOOF_GFS_V17_LAND_HEAT) ----------------------------------------------------------------------------

#: Columns of the fixture under a high sun: dry grassland (soil liquid 0.046), and open shrubland whose canopy the dry
#: soil holds closed at any temperature.
GRASS, SHRUB = 40, 42


@pytest.fixture
def plain_process(monkeypatch):
    """A process with no numerics word and no land switch set."""
    from woof.core import regional_speed
    for name in ("WOOF_GFS_V17_LAND_HEAT", "GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: False)
    return monkeypatch


def test_a_plain_run_takes_the_land_heat_correction(plain_process):
    from woof.core import noahmp_gfs as N, regional_speed
    assert N.suite_options() == N.GFS_V17_OPTIONS and N.GFS_V17_OPTIONS["HEAT"] == 1
    plain_process.setenv("WOOF_GFS_V17_LAND_HEAT", "0")
    assert N.suite_options() == N.SOURCE_OPTIONS and N.SOURCE_OPTIONS["HEAT"] == 0
    assert regional_speed.FIXES_ON_BY_DEFAULT_ENVS.count(N.LAND_HEAT_ENV) == 1      # a run that turns it off records it
    plain_process.setenv("WOOF_GFS_V17_LAND_HEAT", "yes")
    with pytest.raises(ValueError, match="takes 1 or 0"):
        N.suite_options()


def test_strict_numerics_runs_the_source_as_written(plain_process):
    from woof.core import noahmp_gfs as N, regional_speed
    plain_process.setattr(regional_speed, "strict_requested", lambda environ=None: True)
    assert N.suite_options() == N.SOURCE_OPTIONS
    plain_process.setenv("WOOF_GFS_V17_LAND_HEAT", "1")
    with pytest.raises(ValueError, match="strict numerics"):
        N.suite_options()


def test_every_build_of_the_land_kernel_asks_for_the_same_words():
    """A build that named its own option words would run or differentiate another land than the forecast's."""
    root = Path(T.__file__).resolve().parents[1]
    for rel in ("core/gfs_v17_fast_kernels.py", "ad/gfsv17/noahmp.py", "ad/gfsv17/noahmp_fast.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "suite_options()" in text and "GFS_V17_OPTIONS" not in text, rel


def test_dry_land_in_full_sun_transpires_and_the_rest_is_the_source():
    """The defect is in NOAA's own words: the Fortran's dry grassland column reads a skin of 341.6 K and a canopy
    resistance of 5.7e7 s/m after one call."""
    cp = _device_or_skip()
    from woof.core.noahmp_gfs import GFS_V17_OPTIONS, SOURCE_OPTIONS
    _, src, R = _run_fixture("f64", SOURCE_OPTIONS)
    m, new, _ = _run_fixture("f64", GFS_V17_OPTIONS)
    skin = np.array(R["surface_skin_temperature_over_land"][:])
    assert skin[GRASS] > 341.0 and float(src["rca"][GRASS]) > 1e7
    assert float(new["rca"][GRASS]) < 5000.0
    assert float(new["evap"][GRASS]) > 3.0 * float(src["evap"][GRASS])
    assert float(new["tskin"][GRASS]) < skin[GRASS] - 0.5          # in one 360 s call
    # no canopy, no change: glacier (15) and barren (16) columns keep every word of every output, and so does a canopy
    # that the soil holds closed: the thermal roughness is the source's
    import netCDF4
    veg = np.array(netCDF4.Dataset(FIX / "c55-h12-64col.in.nc")["vegetation_type_classification"][:])
    same = np.isin(veg, (15, 16))
    assert same.sum() >= 18 and not same[SHRUB]
    same[SHRUB] = True
    for f in m.arg_specs():
        if f["kind"] == "array" and f["intent"] in ("out", "inout") and f["name"] in new \
                and not f["name"].startswith("albedo_di"):
            a, b = cp.asnumpy(new[f["name"]])[..., same], cp.asnumpy(src[f["name"]])[..., same]
            assert a.tobytes() == b.tobytes(), f["name"]


def test_the_binary32_land_has_the_correction_too():
    cp = _device_or_skip()
    from woof.core.noahmp_gfs import GFS_V17_OPTIONS
    _, a, _ = _run_fixture("f32", GFS_V17_OPTIONS)
    _, b, _ = _run_fixture("f64", GFS_V17_OPTIONS)
    assert float(cp.abs(a["tskin"].astype(cp.float64) - b["tskin"]).max()) < 5e-3
