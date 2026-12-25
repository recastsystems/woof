"""The maps' surface, mixed-layer and most-unstable CAPE and cap in every history file (woof.hex.parcel_fields)."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import parcel_fields
from woof.hex.column_fields import MISSING

CASES = json.loads((Path(__file__).parent / "data" / "parcel_columns.json").read_text())["columns"]
NAMES = tuple(parcel_fields.FIELDS)


def _columns(copies=1):
    """The real columns, side by side: (level, cell) from the ground up."""
    stack = lambda name: np.tile(np.array([c[name] for c in CASES], np.float32).T, copies)   # noqa: E731
    return {name: stack(name) for name in ("theta", "pressure", "qv", "zgrid", "surface_pressure", "t2m", "q2")}


def _agrees(found):
    """Each parcel is the renderer's to 1 J/kg (it takes 0.62197 for the ratio of the gases in a dewpoint, the maps 0.622)."""
    for c, case in enumerate(CASES):
        said, got = case["renderer"], {name: float(found[name][c]) for name in NAMES}
        for parcel in ("sb", "ml"):
            assert got[f"{parcel}cape"] == pytest.approx(said[f"{parcel}cape"], abs=1.0), (c, parcel)
            if said[f"{parcel}cape"] > 1.0:
                assert got[f"{parcel}cin"] == pytest.approx(said[f"{parcel}cin"], abs=1.0) and got[f"{parcel}cin"] <= 0
            else:
                assert got[f"{parcel}cin"] == MISSING or got[f"{parcel}cape"] > 0, "a parcel that never rises has no cap"
        assert max(got["sbcape"], got["mlcape"], got["mucape"]) == pytest.approx(said["mucape_at_least_the_others"], abs=1.0)
    assert [found["mucin"][c] == MISSING for c in range(len(CASES))] == [False, False, False, False, True]


def test_the_parcels_are_the_renderers(tmp_path):
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler to build the kernel's column for the host")
    columns = _columns()
    levels, cells = columns["pressure"].shape
    source = tmp_path / "column.cpp"
    source.write_text(
        "#include <cmath>\nusing namespace std;\n#define __device__\n#define REAL float\n" f"#define NV {levels + 1}\n"
        + parcel_fields.SOURCE + "extern \"C\" void run(int nc,int nl,const float*a,const float*b,const float*c,const float*z,"
        "const float*s,const float*t,const float*q,float*o,float m){for(int i=0;i<nc;++i)column(i,nc,nl,a,b,c,z,s,t,q,o,m);}\n")
    subprocess.run([compiler, "-O2", "-shared", "-fPIC", "-o", str(tmp_path / "column.so"), str(source)], check=True)
    held = [np.ascontiguousarray(columns[name]) for name in ("theta", "pressure", "qv", "zgrid", "surface_pressure", "t2m", "q2")]
    out = np.empty((6, cells), np.float32)
    ctypes.CDLL(str(tmp_path / "column.so")).run(
        ctypes.c_int(cells), ctypes.c_int(levels), *(a.ctypes.data_as(ctypes.c_void_p) for a in (*held, out)),
        ctypes.c_float(float(MISSING)))
    _agrees(dict(zip(NAMES, out)))


def _count(xp, **columns):
    assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in columns.values())
    n = columns["pressure"].shape[1]
    return np.stack([columns["t2m"], columns["q2"], columns["theta"][0], columns["zgrid"][-1], columns["qv"][0],
                     np.full(n, n, np.float32)])


def test_either_routes_names_are_read_and_a_large_mesh_goes_a_block_at_a_time(monkeypatch):
    monkeypatch.setattr(parcel_fields, "BLOCK_CELLS", 4)
    columns = _columns(2)
    frame = {**{name: columns[name] for name in ("theta", "pressure", "qv", "surface_pressure", "q2")}, "t2": columns["t2m"]}
    # the heights of a region's or a partition's pool carry one column more than the frame
    heights = np.concatenate((columns["zgrid"], columns["zgrid"][:, :1]), axis=1).astype(np.float64)
    found = parcel_fields.frame_fields(frame, heights, cp=np, form=_count)
    assert tuple(found) == NAMES and list(found["mucin"]) == [4] * 8 + [2] * 2
    np.testing.assert_array_equal(found["sbcape"], columns["t2m"])
    np.testing.assert_array_equal(found["mlcin"], columns["zgrid"][-1])
    monkeypatch.setenv(parcel_fields.ENV, "off")
    assert parcel_fields.frame_fields(frame, heights, cp=np, form=_count) == {}


def test_a_frame_without_a_field_says_so_once_and_goes_on(capsys):
    parcel_fields._said.clear()
    columns = _columns()
    for _ in range(2):
        assert parcel_fields.frame_fields({"theta": columns["theta"]}, columns["zgrid"], cp=np, form=_count) == {}
    assert capsys.readouterr().err.count("pressure, q2, qv, surface_pressure, t2m") == 1


def test_a_frame_without_2_m_fields_leaves_the_parcels_out_plainly(capsys):
    """A run without a surface layer (the `none` suite, a 1 h 3 km region, 21 Dec 2026) said "not written: ValueError:
    the frame has no q2, t2m", an error's words for a run that has no 2 m fields to give."""
    parcel_fields._said.clear()
    columns = _columns()
    frame = {name: columns[name] for name in ("theta", "pressure", "qv", "surface_pressure")}
    for _ in range(2):
        assert parcel_fields.frame_fields(frame, columns["zgrid"], cp=np, form=_count) == {}
    err = capsys.readouterr().err
    assert err.count("left out: the frame has no 2 m temperature or humidity (q2, t2m), which the parcels start "
                     "from; a run without a surface layer writes none") == 1
    assert "Error" not in err


def test_a_partition_hands_the_same_names_whether_or_not_it_could_form_them(monkeypatch):
    columns = _columns()
    prepared = SimpleNamespace(th_p=columns["theta"], pres_p=columns["pressure"], psfc_p=columns["surface_pressure"])
    driver = SimpleNamespace(atmosphere=SimpleNamespace(
        vertical=SimpleNamespace(zgrid=columns["zgrid"]), state=SimpleNamespace(scalars=np.stack([columns["qv"] * 0, columns["qv"]]))))
    device_fields = parcel_fields.device_fields
    monkeypatch.setattr(parcel_fields, "device_fields", lambda cp, given: device_fields(cp, given, form=_count))
    monkeypatch.setattr(np, "asnumpy", np.asarray, raising=False)
    handed = parcel_fields.rank_fields(np, driver, ["qc", "qv"], prepared, {"t2": columns["t2m"], "q2": columns["q2"]})
    assert tuple(handed) == NAMES
    np.testing.assert_array_equal(handed["mucape"], columns["qv"][0])
    without = parcel_fields.rank_fields(np, driver, ["qc", "qv"], prepared, {"q2": columns["q2"]})
    assert tuple(without) == NAMES and all((value == MISSING).all() for value in without.values())


def test_hour_0_is_formed_again_from_its_completed_2_m_fields():
    columns = _columns()
    kept = np.zeros(len(CASES), np.float32)
    frame = {**columns, "sbcape": kept}
    frame.pop("zgrid")
    parcel_fields.refresh(frame, columns["zgrid"], cp=np, form=_count)
    np.testing.assert_array_equal(kept, columns["t2m"])
    assert set(NAMES) <= set(frame)


def test_an_mpas_suites_file_gets_them_and_its_own_cape_says_its_parcel(monkeypatch):
    from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams
    from woof.hex.output import HistoryField

    columns = _columns()
    item = lambda name: HistoryField(columns[name], ("nVertLevels", "nCells") if columns[name].ndim == 2 else ("nCells",))   # noqa: E731
    snapshot = {name: item(name) for name in columns}
    snapshot["theta"] = HistoryField(columns["theta"].T, ("nCells", "nVertLevels"))
    formed = parcel_fields.frame_fields
    monkeypatch.setattr(parcel_fields, "frame_fields", lambda arrays, zgrid, device: formed(arrays, zgrid, cp=np, form=_count))
    seen = []
    writer = SimpleNamespace(write_stream=lambda target, stream, mesh, snapshot, when, **options: seen.append((stream.name, options)))
    output = SimpleNamespace(
        session=SimpleNamespace(device_pools=SimpleNamespace(cp=np)), contract=SimpleNamespace(writer=writer),
        _native_sentinels=lambda s: s, _bind_file_attributes=lambda jobs: None, _file_attributes={"h": {}, "d": {}}, initial=None,
        layout=SimpleNamespace(packages=()), streams={}, output=Path("."), mesh=None, _per_rank_output=True,
        field_attrs={"cape": {"units": "J kg^{-1}"}}, _add_stage_seconds=lambda *a: None, _publish_closed=lambda *a: None)
    output._parcel_fields = lambda s: PhysicsStreams._parcel_fields(output, s)
    jobs = [(SimpleNamespace(name="output"), "h", 0), (SimpleNamespace(name="diagnostics"), "d", 0)]
    PhysicsStreams._encode(output, jobs, snapshot, None, 6)
    # a later frame of a run that writes its static fields once has no heights of its own
    PhysicsStreams._encode(output, jobs[:1], {name: value for name, value in snapshot.items() if name != "zgrid"}, None, 12)
    (_, history), (_, diagnostics), (_, later) = seen
    for extra in (history["extra_fields"], later["extra_fields"]):
        assert tuple(extra) == NAMES
        value, dims, attrs = extra["mlcin"]
        np.testing.assert_array_equal(value, columns["zgrid"][-1])
        assert dims == ("nCells",) and attrs["units"] == "J kg^{-1}" and "lowest 100 hPa" in attrs["long_name"]
    assert "extra_fields" not in diagnostics
    assert diagnostics["field_attrs"]["cape"]["units"] == "J kg^{-1}"
    assert "equivalent potential temperature" in diagnostics["field_attrs"]["cape"]["comment"]
    assert "POSITIVE" in diagnostics["field_attrs"]["cin"]["comment"]


def test_the_default_routes_file_says_each_parcel(tmp_path, monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    cells = 7
    for name, value in (("N_CELLS", cells), ("N_EDGES", 9), ("N_LEVELS", 5), ("N_INTERFACES", 6), ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)
    arrays = {name: np.full(cells, 100.0, np.float32) for name in (*NAMES, "cape", "cin")}
    arrays["sbcin"][:] = -50.0
    arrays["sbcin"][2] = MISSING
    static = {**{name: np.arange(cells) for name in ("indexToCellID", "latCell", "lonCell", "ter")},
              **{name: np.arange(9) for name in ("indexToEdgeID", "latEdge", "lonEdge")}}
    proof.write_snapshot_netcdf(tmp_path / "f.nc", {"arrays": arrays, "receipt": {"step": 3}}, static)
    with netCDF4.Dataset(tmp_path / "f.nc") as data:
        for name in NAMES:
            assert (data[name].units, data[name].long_name) == parcel_fields.FIELDS[name]
        assert list(np.ma.getmaskarray(data["sbcin"][0])) == [c == 2 for c in range(cells)]
        assert data["cape"].comment == parcel_fields.MPAS_NOTES["cape"] and data["cin"].comment == parcel_fields.MPAS_NOTES["cin"]


@pytest.mark.gpu
def test_the_card_gives_the_same_parcels():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no card")
    columns = _columns(400)
    frame = {name: value for name, value in columns.items() if name != "zgrid"}
    found = parcel_fields.frame_fields(frame, columns["zgrid"])
    _agrees(found)
    for value in found.values():
        np.testing.assert_array_equal(value.reshape(400, -1), np.tile(value[:len(CASES)], (400, 1)))
    # the heights may be on the card, as the default route's are
    again = parcel_fields.frame_fields(frame, cp.asarray(columns["zgrid"], dtype=cp.float64))
    for name in NAMES:
        np.testing.assert_array_equal(again[name], found[name])
