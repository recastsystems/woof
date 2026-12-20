"""Adversarial controls for the offline NetCDF comparison."""
import csv
import io
from pathlib import Path
import sys

import netCDF4
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_reference_fields import audit, compare_pair
sys.path.pop(0)


@pytest.fixture
def pair(tmp_path):
    paths = [tmp_path / name for name in ("reference", "candidate")]
    for name in paths:
        with netCDF4.Dataset(name, "w") as f:
            f.createDimension("z", 2)
            f.createDimension("x", 5)
            f.createVariable("float", "f4", ("z", "x"))[:] = 0
            f.createVariable("label", "S1", ("z",))[:] = np.array(["A", "B"], "S1")
            f.createVariable("int", "i8")[:] = -(2**63)
    return paths


def test_report_and_exit(pair):
    output = io.StringIO()
    line = "test,1,history,{},{}\n".format(*pair)
    header = "suite,hour,stream,reference,candidate\n"
    assert audit(io.StringIO(header + line), output) == 0
    rows = list(csv.DictReader(io.StringIO(output.getvalue())))
    assert sum(int(r["values"]) for r in rows) == 13
    assert all(int(r["different"]) == 0 for r in rows)
    for bad in (header, header + line * 2):
        with pytest.raises(ValueError):
            audit(io.StringIO(bad), io.StringIO())
    with netCDF4.Dataset(pair[1], "r+") as f:
        f["float"][1, 4] = -0.0
    assert audit(io.StringIO(header + line), io.StringIO()) == 1


def test_late_slab_scalar_extremes_and_text(pair):
    with netCDF4.Dataset(pair[1], "r+") as f:
        f["float"][1, 3:] = [-0.0, -2.25]
        f["int"][:] = 2**63 - 1
        f["label"][1] = b"C"
    rows = {r["field"]: r for r in compare_pair(*pair, words=2)}
    assert rows["float"]["first_index"] == "1,3"
    assert rows["float"]["different"] == 2
    assert rows["float"]["max_index"] == "1,4"
    assert rows["float"]["max_abs"] == 2.25
    assert rows["int"]["max_abs"] == 2**64 - 1
    assert rows["label"]["different"] == 1
    assert rows["label"]["max_abs"] == ""


def test_missing_and_incompatible(pair, tmp_path):
    with netCDF4.Dataset(pair[0], "r+") as f:
        f.createVariable("extra", "f4", ("x",))
    with netCDF4.Dataset(pair[1], "r+") as f:
        f.createVariable("extra", "f4", ("z",))
        f.createVariable("new", "i4", ("z",))
    statuses = {r["field"]: r["status"] for r in compare_pair(*pair)}
    assert statuses["extra"] == "incompatible"
    assert statuses["new"] == "candidate_only"
    assert list(compare_pair(pair[1], pair[0]))[-1]["status"] == "reference_only"
    assert next(compare_pair(pair[0], tmp_path / "absent"))["status"] == "missing_file"


def test_nan_payload_is_not_a_zero_bound(pair):
    for i, path in enumerate(pair):
        with netCDF4.Dataset(path, "r+") as f:
            f["float"][0, 1] = np.array([0x7fc00001 + i], "u4").view("f4")[0]
    row = next(compare_pair(*pair))
    assert row["different"] == 1 and row["max_abs"] == "nonfinite"
