# SPDX-License-Identifier: Apache-2.0
"""tools/ad/gfs_v17_param_chain.py: the comparisons it prints say what they are read as.

The tool cuts the coupled gfs_v17 window's chain for one tendency multiplier and sets the tangent of each stage
beside a centred difference of the forward.  Its two comparisons are read to tell a wrong derivative from a forward
that jumps in a few columns.

THE BREAKAGE THIS PREVENTS: a mesh norm alone reads both the same way (the vapour multiplier at 120 km: 13 % in the
norm of rho_theta after the microphysics with the typical column right), and a statistic that called a wrong
derivative "a few columns" would hide it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "ad" / "gfs_v17_param_chain.py"


@pytest.fixture(scope="module")
def tool():
    if not TOOL.exists():
        pytest.skip("the tool is not in this tree (an installed package)")
    spec = importlib.util.spec_from_file_location("gfs_v17_param_chain", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _field(seed=3, nlev=5, ncol=4000):
    return np.random.default_rng(seed).standard_normal((nlev, ncol))


def test_equal_fields_read_as_equal(tool):
    fd = _field()
    rows = tool.compare({"x": fd.copy()}, {"x": fd})
    assert rows["x"]["rel"] == 0.0 and rows["x"]["proj"] == pytest.approx(1.0)
    assert rows["x"]["median"] == 0.0 and rows["x"]["good"] == 1.0


def test_a_derivative_wrong_everywhere_is_not_read_as_a_few_columns(tool):
    fd = _field()
    rows = tool.compare({"x": 0.9 * fd}, {"x": fd})
    row = rows["x"]
    assert row["rel"] == pytest.approx(0.1) and row["proj"] == pytest.approx(0.9)
    assert row["median"] == pytest.approx(0.1), "the typical column is 10 % off"
    assert row["good"] == 0.0, "no column is within 5 %"
    assert row["worst"] < 0.05, "the worst 1 % of the columns do not carry it"
    assert row["rel_rest"] == pytest.approx(0.1, rel=0.05) and row["proj_rest"] == pytest.approx(0.9)


def test_a_forward_that_jumps_in_a_few_columns_is_read_as_that(tool):
    tl = _field()
    fd = tl.copy()
    jumped = np.arange(0, tl.shape[1], 400)          # 10 of 4,000 columns: 0.25 %
    fd[:, jumped] += 50.0                            # a jump divided by a small size
    row = tool.compare({"x": tl}, {"x": fd})["x"]
    assert row["rel"] > 0.5, "the mesh norm is carried by the jumps"
    assert row["median"] == 0.0 and row["good"] > 0.99, "the typical column is right"
    assert row["worst"] > 0.99, "the worst 1 % of the columns carry the difference"
    assert row["rel_rest"] == 0.0 and row["proj_rest"] == pytest.approx(1.0)


def test_a_field_on_one_side_only_is_named(tool):
    fd = _field()
    rows = tool.compare({}, {"x": fd})
    assert rows["x"]["only"] is True and rows["x"]["tl"] is None and rows["x"]["fd"] > 0.0
    assert tool.compare({"x": np.zeros((2, 3))}, {"x": np.zeros((2, 3))}) == {}


def test_few_columns_get_no_statistics(tool):
    assert tool.by_column(np.ones((3, 20)), np.ones((3, 20))) == {"columns": 20}
    assert tool.by_column(np.ones(7), np.ones(7)) == {}


def _measure_case(seed=5, nlev=4, ncol=3000, inside=2000):
    rng = np.random.default_rng(seed)
    w = np.zeros((nlev, ncol))
    w[:, :inside] = 1.0 / (nlev * inside)
    g = {"rho": -w * 300.0, "rho_theta": w, "scalars": np.zeros((2, nlev, ncol))}
    end = {"rho": 1e-3 * rng.standard_normal((nlev, ncol)), "rho_theta": 1.0 + rng.standard_normal((nlev, ncol)),
           "scalars.qv": rng.standard_normal((nlev, ncol)), "scalars.qc": rng.standard_normal((nlev, ncol))}
    return g, end, inside


def test_the_measure_split_reads_a_few_jumping_columns_as_that(tool):
    g, tl_end, inside = _measure_case()
    fd_end = {k: v.copy() for k, v in tl_end.items()}
    fd_end["rho_theta"][:, 7] += 400.0          # one column of the measure's 2,000 jumps
    row = tool.measure_by_column(g, tl_end, fd_end, ["qv", "qc"])
    assert row["columns"] == inside
    assert abs(row["ratio"] - 1.0) > 0.05, "the sums differ"
    assert row["columns_within_5pct"] > 0.999
    assert row["worst_1pct_carry"] == pytest.approx(1.0)
    assert row["ratio_without_worst_1pct"] == pytest.approx(1.0)
    assert row["worst_columns"][0]["column"] == 7, "the column that jumped is named first, by its mesh index"
    assert len(row["worst_columns"]) == inside // 20


def test_the_measure_split_does_not_excuse_a_wrong_gradient(tool):
    g, tl_end, inside = _measure_case()
    fd_end = {k: v.copy() for k, v in tl_end.items()}
    fd_end["rho_theta"] = 1.1 * tl_end["rho_theta"]          # the forward moves 10 % more in every column
    fd_end["rho"] = 1.1 * tl_end["rho"]
    row = tool.measure_by_column(g, tl_end, fd_end, ["qv", "qc"])
    assert row["ratio"] == pytest.approx(1.1)
    assert row["ratio_without_worst_1pct"] == pytest.approx(1.1, abs=0.02)
    assert row["ratio_without_worst_5pct"] == pytest.approx(1.1, abs=0.03)
    assert row["columns_within_5pct"] < 0.6
    assert row["worst_1pct_carry"] < 0.2


def test_the_measure_split_counts_only_the_measure_s_columns(tool):
    g, tl_end, inside = _measure_case()
    fd_end = {k: v.copy() for k, v in tl_end.items()}
    fd_end["rho_theta"][:, inside + 5] += 1.0e6   # a jump outside the measure's region
    row = tool.measure_by_column(g, tl_end, fd_end, ["qv", "qc"])
    assert row["columns"] == inside and row["ratio"] == pytest.approx(1.0)
