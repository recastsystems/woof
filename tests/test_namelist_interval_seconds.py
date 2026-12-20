"""Every writer of a WRF namelist.input states the lateral boundary's own cadence.

``woof.hrrr_route_inputs.render_namelist_input`` wrote
``interval_seconds = 3600`` whatever the boundary beside it held, so a start
prepared with 3-hourly boundaries carried a namelist saying 3600.  WOOF-ArWen
reads the boundary's own record times and its forecast was unaffected, but
the namelist/wrfbdy pair was wrong for anything else that reads it (stock
WRF given the pair stops at the second hour) and the run's record misstated
the cadence.  An hourly namelist is byte for byte the one written before.

CPU only: the boundary files here carry their record times and no tables,
which is all the WRF-input door's coverage reader opens.
"""
from __future__ import annotations

import copy
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from woof.experiment import build_experiment
from woof.experiment_document import render_experiment_document
from woof.fortran_namelist import parse_namelist_text
from woof.hrrr_prepared_bundle import render_wps_namelist
from woof.hrrr_route_inputs import (HrrrRouteInputError, render_namelist_input,
                                     write_hrrr_route_inputs)

from test_hrrr_configured_physics import _native_tables

REPO = Path(__file__).resolve().parents[1]
START = datetime(2024, 5, 21, 18)


def _experiment():
    raw, _ = _native_tables()
    return raw, build_experiment(copy.deepcopy(raw), source="interval test")


def _wrfbdy(path: Path, cadence_seconds: int, records: int = 2) -> Path:
    """A real.exe-shaped wrfbdy carrying only its clock: Times and nextbdytime."""
    stamps = [START + timedelta(seconds=cadence_seconds * k) for k in range(records + 1)]
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as out:
        out.createDimension("Time", None)
        out.createDimension("DateStrLen", 19)
        out.createDimension("bdy_width", 5)
        for name, rows in (("Times", stamps[:-1]),
                           ("md___thisbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_", stamps[:-1]),
                           ("md___nextbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_", stamps[1:])):
            variable = out.createVariable(name, "S1", ("Time", "DateStrLen"))
            variable[:] = np.array([list(f"{t:%Y-%m-%d_%H:%M:%S}") for t in rows], dtype="S1")
    return path


def _interval(text: str) -> list:
    return parse_namelist_text(text)["time_control"]["interval_seconds"]


# -- render_namelist_input: the one namelist.input renderer ----------------------------------------------------------

@pytest.mark.parametrize("cadence", [10800, 21600])
@pytest.mark.parametrize("stock", [False, True])
def test_the_rendered_namelist_states_the_cadence_it_is_given(cadence, stock):
    _, exp = _experiment()
    assert _interval(render_namelist_input(exp, stock=stock, interval_seconds=cadence)) == [cadence]


@pytest.mark.parametrize("cadence", [3600, 10800, 21600])
def test_the_rendered_namelist_states_the_cadence_of_the_boundary_beside_it(tmp_path, cadence):
    _, exp = _experiment()
    bdy = _wrfbdy(tmp_path / "wrfbdy_d01", cadence)
    assert _interval(render_namelist_input(exp, boundary=bdy)) == [cadence]
    assert _interval(render_namelist_input(exp, stock=True, boundary=str(bdy))) == [cadence]


def test_an_hourly_namelist_is_byte_for_byte_the_one_written_before(tmp_path):
    _, exp = _experiment()
    before = render_namelist_input(exp)
    assert _interval(before) == [3600]
    assert render_namelist_input(exp, interval_seconds=3600) == before
    assert render_namelist_input(exp, interval_seconds=3600.0) == before
    assert render_namelist_input(exp, boundary=_wrfbdy(tmp_path / "wrfbdy_d01", 3600)) == before
    # Only the one line moves with the cadence.
    three = render_namelist_input(exp, interval_seconds=10800).splitlines()
    changed = [(a, b) for a, b in zip(before.splitlines(), three) if a != b]
    assert len(three) == len(before.splitlines())
    assert [b.split("=")[0].strip() for _, b in changed] == ["interval_seconds"]


@pytest.mark.parametrize("bad", [0, -3600, 1800.5, True, "10800"])
def test_a_cadence_that_is_not_whole_positive_seconds_is_refused(bad):
    _, exp = _experiment()
    with pytest.raises(HrrrRouteInputError, match="positive whole number of seconds"):
        render_namelist_input(exp, interval_seconds=bad)


def test_a_stated_cadence_the_boundary_does_not_have_is_refused(tmp_path):
    _, exp = _experiment()
    bdy = _wrfbdy(tmp_path / "wrfbdy_d01", 10800)
    with pytest.raises(HrrrRouteInputError, match="differs from the 10800-second cadence"):
        render_namelist_input(exp, interval_seconds=3600, boundary=bdy)


# -- write_hrrr_route_inputs: the route set a door writes beside a configuration ------------------------------------

@pytest.mark.parametrize("cadence", [3600, 10800, 21600])
def test_the_route_set_states_the_cadence_of_its_wps_namelist(tmp_path, cadence):
    raw, exp = _experiment()
    config = tmp_path / "experiment.toml"
    config.write_text(render_experiment_document(raw), encoding="utf-8")
    wps, _, native, stock = write_hrrr_route_inputs(
        config, exp, wps_text=render_wps_namelist(exp, interval_seconds=cadence),
        writer=lambda path, text: path.write_text(text, encoding="utf-8"))
    assert parse_namelist_text(wps.read_text())["share"]["interval_seconds"] == [cadence]
    assert _interval(native.read_text()) == [cadence]
    assert _interval(stock.read_text()) == [cadence]
    if cadence == 3600:
        assert native.read_text() == render_namelist_input(exp)
        assert stock.read_text() == render_namelist_input(exp, stock=True)


# -- tools/ad/regional/make_real_case.py: the adjoint's real-case folder --------------------------------------------

@pytest.mark.parametrize("cadence", [3600, 10800, 21600])
def test_the_adjoint_real_case_namelist_states_its_wrfbdy_cadence(tmp_path, monkeypatch, cadence):
    from tools.ad.regional import make_real_case

    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        if "go" in cmd:
            # The engine's `woof go --prepare-only`: its WRF companion files, the boundary at this cadence.
            out = Path(cmd[cmd.index("--outdir") + 1]) / "chain" / "prep" / "wrf-native-input"
            out.mkdir(parents=True)
            (out / "wrfinput_d01").write_bytes(b"start")
            _wrfbdy(out / "wrfbdy_d01", cadence)
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(make_real_case.subprocess, "run", run)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    folder = make_real_case.make("storm48", tmp_path, python=sys.executable)
    assert _interval((folder / "namelist.input").read_text(encoding="utf-8")) == [cadence]
