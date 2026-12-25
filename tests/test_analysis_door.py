"""``woof run --wrfinput DIR --analysis BUNDLE``: the door's plan, its refusals and the
worker's acts, on real files and a host state.  The forecast itself is
tests/test_analysis_door_gpu.py."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from analysis_bundle_fixtures import bundle_identity, raw_fields, write_wrf_state, write_wrfbdy
from woof.da import analysis_door as door
from woof.da import iau
from woof.io import analysis_bundle as ab

VALID = datetime(2022, 6, 13, 23)
NAMELIST = """&time_control
 run_hours = 1,
 start_year = 2022, start_month = 06, start_day = 13, start_hour = 23,
 end_year = 2022, end_month = 06, end_day = 14, end_hour = 00,
 interval_seconds = 3600,
/
&domains
 time_step = 60, max_dom = {max_dom},
 e_we = 8, 10, 7, e_sn = 7, 10, 7, e_vert = 5, 5, 5,
 parent_id = 1, 1, 2, parent_grid_ratio = 1, 3, 3, i_parent_start = 1, 2, 4, j_parent_start = 1, 2, 5,
/
&dynamics
 hypsometric_opt = 2,
/
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_directory(root: Path, *, max_dom: int = 1) -> Path:
    root.mkdir(parents=True)
    (root / "namelist.input").write_text(NAMELIST.format(max_dom=max_dom), encoding="ascii")
    start = write_wrf_state(root / "wrfinput_d01")
    write_wrfbdy(root / "wrfbdy_d01", start, width=2)
    return root


def _analysis(path: Path, *, theta: float = 1.0, mass: float = 0.0, rain: float = 0.0) -> Path:
    analysis = write_wrf_state(path)
    with netCDF4.Dataset(analysis, "r+") as dataset:
        t = np.asarray(dataset["T"][0])
        t[1, 2, 3] += theta
        t[0, 0, 0] += theta          # on the rim: the boundary must follow it
        dataset["T"][0] = t
        if mass:
            mu = np.asarray(dataset["MU"][0])
            mu[3, 4] += mass
            dataset["MU"][0] = mu
        if rain:
            q = np.asarray(dataset["QRAIN"][0])
            q[2, 3, 3] += rain
            dataset["QRAIN"][0] = q
    return analysis


def _bundle(tmp_path: Path, run: Path, *, name="bundle", increment=True, **changes) -> ab.AnalysisBundle:
    analysis = _analysis(tmp_path / f"{name}-analysis.nc", **changes)
    bundle, _record = ab.make_bundle(tmp_path / name, background=run / "wrfinput_d01", analysis=analysis,
                                     iau_window_s=600.0 if increment else None, **bundle_identity())
    return bundle


def _request(bundle, **flags):
    request = {"analysis": None if bundle is None else bundle.root, "iau": None, "iau_mode": None,
               "iau_fields": None, "iau_window_seconds": None, "analysis_work": None, "plan": None}
    request.update(flags)
    return request


@pytest.fixture
def run(tmp_path):
    return _run_directory(tmp_path / "run")


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------
def test_door_flags_without_a_bundle_are_refused(tmp_path, run):
    with pytest.raises(door.AnalysisDoorRefusal, match="no --analysis"):
        door.resolve(_request(None, iau="on"), directory=run, outdir=tmp_path / "out")
    resolved = door.resolve(_request(None), directory=run, outdir=tmp_path / "out")
    assert resolved["plan"] is None and resolved["directory"] == run


def test_direct_insertion_runs_the_analysis_with_its_boundary_rebased(tmp_path, run):
    from woof.ingest.wrfinput import _check_initial_boundary_pair
    from test_analysis_boundary import _restored, _tables

    bundle = _bundle(tmp_path, run, increment=False)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    assert plan["start"] == "direct-insertion" and plan["iau"]["on"] is False
    work_run = resolved["directory"]
    assert work_run == Path(plan["run_directory"]) and work_run.parent.parent.name == "out.analysis-work"
    assert _sha(work_run / "wrfinput_d01") == _sha(bundle.analysis)
    assert (work_run / "namelist.input").read_bytes() == (run / "namelist.input").read_bytes()
    assert plan["record"]["boundary"]["rebased"] is True
    _check_initial_boundary_pair(_restored(work_run / "wrfinput_d01"), _tables(work_run / "wrfbdy_d01"), 2)
    assert resolved["soil_source"] == run.resolve()
    assert plan["forcing"] is None


def test_iau_starts_at_the_background_with_the_boundary_it_was_made_with(tmp_path, run):
    bundle = _bundle(tmp_path, run)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    assert plan["start"] == "iau"
    assert plan["iau"] == {**plan["iau"], "on": True, "mode": "3d", "fields": "all", "window_seconds": 600.0,
                           "window_source": "manifest iau.window_s", "selected": "bundle default",
                           "boundary": "background"}
    work_run = resolved["directory"]
    # the background is rebuilt bit for bit, so it is the wrfinput the boundary was made from
    assert _sha(work_run / "wrfinput_d01") == _sha(run / "wrfinput_d01")
    assert _sha(work_run / "wrfbdy_d01") == _sha(run / "wrfbdy_d01")
    assert plan["record"]["boundary"] == {**plan["record"]["boundary"], "rebased": False, "onto": "background"}
    assert plan["boundary_pair_file"] is None
    at_once, spread = door.read_split(Path(plan["forcing"]["path"]), plan["forcing"]["sha256"])
    assert at_once == {}
    increment = ab.read_increment(bundle.increment)
    # a dry mass that does not move has nothing to force
    assert sorted(spread) == sorted(set(increment) - {"MU"})
    assert not np.any(increment["MU"]) and "zero everywhere" in plan["record"]["split"]["mass"]
    for name in spread:
        assert np.array_equal(spread[name], increment[name])


def test_the_analysis_boundary_knob_rebases_onto_the_analysis_and_pairs_with_it(tmp_path, run):
    from woof.ingest.wrfinput import _check_initial_boundary_pair
    from test_analysis_boundary import _restored, _tables

    bundle = _bundle(tmp_path, run)
    resolved = door.resolve(_request(bundle, iau_boundary="analysis"), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    work_run = resolved["directory"]
    assert plan["iau"]["boundary"] == "analysis"
    assert plan["record"]["boundary"]["rebased"] is True and plan["record"]["boundary"]["onto"] == "analysis"
    assert plan["boundary_pair_file"] == str(bundle.analysis)
    _check_initial_boundary_pair(_restored(bundle.analysis), _tables(work_run / "wrfbdy_d01"), 2)
    with pytest.raises(ValueError, match="does not match initial"):
        _check_initial_boundary_pair(_restored(work_run / "wrfinput_d01"), _tables(work_run / "wrfbdy_d01"), 2)
    with pytest.raises(door.AnalysisDoorRefusal, match="a restart reads its own boundary"):
        checkpoint = tmp_path / "ckpt"
        checkpoint.write_bytes(b"x")
        door.resolve(_request(bundle, iau_boundary="analysis"), directory=run, outdir=tmp_path / "o2",
                     restart=checkpoint)


def test_a_zero_increment_leaves_every_run_input_byte_for_byte(tmp_path, run):
    bundle, _ = ab.make_bundle(tmp_path / "zero", background=run / "wrfinput_d01",
                               analysis=run / "wrfinput_d01", iau_window_s=600.0, fields="all",
                               **bundle_identity())
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    for name in ("namelist.input", "wrfinput_d01", "wrfbdy_d01"):
        assert _sha(resolved["directory"] / name) == _sha(run / name), name
    plan = door.load_plan(resolved["plan"])
    _at_once, spread = door.read_split(Path(plan["forcing"]["path"]), plan["forcing"]["sha256"])
    assert spread and all(not np.any(value) for value in spread.values())


def test_a_surface_pressure_increment_goes_in_at_the_window_start_balanced(tmp_path, run):
    bundle = _bundle(tmp_path, run, mass=120.0)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    at_once, spread = door.read_split(Path(plan["forcing"]["path"]), plan["forcing"]["sha256"])
    assert sorted(at_once) == ["MU", "PH"]
    assert "MU" not in spread and "T" in spread
    increment = ab.read_increment(bundle.increment)
    np.testing.assert_array_equal(at_once["PH"] + spread["PH"], increment["PH"])
    assert np.count_nonzero(at_once["PH"]) > 0
    assert "WOOF_IAU_MASS=spread" in plan["record"]["split"]["mass_at_window_start"]


def test_the_dynamics_field_set_puts_the_hydrometeors_in_at_once(tmp_path, run):
    bundle = _bundle(tmp_path, run, rain=3.0e-4)
    resolved = door.resolve(_request(bundle, iau_fields="dynamics"), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    at_once, spread = door.read_split(Path(plan["forcing"]["path"]), plan["forcing"]["sha256"])
    assert sorted(at_once) == ["PH", "QRAIN"]
    assert "QRAIN" not in spread and "QVAPOR" in spread


@pytest.mark.parametrize("flags, message", [
    (dict(iau="on", iau_mode="oneshot"), "which is --iau off"),
    (dict(iau="off", iau_mode="3d"), "which is --iau on"),
    (dict(iau="off", iau_window_seconds=300.0), "shapes an IAU window"),
])
def test_contradictory_modes_are_refused_by_name(tmp_path, run, flags, message):
    bundle = _bundle(tmp_path, run)
    with pytest.raises(door.AnalysisDoorRefusal, match=message):
        door.resolve(_request(bundle, **flags), directory=run, outdir=tmp_path / "out")
    assert not (tmp_path / "out.analysis-work" / bundle.manifest_sha256[:16]).exists()


def test_iau_without_an_increment_and_a_window_past_the_run_are_refused(tmp_path, run):
    bare = _bundle(tmp_path, run, name="bare", increment=False)
    with pytest.raises(door.AnalysisDoorRefusal, match="no increment.nc"):
        door.resolve(_request(bare, iau="on"), directory=run, outdir=tmp_path / "out")
    bundle = _bundle(tmp_path, run)
    with pytest.raises(door.AnalysisDoorRefusal, match="part of the increment never applied"):
        door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out", run_seconds=300.0)


def test_the_help_offers_only_modes_that_run():
    """``split`` and ``4d`` were choices of ``--iau-mode`` that always failed, naming internal codes."""
    import argparse
    import re

    parser = argparse.ArgumentParser()
    door.add_analysis_arguments(parser)
    mode, = (action for action in parser._actions if action.dest == "iau_mode")
    assert tuple(mode.choices) == door.DOOR_MODES
    # `G` and a number named an entry of a list no reader has.
    code = re.compile(r"\bG\d+[a-z]?\b")
    page = Path(__file__).resolve().parents[1] / "docs" / "analysis-bundle-wrf.md"
    assert not code.findall(Path(door.__file__).read_text(encoding="utf-8") + page.read_text(encoding="utf-8"))


def test_an_analysis_with_nests_reaches_every_nest_at_the_start(tmp_path):
    run = _run_directory(tmp_path / "nested", max_dom=3)
    nest = write_wrf_state(run / "wrfinput_d02", ny=9, nx=9, theta_offset=3.0, hgt_offset=25.0)
    late = write_wrf_state(run / "wrfinput_d03", ny=6, nx=6, valid="2022-06-14_00:00:00")
    analysis = write_wrf_state(tmp_path / "analysis.nc")
    with netCDF4.Dataset(analysis, "r+") as dataset:
        # Changes that are straight lines across the grid, so what a nest should get is known exactly.
        for name, slope_i, slope_j in (("T", 0.3, 0.2), ("U", 0.1, 0.0), ("V", 0.0, 0.4), ("MU", 6.0, 0.0), ("QVAPOR", -2e-3, 0.0)):
            values = np.asarray(dataset[name][0])
            j, i = np.mgrid[0:values.shape[-2], 0:values.shape[-1]]
            dataset[name][0] = values + np.float32(slope_i * i + slope_j * j)
    bundle, _record = ab.make_bundle(tmp_path / "bundle", background=run / "wrfinput_d01", analysis=analysis,
                                     iau_window_s=600.0, **bundle_identity())
    resolved = door.resolve(_request(bundle, iau="off"), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    assert plan["start"] == "direct-insertion" and plan["iau"]["on"] is False
    assert plan["forcing"] is None
    started = resolved["directory"]
    assert _sha(started / "wrfinput_d01") == _sha(bundle.analysis)

    before, after = raw_fields(nest), raw_fields(started / "wrfinput_d02")
    first = 2.0 / 3.0  # the centre of the nest's first cell, in outer cells from 0 (i_parent_start = 2, ratio 3)
    i, j = np.arange(9) / 3.0 + first, (np.arange(9) / 3.0 + first)[:, None]
    np.testing.assert_allclose((after["T"] - before["T"])[2], 0.3 * i + 0.2 * j, atol=2e-6)
    np.testing.assert_allclose((after["U"] - before["U"])[0, 4], 0.1 * (np.arange(10) / 3.0 + 1.0), atol=2e-6)
    np.testing.assert_allclose((after["V"] - before["V"])[0, :, 4], 0.4 * (np.arange(10) / 3.0 + 1.0), atol=2e-6)
    np.testing.assert_allclose((after["MU"] - before["MU"])[3], 6.0 * i, atol=1e-4)
    # Drier air stops at none, and the geopotential is the nest's own.
    assert after["QVAPOR"].min() == 0.0 and np.all(after["QVAPOR"] <= before["QVAPOR"])
    assert np.count_nonzero(after["PH"] != before["PH"]) > 0
    np.testing.assert_array_equal(after["HGT"], before["HGT"])
    # A nest that opens an hour later keeps its file; the outer domain carries the analysis to it.
    assert _sha(started / "wrfinput_d03") == _sha(late)
    assert set(plan["record"]["nests"]) == {"d02", "d03"} and "run/wrfinput_d02" in plan["derived"]

    # The worker has nothing to add, whatever the tree holds; the same command goes on from a checkpoint of its own.
    checkpoint = tmp_path / "ckpt"
    checkpoint.write_bytes(b"x")
    again = door.resolve(_request(bundle, iau="off"), directory=run, outdir=tmp_path / "out", restart=checkpoint)
    assert again["directory"] == started


def test_a_moist_theta_start_has_the_analysed_temperature_in_every_domain(tmp_path, monkeypatch):
    """The start reads THM where use_theta_m = 1; a bundle of 3.0.19 or another tool left the background's in it."""
    run = tmp_path / "nested"
    run.mkdir()
    (run / "namelist.input").write_text(NAMELIST.format(max_dom=2), encoding="ascii")
    start = write_wrf_state(run / "wrfinput_d01", use_theta_m=1)
    write_wrfbdy(run / "wrfbdy_d01", start, width=2)
    write_wrf_state(run / "wrfinput_d02", ny=9, nx=9, use_theta_m=1)
    stale = {"THM": (("bottom_top", "south_north", "west_east"), raw_fields(start)["THM"])}
    analysis = write_wrf_state(tmp_path / "analysis.nc", use_theta_m=1, theta_offset=2.0, extra=stale)
    with monkeypatch.context() as older:
        older.setattr(ab, "moist_theta_updates", lambda *_args: {})
        bundle, _record = ab.make_bundle(tmp_path / "bundle", background=start, analysis=analysis,
                                         **bundle_identity())
    np.testing.assert_array_equal(raw_fields(bundle.analysis)["THM"], raw_fields(start)["THM"])
    started = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")["directory"]
    for name in ("wrfinput_d01", "wrfinput_d02"):
        before, after = raw_fields(run / name), raw_fields(started / name)
        np.testing.assert_allclose(after["T"] - before["T"], 2.0, atol=1e-4)
        np.testing.assert_allclose(after["THM"] - before["THM"], 2.0 * (1.0 + 461.6 / 287.0 * after["QVAPOR"]), atol=2e-4)


def test_a_nest_written_as_netcdf4_is_started_too(tmp_path):
    """WRF writes NetCDF-4 unless it was built otherwise; a derived file is a patched copy of a classic one."""
    run = _run_directory(tmp_path / "nested", max_dom=2)
    plain = write_wrf_state(tmp_path / "plain", ny=9, nx=9)
    write_wrf_state(run / "wrfinput_d02", ny=9, nx=9, fmt="NETCDF4")
    bundle = _bundle(tmp_path, run)
    started = door.resolve(_request(bundle, iau="off"), directory=run, outdir=tmp_path / "out")["directory"] / "wrfinput_d02"
    before, after = raw_fields(plain), raw_fields(started)
    assert set(before) == set(after) and not list(started.parent.glob("*.classic"))
    changed = {name for name in before if not np.array_equal(before[name], after[name])}
    assert changed == {"T", "PH"}
    with netCDF4.Dataset(plain) as a, netCDF4.Dataset(started) as b:
        assert b"".join(b["Times"][0].tolist()) == b"".join(a["Times"][0].tolist())
        assert {name: getattr(a, name) for name in a.ncattrs()} == {name: getattr(b, name) for name in b.ncattrs()}
        assert {name: len(size) for name, size in a.dimensions.items()} == {name: len(size) for name, size in b.dimensions.items()}


def test_a_run_goes_on_from_its_own_checkpoint_with_the_flags_it_started_with(tmp_path, run):
    """What only a new start takes was refused of the same command on the run's own checkpoint."""
    checkpoint = tmp_path / "ckpt"
    checkpoint.write_bytes(b"x")
    for name, bundle, flags in (("plain", _bundle(tmp_path, run, increment=False), {}),
                                ("rim", _bundle(tmp_path, run, name="with"), dict(iau_boundary="analysis"))):
        started = door.resolve(_request(bundle, **flags), directory=run, outdir=tmp_path / name)
        again = door.resolve(_request(bundle, **flags), directory=run, outdir=tmp_path / name, restart=checkpoint)
        assert again["plan"] == started["plan"]


def test_nest_levels_and_places(tmp_path):
    from woof.da import analysis_nests

    (tmp_path / "namelist.input").write_text(NAMELIST.format(max_dom=3), encoding="ascii")
    places = analysis_nests.nest_places(tmp_path / "namelist.input")
    assert places[2]["x0"] == pytest.approx(2.0 / 3.0) and places[2]["step"] == pytest.approx(1.0 / 3.0)
    # The third grid's first cell lies under the second's fourth: 2/3 + 3/3 less one of its own cells.
    assert places[3]["x0"] == pytest.approx(2.0 / 3.0 + 1.0 - 1.0 / 9.0) and places[3]["step"] == pytest.approx(1.0 / 9.0)
    column = np.array([0.0, 1.0, 2.0, 3.0])[:, None, None] * np.ones((4, 2, 2))
    finer = analysis_nests._onto_levels(column, np.array([1.0, 0.7, 0.4, 0.1]), np.array([1.0, 0.85, 0.55, 0.1]))
    np.testing.assert_allclose(finer[:, 0, 0], [0.0, 0.5, 1.5, 3.0])


def test_a_bundle_on_another_grid_is_refused(tmp_path, run):
    other = tmp_path / "other"
    other.mkdir()
    background = write_wrf_state(other / "wrfinput_d01", hgt_offset=40.0)
    analysis = write_wrf_state(other / "analysis.nc", hgt_offset=40.0, theta_offset=0.5)
    bundle, _ = ab.make_bundle(tmp_path / "bundle", background=background, analysis=analysis,
                               iau_window_s=600.0, **bundle_identity())
    with pytest.raises(door.AnalysisDoorRefusal, match="static fields"):
        door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")


def test_a_resume_reuses_the_plan_and_a_fresh_run_refuses_a_stale_one(tmp_path, run):
    bundle = _bundle(tmp_path, run)
    first = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    checkpoint = tmp_path / "out" / "restart_d01.gpuwmrst"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"a checkpoint")
    again = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out", restart=checkpoint)
    assert again["plan"] == first["plan"] and again["directory"] == first["directory"]
    with pytest.raises(door.AnalysisDoorRefusal, match="already holds a plan"):
        door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    with pytest.raises(door.AnalysisDoorRefusal, match="integrates the leg it continues"):
        door.resolve(_request(bundle, iau_window_seconds=300.0), directory=run, outdir=tmp_path / "out",
                     restart=checkpoint)
    background = Path(first["directory"]) / "wrfinput_d01"
    background.write_bytes(background.read_bytes()[:-4] + b"\0\0\0\1")
    with pytest.raises(door.AnalysisDoorRefusal, match="changed after it was written"):
        door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out", restart=checkpoint)


def test_a_wrfout_form_analysis_starts_only_a_restart(tmp_path, run):
    analysis = _analysis(tmp_path / "a.nc")
    bundle, _ = ab.make_bundle(tmp_path / "wrfout-bundle", background=run / "wrfinput_d01", analysis=analysis,
                               iau_window_s=600.0, form="wrfout", **bundle_identity())
    with pytest.raises(door.AnalysisDoorRefusal, match="cycling restart"):
        door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    checkpoint = tmp_path / "ckpt"
    checkpoint.write_bytes(b"x")
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out2", restart=checkpoint)
    plan = door.load_plan(resolved["plan"])
    assert plan["start"] == "cycling-restart" and resolved["directory"] == run.resolve()


# ---------------------------------------------------------------------------
# the worker
# ---------------------------------------------------------------------------
def _host_state(path: Path):
    raw = raw_fields(path)
    nz, ny, nx = raw["T"].shape
    zeros = lambda *shape: np.zeros(shape, np.float32)  # noqa: E731
    state = SimpleNamespace(
        thp=raw["T"].copy(), u=raw["U"].copy(), v=raw["V"].copy(), w=raw["W"].copy(), php=raw["PH"].copy(),
        mup=raw["MU"].copy(), qv=raw["QVAPOR"].copy(), qr=raw["QRAIN"].copy(),
        mub2d=raw["MUB"].copy(), c1h=raw["C1H"], c2h=raw["C2H"], c1f=raw["C1F"], c2f=raw["C2F"],
        p=(raw["P"] + raw["PB"]).astype(np.float32), thb=np.full(nz, 300.0, np.float32),
        has_msf=False, elapsed_seconds=0.0,
        rth_t=zeros(nz, ny, nx), ru_t=zeros(nz, ny, nx + 1), rv_t=zeros(nz, ny + 1, nx),
        rph_t=zeros(nz + 1, ny, nx), rw_t=zeros(nz + 1, ny, nx),
        **{name.lower(): raw[name] for name in ("C3H", "C4H", "C3F", "C4F", "DNW", "RDNW", "RDN", "ZNU", "ZNW")},
        p_top=float(raw["P_TOP"]))
    return state


def _cfg():
    return SimpleNamespace(moist=True, mp_physics=8, hypsometric_opt=2, dt=60.0, specified=True,
                           nested=False, open_x=False, open_y=False, spec_bdy_width=2)


def _tree(state):
    node = SimpleNamespace(state=state, cfg=SimpleNamespace(run=_cfg()))
    return SimpleNamespace(root=node), {1: node}


def _nested_tree(directory: Path, *, elapsed: float = 0.0):
    """The three domains of NAMELIST with their files' states, linked as the running tree links them."""
    nodes = {}
    for number, parent, i, j in ((1, 0, 1, 1), (2, 1, 2, 2), (3, 2, 4, 5)):
        state = _host_state(directory / f"wrfinput_d{number:02d}")
        state.elapsed_seconds = elapsed
        run = _cfg()
        run.nested, run.specified, run.dt = number > 1, number == 1, 60.0 / 3 ** (number - 1)
        nodes[number] = SimpleNamespace(
            state=state, parent=nodes.get(parent),
            cfg=SimpleNamespace(run=run, grid_id=number, i_parent_start=i, j_parent_start=j, parent_grid_ratio=3 if parent else 1))
    return SimpleNamespace(root=nodes[1]), nodes


def _nested_run(tmp_path: Path):
    """A three-domain run and a bundle whose changes are straight lines across the outer grid."""
    run = _run_directory(tmp_path / "nested", max_dom=3)
    write_wrf_state(run / "wrfinput_d02", ny=9, nx=9, theta_offset=3.0)
    write_wrf_state(run / "wrfinput_d03", ny=6, nx=6)
    analysis = write_wrf_state(tmp_path / "analysis.nc")
    with netCDF4.Dataset(analysis, "r+") as dataset:
        for name, slope in (("T", 0.3), ("U", 0.1), ("MU", 6.0), ("QVAPOR", 2e-4)):
            values = np.asarray(dataset[name][0])
            dataset[name][0] = values + np.float32(slope) * np.arange(values.shape[-1], dtype=np.float32)
    bundle, _record = ab.make_bundle(tmp_path / "nest-bundle", background=run / "wrfinput_d01", analysis=analysis,
                                     iau_window_s=600.0, **bundle_identity())
    # The mass points' places on the outer grid, in outer cells from 0, by domain.
    where = {2: 2.0 / 3.0 + np.arange(9) / 3.0, 3: 5.0 / 3.0 - 1.0 / 9.0 + np.arange(6) / 9.0}
    return run, bundle, where


def _forced(worker, nodes, *, start: float, end: float) -> dict:
    """The tree's step order on states that do not move: what the forcing puts in, by domain."""
    added = {number: np.zeros_like(node.state.thp, dtype=np.float64) for number, node in nodes.items()}

    def step(number, t):
        node, cfg = nodes[number], nodes[number].cfg.run
        node.state.elapsed_seconds = t
        node.state.rth_t[...] = 0.0
        mass = (node.state.mub2d + node.state.mup).astype(np.float64)
        tendency = iau.fold_step_tendencies(node.state, cfg, None)
        if tendency is not None:
            tendency.add_to_slow(node.state)
            added[number] += cfg.dt * node.state.rth_t / mass[None]
        node.state.elapsed_seconds = t + cfg.dt
        worker.step_observer(grid_id=number, model_seconds=t + cfg.dt, step_count=1)
        if number + 1 in nodes:
            for child in range(3):
                step(number + 1, t + child * cfg.dt / 3.0)

    while start < end - 1e-6:
        step(1, start)
        start += 60.0
    return added


def test_an_increment_enters_every_nest_over_the_same_window(tmp_path, no_diagnostics):
    """The window was the outer domain's alone, and refused with nests: a two-way nest gave the state without the
    increment back over it."""
    run, bundle, where = _nested_run(tmp_path)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    plan = door.load_plan(resolved["plan"])
    assert plan["start"] == "iau" and plan["iau"]["on"] is True and plan["nest_cells"] == [81, 36]
    for name in ("wrfinput_d01", "wrfinput_d02", "wrfinput_d03"):  # every domain starts before the analysis
        assert _sha(resolved["directory"] / name) == _sha(run / name)
    model, nodes = _nested_tree(resolved["directory"])
    before = {number: (node.state.mup.copy(), node.state.php.copy()) for number, node in nodes.items()}
    worker = _initialization(resolved["plan"], tmp_path / "out")
    terms = worker.device_terms()
    held = terms["IAU forcing (float32)"] + terms["dry-mass increment (float64)"]
    assert terms["the same in every nest"] == int(held * 117 / 42)
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    added = _forced(worker, nodes, start=0.0, end=900.0)
    for number, places in where.items():
        # The edge row follows the parent; everywhere else the whole increment is in, dry mass and all.
        np.testing.assert_allclose(added[number][2, 2, 1:-1], 0.3 * places[1:-1], rtol=2e-3)
        np.testing.assert_allclose((nodes[number].state.mup - before[number][0])[2], 6.0 * places, atol=0.05)
        assert np.count_nonzero(nodes[number].state.php != before[number][1]) > 0
    block = worker.run_report_blocks(model)["analysis_bundle"]
    assert set(block["nests"]) == {"d02", "d03"}
    for nest in block["nests"].values():
        assert nest["iau_forcing"]["applied_fraction"] == pytest.approx(1.0, abs=1e-9)
        assert nest["mass_iau"]["applied_fraction"] == pytest.approx(1.0, abs=1e-9)
    worker.retire_window(model)
    assert not any(hasattr(node.state, name) for node in nodes.values()
                   for name in (iau.IAU_STATE_ATTRIBUTE, iau.IAU_AFTER_STEP_ATTRIBUTE))


def test_a_nest_that_stops_inside_the_window_fails_the_run(tmp_path, no_diagnostics):
    run, bundle, _where = _nested_run(tmp_path)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    model, nodes = _nested_tree(resolved["directory"])
    worker = _initialization(resolved["plan"], tmp_path / "out")
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    _forced(worker, nodes, start=0.0, end=900.0)
    worker._nests.acts[3].forcing.nodes[0].applied = 0.4
    with pytest.raises(iau.IauError, match="nest d03"):
        worker.run_report_blocks(model)


def test_a_resumed_window_forces_in_a_nest_what_the_unbroken_one_does(tmp_path, no_diagnostics):
    run, bundle, _where = _nested_run(tmp_path)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    model, nodes = _nested_tree(resolved["directory"])
    worker = _initialization(resolved["plan"], tmp_path / "out")
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    _forced(worker, nodes, start=0.0, end=300.0)
    checkpoint = tmp_path / "ckpt.gpuwmrst"
    checkpoint.write_bytes(b"inside the window")
    kept = {number: node.state for number, node in nodes.items()}
    first = {number: act.forcing for number, act in worker._nests.acts.items()}
    worker.retire_window = None
    for number in (2, 3):
        worker._nests.detach(number)
    iau.detach(kept[1])
    again = _initialization(resolved["plan"], tmp_path / "again")
    again.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0, restart=checkpoint)
    for number, act in again._nests.acts.items():
        assert act.forcing.applied_fraction == pytest.approx(0.5, abs=1e-9)
        assert act._mass.applied_fraction == pytest.approx(0.5, abs=1e-9)
        for name, value in act.forcing.nodes[0].increments.items():
            np.testing.assert_array_equal(value, first[number].nodes[0].increments[name])


def test_a_nest_that_moves_inside_the_window_is_served_where_it_is(tmp_path, no_diagnostics):
    run, bundle, _where = _nested_run(tmp_path)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    model, nodes = _nested_tree(resolved["directory"])
    worker = _initialization(resolved["plan"], tmp_path / "out")
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    _forced(worker, nodes, start=0.0, end=300.0)
    moved = _host_state(resolved["directory"] / "wrfinput_d02")
    moved.elapsed_seconds = 300.0
    nodes[2].state, nodes[2].cfg.i_parent_start = moved, 3
    added = _forced(worker, nodes, start=300.0, end=900.0)
    np.testing.assert_allclose(added[2][2, 2, 1:-1], 0.5 * 0.3 * (5.0 / 3.0 + np.arange(9) / 3.0)[1:-1], rtol=2e-3)
    block = worker.run_report_blocks(model)["analysis_bundle"]["nests"]
    # The third grid lies in the second, so it moved too.
    assert block["d02"]["moves_followed"] == block["d03"]["moves_followed"] == 1
    assert block["d02"]["iau_forcing"]["applied_fraction"] == pytest.approx(1.0, abs=1e-9)


def test_an_analysis_at_a_restart_reaches_every_nest(tmp_path, no_diagnostics):
    """Another run's checkpoint with nests was refused: the bundle holds the outer domain's analysis."""
    run, bundle, where = _nested_run(tmp_path)
    background = tmp_path / "member-ckpt.gpuwmrst"
    background.write_bytes(b"another run's state at the valid time")
    for name, flags in (("off", dict(iau="off")), ("on", {})):
        resolved = door.resolve(_request(bundle, **flags), directory=run, outdir=tmp_path / name, restart=background)
        assert door.load_plan(resolved["plan"])["start"] == "cycling-restart"
        model, nodes = _nested_tree(run, elapsed=3600.0)
        before = {number: {field: getattr(node.state, field).copy() for field in ("thp", "mup", "php", "qv", "u")}
                  for number, node in nodes.items()}
        worker = _initialization(resolved["plan"], tmp_path / f"{name}-leg")
        worker.after_restore(model=model, nodes=nodes, start_time=datetime(2022, 6, 13, 22), run_seconds=7200.0,
                             restart=background)
        for number, places in where.items():
            state, old = nodes[number].state, before[number]
            if name == "on":
                assert getattr(state, iau.IAU_STATE_ATTRIBUTE).span == (3600.0, 4200.0)
                np.testing.assert_array_equal(state.thp, old["thp"])
                continue
            assert getattr(state, iau.IAU_STATE_ATTRIBUTE, None) is None
            np.testing.assert_allclose((state.thp - old["thp"])[2, 3], 0.3 * places, atol=2e-6)
            np.testing.assert_allclose((state.mup - old["mup"])[3], 6.0 * places, atol=1e-4)
            np.testing.assert_allclose((state.qv - old["qv"])[1, 3], 2e-4 * places, atol=2e-8)
            assert np.all(state.php[1:] != old["php"][1:]) and np.array_equal(state.php[0], old["php"][0])


@pytest.fixture
def no_diagnostics(monkeypatch):
    calls = []
    monkeypatch.setattr("woof.core.diagnostics.update_diagnostics",
                        lambda state, hopt, **kwargs: calls.append(hopt))
    monkeypatch.setattr("woof.core.moist.moist_species", lambda state: ("qv", "qr"))
    return calls


def _door_threads() -> set:
    """The door's reads beside its construction that are still running."""
    return {thread for thread in threading.enumerate() if thread.name == "analysis-door-beside"}


def _initialization(plan_path: Path, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    return door.AnalysisInitialization(SimpleNamespace(lateral_boundaries=None), door.load_plan(plan_path),
                                       outdir=outdir)


def test_the_worker_forces_the_increment_and_it_lands_whole(tmp_path, run, no_diagnostics):
    bundle = _bundle(tmp_path, run)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    state = _host_state(Path(resolved["directory"]) / "wrfinput_d01")
    model, nodes = _tree(state)
    worker = _initialization(resolved["plan"], tmp_path / "out")
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    forcing = getattr(state, iau.IAU_STATE_ATTRIBUTE)
    assert forcing.fields == {"thp", "u", "v", "w", "php", "qv"}
    start = json.loads((tmp_path / "out" / "forecast-start.json").read_text())
    assert start["start"] == "iau" and start["analysis_bundle"] == bundle.manifest_sha256
    increment = ab.read_increment(bundle.increment)
    cfg = nodes[1].cfg.run
    mass = (state.mub2d + state.mup).astype(np.float64)
    added = np.zeros_like(state.thp, dtype=np.float64)
    t = 0.0
    while t < 900.0:
        state.elapsed_seconds = t
        state.rth_t[...] = 0.0
        tendency = iau.fold_step_tendencies(state, cfg, None)
        if tendency is not None:
            tendency.add_to_slow(state)
            added += cfg.dt * state.rth_t / mass[None]
        t += cfg.dt
    # the interior lands whole; the specified ring is excluded like the physics couplers
    np.testing.assert_allclose(added[:, 1:-1, 1:-1], increment["T"][:, 1:-1, 1:-1], rtol=2e-6, atol=1e-7)
    assert forcing.boundary_rows == 1
    assert forcing.receipt()["steps_forced"] == 10 and abs(forcing.applied_fraction - 1.0) < 1e-12
    for minute in range(1, 4):
        worker.step_observer(grid_id=1, model_seconds=60.0 * minute, step_count=minute)
    block = worker.run_report_blocks(model)["analysis_bundle"]
    assert block["iau_forcing"]["applied_fraction"] == pytest.approx(1.0, abs=1e-12)
    assert block["applied_now"]["applied"] is True
    assert block["balance"]["series"]["minutes"] == [1.0, 2.0, 3.0]
    assert block["balance"]["interior_margin_cells"] == 2


def test_with_the_analysis_boundary_the_forcing_leaves_the_boundary_zone(tmp_path, run, no_diagnostics):
    bundle = _bundle(tmp_path, run)
    resolved = door.resolve(_request(bundle, iau_boundary="analysis"), directory=run, outdir=tmp_path / "out")
    state = _host_state(Path(resolved["directory"]) / "wrfinput_d01")
    model, nodes = _tree(state)
    _initialization(resolved["plan"], tmp_path / "out").after_restore(
        model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    forcing = getattr(state, iau.IAU_STATE_ATTRIBUTE)
    assert forcing.boundary_rows == 2               # the stub's spec_bdy_width
    tendency = forcing.fold(state, nodes[1].cfg.run, None)
    rth = tendency.slow["rth_t"]
    assert not rth[:, :2, :].any() and not rth[:, :, -2:].any()


def test_a_window_the_run_left_unfinished_raises(tmp_path, run, no_diagnostics):
    bundle = _bundle(tmp_path, run)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    state = _host_state(Path(resolved["directory"]) / "wrfinput_d01")
    model, nodes = _tree(state)
    worker = _initialization(resolved["plan"], tmp_path / "out")
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0)
    state.elapsed_seconds = 900.0
    with pytest.raises(iau.IauError, match="of the increment applied"):
        worker.run_report_blocks(model)
    with pytest.raises(door.AnalysisDoorRefusal, match="part of the increment never"):
        _initialization(resolved["plan"], tmp_path / "out3").after_restore(
            model=model, nodes=nodes, start_time=VALID, run_seconds=300.0)


def test_a_resume_inside_the_window_rebuilds_the_forcing_and_inserts_nothing(tmp_path, run, no_diagnostics):
    bundle = _bundle(tmp_path, run, mass=80.0)
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out")
    checkpoint = tmp_path / "ckpt.gpuwmrst"
    checkpoint.write_bytes(b"mid-window")
    state = _host_state(Path(resolved["directory"]) / "wrfinput_d01")
    before = state.mup.copy()
    state.elapsed_seconds = 300.0
    model, nodes = _tree(state)
    worker = _initialization(resolved["plan"], tmp_path / "out2")
    worker.after_restore(model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0, restart=checkpoint)
    forcing = getattr(state, iau.IAU_STATE_ATTRIBUTE)
    assert forcing.applied_fraction == pytest.approx(0.5, abs=1e-12)
    assert np.array_equal(state.mup, before)          # the mass went in at t0, before the checkpoint
    assert worker.run_report_blocks(model)["analysis_bundle"]["applied_now"]["applied"] is False
    past = _host_state(Path(resolved["directory"]) / "wrfinput_d01")
    past.elapsed_seconds = 900.0
    model, nodes = _tree(past)
    _initialization(resolved["plan"], tmp_path / "out3").after_restore(
        model=model, nodes=nodes, start_time=VALID, run_seconds=3600.0, restart=checkpoint)
    assert getattr(past, iau.IAU_STATE_ATTRIBUTE, None) is None


def test_a_cycling_restart_applies_at_its_instant_once(tmp_path, run, no_diagnostics):
    bundle = _bundle(tmp_path, run, mass=60.0)
    background = tmp_path / "member-ckpt.gpuwmrst"
    background.write_bytes(b"the member's background at the valid time")
    resolved = door.resolve(_request(bundle, iau="off"), directory=run, outdir=tmp_path / "out",
                            restart=background)
    plan = door.load_plan(resolved["plan"])
    assert plan["start"] == "cycling-restart" and plan["iau"]["mode"] == "oneshot"
    increment = ab.read_increment(bundle.increment)

    def leg(restart):
        state = _host_state(run / "wrfinput_d01")
        state.elapsed_seconds = 3600.0
        model, nodes = _tree(state)
        worker = _initialization(resolved["plan"], tmp_path / "legs")
        worker.after_restore(model=model, nodes=nodes, start_time=datetime(2022, 6, 13, 22),
                             run_seconds=7200.0, restart=restart)
        return state, worker

    state, worker = leg(background)
    expected = (raw_fields(run / "wrfinput_d01")["MU"].astype(np.float64) + increment["MU"]).astype(np.float32)
    assert np.array_equal(state.mup, expected)
    block = worker.run_report_blocks(None)["analysis_bundle"]
    assert block["applied_now"]["applied"] is True
    # the restored state is the background the increment was computed against, field for field
    match = block["background_match"]
    assert match.pop("measured") is True and set(match) == {"U", "V", "W", "PH", "MU", "QVAPOR", "T"}
    assert all(value == 0.0 for value in match.values())
    assert block["balance"]["insertion_jump"]["mu_mean_abs_hpa"] > 0.0
    # the same background checkpoint again (an attempt that died): applied again
    state, _ = leg(background)
    assert np.array_equal(state.mup, expected)
    # the leg's own checkpoint at that instant: the analysis is already in it
    own = tmp_path / "own.gpuwmrst"
    own.write_bytes(b"this leg after the analysis went in")
    earlier = _door_threads()
    state, _ = leg(own)
    assert np.array_equal(state.mup, raw_fields(run / "wrfinput_d01")["MU"])
    # that leg never read the rebuilt background, and its decode of it ended with the act all the same
    assert _door_threads() <= earlier


def test_a_restart_before_the_analysis_time_is_refused(tmp_path, run, no_diagnostics):
    bundle = _bundle(tmp_path, run)
    background = tmp_path / "early.gpuwmrst"
    background.write_bytes(b"x")
    resolved = door.resolve(_request(bundle), directory=run, outdir=tmp_path / "out", restart=background)
    state = _host_state(run / "wrfinput_d01")
    state.elapsed_seconds = 1800.0
    model, nodes = _tree(state)
    earlier = _door_threads()
    with pytest.raises(door.AnalysisDoorRefusal, match="not before it"):
        _initialization(resolved["plan"], tmp_path / "w").after_restore(
            model=model, nodes=nodes, start_time=datetime(2022, 6, 13, 22), run_seconds=7200.0,
            restart=background)
    # the background's decode started beside the construction ended with the refused act: nothing of
    # this leg goes on starting rw_netcdf beside what the process does next
    assert _door_threads() <= earlier


def test_an_increment_the_runs_physics_does_not_carry_is_refused():
    state = SimpleNamespace(thp=np.zeros((2, 2, 2)), qv=np.zeros((2, 2, 2)))
    with pytest.raises(door.AnalysisDoorRefusal, match="QHAIL"):
        door.state_increments({"QHAIL": np.zeros((2, 2, 2))}, state, _cfg())
    assert sorted(door.state_increments({"T": np.zeros((2, 2, 2)), "QVAPOR": np.zeros((2, 2, 2))},
                                        state, _cfg())) == ["qv", "thp"]
