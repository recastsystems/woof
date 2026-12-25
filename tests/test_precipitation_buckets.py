"""A run with ``bucket_mm`` empties RAINC and RAINNC and counts it: every reader of a run total adds that back.

THE BREAKAGE: the readers summed RAINC + RAINNC alone, so where a bucket had been emptied the maps, receipts, ensemble
products and nests lost that rain, the heaviest first. Each case here has cells emptied a different number of times,
and the expected total is written out, not taken from the code under test.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from woof import numerics

MM = 10.0
NY, NX = 6, 7
#: What fell (mm), by cell: 0 to 41 mm grid-scale and 0 to 20.5 mm cumulus rain.
GRID_SCALE = np.arange(NY * NX, dtype=np.float32).reshape(NY, NX)
CUMULUS = GRID_SCALE[::-1] * np.float32(0.5)
TOTAL = GRID_SCALE + CUMULUS


def emptied(total):
    counts = np.floor(total / MM).astype(np.int32)
    return (total - counts * np.float32(MM)).astype(np.float32), counts


@pytest.fixture
def default_numerics(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


@pytest.fixture
def strict_numerics(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: True)


def write_frame(path, *, bucket=True, sized=True):
    netCDF4 = pytest.importorskip("netCDF4")
    ones = np.ones((NY, NX), np.float32)
    planes = {"XLAT": ones * 35 + np.arange(NY, dtype="f4")[:, None] * .03, "LANDMASK": ones,
              "XLONG": ones * -97 + np.arange(NX, dtype="f4")[None] * .03, "T2": ones * 290, "Q2": ones * .008,
              "PSFC": ones * 97000, "U10": ones * 3, "V10": ones * 4}
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        for name, size in (("Time", None), ("DateStrLen", 19), ("bottom_top", 1), ("south_north", NY), ("west_east", NX)):
            d.createDimension(name, size)
        d.setncattr("DX", np.float32(3000.))
        if bucket and sized:
            d.setncattr("BUCKET_MM", np.float32(MM))
        d.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = np.array(list("2026-05-26_06:00:00"), "S1")
        d.createVariable("REFL_10CM", "f4", ("Time", "bottom_top", "south_north", "west_east"))[0] = ones[None]
        for name, total in (("RAINNC", GRID_SCALE), ("RAINC", CUMULUS)):
            amount, counts = emptied(total) if bucket else (total, None)
            planes[name] = amount
            if bucket:
                d.createVariable("I_" + name, "i4", ("Time", "south_north", "west_east"))[0] = counts
        for name, plane in planes.items():
            d.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = plane
    return path


@pytest.fixture
def frame(tmp_path):
    return write_frame(tmp_path / "wrfout_d01_2026-05-26_06_00_00")


# ---- the file says how big a bucket is, and keeps the counter with its amount ----

def test_a_history_names_its_bucket_size_only_when_it_has_buckets():
    from dataclasses import replace
    from woof.io.wrfout import wrf_global_attrs
    from test_restart import _cfg
    grid = SimpleNamespace(truelat1=38.5, truelat2=39.5, stand_lon=-96.5, ref_lat=39.0, ref_lon=-96.5)
    start = datetime(2026, 5, 26)
    plain = wrf_global_attrs(grid, start, run=_cfg())
    assert not {'BUCKET_MM', 'BUCKET_J'} & set(plain)
    with_buckets = wrf_global_attrs(grid, start, run=replace(_cfg(), bucket_mm=MM, bucket_j=1.e9))
    assert with_buckets['BUCKET_MM'] == np.float32(MM) and with_buckets['BUCKET_J'] == np.float32(1.e9)
    assert {k: v for k, v in with_buckets.items() if not k.startswith('BUCKET')}.keys() == plain.keys()


@pytest.mark.parametrize("table", [dict(preset="minimal"), dict(history_vars=("RAINNC", "RAINC")),
                                   dict(preset="full", history_drop=("I_RAINNC",))])
def test_a_selection_that_keeps_an_amount_keeps_its_counter(table):
    from woof.io.history_selection import HistorySelection
    selection = HistorySelection(**table)
    assert {"I_RAINC", "I_RAINNC"} <= set(selection.select(("RAINC", "I_RAINC", "RAINNC", "I_RAINNC")))


def test_a_selection_without_the_amount_drops_its_counter_too():
    from woof.io.history_selection import HistorySelection
    selection = HistorySelection(history_vars=("T2", "RAINNC"))
    assert selection.select(("T2", "RAINC", "I_RAINC", "RAINNC", "I_RAINNC")) == ("T2", "RAINNC", "I_RAINNC")


# ---- readers of a file ----

def read_member(path):
    from woof.verify.ensemble.members import WrfoutMember
    member = WrfoutMember({"id": "a", "path": str(path)})
    return member.fields(member.valid_times()[0])["rain_acc"]


def read_pool(path):
    from woof.verify.ensemble.members import PoolMember
    root = path.parent / "pool"
    root.mkdir()
    (root / "frame.nc").write_bytes(path.read_bytes())
    member = PoolMember({"id": "a", "path": str(root)})
    return member.fields(member.valid_times()[0])["rain_acc"]


def read_observation_scores(path):
    from woof.verify.obs import model_source
    source = object.__new__(model_source.WrfHistorySource)
    source._precipitation_variables = ("RAINNC", "RAINC")
    source.frame_path = lambda valid: path
    return source.precipitation_accumulation("any")


def read_family(path):
    from woof.ensemble.family_products import _read_history
    frame = _read_history(path)
    return frame["rain_total"] + frame["RAINC"]


def read_moving_window(path):
    from woof.moving_downscale import read_window_fields
    got = read_window_fields(path, ("RAINNC", "RAINC"), i0=0, j0=0, ni=NX, nj=NY)
    return (got["RAINNC"] + got["RAINC"]).reshape(NY, NX)


class FakeReader:
    """wrf-rust's two calls the drawing readers make: a stored plane, and the file's path."""
    def getvar(self, file, name, timeidx=0):
        import netCDF4
        with netCDF4.Dataset(file.path) as d:
            return np.asarray(d.variables[name][timeidx])


def read_ensemble_map(path):
    from woof.da.enprod import _extract_precip
    return _extract_precip(FakeReader(), SimpleNamespace(path=str(path)), 0)


def read_gate_score(path):
    import ast, pathlib
    import netCDF4
    text = (pathlib.Path(__file__).parents[1] / "tools/wrf480_gate/score_obs.py").read_text(encoding="utf-8")
    body = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == "run_total"]
    names = {"np": np}
    exec(compile(ast.Module(body, []), "score_obs", "exec"), names)
    with netCDF4.Dataset(path) as d:
        return names["run_total"](d)


READERS = [read_member, read_pool, read_observation_scores, read_family, read_moving_window, read_ensemble_map,
           read_gate_score]


@pytest.mark.parametrize("read", READERS, ids=lambda f: f.__name__)
def test_every_file_reader_adds_the_emptied_buckets_back(frame, read):
    np.testing.assert_allclose(read(frame), TOTAL, atol=1e-5)


@pytest.mark.parametrize("read", READERS, ids=lambda f: f.__name__)
def test_a_run_without_buckets_reads_as_before(tmp_path, read):
    path = write_frame(tmp_path / "wrfout_d01_2026-05-26_06_00_00", bucket=False)
    np.testing.assert_array_equal(read(path), TOTAL)


@pytest.mark.parametrize("read", READERS, ids=lambda f: f.__name__)
def test_an_emptied_bucket_of_unknown_size_is_refused(tmp_path, read):
    path = write_frame(tmp_path / "wrfout_d01_2026-05-26_06_00_00", sized=False)
    with pytest.raises((ValueError, SystemExit), match="BUCKET_MM"):
        read(path)


# ---- readers of a live state ----

def live_state():
    (grid_scale, n), (cumulus, m) = emptied(GRID_SCALE), emptied(CUMULUS)
    scratch = {"mp_rainnc": grid_scale, "cu_rainc": cumulus, "i_rainnc": n, "i_rainc": m}
    physics = SimpleNamespace(rainc=cumulus, microphysics=SimpleNamespace(rainnc=grid_scale), fields={})
    return SimpleNamespace(_bucket_mm=MM, _scratch=scratch, existing_scratch=scratch.get, physics=physics)


def test_the_ensemble_launcher_and_its_counters_take_the_run_total():
    from woof.ensemble.mass_launcher import ThinCapture as Capture
    from woof.ensemble import output_counters
    state = live_state()
    np.testing.assert_allclose(Capture.rain(state), TOTAL, atol=1e-5)
    cfg = SimpleNamespace(ny=NY, nx=NX, mp_physics=8, cu_physics=1, bucket_mm=MM)
    fields, zero, reason = output_counters._resident_counters(state, cfg)
    assert reason is None and zero == {"RAINSH"}
    np.testing.assert_allclose(fields["RAINNC"] + fields["RAINC"], TOTAL, atol=1e-5)
    store = {"scratch/" + name: value for name, value in state._scratch.items()}
    fields, _, reason = output_counters._started_store_counters(store, cfg)
    assert reason is None
    np.testing.assert_allclose(fields["RAINNC"] + fields["RAINC"], TOTAL, atol=1e-5)
    fields, _, reason = output_counters._streamed_counters(SimpleNamespace(store=store), cfg)
    assert reason is None
    np.testing.assert_allclose(fields["RAINNC"] + fields["RAINC"], TOTAL, atol=1e-5)


def test_a_resident_members_point_store_takes_the_run_total(monkeypatch):
    # The member's column frame is cut from the state's own history frame and keeps no counter.
    from woof import live_columns
    from woof.io import wrfout
    state = live_state()
    grid = {name: np.ones((2, NY, NX), np.float32) for name in live_columns.SOUNDING_FIELDS}
    monkeypatch.setattr(wrfout, "state_frame", lambda *a, **k: {
        **grid, "RAINC": state._scratch["cu_rainc"], "RAINNC": state._scratch["mp_rainnc"][None]})
    frame = live_columns.sounding_frame(state=state)
    np.testing.assert_allclose(frame["RAINNC"] + frame["RAINC"], TOTAL, atol=1e-5)
    del state._bucket_mm
    frame = live_columns.sounding_frame(state=state)
    assert np.array_equal(frame["RAINC"], state._scratch["cu_rainc"])


def test_ranked_streams_bring_the_counters_home_with_the_amounts():
    from woof.ensemble import output_counters
    store = {"scratch/" + name: value for name, value in live_state()._scratch.items()}
    asked = []
    run = SimpleNamespace(ranked=True, raw_store=store, download=asked.extend, pending_downloads=lambda: (),
                          wait_downloads=lambda named: None)
    cfg = SimpleNamespace(ny=NY, nx=NX, mp_physics=8, cu_physics=1, bucket_mm=MM)
    fields, _, reason = output_counters._streamed_counters(SimpleNamespace(_run=run), cfg)
    assert reason is None and set(asked) == set(store)
    np.testing.assert_allclose(fields["RAINNC"] + fields["RAINC"], TOTAL, atol=1e-5)


def test_a_catchment_never_sees_an_emptied_bucket_as_negative_rain():
    from woof.hydro.forcing import _run_totals
    state = live_state()
    totals, refresh = _run_totals(state, state.physics, (state.physics.rainc, state.physics.microphysics.rainnc))
    np.testing.assert_allclose(totals[0] + totals[1], TOTAL, atol=1e-5)
    # The next hour empties one more bucket in every cell and 0.5 mm falls.
    state.physics.microphysics.rainnc += np.float32(0.5 - MM)
    state._scratch["i_rainnc"] += 1
    refresh()
    np.testing.assert_allclose(totals[0] + totals[1], TOTAL + 0.5, atol=1e-5)
    del state._bucket_mm
    same = (state.physics.rainc,)
    assert _run_totals(state, state.physics, same) == (same, None)


def test_physics_sums_the_run_total_and_strict_numerics_wrfs_amount(monkeypatch):
    from woof.core import bucket_totals
    state = live_state()
    amount = state.physics.microphysics.rainnc
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    np.testing.assert_allclose(bucket_totals.physics_total(state, "rainnc", amount), GRID_SCALE, atol=1e-5)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert bucket_totals.physics_total(state, "rainnc", amount) is amount


# ---- nests ----

def nest_run(**keys):
    return SimpleNamespace(bucket_mm=MM, spec_zone=1, nest_accumulation_archive=True, **keys)


def test_a_moved_nest_keeps_what_it_had_emptied(default_numerics):
    from woof.core import bucket_totals, nest_accumulation
    from woof.core.nest_relocation import Placement, plan_relocation
    from woof.core.physics_continuation import shift_continuation
    total = np.arange(144, dtype=np.float32).reshape(12, 12)
    amount, counts = emptied(total)
    child = SimpleNamespace(run=nest_run())

    def move(captured, archive, start, end):
        plan = plan_relocation(placement_from=Placement(2, start, 10), placement_to=Placement(2, end, 10),
                               parent_grid_ratio=3, child_nx=12, child_ny=12)
        captured = bucket_totals.fold(captured, child.run)
        archive, strip, _ = nest_accumulation.relocate(archive, captured, plan, 1, None, child)
        return shift_continuation(captured, plan, strip=strip, ring=1), archive

    there, archive = move({"mp_rainnc": amount, "i_rainnc": counts}, {}, 10, 12)
    back, _ = move(there, archive, 12, 10)
    np.testing.assert_allclose((back["mp_rainnc"] + MM * back["i_rainnc"])[1:-1, 1:-1], total[1:-1, 1:-1], atol=1e-4)
    # The captured arrays themselves are left as they were.
    np.testing.assert_array_equal(counts, np.floor(total / MM))


def test_new_ground_takes_the_parents_whole_total(default_numerics):
    from woof.core.physics_continuation import parent_strip_accumulations
    total = np.full((20, 20), 34.0, np.float32)
    amount, counts = emptied(total)
    scratch = {"mp_rainnc": amount, "i_rainnc": counts}
    parent = SimpleNamespace(state=SimpleNamespace(existing_scratch=scratch.get),
                             cfg=SimpleNamespace(run=nest_run(nx=20, ny=20)))
    child = SimpleNamespace(run=nest_run(nx=12, ny=12), parent_grid_ratio=3, i_parent_start=5, j_parent_start=5)
    strip, _ = parent_strip_accumulations(parent, child, ("mp_rainnc",))
    np.testing.assert_allclose(strip["mp_rainnc"], 34.0, atol=1e-4)


def test_a_moves_replaced_rain_is_counted_in_whole_totals():
    from woof.core.nest_rain_relocation import _rain_totals
    jj, ii = np.array([5, 4, 0]), np.array([6, 1, 0])
    picked = _rain_totals(live_state(), jj, ii)
    np.testing.assert_allclose(picked["rainnc"], GRID_SCALE[jj, ii], atol=1e-5)
    np.testing.assert_allclose(picked["rainc"], CUMULUS[jj, ii], atol=1e-5)
