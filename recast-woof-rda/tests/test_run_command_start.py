"""What `woof rda run --engine 4dvar` checks before it analyses, and what its receipt says. No card needed."""
import datetime as dt
import json

import netCDF4 as nc
import numpy as np
import pytest

from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import MissingDataError, RefusedInputError

T0 = dt.datetime(2026, 8, 20, 17, 15, tzinfo=dt.timezone.utc)


def _state(path, stamp):
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list(stamp.ljust(64)), dtype="S1")
    return path


def _mesh_receipt(tmp_path, start_stamp):
    (tmp_path / "lbc").mkdir()
    for name in ("grid.nc", "static.nc"):
        (tmp_path / name).write_bytes(b"x")
    init = _state(tmp_path / "init.nc", start_stamp)
    rec = tmp_path / "mesh_receipt.json"
    rec.write_text(json.dumps({"mesh_row": "q3.test", "grid_nc": str(tmp_path / "grid.nc"), "static_nc": str(tmp_path / "static.nc"),
                               "init_nc": str(init), "lbc_dir": str(tmp_path / "lbc")}), encoding="utf-8")
    return rec, init


def _route(rec, **kw):
    return R.resolve_init_routing(background="hrrr", mesh_receipt_path=rec, t0_dt=T0, window_minutes=15, **kw)


def test_an_old_start_file_is_not_taken_for_the_forecast(tmp_path):
    rec, _ = _mesh_receipt(tmp_path, "2026-08-20_16:00:00")
    with pytest.raises(RefusedInputError) as e:
        _route(rec)
    assert "XTIME MISMATCH" in str(e.value) and "--ctrl-dir" in str(e.value)


def test_a_start_file_of_the_right_minute_passes(tmp_path):
    rec, init = _mesh_receipt(tmp_path, "2026-08-20_17:00:00")
    end = _state(tmp_path / "history.2026-08-20_17.15.00.nc", "2026-08-20_17:15:00")
    assert _route(rec, bg_end_nc=end)["bg_beg_nc"] == init
    ctrl = tmp_path / "ctrl"
    ctrl.mkdir()
    for hhmm in ("17.00", "17.15"):
        _state(ctrl / f"history.2026-08-20_{hhmm}.00.nc", f"2026-08-20_{hhmm.replace('.', ':')}:00")
    assert _route(rec, ctrl_dir=ctrl)["bg_end_nc"].parent == ctrl


def test_a_window_without_any_report_stops(tmp_path):
    none = [None] * 4
    args = dict(o_cfg={}, aux_obs_root=None, obs_dir=tmp_path, t_beg_dt=T0 - dt.timedelta(minutes=15), t0_dt=T0)
    with pytest.raises(MissingDataError, match="NO REPORTS for 2026-08-20 17:00 to 2026-08-20 17:15 UTC"):
        R.refuse_without_reports(none, none, {"sfc_slots": none, "upper_s1": none, "upper_s2": none, "glm_slots": none}, **args)
    for z, vr, aux in (([None, 1], none, {}), (none, [1], {}), (none, none, {"sfc_slots": [1]}), (none, none, {"upper_s2": [1]}),
                       (none, none, {"glm_slots": [1]})):
        R.refuse_without_reports(z, vr, aux, **args)
    with pytest.raises(MissingDataError):       # lightning the recipe leaves out is no report
        R.refuse_without_reports(none, none, {"glm_slots": [1]}, **{**args, "o_cfg": {"goes_glm_lightning": False}})


def test_a_time_without_a_zone_is_utc(monkeypatch):
    import time
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        assert R._parse_iso_utc("2026-08-20T17:15:00") == R._parse_iso_utc("2026-08-20T17:15:00Z") == T0
    finally:
        monkeypatch.undo()
        time.tzset()


def test_the_forecast_runs_with_the_recipes_sound_steps(tmp_path, monkeypatch):
    """With none named, the hrrrv5 suite's table gave the 3 km mesh 2 where the analysis window had 4."""
    asked = []
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **kw: asked.append(cmd) or type("P", (), {"returncode": 0, "stderr": ""})())
    R.run_gpuwm_hex_forecast(gpu_id=0, mesh_row="q3.test", grid_nc=tmp_path / "g.nc", static_nc=tmp_path / "s.nc", init_nc=tmp_path / "i.nc",
                             lbc_dir=tmp_path, start_time_mpas="2026-12-06_19:00:00", hours=3.0, out_dir=tmp_path / "fc", n_acoustic_sub_steps=4)
    at = asked[0].index("--acoustic-substeps")
    assert asked[0][at + 1] == "4"
    assert 'n_acoustic_sub_steps=int(m_cfg["n_acoustic_sub_steps"])' in open(R.__file__).read()        # and the cycle passes its own


def test_the_receipt_tells_two_programs_apart(tmp_path, monkeypatch):
    """Two runs of one recipe with two sources left the same receipt."""
    import shutil
    import woof_rda

    first = R.program_of_this_run()
    assert first["woof_rda_version"] == woof_rda.__version__ and first["woof_version"]
    assert first == R.program_of_this_run()
    copy = tmp_path / "woof_rda"
    shutil.copytree(R.Path(woof_rda.__file__).parent / "engines" / "fourdvar", copy / "engines" / "fourdvar")
    (copy / "__init__.py").write_text("")
    monkeypatch.setattr(woof_rda, "__file__", str(copy / "__init__.py"))
    before = R.program_of_this_run()["woof_rda_files_sha256"]
    runner = copy / "engines" / "fourdvar" / "runner.py"
    runner.write_text(runner.read_text().replace("25.0", "35.0", 1) + "\n# 35 dBZ\n")
    assert R.program_of_this_run()["woof_rda_files_sha256"] != before
    for name in ("runner.py", "distributed_4dvar.py"):
        assert "program = program_of_this_run()" in (R.Path(R.__file__).parent / name).read_text(), name
