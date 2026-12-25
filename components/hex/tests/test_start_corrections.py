"""The repairs of the start and edge programs' own text (woof.hex.start_corrections): asked for by name in a plain start,
left out where the original is wanted, and never dropped without a word by a program from before them."""
import argparse
import json

import pytest

from woof.hex import numerics, start_corrections as sc
from woof.hex.lbc_producer import boundary_hydrometeors, lbc_physics_mode
from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs

COLUMN = ["ground_pressure", "level_humidity", "ground_air"]
EDGES = [*COLUMN, "ice_number"]
MPAS = [*COLUMN, "level_updraught", "lake_ice_share", "ice_number"]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.delenv(sc.ENV, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def _program(folder, text):
    path = folder / "program"
    path.write_text(f"#!/bin/sh\ncat <<'END'\n{text}\nEND\n")
    path.chmod(0o755)
    return path


def _receipt(init, applied):
    (init.parent / (init.name + ".provenance.json")).write_text(json.dumps({sc.RECEIPT: {"applied": applied}}))


def test_a_plain_start_asks_for_every_repair_and_the_proof_modes_for_none(monkeypatch):
    assert sc.wanted() == MPAS and sc.wanted(producer=True) == [*MPAS[:-1], "tempo_graupel", "ice_number"]
    assert sc.environment("correct") == {} == sc.environment(None)
    assert sc.environment("exact") == {sc.ENV: "none"}
    monkeypatch.setenv(sc.ENV, "none")
    assert sc.wanted(producer=True) == [] and "exact mode" in sc.record([], [])["reason"]
    monkeypatch.setenv(sc.ENV, "level_updraught, ground_air")
    assert sc.wanted() == ["ground_air", "level_updraught"] and sc.environment("exact") == {}
    monkeypatch.setenv(sc.ENV, "updraught")
    with pytest.raises(ValueError, match="names updraught; it is all, none or some of ground_pressure"):
        sc.wanted()
    monkeypatch.setenv(sc.ENV, "all")
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert sc.wanted(producer=True) == []


def test_the_edges_take_what_the_start_beside_them_took(tmp_path, monkeypatch):
    """An edge with the source's own ground pressure beside a start without it: a step of 0.7 hPa at the rim."""
    init = tmp_path / "init.nc"
    assert sc.wanted_at_the_edges(init) == EDGES
    for applied, edges in ((MPAS, EDGES), (["ground_pressure", "level_updraught"], ["ground_pressure"]), ([], [])):
        _receipt(init, applied)
        assert sc.wanted_at_the_edges(init) == edges
    # A start from before the repairs has no such line.
    (tmp_path / "init.nc.provenance.json").write_text("{}")
    assert sc.wanted_at_the_edges(init) == []
    monkeypatch.setenv(sc.ENV, "none")
    _receipt(init, MPAS)
    assert sc.wanted_at_the_edges(init) == []


def test_the_command_line_programs_get_the_names_they_know(tmp_path, capfd):
    """Both pass over a word they do not know, so an older one would leave the repair out without a sign."""
    now = _program(tmp_path, f"rw_mpas_init ... [{sc.FLAG} NAME,NAME]  names: {', '.join(sc.CORRECTIONS)}")
    assert sc.for_program(now, MPAS) == ([sc.FLAG, ",".join(MPAS)], MPAS)
    assert capfd.readouterr().err == "" and sc.for_program(now, []) == ([], [])
    before = _program(tmp_path, "rw_mpas_init ... [--virtual-factor F]")
    assert sc.for_program(before, ["level_updraught"]) == ([], [])
    said = capfd.readouterr().err
    assert "from before 1 repair of the start" in said and "the wrong sign" in said and "woof fetch-bridges" in said
    line = sc.record(["level_updraught"], [])
    assert line == {"applied": [], "missing": {"level_updraught": sc.CORRECTIONS["level_updraught"].without}}


def test_the_edge_program_is_told_and_its_record_says_so(tmp_path):
    grid = tmp_path / "init.nc"
    _receipt(grid, ["ground_pressure", "level_humidity", "lake_ice_share"])
    asked = boundary_hydrometeors(argparse.Namespace(first_guess_hydrometeors="yes"), grid)
    assert asked[sc.RECEIPT] == ["ground_pressure", "level_humidity"]
    program = _program(tmp_path, "rw_mpas_lbc ... [--physics-mode exact|correct] [--first-guess-hydrometeors yes|no] "
                                 "[--column-cloud yes|no] [--condensate-load yes|no] "
                                 f"[{sc.FLAG} NAME,NAME] names: {', '.join(COLUMN)}")
    argv, record = lbc_physics_mode(program, "correct", asked)
    assert argv[-2:] == [sc.FLAG, "ground_pressure,level_humidity"]
    assert record[sc.RECEIPT] == ["ground_pressure", "level_humidity"]
    assert lbc_physics_mode(program, "exact", asked) == (["--physics-mode", "exact"], None)


def _case9(tmp_path, row=None, **kwargs):
    row = row or cs.producer_for_suite("hrrrv5")[1]
    return cs.case9_jobs(row, init=tmp_path / "init.nc", start_time="2023-07-08_12:00:00",
                         intervals=[("2023-07-08_13:00:00", tmp_path / "m13")], nfglevels=34, out_dir=tmp_path,
                         carrier=tmp_path / "c.nc", aerosols=tmp_path / "q", hydrometeors="no", condensate_load=False,
                         **kwargs)


def test_the_producer_s_jobs_name_the_repairs_and_an_older_worker_loses_them_by_name(tmp_path, monkeypatch, capfd):
    _receipt(tmp_path / "init.nc", MPAS)
    case9 = _case9(tmp_path)[1]
    assert case9["config"]["corrections"] == dict.fromkeys(EDGES, True)
    assert "corrections" not in _case9(tmp_path, start_repairs=["level_updraught"])[1]["config"]
    # NOAA's own recipe is the fork's case 9.
    hexs = cs.producer_for_suite("hrrrv5")[1]
    assert "corrections" not in _case9(tmp_path, dict(hexs, lbc=dict(hexs["lbc"], absent_numbers="zero")))[1]["config"]

    jobs = [{"stage": "prepare", "config": {}},
            {"stage": "case7", "config": {"a": 1, "corrections": dict.fromkeys(sc.CORRECTIONS, True)}}]
    known = _program(tmp_path, json.dumps({"corrections": list(sc.CORRECTIONS)}))
    assert cs.switches_worker_takes(known, jobs) == jobs and capfd.readouterr().err == ""
    some = _program(tmp_path, json.dumps({"corrections": ["ground_pressure"]}))
    taken = cs.switches_worker_takes(some, jobs)
    assert taken[1]["config"] == {"a": 1, "corrections": {"ground_pressure": True}}
    assert "from before 6 repairs" in capfd.readouterr().err
    # A program that refuses a word it does not know gets none.
    before = _program(tmp_path, json.dumps({"lbc_series": True}))
    taken = cs.switches_worker_takes(before, jobs)
    assert taken[1]["config"] == {"a": 1}
    line = cs._start_repairs(jobs, taken)
    assert line["applied"] == [] and list(line["missing"]) == list(sc.CORRECTIONS)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert "corrections" not in _case9(tmp_path)[1]["config"]


def test_a_start_made_again_keeps_the_repairs_it_had(tmp_path, monkeypatch):
    """Its edge files were made to fit it; one from before the repairs is made again without them."""
    from woof.hex import start_again
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def run(command, **kwargs):
        seen.append(kwargs["env"][sc.ENV])
        out = tmp_path / "init.nc"
        out.write_bytes(b"")
        (tmp_path / "init.nc.provenance.json").write_text("{}")
        return Done()

    monkeypatch.setattr(start_again.subprocess, "run", run)
    for record in ({}, {sc.RECEIPT: {"applied": COLUMN}}, {sc.RECEIPT: {"applied": []}}):
        start_again.make(record, [], tmp_path, start_time="2026-12-23_00:00:00")
    assert seen == ["none", ",".join(COLUMN), "none"]
