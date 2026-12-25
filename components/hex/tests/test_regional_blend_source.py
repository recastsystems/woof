# SPDX-License-Identifier: Apache-2.0
"""The regional door takes a blend row (--source hrrr-gfs): it runs the blend's outside row for the start, the met and
the boundaries, and blends the inside source over that start at the init stage (0.6.2)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import cli, regional_door as rd


def test_the_blend_row_names_an_outside_row_the_region_can_run():
    _, blend = rd.resolve_regional_source("hrrr-gfs")
    assert blend.get("blend") and "first_guess" not in blend
    _, outside = rd.resolve_regional_source(blend["blend"]["outside"])
    assert outside["first_guess"]["nfglevels"]


def _value(tmp_path):
    return {"blend_source": "hrrr-gfs", "cycle": "2024-05-21T12", "lead_hours": 0, "source": {"id": "gfs-rrfs"},
            "_cull": {"grid": str(tmp_path / "cull.grid.nc"), "static": str(tmp_path / "cull.static.nc")}}


def test_the_blend_takes_the_outside_start_and_replaces_it(tmp_path, monkeypatch):
    init = tmp_path / "init" / "init.nc"
    init.parent.mkdir()
    init.write_text("gfs")
    seen = []

    def cli(argv, status):
        seen.append(argv)
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True)
        (out / "init.nc").write_text("blended over " + Path(argv[argv.index("--outside-init") + 1]).read_text())
        return 0

    monkeypatch.setattr(rd, "_cli", cli)
    monkeypatch.setattr(rd, "_generated", lambda value: {"cull": value["_cull"]})
    status = SimpleNamespace(note=lambda text: None)
    args = SimpleNamespace(workers=4, geog=tmp_path / "geog")
    out = rd._blend_over_init(args, _value(tmp_path), status, init, ["--physics-suite", "hrrrv5"])
    assert out["returncode"] == 0 and init.read_text() == "blended over gfs"
    assert (init.parent / "init.outside.nc").read_text() == "gfs"
    argv = seen[0]
    assert argv[:3] == ["init-source", "--source", "hrrr-gfs"]
    assert argv[argv.index("--physics-suite") + 1] == "hrrrv5" and "--geog" in argv
    assert argv[argv.index("--outside-init") + 1] == str(init.parent / "init.outside.nc")


def test_a_failed_blend_leaves_no_start_a_rerun_would_reuse(tmp_path, monkeypatch):
    init = tmp_path / "init" / "init.nc"
    init.parent.mkdir()
    init.write_text("gfs")
    monkeypatch.setattr(rd, "_cli", lambda argv, status: 2)
    monkeypatch.setattr(rd, "_generated", lambda value: {"cull": value["_cull"]})
    with pytest.raises(rd.RegionalRefusal, match="blend"):
        rd._blend_over_init(SimpleNamespace(workers=4, geog=None), _value(tmp_path),
                            SimpleNamespace(note=lambda text: None), init, [])
    assert not init.exists() and not (init.parent / "init.outside.nc").exists()
    assert (init.parent / "init.outside-unblended.nc").read_text() == "gfs"


@pytest.mark.parametrize("suite, named", [("rrfs_v2_dev", False), (None, False), ("hrrrv5", True)])
def test_a_named_geography_reaches_the_blend_only_when_its_init_reads_it(tmp_path, suite, named):
    """`country --source hrrr-gfs --geog DIR` on rrfs_v2_dev stopped at the blend: init-source refuses a geography that
    its init does not read, and the region doors named it for every suite."""
    from argparse import Namespace
    from woof.hex.init_sources import producer_geog_flags
    from woof.hex.regional_door import blend_over_start
    start = tmp_path / "mesh.init.nc"
    start.write_bytes(b"outside")
    seen = []

    def run(argv):
        seen.append(argv)
        word = lambda flag: argv[argv.index(flag) + 1] if flag in argv else None
        producer_geog_flags(Namespace(geog=word("--geog"), physics_suite=word("--physics-suite")))   # refuses by name
        out = Path(word("--out-dir"))
        out.mkdir()
        (out / "init.nc").write_bytes(b"blended")
        return 0

    blend_over_start("hrrr-gfs", "gfs", cycle="2026-12-22T06", lead=0, grid=tmp_path / "g.nc", static=tmp_path / "s.nc",
                     init=start, out_dir=tmp_path / "blend", run=run, note=lambda *a, **k: None, geog=tmp_path, suite=suite)
    assert ("--geog" in seen[0]) is named
    assert start.read_bytes() == b"blended"


@pytest.mark.parametrize("commands, suite", [
    ({"init": ["init-source", "--source", "gfs"]}, None),
    ({"init": ["init-source", "--source", "gfs", "--physics-suite", "rrfs_v2_dev"]}, "rrfs_v2_dev"),
    ({"init": ["init-source"], "producer_init": ["init", "--physics-suite", "hrrrv5"]}, "hrrrv5")])
def test_a_country_blend_names_the_suite_its_outside_start_was_made_for(tmp_path, monkeypatch, commands, suite):
    """`country --source hrrr-gfs` on rrfs_v2_dev: the GFS start had RUC's nine soil levels, HRRR's half Noah's four."""
    from woof.hex import country_door
    seen = {}
    monkeypatch.setattr(rd, "blend_over_start", lambda *a, **k: seen.update(k))
    args = SimpleNamespace(work_dir=tmp_path, cycle="2026-12-22T06", lead_hours=0, endpoint_workers=1, geog=None)
    value = {"blend": {"source": "hrrr-gfs", "member": None, "outside_member": None}, "row": {"init_source": "gfs"},
             "paths": {"init": str(tmp_path / "mesh.init.nc")}, "commands": commands}
    country_door._blend_start(args, value, SimpleNamespace(note=lambda *a, **k: None))
    assert seen["suite"] == suite


def _plan(tmp_path, *words):
    from woof.hex.cli import build_parser
    return rd.plan(build_parser().parse_args(["regional", "--work-dir", str(tmp_path / "run"), "--fine-dx-m", "3000", "--point",
                                              "41.6,-93.6", "--radius-km", "200", "--hours", "2", *words]))


@pytest.mark.parametrize("words, outside", [
    (("hrrr-gfs",), "gfs-rrfs"), (("hrrr-gefs", "--member", "5"), "gefs"), (("hrrr-gfs", "--boundary-source", "gfs-rrfs"), "gfs-rrfs")])
def test_the_outside_half_starts_from_the_boundary_cycle(tmp_path, monkeypatch, words, outside):
    """The breakage: HRRR 21Z inside GEFS 18Z was planned, then the start asked GEFS for a 21Z run (HTTP 404)."""
    value = _plan(tmp_path, "--source", *words, "--cycle", "2026-12-22T21", "--boundary-cycle", "2026-12-22T18")
    assert (value["source"]["id"], value["cycle"], value["lead_hours"]) == (outside, "2026-12-22T18", 3)
    assert value["start_time"] == "2026-12-22_21:00:00"
    assert (value["boundary_cycle"], value["boundary_lead_hours"], value["split_boundary"]) == ("2026-12-22T18", 3, False)
    seen = {}
    monkeypatch.setattr(rd, "blend_over_start", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(rd, "_generated", lambda value: {"cull": {"grid": "g", "static": "s"}})
    rd._blend_over_init(SimpleNamespace(workers=1, geog=None), value, SimpleNamespace(note=None), tmp_path / "init.nc", [])
    assert (seen["cycle"], seen["lead"]) == ("2026-12-22T21", 0)      # HRRR's own hour


def test_a_blend_at_its_outside_sources_own_hour_is_planned_as_before(tmp_path):
    value = _plan(tmp_path, "--source", "hrrr-gfs", "--cycle", "2026-12-22T18")
    assert (value["cycle"], value["lead_hours"]) == ("2026-12-22T18", 0) and "blend_cycle" not in value


@pytest.mark.parametrize("extra", [(), ("--boundary-source", "ifs", "--boundary-cycle", "2026-12-22T18")])
def test_an_hour_the_outside_source_does_not_run_is_refused_in_the_plan(tmp_path, extra):
    with pytest.raises(rd.RegionalRefusal, match="no 2026-12-22T21 run.*--boundary-cycle 2026-12-22T18"):
        _plan(tmp_path, "--source", "hrrr-gfs", "--cycle", "2026-12-22T21", *extra)


def test_a_boundary_cycle_after_the_start_is_refused_for_the_outside_half(tmp_path):
    with pytest.raises(rd.RegionalRefusal, match="later than the run's start"):
        _plan(tmp_path, "--source", "hrrr-gfs", "--cycle", "2026-12-22T15", "--boundary-cycle", "2026-12-22T18")


@pytest.mark.parametrize("words, outside", [(("hrrr-gfs", "--members", "1-4"), "gfs-rrfs"),
                                            (("hrrr-gefs", "--members", "1-3"), "gefs"),
                                            (("hrrr-gfs", "--members", "1-2", "--lagged", "0,1"), "gfs-rrfs")])
def test_an_ensemble_of_a_blend_starts_between_the_outside_source_s_runs(tmp_path, monkeypatch, words, outside):
    """The members' plans, 0.7.15 against the repair: refused as "--boundary-cycle does not apply to --members"."""
    from woof.hex import regional_ensemble as re_
    monkeypatch.setattr(rd, "admit_boundary_cycle", lambda row, cycle: None)
    parser = cli.build_parser()
    argv = ["regional", "--point", "39.0,-97.5", "--source", *words, "--cycle", "2026-12-22T21", "--boundary-cycle",
            "2026-12-22T18", "--hours", "6", "--work-dir", str(tmp_path / "run")]
    args = parser.parse_args(argv)
    _start, requests = re_.member_requests(args, tmp_path / "run")
    assert len(requests) >= 3 and all(r["boundary_cycle"] == "2026-12-22T18" and "refused" not in r for r in requests)
    for request in requests:
        words_of = re_.member_argv(args, request, ["--point", "39.0,-97.5", "--hours", "6"], parser)
        assert "--boundary-cycle=2026-12-22T18" in words_of
        value = rd.plan(parser.parse_args(words_of))
        assert value["boundary_cycle"] == "2026-12-22T18" and value["boundary_lead_hours"] == 3
        assert value["source"]["id"] == outside and value["member"] == request["member"]
    if outside == "gefs":
        assert [r["member"] for r in requests] == [1, 2, 3]


def test_an_ensemble_of_one_source_still_reads_its_own_edges(tmp_path):
    from woof.hex import regional_ensemble as re_
    args = cli.build_parser().parse_args(["regional", "--point", "39.0,-97.5", "--source", "gefs", "--members", "3", "--cycle",
                                          "2026-12-22T18", "--boundary-cycle", "2026-12-22T12", "--work-dir", str(tmp_path)])
    with pytest.raises(re_.RegionalEnsembleRefusal, match="--boundary-cycle does not apply"):
        re_.member_requests(args, tmp_path)
