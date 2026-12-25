"""A REFS member start (the rrfs-ens row): the row, the door's member and start-lead words, the packaged road's fetch
and compose of one member at any lead, and the refusals, before any download or mesh.

THE BREAKAGE THESE PREVENT: hex could start from the deterministic RRFS but not from NOAA's five REFS members; the
packaged road passed no member (a REFS fetch took m001 whatever was asked), reused a fetch whatever member it held,
read every series from lead 0 and refused --lead-hours, so neither a member nor a time-lagged start could be run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import packaged_intermediate as packaged
from woof.hex import regional_door as door
from woof.hex.cli import build_parser
from woof.hex.hrrr_intermediate import IntermediateRefusal
from woof.hex.init_sources import InitSourceRefusal, load_table, resolve_source

POINT = "41.5,-75.0"


@pytest.fixture
def engine_ok(monkeypatch):
    """The installed engine counts as 3.0.13 (the member compose's minimum) for planning."""
    import woof
    monkeypatch.setattr(woof, "__version__", "3.0.13", raising=False)


def _plan(tmp_path, *extra):
    args = build_parser().parse_args(["regional", "--point", POINT, "--radius-km", "220", "--fine-dx-m", "3000",
                                      "--background-km", "96", "--work-dir", str(tmp_path / "run"), *extra])
    return args, door.plan(args)


def _rows():
    return {row["id"]: row for row in load_table()["sources"]}


def test_the_row_is_the_contract_row():
    rows = _rows()
    refs, rrfs = rows["rrfs-ens"], rows["rrfs"]
    ids = [row["id"] for row in load_table()["sources"]]
    assert ids[ids.index("rrfs") + 1] == "rrfs-ens"
    for alias in ("refs", "refs-member", "rrfsens", "REFS"):
        assert resolve_source(load_table(), alias, coverage="limited_area")["id"] == "rrfs-ens"
    assert refs["label"] == "REFS" and refs["engine_source_id"] == "rrfs-ens" and refs["role"] == "ensemble"
    assert refs["coverage_window"] == rrfs["coverage_window"] and refs["grid"] == rrfs["grid"]
    assert refs["members"] == {"perturbed": {"first": 1, "last": 5, "tag": "m{member:03d}"}}
    assert refs["intermediate"]["engine_minimum"] == "3.0.13" and "profile" not in refs["intermediate"]
    assert refs["intermediate"]["condensate"] == {"source": None,
                                                  "companion": "rrfs-ens-member-companion-condensate-grib2-v1"}
    assert refs["cycles"]["first"] == "2026-09-09T12" and refs["posting"]["cycle_hours"] == [0, 6, 12, 18]
    assert refs["boundaries"] == {"default": "rrfs-ens",
                                  "selectable": ["rrfs-ens", "rrfs", "gfs", "gefs", "ifs-ens", "aifs-ens"]}
    assert refs["first_guess"] == {"nfglevels": 29, "nfgsoillevels": 4, "use_spechumd": "yes"}
    assert any("250 hPa" in line for line in refs["limits"]) and any("dry" in line for line in refs["limits"])
    assert rrfs["posting"]["cycle_hours"] == [0, 3, 6, 9, 12, 15, 18, 21]
    # A member start fetches the member and its companion (the deterministic RRFS of the same cycle and lead), so the
    # cycle is posted for the row only when both are: at 00/12Z the companion posts 5-8 min after the members.
    assert refs["posting"]["lag_minutes"] >= rrfs["posting"]["lag_minutes"]
    hrrr = rows["hrrr"]["forecast"]
    assert hrrr["max_hours"] == 48 and hrrr["ladders"][0] == {"cycle_hours": [0, 6, 12, 18], "steps": [[48, 1]]}


def test_one_member_with_its_own_boundaries(tmp_path, engine_ok):
    for token in ("m003", "3", "003", "M3"):
        _, value = _plan(tmp_path, "--source", "refs", "--member", token, "--cycle", "2026-12-07T00", "--hours", "6")
        assert value["member"] == 3 and value["member_rows"] == ["rrfs-ens"]
    assert value["source"]["id"] == "rrfs-ens" and value["boundary_source"]["id"] == "rrfs-ens"
    assert not value["split_boundary"] and value["boundary_interval_hours"] == 1
    assert value["start_time"] == "2026-12-07_00:00:00" and value["paths"]["lbc_met"] == value["paths"]["met"]
    assert door._series_hours(value) == (0, 6)
    assert door._series_words(value) == ["--member", "3"]
    assert "start_condensate" not in value and "source_cache" not in value


def test_a_time_lagged_member_reads_its_series_from_the_lead(tmp_path, engine_ok):
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "m003", "--cycle", "2026-12-06T18",
                     "--lead-hours", "6", "--hours", "6", "--start-condensate", "companion",
                     "--source-cache", str(tmp_path / "cache"))
    assert value["start_time"] == "2026-12-07_00:00:00" and value["boundary_lead_hours"] == 6
    assert door._series_hours(value) == (6, 12)
    assert door._series_words(value) == ["--lead-hours", "6", "--member", "3", "--start-condensate", "companion",
                                         "--source-cache", str((tmp_path / "cache").absolute())]
    assert door._series_words(value, prefetch=True)[:2] == ["--lead-hours=6", "--member=3"]
    # f060 is the last posted lead: a 6 h run from f056 is refused in the plan, before the mesh.
    with pytest.raises(door.RegionalRefusal, match="writes no lead"):
        _plan(tmp_path, "--source", "rrfs-ens", "--member", "m003", "--cycle", "2026-12-06T18",
              "--lead-hours", "56", "--hours", "6")


def test_member_boundaries_from_the_deterministic_or_gfs_split_the_series(tmp_path, engine_ok):
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "2", "--cycle", "2026-12-07T00", "--hours", "6",
                     "--boundary-source", "rrfs")
    assert value["split_boundary"] and value["member_rows"] == ["rrfs-ens"]
    start, edges = door._met_series(value)
    assert door._series_words(start) == ["--member", "2"] and door._series_words(edges) == []
    with pytest.raises(door.RegionalRefusal, match="cannot use icon boundaries"):
        _plan(tmp_path, "--source", "rrfs-ens", "--member", "2", "--cycle", "2026-12-07T00", "--hours", "6",
              "--boundary-source", "icon")


def test_refusals_name_the_thing_before_any_download(tmp_path, engine_ok, monkeypatch):
    with pytest.raises(door.RegionalRefusal, match=r"^--member 'm006' is not a member of rrfs-ens "
                                                   r"\(published: m001\.\.m005, no control\)$"):
        _plan(tmp_path, "--source", "rrfs-ens", "--member", "m006", "--cycle", "2026-12-07T00", "--hours", "6")
    with pytest.raises(door.RegionalRefusal, match="is an ensemble; pass --member"):
        _plan(tmp_path, "--source", "rrfs-ens", "--cycle", "2026-12-07T00", "--hours", "6")
    with pytest.raises(InitSourceRefusal, match="predates the publication"):      # admit_cycle's own words
        _plan(tmp_path, "--source", "rrfs-ens", "--member", "1", "--cycle", "2026-09-09T06", "--hours", "6")
    with pytest.raises(InitSourceRefusal, match="no full state at cycle 2026-12-07T03"):
        _plan(tmp_path, "--source", "rrfs-ens", "--member", "1", "--cycle", "2026-12-07T03", "--hours", "6")
    with pytest.raises(door.RegionalRefusal) as caught:
        _plan(tmp_path, "--source", "rrfs", "--cycle", "2026-12-07T00", "--hours", "6",
              "--start-condensate", "companion")
    assert str(caught.value) == "--start-condensate companion: rrfs has no companion that carries cloud and precipitation"
    import woof
    from woof import source_intermediate
    monkeypatch.setattr(woof, "__version__", "3.0.12")
    monkeypatch.delattr(source_intermediate, "MEMBER_COMPOSE", raising=False)
    with pytest.raises(door.RegionalRefusal) as caught:
        _plan(tmp_path, "--source", "rrfs-ens", "--member", "1", "--cycle", "2026-12-07T00", "--hours", "6")
    assert str(caught.value) == ("rrfs-ens needs woof 3.0.13 or later for the member compose; "
                                 "this install has woof 3.0.12")
    # the deterministic start is untouched by the member row's minimum
    _plan(tmp_path, "--source", "rrfs", "--cycle", "2026-12-07T00", "--hours", "6")
    # an engine that names the member compose is admitted before its version says 3.0.13
    monkeypatch.setattr(source_intermediate, "MEMBER_COMPOSE", "gpuwm-member-compose-v1", raising=False)
    _plan(tmp_path, "--source", "rrfs-ens", "--member", "1", "--cycle", "2026-12-07T00", "--hours", "6")


def test_another_ensembles_edges_under_one_member_read_the_start_members_number(tmp_path, engine_ok):
    """The contract's temporary refusal ("gefs boundaries under rrfs-ens need --boundary-member") went when
    --boundary-member landed: unset, the edges read the start's member number; given, the member named."""
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "m003", "--cycle", "2026-12-07T00", "--hours", "6",
                     "--boundary-source", "gefs")
    assert value["member"] == 3 and value["member_rows"] == ["rrfs-ens", "gefs"]
    # Unset, the plan carries no boundary_member key (the tip's keys); the edges series reads member 3.
    assert "boundary_member" not in value and door._series_words(door._met_series(value)[1]) == ["--member", "3"]
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "m003", "--cycle", "2026-12-07T00", "--hours", "6",
                     "--boundary-source", "gefs", "--boundary-member", "gep07")
    assert value["member"] == 3 and value["boundary_member"] == 7


def test_an_hrrr_start_with_another_sources_boundaries_asks_for_the_two_hours_its_decoder_takes(tmp_path, engine_ok):
    _, value = _plan(tmp_path, "--source", "hrrr", "--cycle", "2026-07-28T12", "--hours", "12", "--boundary-source", "ifs")
    start, edges = door._met_series(value)
    assert door._series_hours(start) == (0, 1) and door._series_hours(edges) == (0, 12)
    _, value = _plan(tmp_path, "--source", "hrrr", "--cycle", "2026-07-28T12", "--hours", "12")
    assert door._series_hours(value) == (0, 12)


def test_plain_starts_keep_their_words(tmp_path):
    _, value = _plan(tmp_path, "--source", "rrfs", "--cycle", "2026-12-07T00", "--hours", "6")
    assert door._series_words(value) == [] and door._series_hours(value) == (0, 6)
    assert value["boundary_source"]["id"] == "rrfs" and len(door._met_series(value)) == 1
    _, split = _plan(tmp_path, "--source", "rrfs", "--boundary-source", "gfs", "--cycle", "2026-12-07T00", "--hours", "6")
    start, _ = door._met_series(split)
    assert door._series_words(start) == [] and door._series_hours(start) == (0, 0)
    assert door.member_brand_argv(SimpleNamespace(brand=None), value) == []
    _, gefs = _plan(tmp_path, "--source", "gefs", "--member", "3", "--cycle", "2026-11-11T12", "--hours", "6")
    assert gefs["member"] == 3 and isinstance(gefs["member"], int)


def test_member_brand_names_the_member_and_the_lag(tmp_path, engine_ok):
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "m003", "--cycle", "2026-12-06T18",
                     "--lead-hours", "6", "--hours", "6")
    argv = door.member_brand_argv(SimpleNamespace(brand=None), value)
    assert argv[0] == "--brand" and argv[1].endswith("Init REFS m003 6 Dec 2026 18Z +6h"), argv
    assert "3 km" in argv[1]
    assert door.member_brand_argv(SimpleNamespace(brand="mine"), value) == []


@pytest.mark.skipif(os.name == "nt", reason="WPS intermediate names carry ':', which NTFS reads as a stream")
def test_stage_passes_member_and_lead_to_the_intermediate_door(tmp_path, engine_ok, monkeypatch):
    args, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "m003", "--cycle", "2026-12-06T18",
                        "--lead-hours", "6", "--hours", "6")
    monkeypatch.setattr(door, "_generated", lambda v: {"_path": "generated-plan.json", "cull": {"grid": "cull.nc"}})
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append(argv) or 0)
    assert door._stage_intermediate(args, value, SimpleNamespace(note=lambda *a: None))["returncode"] == 0
    argv = seen[0]
    assert argv[argv.index("--hours") + 1] == "6-12"
    assert argv[-4:] == ["--lead-hours", "6", "--member", "3"]
    # the intermediate door parses the same words
    parsed = build_parser().parse_args(argv)
    assert parsed.member == 3 and parsed.lead_hours == 6 and parsed.start_condensate == "auto"


class _Target:
    south, west, dlat, dlon, nx, ny = 38.0, -79.6, 0.025, 0.025, 369, 279

    def as_dict(self):
        return {"south": self.south}


def _fake_engine(tmp_path, monkeypatch, *, leads, member="m003"):
    calls = []

    def run(argv, stdout=None, stderr=None, capture_output=False, text=False):
        calls.append(list(argv))
        command = argv[3]
        if command == "fetch":
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "fetch-manifest.json").write_text(json.dumps({"complete": True, "request": {
                "source": "rrfs-ens", "cycle": argv[argv.index("--cycle") + 1], "leads": leads,
                "member": member}}))
            return SimpleNamespace(returncode=0)
        out = Path(argv[argv.index("--out-dir") + 1])
        written = []
        for index, valid in enumerate(argv[i + 1] for i, word in enumerate(argv) if word == "--valid-time"):
            path = out / f"MET:{valid[:13]}"
            path.write_bytes(b"wps")
            receipt = out / f"r{index}.json"
            receipt.write_text("{}")
            written.append({"output": {"path": str(path)}, "valid_time": valid, "receipt": str(receipt),
                            "nfglevels": 29, "nfgsoillevels": 9})
        return SimpleNamespace(returncode=0, stdout=json.dumps({"written": written}) + "\n", stderr="")

    monkeypatch.setattr(packaged.subprocess, "run", run)
    return calls


@pytest.mark.skipif(os.name == "nt", reason="WPS intermediate names carry ':', which NTFS reads as a stream")
def test_packaged_road_fetches_and_composes_one_member_from_its_lead(tmp_path, engine_ok, monkeypatch):
    from datetime import datetime
    calls = _fake_engine(tmp_path, monkeypatch, leads=list(range(6, 13)))
    receipt = packaged.build_packaged_intermediates(
        source="rrfs-ens", grib_dir=tmp_path / "grib", cycle=datetime(2026, 12, 6, 18), hours=tuple(range(6, 13)),
        target=_Target(), out_dir=tmp_path / "met", workers=2, log=lambda *_: None, physics_suite="hrrrv5",
        member=3, lead_hours=6, condensate="companion", source_cache=tmp_path / "cache")
    fetch, compose = calls
    assert fetch[3:] [:7] == ["fetch", "--source", "rrfs-ens", "--cycle", "2026-12-06T18", "--hours", "6"]
    assert fetch[fetch.index("--forecast-start-hour") + 1] == "6"
    assert fetch[fetch.index("--member") + 1] == "m003"
    assert fetch[fetch.index("--record-profile") + 1] == "rrfs-ens-member-companion-condensate-grib2-v1"
    assert fetch[fetch.index("--companion-cache") + 1] == str((tmp_path / "cache").absolute())
    assert compose[compose.index("--member") + 1] == "3"
    assert compose[compose.index("--member-identity") + 1] == "rrfs-ops-subset-grib2-members-v1"
    assert compose[compose.index("--profile") + 1] == "rrfs-ens-member-companion-condensate-grib2-v1"
    assert compose[compose.index("--soil-set") + 1] == "nodes"
    assert [compose[i + 1] for i, w in enumerate(compose) if w == "--valid-time"][0] == "2026-12-07T00:00:00"
    assert "--supplement" not in compose
    assert (receipt["member"], receipt["member_tag"], receipt["lead_hours"], receipt["condensate"]) == (
        3, "m003", 6, "companion")
    assert receipt["engine_version"] == "3.0.13"
    # the same member's fetch is reused; another member's is not
    assert packaged._fetch_complete(tmp_path / "grib", "rrfs-ens", datetime(2026, 12, 6, 18), tuple(range(6, 13)),
                                    member=3)
    assert not packaged._fetch_complete(tmp_path / "grib", "rrfs-ens", datetime(2026, 12, 6, 18),
                                        tuple(range(6, 13)), member=1)
    assert not packaged._fetch_complete(tmp_path / "grib", "rrfs-ens", datetime(2026, 12, 6, 18),
                                        tuple(range(6, 13)))


def test_packaged_hours_run_from_the_start_lead(tmp_path):
    with pytest.raises(IntermediateRefusal, match="from the start lead 6, contiguous"):
        packaged.build_packaged_intermediates(source="rrfs-ens", grib_dir=tmp_path, cycle=None, hours=(5, 6, 7),
                                              target=None, out_dir=tmp_path / "met", workers=1, lead_hours=6,
                                              log=lambda *_: None)


def test_packaged_fetch_argv_without_the_new_words_is_the_old_command(tmp_path):
    from datetime import datetime
    row = resolve_source(load_table(), "rrfs", coverage="limited_area")
    argv = packaged.fetch_argv(row, datetime(2026, 12, 7, 0), tuple(range(0, 7)), tmp_path,
                               profile=row["intermediate"]["profile"])
    assert argv[3:] == ["fetch", "--source", "rrfs", "--cycle", "2026-12-07T00", "--hours", "6", "--out",
                        str(tmp_path), "--record-profile", "rrfs-prslev-2dfld-state-grib2-v1"]
    # a shared cache is passed only to a route that fetches a companion
    assert "--companion-cache" not in packaged.fetch_argv(row, datetime(2026, 12, 7, 0), (0,), tmp_path,
                                                          source_cache=tmp_path / "cache")


def test_prefetch_carries_member_and_lead(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(door.subprocess, "run", lambda argv, **k: seen.append(argv) or SimpleNamespace(returncode=0))
    assert door._prefetch_source(["rrfs-ens", str(tmp_path / "grib"), "2026-12-06T18", str(tmp_path / "met"), "16",
                                  *map(str, range(6, 13)), "--lead-hours=6", "--member=3"]) == 0
    command = seen[0]
    assert command[command.index("--member") + 1] == "m003" and command[command.index("--hours") + 1] == "6"
    assert command[command.index("--forecast-start-hour") + 1] == "6"


def test_intermediate_cli_refuses_words_its_native_road_cannot_carry(tmp_path):
    from woof.hex.hrrr_intermediate import run_intermediate
    base = ["intermediate", "--source", "hrrr", "--grib-dir", str(tmp_path), "--cycle", "2026-12-07T00",
            "--point", POINT, "--radius-km", "100", "--out-dir", str(tmp_path / "met")]
    for extra, words in ((["--member", "3"], "hrrr declares no members"),
                         (["--start-condensate", "companion"], "hrrr has no companion"),
                         (["--hours", "0-6", "--lead-hours", "6"], "must start at lead 6")):
        with pytest.raises(IntermediateRefusal, match=words):
            run_intermediate(build_parser().parse_args(base + extra))


def test_the_country_door_keeps_refusing_a_time_lagged_hrrr_start(tmp_path):
    """THE BREAKAGE (2026-12-07): the hrrr row gained a forecast block for the regional
    door's lagged starts, and the country door then planned --source hrrr --lead-hours 6, a road no country run was
    checked on.  The country door keeps the refusal it gave before; a plain hrrr country plan is unchanged."""
    import subprocess
    import sys

    words = [sys.executable, "-m", "woof.hex", "country", "--point=41.5,-75.0", "--radius-km", "220",
             "--fine-dx-m", "3000", "--background-km", "96", "--hours", "6", "--source", "hrrr",
             "--cycle", "2026-12-06T18", "--stage", "plan"]
    lagged = subprocess.run(words + ["--lead-hours", "6", "--work-dir", str(tmp_path / "a")], capture_output=True,
                            text=True)
    assert lagged.returncode != 0 and "reads one cycle's lead hours from 0" in lagged.stderr
    plain = subprocess.run(words + ["--work-dir", str(tmp_path / "b")], capture_output=True, text=True)
    assert plain.returncode == 0, plain.stderr[-2000:]


def test_the_engine_banner_is_never_the_fetch_refusal():
    """THE BREAKAGE (2026-12-07): with no network the door said only the engine's version
    banner, the one ``woof fetch:`` line of a fetch that ended in retries."""
    from woof.hex.packaged_intermediate import _engine_sentence

    retries = ("fetch rrfs-ens: nomads did not serve upstream/x (the connection failed)\n"
               "fetch rrfs-ens: rrfs-ens f000 of the 2026-12-07T00 cycle could not be heard\n")
    for where in ("editable source at /e, git 0478d11aba8a", "installed wheel at /v/gpuwm", "source tree at /e"):
        banner = f"woof fetch: woof 3.0.13 -- {where}\n"
        assert _engine_sentence(banner + retries, "fetch") is None
        assert _engine_sentence(banner + retries + "woof fetch: cycle 2026-12-31T00 is in the future\n",
                                "fetch") == "cycle 2026-12-31T00 is in the future"


def test_every_refs_row_waits_for_its_companion_as_the_site_does():
    """A member start fetches the member and the deterministic companion of the same cycle, lead and domain. At 00/12Z
    the companion posts last, up to 111.5 min after the cycle (S3 Last-Modified, 5-7 Dec 2026, every domain), so a row
    due at 104 or 110 min sent `--cycle latest` and the due-time wait to a cycle whose companion was not yet posted.
    112 is the site's figure for the same start (apps/web CYCLE_RULES, HEX_SOURCE_POSTING_MINUTES)."""
    rows = {row["id"]: row for row in load_table()["sources"]}
    for rid in ("rrfs-ens", "rrfs-ens-ak", "rrfs-ens-hi", "rrfs-ens-pr"):
        assert rows[rid]["posting"]["lag_minutes"] >= 112, rid


# ---------------------------------------------------------------------------
# a REFS member takes the deterministic run's cloud and precipitation by default
# ---------------------------------------------------------------------------
def _compose_of(calls):
    return [call for call in calls if call[3] != "fetch"]


def test_a_member_takes_the_companions_clouds_unless_told_not_to():
    """THE BREAKAGE: REFS files carry no cloud and no precipitation, and the companion that has them was off by
    default, so every member spent its first hours building the storms already on the map."""
    rows = _rows()
    companion = "rrfs-ens-member-companion-condensate-grib2-v1"
    assert packaged.condensate_profile(rows["rrfs-ens"]) == packaged.condensate_profile(rows["rrfs-ens"], "auto") == companion
    assert packaged.condensate_profile(rows["rrfs-ens"], "source") is None
    assert "rrfs-ens" in packaged.lending_rows() and "rrfs" not in packaged.lending_rows()
    # Every other row keeps its own profile.
    assert packaged.condensate_profile(rows["rrfs"]) == rows["rrfs"]["intermediate"]["profile"]
    assert packaged.dry_start_line(rows["rrfs"]) is None and packaged.dry_start_line(rows["rrfs-ens"]) is None
    for argv in (["regional", "--source", "rrfs-ens", "--work-dir", "w"], ["intermediate", "--source", "rrfs-ens", "--grib-dir", "g",
                                                        "--cycle", "2026-12-07T00", "--out-dir", "o"]):
        assert build_parser().parse_args(argv).start_condensate == "auto"


@pytest.mark.parametrize("map_", ["ak", "hi", "pr"])
def test_a_member_on_the_other_maps_takes_the_rrfs_of_its_own_map(monkeypatch, map_):
    """THE BREAKAGE: the three maps beside CONUS had no companion profile, so a member there always began with no cloud
    and no rain.  gpuwm 3.1.0 packages one for each; an earlier woof still starts dry, and the line names the upgrade."""
    import woof.source_authorities as authorities
    from woof.hex.hrrr_intermediate import IntermediateRefusal
    name, lent = f"rrfs-ens-{map_}", f"rrfs-ens-{map_}-member-companion-condensate-grib2-v1"
    row = _rows()[name]
    monkeypatch.setattr(authorities, "packaged_profile_ids", lambda: (lent,))
    assert packaged.condensate_profile(row) == lent and packaged.dry_start_line(row) is None
    assert name in packaged.lending_rows() and packaged.condensate_profile(row, "source") is None
    monkeypatch.setattr(authorities, "packaged_profile_ids", lambda: ())
    assert packaged.condensate_profile(row) == row["intermediate"].get("profile")
    assert name not in packaged.lending_rows() and "woof 3.1.0 or later" in packaged.dry_start_line(row)
    with pytest.raises(IntermediateRefusal, match="woof 3.1.0 or later"):
        packaged.condensate_profile(row, "companion")


def test_an_explicit_dry_start_and_split_edges_travel_by_name(tmp_path, engine_ok):
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "3", "--cycle", "2026-12-07T00", "--hours", "6",
                     "--start-condensate", "source", "--boundary-member", "m001")
    assert value["start_condensate"] == "source"
    start, edges = door._met_series(value)
    assert door._series_words(start) == ["--member", "3", "--start-condensate", "source"]
    # Edges of their own stay as published, whatever the start takes.
    _, value = _plan(tmp_path, "--source", "rrfs-ens", "--member", "3", "--cycle", "2026-12-07T00", "--hours", "6",
                     "--boundary-member", "m001")
    start, edges = door._met_series(value)
    assert door._series_words(start) == ["--member", "3"]
    assert door._series_words(edges) == ["--member", "1", "--start-condensate", "source"]


def test_the_download_beside_the_mesh_takes_the_records_the_start_reads(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(door.subprocess, "run", lambda argv, **k: seen.append(argv) or SimpleNamespace(returncode=0))
    base = ["rrfs-ens", str(tmp_path / "grib"), "2026-12-06T18", str(tmp_path / "met"), "16", "0", "1", "--member=3"]
    door._prefetch_source(base)
    door._prefetch_source([*base, "--start-condensate=source"])
    assert seen[0][seen[0].index("--record-profile") + 1] == "rrfs-ens-member-companion-condensate-grib2-v1"
    assert "--record-profile" not in seen[1]


def _build_member(tmp_path, said, **words):
    from datetime import datetime
    return packaged.build_packaged_intermediates(
        source="rrfs-ens", grib_dir=tmp_path / "grib", cycle=datetime(2026, 12, 6, 18), hours=(6, 7),
        target=_Target(), out_dir=tmp_path / "met", workers=2, log=said.append, physics_suite="hrrrv5",
        member=3, lead_hours=6, **words)


@pytest.mark.skipif(os.name == "nt", reason="WPS intermediate names carry ':', which NTFS reads as a stream")
def test_a_companion_that_cannot_be_used_leaves_a_dry_start_and_one_line(tmp_path, engine_ok, monkeypatch):
    calls = _fake_engine(tmp_path, monkeypatch, leads=[6, 7])
    good = packaged.subprocess.run

    def run(argv, **words):
        if argv[3] != "fetch" and "--profile" in argv:
            calls.append(list(argv))
            return SimpleNamespace(returncode=2, stdout="",
                                   stderr="woof source-intermediate: the compose needs 27.0 GB, 12.0 GB is free\n")
        return good(argv, **words)

    monkeypatch.setattr(packaged.subprocess, "run", run)
    said = []
    receipt = _build_member(tmp_path, said)
    assert receipt["condensate"] == "source" and receipt["condensate_fallback"].startswith("the compose needs 27.0 GB")
    lines = [line for line in said if line.startswith("START ")]
    assert len(lines) == 1 and "as published, with no cloud or precipitation" in lines[0] and "27.0 GB" in lines[0]
    fetches = [call for call in calls if call[3] == "fetch"]
    assert "--record-profile" in fetches[0] and "--record-profile" not in fetches[1]
    assert fetches[1][fetches[1].index("--out") + 1].endswith("as-published")


@pytest.mark.skipif(os.name == "nt", reason="WPS intermediate names carry ':', which NTFS reads as a stream")
def test_the_companion_asked_for_by_name_still_stops_when_it_cannot_be_had(tmp_path, engine_ok, monkeypatch):
    _fake_engine(tmp_path, monkeypatch, leads=[6, 7])
    good = packaged.subprocess.run
    monkeypatch.setattr(packaged.subprocess, "run", lambda argv, **words: (
        SimpleNamespace(returncode=2, stdout="", stderr="woof source-intermediate: 12.0 GB is free\n")
        if "--profile" in argv and argv[3] != "fetch" else good(argv, **words)))
    with pytest.raises(IntermediateRefusal, match="12.0 GB is free"):
        _build_member(tmp_path, [], condensate="companion")


@pytest.mark.skipif(os.name == "nt", reason="WPS intermediate names carry ':', which NTFS reads as a stream")
@pytest.mark.parametrize("last, told", [
    ("RuntimeError: deep soil donor gfs unavailable\n", "Could not prepare rrfs-ens; see "),
    ("woof source-intermediate: the source ends at 50 hPa\n", "the source ends at 50 hPa")])
def test_the_engine_banner_is_never_the_composes_refusal(tmp_path, engine_ok, monkeypatch, last, told):
    """THE BREAKAGE (24 Dec 2026): a NAM start that could not reach GFS for the air above 50 hPa gave "gpuwm 3.0.20 --
    editable source at ..." as its reason, the one line of the compose that began with its name."""
    _fake_engine(tmp_path, monkeypatch, leads=[6, 7])
    good = packaged.subprocess.run
    banner = "woof source-intermediate: woof 3.0.20 -- installed wheel at /v/woof\n"
    monkeypatch.setattr(packaged.subprocess, "run", lambda argv, **words: (
        SimpleNamespace(returncode=1, stdout="", stderr=banner + last)
        if "--profile" in argv and argv[3] != "fetch" else good(argv, **words)))
    with pytest.raises(IntermediateRefusal) as said:
        _build_member(tmp_path, [], condensate="companion")
    assert str(said.value).startswith(told)


@pytest.mark.skipif(os.name == "nt", reason="WPS intermediate names carry ':', which NTFS reads as a stream")
def test_a_member_built_without_the_word_is_wet(tmp_path, engine_ok, monkeypatch):
    calls = _fake_engine(tmp_path, monkeypatch, leads=[6, 7])
    said = []
    receipt = _build_member(tmp_path, said)
    assert receipt["condensate"] == "companion" and "condensate_fallback" not in receipt
    compose = _compose_of(calls)[0]
    assert compose[compose.index("--profile") + 1] == "rrfs-ens-member-companion-condensate-grib2-v1"
    assert not [line for line in said if line.startswith("START ")]
