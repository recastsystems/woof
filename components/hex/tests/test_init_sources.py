"""The init-source table and its one path.

THE BREAKAGES THESE PREVENT.  (1) A per-model branch creeping into the path:
the arbitrary acceptance test (2026-08-16) says a new source is
table work, so the module must not name any source.  (2) A row whose Vtable
or first-guess declaration is missing reaches met_intermediate or the init
door and fails after the download was paid for, or silently drops fields.
(3) A member request that addresses the wrong member's bytes: the receipt
would name member 7 while the state came from member 1.  (4) Two rows
claiming one name, so a request picks one silently.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from woof.hex import init_sources as src

TABLE = src.load_table()


def test_the_table_loads_and_every_runnable_row_has_its_vtable():
    runnable = [row for row in TABLE["sources"]
                if row.get("status") != "refused" and not row.get("blend") and row.get("coverage", "global") == "global"]
    assert {row["id"] for row in runnable} >= {"gfs", "ifs", "aifs", "ifs-ens", "gefs", "era5", "icon"}
    for row in runnable:
        assert src.resolve_vtable(row).is_file(), row["id"]


# ---------------------------------------------------------------------------
# an installed wheel can run the door (g16 fresh-install QA, 2026-10-12)
# ---------------------------------------------------------------------------
def test_every_vtable_ships_inside_the_package():
    # THE BREAKAGE: the Vtables lived at the repository root, outside tree/,
    # so neither the wheel nor the sdist carried them and an installed door
    # refused "Vtable <venv>/lib/vtables/Vtable.GFS does not exist" for every
    # row, after paying for the download.  data/** is package data, so a
    # Vtable under the package directory is in every artifact.
    import woof.hex

    package = Path(woof.hex.__file__).resolve().parent
    for row in TABLE["sources"]:
        if row.get("status") == "refused" or row.get("blend") or row.get("coverage", "global") != "global":
            continue
        vtable = src.resolve_vtable(row)
        assert vtable.is_relative_to(package / "data"), (row["id"], vtable)


def _no_engine_estate(monkeypatch, tmp_path, name):
    from woof.hex import engines

    for spec in (engines.MET_INTERMEDIATE, engines.GDT101_REMAP):
        for env in (*spec.env_names, spec.gpuwm_env):
            monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(engines, "_gpuwm_module_candidates", lambda spec: None)
    # The ladder also reads the active environment's installed woof (sysconfig purelib); an estate with no
    # engine has none there either, or this test reads whatever woof the test environment installed.
    import sysconfig
    real_get_path = sysconfig.get_path
    monkeypatch.setattr(sysconfig, "get_path", lambda key, *args, **kwargs: (
        str(tmp_path / "purelib") if key == "purelib" else real_get_path(key, *args, **kwargs)))
    monkeypatch.setattr(engines, "_gpuwm_package_dir", lambda: tmp_path / "site" / "woof")
    monkeypatch.setattr(engines, "USER_BRIDGE_DIR", tmp_path / "home" / ".woof" / "bridges")
    # The installed woof release staging folder (~/.woof/bridges/v<release>-<pins>/): a box where woof fetch-bridges
    # ran keeps writers there, and this estate has no engine (on a host, 18 Dec 2026, the absent-writer tests
    # resolved ~/.woof/bridges/v3.0.16-1f4dca839142/met_intermediate and failed).
    monkeypatch.setattr(engines, "_staging_dir", lambda: None)
    # The folder the installed woof names for its programs (woof.bridges.packaged_bridge_dir): this estate has none.
    monkeypatch.setattr(engines, "_gpuwm_packaged_dir", lambda: None)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    return tmp_path / "site" / "woof" / "libexec" / "bridges" / engines.executable_name(name)


@pytest.mark.parametrize("resolver,name", [(src.resolve_writer, "met_intermediate"),
                                           (src.resolve_remapper, "gdt101_remap")])
def test_the_writers_are_found_where_the_gpuwm_wheel_installs_them(tmp_path, monkeypatch, resolver, name):
    # THE BREAKAGE: the door read only its flag, one variable and PATH, so a
    # clean `pip install recast-woof woof hex` refused "met_intermediate was not
    # found" while woof's wheel carried the binary in libexec/bridges.
    import os

    bundled = _no_engine_estate(monkeypatch, tmp_path, name)
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"#!/bin/sh\n")
    bundled.chmod(0o755)
    assert os.path.samefile(resolver(None), bundled)


@pytest.mark.parametrize("resolver,name", [(src.resolve_writer, "met_intermediate"),
                                           (src.resolve_remapper, "gdt101_remap")])
def test_an_absent_writer_refuses_by_name_with_the_staging_command(tmp_path, monkeypatch, resolver, name):
    from woof.hex import engines

    _no_engine_estate(monkeypatch, tmp_path, name)
    with pytest.raises(engines.EngineRefusal, match=f"{name} not found"):
        resolver(None)
    with pytest.raises(engines.EngineRefusal, match="not a file"):
        resolver(tmp_path / "named-but-missing")


def test_the_writer_is_resolved_before_the_download(tmp_path, monkeypatch):
    # A missing writer found after the acquire stage costs the whole transfer.
    import argparse

    from woof.hex import engines

    _no_engine_estate(monkeypatch, tmp_path, "met_intermediate")

    def _no_download(*args, **kwargs):
        raise AssertionError("acquire ran before the writer was resolved")

    monkeypatch.setattr(src, "acquire", _no_download)
    arguments = argparse.Namespace(
        table=None, list=False, source="gfs", cycle="2026-10-11T12", member=None,
        out_dir=tmp_path / "out", grid=None, static=None, vertical_spec=None, staged=[],
        writer=None, remapper=None, jobs=1, stop_after=None, order_map=None, hex_order=None,
        case_template=None, keep_unordered=False)
    with pytest.raises(engines.EngineRefusal, match="met_intermediate not found"):
        src.run_init_source_command(arguments)


def test_the_writer_is_a_doctor_row():
    from woof.hex import engines

    assert engines.MET_INTERMEDIATE in engines.ENGINES
    # The build remedy names the workspace the bridge actually builds in.
    assert "run at tools/grib1_bridge" in engines.remedy(engines.MET_INTERMEDIATE)
    assert "run at tools/rustwx" in engines.remedy(engines.INIT)


def test_the_path_names_no_source():
    tree = ast.parse(Path(src.__file__).read_text(encoding="utf-8"))
    literals = {node.value.lower() for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    names = set()
    for row in TABLE["sources"]:
        names.update(n.lower() for n in (row["id"], *row.get("aliases", ())))
    assert not (names & literals), sorted(names & literals)


def test_map_source_labels_are_the_writers_closed_vocabulary():
    # met_intermediate refuses an unknown label; the rows must use its labels.
    known = {"ncep-gfs", "ncep-gefs", "ncep-cdas-cfsv2", "ecmwf", "dwd"}
    for row in TABLE["sources"]:
        if row.get("status") != "refused" and not row.get("blend") and row.get("coverage", "global") == "global":
            assert row["decode"]["map_source"] in known, row["id"]


def test_aliases_resolve_and_an_unknown_name_is_sent_to_the_list():
    assert src.resolve_source(TABLE, "ECMWF")["id"] == "ifs"
    assert src.resolve_source(TABLE, "aifs_single")["id"] == "aifs"
    with pytest.raises(src.InitSourceRefusal, match="`woof hex sources` lists them all"):
        src.resolve_source(TABLE, "nope")


def test_a_refused_row_refuses_with_its_named_breakage(tmp_path):
    table = json.loads(src.TABLE_PATH.read_text(encoding="utf-8"))
    table["sources"].append({"id": "nowhere", "display_name": "x", "status": "refused",
                             "refusal": "its bytes are on a grid no writer reads"})
    path = tmp_path / "t.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(src.InitSourceRefusal, match="no writer reads"):
        src.resolve_source(src.load_table(path), "nowhere")


def test_an_unstructured_source_is_rows_sets_and_a_remap_stage():
    # ICON global: 2 coordinate records, 5 pressure fields x 18 levels, 14
    # surface/invariant fields (SOILTYP is the gfs_v17 starts: TERRAs soil
    # type), 8 soil-temperature nodes, 8 soil-water layers.
    icon = src.resolve_source(TABLE, "icon")
    plans = src.plan_products(icon, src.Cycle.parse("2026-10-11T12"), None)
    assert len(plans) == 2 + 90 + 14 + 8 + 8 + 5   # the last five: cloud water, ice, rain, snow, total cover
    t850 = [p for p in plans if p.filename.endswith("_000_850_T.grib2")]
    assert len(t850) == 1 and t850[0].remap == {"selector": "0,0,0,100,85000,255,0", "method": "idw4", "lead": "0"}
    # DWD v1 tree (the old /weather/nwp/icon/grib/ tree ends after 30 Nov 2026): plain GRIB2, the level in Pa.
    assert t850[0].url == ("https://opendata.dwd.de/weather/nwp/v1/m/icon/p/T/lvt1/100/lv1/85000/r/2026-10-11T12:00/"
                           "s/PT000H00M.grib2")
    assert t850[0].codec is None and t850[0].streams == 1
    layer = [p for p in plans if p.filename.endswith("_000_9_W_SO.grib2")][0]
    assert layer.remap["selector"] == "2,3,20,106,0.09,106,0.27"
    assert sum(1 for p in plans if p.remap is None) == 2   # CLAT and CLON build the plan only


def test_member_addressing_selects_that_members_records():
    cycle = src.Cycle.parse("2026-10-03T12")
    ens = src.resolve_source(TABLE, "ifs-ens")
    plans = src.plan_products(ens, cycle, 7)
    assert {k: v for k, v in plans[0].index_select.items() if k != "param"} == {"type": "pf", "number": "7"}
    assert "2t" in plans[0].index_select["param"] and "mx2t3" not in plans[0].index_select["param"]
    assert plans[0].filename.endswith("-m07.grib2")
    assert plans[1].index_select == {"param": "z", "levtype": "sfc"}
    # The enfo publication has no control record; member 0 refuses by name.
    with pytest.raises(src.InitSourceRefusal, match="no control member is published"):
        src.plan_products(ens, cycle, 0)
    gefs = src.resolve_source(TABLE, "gefs")
    urls = [p.url for p in src.plan_products(gefs, cycle, 3)]
    assert all("/gep03.t12z." in url for url in urls) and "gefs.20261003/12/" in urls[0]
    assert "/gec00.t12z." in src.plan_products(gefs, cycle, 0)[0].url
    with pytest.raises(src.InitSourceRefusal, match="pass --member"):
        src.plan_products(gefs, cycle, None)
    with pytest.raises(src.InitSourceRefusal, match="outside"):
        src.plan_products(gefs, cycle, 31)
    with pytest.raises(src.InitSourceRefusal, match="declares no members"):
        src.plan_products(src.resolve_source(TABLE, "gfs"), cycle, 1)


def test_index_selection_matches_every_declared_key():
    index = "\n".join(json.dumps(r) for r in (
        {"type": "pf", "number": "1", "param": "t", "_offset": 0, "_length": 5},
        {"type": "pf", "number": "10", "param": "t", "_offset": 5, "_length": 5},
        {"type": "cf", "param": "t", "_offset": 10, "_length": 5},
    ))
    assert [r["_offset"] for r in src.select_index_records(index, {"type": "pf", "number": "1"})] == [0]
    assert [r["_offset"] for r in src.select_index_records(index, {"type": "cf"})] == [10]


def test_ecmwf_open_data_rows_take_only_the_records_the_vtable_reads():
    """The ifs, ifs-0p1 and aifs primaries moved whole objects: the 0.1-degree pair is 451 MB a lead and the
    vtable reads about 185 MB of it.  Every primary now selects by its .index, with a clause list."""
    index = "\n".join(json.dumps(r) for r in (
        {"levtype": "pl", "param": "t", "levelist": "500", "_offset": 0, "_length": 5},
        {"levtype": "pl", "param": "w", "levelist": "500", "_offset": 5, "_length": 5},
        {"levtype": "sfc", "param": "sd", "_offset": 10, "_length": 5},
        {"levtype": "sfc", "param": "ptype", "_offset": 15, "_length": 5},
        {"levtype": "sol", "param": "vsw", "levelist": "1", "_offset": 20, "_length": 5},
    ))
    cycle = src.Cycle.parse("2026-10-28T12")
    for name in ("ifs", "ifs-0p1", "aifs"):
        row = src.resolve_source(TABLE, name)
        for lead in (0, 6):
            primaries = [p for p in src.plan_products(row, cycle, None, lead) if p.role == "primary"]
            assert primaries and all(p.index_format == "ecmwf-jsonl" and p.index_url.endswith(".index")
                                     for p in primaries), (name, lead)
            for plan in primaries:
                kept = src.select_index_records(index, plan.index_select)
                assert [r["_offset"] for r in kept] == [0, 10, 20], (name, plan.filename)
    # mx2t3/mn2t3 match the vtable's 2 m TT selector too; read whole, they overwrote 2t (t2m 0 K at step 0).
    ens = [p for p in src.plan_products(src.resolve_source(TABLE, "ifs-ens"), cycle, 1) if p.role == "primary"]
    members = "\n".join(json.dumps(r) for r in (
        {"type": "pf", "number": "1", "levtype": "sfc", "param": "2t", "_offset": 0, "_length": 5},
        {"type": "pf", "number": "1", "levtype": "sfc", "param": "mx2t3", "_offset": 5, "_length": 5},
        {"type": "pf", "number": "2", "levtype": "sfc", "param": "2t", "_offset": 10, "_length": 5},
    ))
    assert [r["_offset"] for r in src.select_index_records(members, ens[0].index_select)] == [0]
    bad = json.loads(json.dumps(TABLE))
    next(r for r in bad["sources"] if r["id"] == "ifs")["products"][0]["index"]["select"] = [{"param": []}]
    with pytest.raises(src.InitSourceRefusal, match="ecmwf-jsonl index selects"):
        src.validate_row(next(r for r in bad["sources"] if r["id"] == "ifs"))


def test_every_row_initialises_under_the_same_run_switches(tmp_path):
    cycle = src.Cycle.parse("2026-10-03T12")
    tails = set()
    for row in TABLE["sources"]:
        if row.get("status") == "refused" or row.get("blend") or row.get("coverage", "global") != "global":
            continue
        argv = src.init_argv(TABLE, row, met=tmp_path / "m", grid=tmp_path / "g", static=tmp_path / "s",
                             vertical_spec=tmp_path / "v", out=tmp_path / "o", cycle=cycle)
        tails.add(tuple(argv[argv.index("--extrap-airtemp"):]))
        assert argv[argv.index("--start-time") + 1] == "2026-10-03_12:00:00"
    assert len(tails) == 1


def test_staged_products_are_used_without_transport(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "gfs.t12z.pgrb2.0p25.f000").write_bytes(b"GRIB-bytes")
    (staged / "gfs.t12z.sfcanl.nc").write_bytes(b"native-soil-bytes")
    cycle = src.Cycle.parse("2026-10-03T12")
    plans = src.plan_products(src.resolve_source(TABLE, "gfs"), cycle, None)
    out = src.acquire(plans, tmp_path / "products", cycle, staged=[staged])
    assert out[0]["staged_from"].endswith("gfs.t12z.pgrb2.0p25.f000") and out[0]["bytes"] == 10


def test_a_row_with_a_misspelt_key_refuses(tmp_path):
    table = json.loads(src.TABLE_PATH.read_text(encoding="utf-8"))
    table["sources"][0]["frist_guess"] = {}
    path = tmp_path / "t.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(src.InitSourceRefusal, match="unknown keys"):
        src.load_table(path)


# ---------------------------------------------------------------------------
# one vertical artifact per mesh, whatever the source's first-guess ladder
# ---------------------------------------------------------------------------
def _door_arguments(tmp_path, nfglevels, nfgsoillevels, use_spechumd="no"):
    import argparse

    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")
    return argparse.Namespace(
        grid=tmp_path / "grid.nc", static=tmp_path / "static.nc", vertical_spec=spec,
        start_time="2026-10-03_12:00:00", nfglevels=nfglevels, nfgsoillevels=nfgsoillevels,
        use_spechumd=use_spechumd, frac_seaice="yes", extrap_airtemp="constant",
        tsk_seaice_threshold=100.0, landuse_table="MODIFIED_IGBP_MODIS_NOAH")


def test_the_first_guess_ladder_does_not_enter_the_vertical_cache_key(tmp_path, monkeypatch):
    # THE BREAKAGE: with nfglevels in the key, GFS (34), IFS (15), GEFS (32),
    # ERA5 (38) and ICON (19, 8 soil) each rebuilt the same vertical arrays
    # into a separate 5.9 GB file (measured: 35 GB for one 30 km mesh).
    import woof.hex.init_door as door
    import woof.hex.rust_geometry as rust_geometry
    import woof.hex.vertical_spec as vertical_spec

    class _Spec:
        def sha256(self):
            return "spec"

    monkeypatch.setattr(door, "_sha256", lambda path: "digest")
    monkeypatch.setattr(vertical_spec.VerticalSpec, "from_file", classmethod(lambda cls, path: _Spec()))
    monkeypatch.setattr(rust_geometry, "geometry_engine", lambda: (None, "geometry"))
    gfs, _ = door._vertical_cache_key(_door_arguments(tmp_path, 34, 4))
    icon, _ = door._vertical_cache_key(_door_arguments(tmp_path, 19, 8))
    aifs, material = door._vertical_cache_key(_door_arguments(tmp_path, 15, 2, use_spechumd="yes"))
    assert gfs == icon
    assert gfs != aifs  # a YES/NO declaration changes width, so it stays in the key
    assert not set(door.STAMPED_DECLARATIONS) & set(material["declarations"])


def test_the_cached_artifact_is_stamped_with_this_runs_ladder(tmp_path):
    import numpy as np
    from netCDF4 import Dataset

    import woof.hex.init_door as door

    artifact = tmp_path / "v.nc"
    with Dataset(artifact, "w", format="NETCDF3_64BIT_OFFSET") as dataset:
        dataset.setncattr("config_start_time", "2026-10-03_12:00:00")
        dataset.setncattr("config_nfglevels", np.int32(34))
        dataset.setncattr("config_nfgsoillevels", np.int32(4))
    declarations = {"config_start_time": "2026-10-11_12:00:00", "config_nfglevels": 19,
                    "config_nfgsoillevels": 8, "config_use_spechumd": False}
    stamp = door._stamp_run_declarations(artifact, declarations)
    assert stamp["config_nfglevels_before"] == 34 and stamp["config_nfglevels"] == 19
    with Dataset(artifact) as dataset:
        assert dataset.getncattr("config_start_time") == "2026-10-11_12:00:00"
        assert int(dataset.getncattr("config_nfglevels")) == 19
        assert dataset.getncattr("config_nfglevels").dtype == np.int32
        assert int(dataset.getncattr("config_nfgsoillevels")) == 8


# ---------------------------------------------------------------------------
# byte-range subset (fresh-box start timing, 2026-10-16: the whole 512 MB GFS
# object on one HTTPS stream was 73 % of a hex global row's start)
# ---------------------------------------------------------------------------
NCEP_IDX = "\n".join((
    "1:0:d=2026101612:PRMSL:mean sea level:anl:",
    "2:100:d=2026101612:CLMR:1 hybrid level:anl:",
    "3:180:d=2026101612:TMP:500 mb:anl:",
    "4:260:d=2026101612:RH:500 mb:anl:",
    "5:300:d=2026101612:VVEL:500 mb:anl:",
    "6:350:d=2026101612:TMP:80 m above ground:anl:",
    "7:400:d=2026101612:HGT:surface:anl:",
))


def test_ncep_idx_selection_takes_full_matches_and_runs_the_last_record_to_the_end():
    # THE BREAKAGE: a selector that matched by prefix ("TMP:5" taking TMP:50 mb
    # and TMP:500 mb) or that cut the last record of the file short would decode
    # to wrong or truncated fields.
    select = {"records": [["TMP|RH", "[0-9.]+ mb"], ["PRMSL", "mean sea level"], ["HGT", "surface"]]}
    chosen = src.select_ncep_idx_records(NCEP_IDX, select)
    assert [r["record"] for r in chosen] == ["PRMSL:mean sea level", "TMP:500 mb", "RH:500 mb", "HGT:surface"]
    assert [(r["_offset"], r["_length"]) for r in chosen] == [(0, 100), (180, 80), (260, 40), (400, None)]


def test_coalesced_pieces_are_exactly_the_selected_bytes_in_order():
    blob = bytes(range(256)) * 4
    spans = [(0, 99), (180, 259), (260, 299), (400, None)]
    pieces = src.coalesce_spans(spans, piece=32)
    assert all(last is None or last - first + 1 <= 32 for first, last in pieces)
    joined = b"".join(blob[first:(None if last is None else last + 1)] for first, last in pieces)
    wanted = b"".join(blob[first:(None if last is None else last + 1)] for first, last in spans)
    assert joined == wanted
    # touching records collapse into one run before splitting: 180-259 and 260-299 are one run
    assert src.coalesce_spans(spans, piece=1 << 20) == [(0, 99), (180, 299), (400, None)]


def test_an_ncep_idx_index_without_records_refuses():
    row = json.loads(json.dumps(src.resolve_source(TABLE, "gfs")))
    row["products"][0]["index"]["select"] = {"records": []}
    with pytest.raises(src.InitSourceRefusal, match="select.records"):
        src.validate_row(row)


def test_the_gfs_row_fetches_its_records_by_range_on_many_streams():
    plan = src.plan_products(src.resolve_source(TABLE, "gfs"), src.Cycle.parse("2026-10-16T12"), None)[0]
    assert plan.index_format == "ncep-idx" and plan.index_url == plan.url + ".idx"
    assert plan.streams >= 8


def test_the_gefs_halves_take_the_vtable_records_by_idx_and_fall_back_whole(tmp_path, monkeypatch):
    """A GEFS member moved both halves whole, 105-118 MB per lead, for the 33-38 MB Vtable.GFS reads
    (pgrb2b: 114-115 of its 473-505 records).  Both halves now select by their .idx with the gfs row's
    records; an absent .idx moves that half whole from the same address."""
    from datetime import datetime, timezone
    table = src.load_table()
    # The gefs row decodes Vtable.GFS-hydrometeors.rw with the gfs row's records, hydrometeor rows included: GEFS
    # posts its cloud water (CLMR) in pgrb2b (woof hex 0.7.5 known issue: gefs starts carried no cloud).
    gfs_records = src.resolve_source(table, "gfs")["products"][0]["index"]["select"]["records"]
    assert ["CLMR|CLWMR|ICMR|RWMR|SNMR|GRLE", "[0-9.]+ mb"] in gfs_records
    cycle = src.Cycle.parse("2026-10-28T00")
    plans = src.plan_products(src.resolve_source(table, "gefs"), cycle, 1, 0)
    assert src.resolve_source(table, "gefs")["decode"]["vtable"] == "vtables/Vtable.GFS-hydrometeors.rw"
    assert [p.filename for p in plans] == ["gep01.t00z.pgrb2a.0p50.f000", "gep01.t00z.pgrb2b.0p50.f000"]
    for plan in plans:
        assert plan.index_format == "ncep-idx" and plan.index_url == plan.url + ".idx"
        assert plan.index_select["records"] == gfs_records
        assert plan.url_mirrors == (plan.url,) and plan.index_mirrors == ()
        assert plan.streams >= 8
    # Boundary leads take the same selection.
    assert all(p.index_url for p in src.plan_products(src.resolve_source(table, "gefs"), cycle, 1, 6))
    asked: list[str] = []

    def get(url, **k):
        asked.append(url)
        src._refuse(f"{url} answered HTTP 404; the product is not published at that address")

    def whole(plan, target, url):
        asked.append(url)
        target.write_bytes(b"GRIB")
        return {"attempts": 1}

    monkeypatch.setattr(src, "_http_get", get)
    monkeypatch.setattr(src, "_fetch_whole_from", whole)
    monkeypatch.setattr(src, "_object_size", lambda url: None)
    monkeypatch.setattr(src, "_utcnow", lambda: datetime(2026, 10, 29, 18, 0, tzinfo=timezone.utc))
    got = src.acquire(plans[1:], tmp_path, cycle, jobs=1)
    assert asked == [plans[1].url + ".idx", plans[1].url]
    assert got[0]["index_url"] is None and got[0]["url"] == plans[1].url


def test_keyless_reanalysis_row_uses_engine_rust_fetch_and_specific_humidity():
    row = src.resolve_source(TABLE, 'era5-arco')
    assert row['id'] == 'era5' and src.resolve_source(TABLE, 'era5')['id'] == 'era5'
    plan, = src.plan_products(row, src.Cycle.parse('2023-03-31T12'), None)
    assert plan.transport == 'engine-fetch'
    assert plan.fetch_args == ['--source', 'era5', '--era5-provider', 'arco', '--retrieve',
                               '--cycle', '2023-03-31T12', '--hours', '0', '--area=-90,0,90,360']
    assert plan.streams == 8
    assert row['first_guess']['use_spechumd'] == 'yes'
    # Ruling of 2026-10-20: the Licence to Use Copernicus Products permits commercial use
    # with attribution, so the keyless row is the default ERA5 route and carries it.
    assert 'Copernicus' in row['license'] and 'commercial use permitted with attribution' in row['license']
    assert 'Copernicus Climate Change Service' in row['attribution']
    assert row['decode']['mapping'] == 'rw-wps-era5-arco-netcdf-donor.mapping.json'
    assert not row['decode']['composition']['field_sources']
    assert row['decode']['mapping_fields']['air_pressure_at_mean_sea_level']['selectors'][0]['name'] == ['PMSL']
    assert row['decode']['in_band_supplements'] == {'primary_surface': 'primary_surface_provenance'}


def test_engine_fetch_receipts_parallel_workers_and_never_uses_cds(tmp_path, monkeypatch):
    import subprocess
    row = src.resolve_source(TABLE, 'era5-arco')
    cycle = src.Cycle.parse('2023-03-31T12')
    def run(argv, **kwargs):
        assert argv[:4] == [src.sys.executable, '-m', 'woof', 'fetch']
        assert kwargs['env']['GPUWM_RW_ZARR_WORKERS'] == '5'
        (tmp_path / 'products' / 'era5-combined.nc').write_bytes(b'native-output')
        return subprocess.CompletedProcess(argv, 0, 'Rust Zarr read\n', '')
    monkeypatch.setattr(src.subprocess, 'run', run)
    monkeypatch.setattr(src, '_fetch_cds', lambda *args: pytest.fail('CDS route called'))
    receipts = src.acquire(src.plan_products(row, cycle, None), tmp_path / 'products', cycle, jobs=5)
    assert receipts[0]['workers'] == 5
    assert receipts[0]['bytes'] == 13
    assert Path(receipts[0]['log']).read_text() == 'Rust Zarr read\n'


def test_engine_fetch_failure_retains_diagnostic(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(src.subprocess, 'run', lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 7, '', 'native store refused'))
    row = src.resolve_source(TABLE, 'era5-arco')
    cycle = src.Cycle.parse('2023-03-31T12')
    with pytest.raises(src.InitSourceRefusal, match='native store refused'):
        src.acquire(src.plan_products(row, cycle, None), tmp_path, cycle)
    assert 'native store refused' in (tmp_path / 'era5-combined.nc.fetch.log').read_text()


def test_mapped_decode_rejects_missing_composition_and_unsafe_mapping():
    import copy
    row = copy.deepcopy(src.resolve_source(TABLE, 'era5-arco'))
    row['decode']['mapping'] = '../outside.json'
    with pytest.raises(src.InitSourceRefusal, match='packaged mapping filename'):
        src.validate_row(row)
    row['decode']['mapping'] = 'packaged.json'
    row['decode']['workers'] = 0
    with pytest.raises(src.InitSourceRefusal, match='positive integer'):
        src.validate_row(row)


def test_mapped_export_preserves_previous_intermediate_until_validated(tmp_path, monkeypatch):
    import subprocess
    import types

    package = tmp_path / 'engine'
    authorities = package / 'authorities'
    authorities.mkdir(parents=True)
    row = src.resolve_source(TABLE, 'era5-arco')
    (authorities / row['decode']['mapping']).write_text('{"fields": {}}')
    writer = package / 'mapped-engine'
    writer.write_bytes(b'engine')
    primary = tmp_path / 'primary.nc'
    primary.write_bytes(b'input')
    monkeypatch.setitem(src.sys.modules, 'woof', types.SimpleNamespace(__file__=str(package / '__init__.py')))
    monkeypatch.setitem(src.sys.modules, 'woof.mapped_authoring', types.SimpleNamespace(
        author_input_manifest=lambda *a, **kw: {'manifest': {'path': 'inputs.json', 'sha256': 'digest'}}))
    monkeypatch.setitem(src.sys.modules, 'woof.mapped_engine_bridge', types.SimpleNamespace(
        run_engine=lambda *a, **kw: {'receipt': {}}))
    monkeypatch.setitem(src.sys.modules, 'woof.ingest.preparation_workers', types.SimpleNamespace(
        worker_environment=lambda n: {'WORKERS': str(n)}))
    cycle = src.Cycle.parse('2023-03-31T12')
    met = tmp_path / 'MET:2023-03-31_12'
    met.write_bytes(b'previous')
    import numpy as np
    from woof.hex import hrrr_intermediate as hi
    from test_init_inland_water import TARGET
    replacement = hi.wps_record_bytes(hdate='2023-03-31_12:00:00', xfcst=0.0, map_source='ECMWF', field_name='SM000007',
                                      units='-', description='-', level=200100.0, target=TARGET,
                                      values=np.zeros((TARGET.ny, TARGET.nx), dtype=np.float32))
    def export(argv, **kwargs):
        Path(argv[-1]).write_bytes(replacement)
        return subprocess.CompletedProcess(argv, 0, json.dumps(native), '')
    monkeypatch.setattr(src.subprocess, 'run', export)
    native = {'nfglevels': 1, 'nfgsoillevels': 4}
    with pytest.raises(src.InitSourceRefusal, match='disagrees with row'):
        src.decode(row, [str(primary)], cycle, tmp_path, writer)
    assert met.read_bytes() == b'previous'
    native['nfglevels'] = 38
    receipt = src.decode(row, [str(primary)], cycle, tmp_path, writer)
    assert met.read_bytes() == replacement.replace(b'ECMWF     ', b'ECMWF ERA5')         # ERA5's file says it is ERA5's
    assert receipt['met_bytes'] == len(replacement) and receipt['met_sha256'] == src._sha256_file(met)


def test_arco_surface_series_declares_only_native_surface_fields():
    row = src.resolve_source(TABLE, "era5-arco")
    surface = row["surface_series"]
    assert surface["interval_hours"] == 1
    assert surface["decode"]["format"] == "regular-netcdf"
    request = surface["products"][0]["request"]
    assert {f["source"] for f in request["fields"]} == {
        "sea_surface_temperature", "sea_ice_cover", "land_sea_mask"}
    assert all(not f["pressure"] for f in request["fields"])
    assert {f["output"] for f in request["fields"]} == {f["name"] for f in surface["decode"]["fields"]}


# a recorded run (2026-10-26 07:29Z): GFS 06Z asked for before it posted (about 09:30Z) was refused
# as "https://data.gdex.ucar.edu/... answered HTTP 404", the last address tried (an archive about two days behind).
def _all_404(monkeypatch, asked):
    def refuse(url, *a, **k):
        asked.append(url)
        src._refuse(f"{url} answered HTTP 404; the product is not published at that address")
    monkeypatch.setattr(src, "_http_get", lambda url, **k: refuse(url))
    monkeypatch.setattr(src, "_fetch_whole_from", lambda plan, target, url: refuse(url))
    monkeypatch.setattr(src, "_object_size", lambda url: None)


def test_a_cycle_not_posted_yet_names_every_address_noaa_first_and_when_it_posts(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    row = src.resolve_source(src.load_table(), "gfs")
    plan = src.plan_products(row, src.Cycle.parse("2026-10-26T06"), None, 0)[0]
    asked: list[str] = []
    _all_404(monkeypatch, asked)
    monkeypatch.setattr(src, "_utcnow", lambda: datetime(2026, 10, 26, 7, 29, tzinfo=timezone.utc))
    with pytest.raises(src.InitSourceRefusal) as refusal:
        src.acquire([plan], tmp_path, src.Cycle.parse("2026-10-26T06"), jobs=1)
    text = str(refusal.value)
    assert text.startswith("gfs 2026-10-26T06 f000: no address has it (noaa-gfs-bdp-pds.s3.amazonaws.com: HTTP 404; "
                           "noaa-gfs-bdp-pds.s3.amazonaws.com: HTTP 404; osdf-director.osg-htc.org: skipped"), text
    assert "data.gdex.ucar.edu: skipped" in text
    assert "usually posts around 09:31Z (posting lag 211 min), and it is 07:29Z" in text
    assert not any("gdex" in url for url in asked)


def test_an_old_cycle_still_reaches_the_archive(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    row = src.resolve_source(src.load_table(), "gfs")
    cycle = src.Cycle.parse("2018-06-01T00")
    plan = src.plan_products(row, cycle, None, 0)[0]
    asked: list[str] = []

    def get(url, **k):
        asked.append(url)
        src._refuse(f"{url} answered HTTP 404; the product is not published at that address")

    def whole(plan, target, url):
        asked.append(url)
        target.write_bytes(b"GRIB")
        return {"attempts": 1}

    monkeypatch.setattr(src, "_http_get", get)
    monkeypatch.setattr(src, "_fetch_whole_from", whole)
    monkeypatch.setattr(src, "_object_size", lambda url: None)
    monkeypatch.setattr(src, "_utcnow", lambda: datetime(2026, 10, 26, 7, 29, tzinfo=timezone.utc))
    got = src.acquire([plan], tmp_path, cycle, jobs=1)
    # OSDF first: data.gdex.ucar.edu sends a certificate chain that did not verify on the hosts tested (3 Dec 2026)
    assert got[0]["url"].startswith("https://osdf-director.osg-htc.org/ncar/gdex/d084001/2018/20180601/")
    assert [("gdex" in u) for u in asked] == [False, False, True]


def test_concurrent_whole_downloads_publish_the_same_object(tmp_path):
    """Cold preparation can request one source object in two parallel branches."""
    from concurrent.futures import ThreadPoolExecutor
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from woof.hex import init_sources

    payload = bytes(range(256)) * 4096
    both_reading = threading.Barrier(2)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Accept-Ranges', 'bytes')
            self.end_headers()

        def do_GET(self):
            span = self.headers['Range'].removeprefix('bytes=')
            first, last = map(int, span.split('-'))
            body = payload[first:last + 1]
            both_reading.wait(timeout=10)
            self.send_response(206)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Content-Range', f'bytes {first}-{last}/{len(payload)}')
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    target = tmp_path / 'analysis.nc'
    try:
        url = f'http://127.0.0.1:{server.server_port}/analysis.nc'
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: init_sources._fetch_whole_parallel(target, url, 2), range(2)))
        assert all(row['mode'] == 'parallel-range' for row in results)
        assert target.read_bytes() == payload
        assert list(tmp_path.glob('*.part')) == []
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
