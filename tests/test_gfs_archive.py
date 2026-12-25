from datetime import datetime
import pytest
from woof import fetch, fetch_endpoints as endpoints, source_readiness as readiness

def test_archive_routes_preserve_date_resolution_and_lead():
    cycle = datetime(2019, 9, 18, 12)
    expected = {
        "gdex": "https://data.gdex.ucar.edu/d084001/2019/20190918/gfs.0p25.2019091812.f006.grib2",
        "ncei-0p5": "https://www.ncei.noaa.gov/oa/prod-model/global-forecast-system/access/historical/forecast/grid-004-0.5-degree/201909/20190918/gfs_4_20190918_1200_006.grb2",
        "ncei-1p0": "https://www.ncei.noaa.gov/oa/prod-model/global-forecast-system/access/historical/forecast/grid-003-1.0-degree/201909/20190918/gfs_3_20190918_1200_006.grb2",
    }
    for host, url in expected.items():
        assert fetch.gfs_object_url(cycle, 6, transport=host) == url
        assert host in fetch.FETCH_TRANSPORTS
        assert fetch.transport_refusal("gfs", host) is None
    assert [r.name for r in endpoints.serving_ladder("gfs", cycle=cycle)] == list(expected)

def test_aws_layout_boundary():
    assert "/00/gfs.t00z" in fetch.gfs_object_url(datetime(2021, 1, 1), 0, transport="s3")
    assert "/12/atmos/gfs.t12z" in fetch.gfs_object_url(datetime(2021, 3, 22, 12), 0, transport="s3")
    with pytest.raises(ValueError, match="no declared"):
        fetch.gfs_object_url(datetime(2019, 1, 1), 0, transport="s3")

def test_missing_lead_is_not_a_catalogue_success():
    window = readiness.resolve_window("gfs", datetime(2017, 9, 18, 12), 6,
                                      cadence=3, transport="gdex")
    calls = []
    def probe(url):
        calls.append(url)
        return ".f003." not in url
    assert readiness.lead_answer(window, 0, probe=probe)["answer"] == "posted"
    assert readiness.lead_answer(window, 3, probe=probe)["answer"] == "not_posted"
    assert readiness.lead_answer(window, 6, probe=probe)["answer"] == "posted"
    assert len(calls) == 3
    assert all(not url.endswith(".idx") for url in calls)

def test_unsupported_archive_lead_does_not_probe_or_crash():
    window = readiness.Window("gfs", datetime(2017, 9, 18, 12), (1,), 1,
                              transport="gdex")
    def probe(url):
        pytest.fail("undeclared lead must not be probed")
    assert readiness.lead_answer(window, 1, probe=probe)["answer"] == "not_posted"

def test_whole_window_checks_interior_boundaries():
    calls = []
    def probe(url):
        calls.append(url)
        return ".f006." not in url
    document, code = readiness.readiness(
        "gfs", cycle=datetime(2017, 9, 18, 12), hours=12, cadence=3,
        transport="gdex", as_posted=False, probe=probe)
    # An archive hole years past its late time is refused, not waited on
    # (door item 11: it answered exit 75, retry in 30 s, before).
    assert code == readiness.REFUSED_EXIT
    assert document["state"] == "refused"
    assert "lead 6" in document["refusal"] and ".f006." in document["refusal"]
    assert {row["lead"] for row in document["start_needs"]} == {0, 3, 6, 9, 12}
    assert len(calls) == 5

def test_go_dry_run_refuses_missing_archive_boundary_before_planning(tmp_path, monkeypatch, capsys):
    from woof import cli, go_cli
    config = tmp_path / "archive.toml"
    config.write_text('[fetch]\nsource="gfs"\ncycle="2017-09-18T12"\n'
                      'hours=12\ncadence=3\ntransport="gdex"\n')
    monkeypatch.setattr(fetch, "_head_answer", lambda url: ".f006." not in url)
    args = cli.build_parser().parse_args(["go", str(config), "--dry-run"])
    assert go_cli.go_main(args) == readiness.REFUSED_EXIT
    said = capsys.readouterr()
    assert "schema" not in said.out + said.err, "a dry run answers a person: --readiness prints the document"
    line = next(row for row in said.err.splitlines() if row.startswith("go: this forecast cannot fetch its inputs"))
    assert "gfs 2017-09-18T12, f000 to f012" in line and "f006" in line


@pytest.mark.parametrize("document, words", [
    ({"state": "ready"}, "the inputs of this forecast are posted (gfs 2024-05-21T00, f000 to f003)"),
    ({"state": "waiting", "expected_ready_at": "2024-05-21T03:31:22Z",
      "start_needs": [{"lead": 0, "answer": "posted"}, {"lead": 3, "answer": "not_posted"}]},
     "not every input of this forecast is posted yet (gfs 2024-05-21T00, f000 to f003; missing f003); "
     "expected by 2024-05-21T03:31:22Z"),
    ({"state": "unprobeable"}, "whether the inputs of this forecast are posted (gfs 2024-05-21T00, f000 to f003) "
                               "is not known before the download"),
])
def test_a_dry_run_says_the_answer_in_one_line(document, words):
    """The README's first dry run opened with 60 lines of JSON for programs before the plan."""
    from woof import go_cli

    assert go_cli._archive_dry_line({"source": "gfs", "cycle": "2024-05-21T00",
                                     "window": {"start_lead": 0, "final_lead": 3}, **document}) == words


@pytest.mark.parametrize("route", ["case_data", "prepared_root", "restart", "wps_namelist"])
def test_local_input_dry_run_never_probes_an_unused_archive(monkeypatch, route):
    """An old [fetch] label must not block review of declared or prepared inputs."""
    from types import SimpleNamespace
    from woof import go_cli

    payload = {"fetch": {"source": "gfs", "cycle": "1999-05-03T12", "hours": 6}}
    args = SimpleNamespace(dry_run=True)
    if route == "case_data":
        payload[route] = {"forcing": ["already-on-disk.grb"]}
    else:
        setattr(args, route, "already-on-disk")

    def unused(*args, **kwargs):
        pytest.fail("a local-input review contacted an archive it will not fetch")

    monkeypatch.setattr(go_cli, "_readiness_answer", unused)
    assert go_cli._archive_dry_readiness(args, payload, None) is None


@pytest.mark.parametrize("mutate", [False, True])
def test_archive_rename_preserves_verified_publication(tmp_path, monkeypatch, mutate):
    from woof import rustwx_fetch
    import hashlib
    landed = tmp_path / "gfs.0p25.2017091812.f000.grib2"
    payload = b"archive transfer test"
    landed.write_bytes(payload)
    receipt = {"name": landed.name, "bytes": len(payload),
               "publication": fetch._publication(fetch._stat_identity(landed)),
               "sha256": hashlib.sha256(payload).hexdigest(),
               "grib2_messages": 7, "wall_seconds": 1.0, "source": "gdex",
               "mode": "full-file", "mode_reason": "archive"}
    if mutate:
        landed.write_bytes(b"a changed transfer test")  # another length: two writes can share one clock tick
    monkeypatch.setattr(rustwx_fetch, "run_fetch",
                        lambda *a, **kw: {"files": [receipt]})
    kwargs = dict(binary=tmp_path / "rw_fetch", cycle=datetime(2017, 9, 18, 12),
                  hour=0, source="gfs", out=tmp_path, cache_dir=None,
                  progress=lambda _: None, transport="gdex")
    if mutate:
        with pytest.raises(ValueError, match="changed|differs"):
            fetch._rw_fetch_gfs_fullfile(**kwargs)
        assert landed.exists()
    else:
        result = fetch._rw_fetch_gfs_fullfile(**kwargs)
        canonical = tmp_path / "gfs.t12z.pgrb2.0p25.f000"
        assert canonical.read_bytes() == payload
        assert not landed.exists()
        assert result["publication"] == fetch._publication(fetch._stat_identity(canonical))
        monkeypatch.setattr(fetch, "sha256_file", lambda p: pytest.fail("lost receipt"))
        assert fetch._fetched_digest(canonical) == receipt["sha256"]
        assert fetch._fetched_records(canonical) == 7


# NCEI's GFS trees, listed 2026-12-18 21:35Z: the 0.5 degree forecasts sit in
# historical/forecast/ for 2019-08-01 00Z to 2020-05-15 06Z and in the
# forecast tree for 2022-11-11 00Z to 2023-11-26 12Z and from 2025-12-13 00Z;
# the 1.0 degree ones for 2019-05-16 00Z to 2020-05-15 06Z (historical) and
# 2022-11-11 00Z to 2023-11-29 18Z.  The rows said 2006 and 2005 on, so a
# 2012 or 2024 start was sent to NCEI, answered 404 for every lead and
# reported missing instead of refused with a door that holds it.
NCEI = "https://www.ncei.noaa.gov/oa/prod-model/global-forecast-system/access/"


@pytest.mark.parametrize("cycle, host, url", [
    (datetime(2019, 8, 1, 0), "ncei-0p5",
     NCEI + "historical/forecast/grid-004-0.5-degree/201908/20190801/gfs_4_20190801_0000_006.grb2"),
    (datetime(2020, 5, 15, 6), "ncei-0p5",
     NCEI + "historical/forecast/grid-004-0.5-degree/202005/20200515/gfs_4_20200515_0600_006.grb2"),
    (datetime(2022, 11, 11, 0), "ncei-0p5",
     NCEI + "grid-004-0.5-degree/forecast/202211/20221111/gfs_4_20221111_0000_006.grb2"),
    (datetime(2023, 11, 26, 12), "ncei-0p5",
     NCEI + "grid-004-0.5-degree/forecast/202311/20231126/gfs_4_20231126_1200_006.grb2"),
    (datetime(2025, 12, 13, 0), "ncei-0p5",
     NCEI + "grid-004-0.5-degree/forecast/202512/20251213/gfs_4_20251213_0000_006.grb2"),
    (datetime(2019, 5, 16, 0), "ncei-1p0",
     NCEI + "historical/forecast/grid-003-1.0-degree/201905/20190516/gfs_3_20190516_0000_006.grb2"),
    (datetime(2023, 11, 29, 18), "ncei-1p0",
     NCEI + "grid-003-1.0-degree/forecast/202311/20231129/gfs_3_20231129_1800_006.grb2"),
])
def test_ncei_rows_send_a_held_start_to_the_tree_that_holds_it(cycle, host, url):
    assert fetch.gfs_object_url(cycle, 6, transport=host) == url


@pytest.mark.parametrize("cycle, host", [
    (datetime(2012, 3, 2, 12), "ncei-0p5"),
    (datetime(2019, 7, 31, 18), "ncei-0p5"),
    (datetime(2020, 5, 15, 12), "ncei-0p5"),
    (datetime(2021, 6, 1, 0), "ncei-0p5"),
    (datetime(2023, 11, 26, 18), "ncei-0p5"),
    (datetime(2024, 6, 1, 0), "ncei-0p5"),
    (datetime(2025, 12, 12, 18), "ncei-0p5"),
    (datetime(2012, 3, 2, 12), "ncei-1p0"),
    (datetime(2019, 5, 15, 18), "ncei-1p0"),
    (datetime(2023, 11, 30, 0), "ncei-1p0"),
    (datetime(2025, 12, 15, 0), "ncei-1p0"),
])
def test_ncei_rows_refuse_a_start_no_tree_holds(cycle, host):
    with pytest.raises(ValueError, match="no declared archive layout"):
        fetch.gfs_object_url(cycle, 6, transport=host)
    refusal = endpoints.layout_refusal("gfs", cycle, pinned=host, now=datetime(2026, 12, 18, 22))
    assert refusal is not None and "will not appear by waiting" in refusal
    assert host not in [rung.name for rung in endpoints.serving_ladder("gfs", cycle=cycle)]


def test_a_start_in_ncei_s_gap_is_not_offered_ncei_as_another_door():
    gap = endpoints.alternatives_for("gfs", datetime(2024, 6, 1, 0))
    assert "--source gfs --transport gdex" in gap
    assert not any("ncei" in text for text in gap)
    held = endpoints.alternatives_for("gfs", datetime(2019, 9, 18, 12))
    assert "--source gfs --transport ncei-0p5" in held and "--source gfs --transport ncei-1p0" in held
