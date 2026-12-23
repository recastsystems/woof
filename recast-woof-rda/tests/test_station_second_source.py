"""The station reports when the Iowa archive does not answer: the same METARs come from the US aviation weather service,
and an order does not wait through every retry first (21 Dec 2026: the archive was down and a build sat over ten minutes)."""
import datetime as dt
import json
import time

import netCDF4 as nc
import numpy as np
import pytest
import requests

from woof_rda.obs import build_cycle_obs as b

T0 = dt.datetime(2026, 12, 21, 8, 0, tzinfo=dt.timezone.utc)
BOX = dict(south=26.5, north=36.0, west=-86.0, east=-75.0)


class Answer:
    def __init__(self, body, code=200):
        self.text, self.status_code = body, code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return json.loads(self.text)


def metar(sid, lat, lon, minutes=0, state="GA", **kw):
    row = dict(icaoId=sid, state=state, lat=lat, lon=lon, elev=100, obsTime=int(T0.timestamp()) - 60 * minutes, temp=10.0, dewp=5.0,
               wdir=270, wspd=10, altim=1013.25)
    row.update(kw)
    return row


class Net:
    """The two sources: ``iowa`` is an exception to raise or a CSV body, ``metars`` the reports the second one holds."""

    def __init__(self, iowa, metars=(), limit=400):
        self.iowa, self.metars, self.limit, self.asked = iowa, list(metars), limit, []

    def get(self, url, timeout=None):
        self.asked.append((url, timeout))
        if url.startswith(b.STATION_ARCHIVE):
            if isinstance(self.iowa, Exception):
                raise self.iowa
            return Answer(self.iowa)
        q = dict(x.split("=") for x in url.split("?")[1].split("&"))
        until = dt.datetime.strptime(q["date"], "%Y%m%d_%H%M").replace(tzinfo=dt.timezone.utc).timestamp()
        got = [m for m in self.metars if q["ids"] == "@" + m["state"] and until - 3600 * int(q["hours"]) <= m["obsTime"] <= until]
        return Answer(json.dumps(sorted(got, key=lambda m: -m["obsTime"])[: self.limit]))

    def count(self, base):
        return sum(u.startswith(base) for u, _ in self.asked)


def build(net, tmp_path):
    return b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **BOX)


def stations(info):
    out = {}
    for k in ("train_path", "holdout_path"):
        if info[k] is None:
            continue
        with nc.Dataset(info[k]) as d:
            for i, sid in enumerate(d["MetaData/stationIdentification"][:]):
                out[str(sid)] = {v: float(d[f"ObsValue/{v}"][i]) for v in ("airTemperature", "specificHumidity", "windEastward", "windNorthward", "stationPressure")}
    return out


def test_archive_down_uses_the_second_source_without_the_long_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    net = Net(requests.exceptions.ConnectTimeout("no answer"), [metar(f"K{i:03d}", 30 + 0.01 * i, -82) for i in range(40)])
    info = build(net, tmp_path)
    assert net.count(b.STATION_ARCHIVE) == b.STATION_TRIES
    assert all(isinstance(t, tuple) and t[0] <= 10 for _, t in net.asked)
    assert info["fetch_mode"] == "aviationweather_metar" and info["n_train_obs"] + info["n_holdout_obs"] == 40
    got = stations(info)["K000"]
    assert got["airTemperature"] == pytest.approx(283.15, abs=1e-3)
    assert got["windEastward"] == pytest.approx(5.14444, abs=1e-3) and got["windNorthward"] == pytest.approx(0, abs=1e-3)
    assert got["stationPressure"] == pytest.approx(101325 * (1 - 2.25577e-5 * 100) ** 5.25588, rel=1e-4)
    assert 0.0050 < got["specificHumidity"] < 0.0060


def test_a_real_session_does_not_retry_a_dead_archive():
    s = b.make_session()
    assert s.get_adapter(b.STATION_ARCHIVE + "x").max_retries.connect == 0
    assert s.get_adapter("https://noaa-nexrad-level2.s3.amazonaws.com/x").max_retries.connect is None


def test_archive_up_is_unchanged_and_the_second_source_is_not_asked(tmp_path):
    body = ("station,valid,lon,lat,elevation,tmpf,dwpf,drct,sknt,alti,mslp\n"
            "ATL,2026-12-21 07:52,-84.4,33.6,313.0,50.0,41.0,270,10,29.92,M\n")
    net = Net(body, [metar("KJAX", 30.5, -81.7)])
    info = build(net, tmp_path)
    assert net.count(b.STATION_SECOND) == 0 and info["fetch_mode"] == "single_multi_network"
    assert stations(info)["KATL"]["airTemperature"] == pytest.approx(283.15, abs=1e-3)


class TenAtMost(Net):
    """The archive as it is since December 2026: more than ten networks in a request are refused with 422."""

    def __init__(self, silent=()):
        super().__init__("")
        self.silent = set(silent)

    def get(self, url, timeout=None):
        if not url.startswith(b.STATION_ARCHIVE):
            return super().get(url, timeout)
        self.asked.append((url, timeout))
        names = [x.split("=")[1][:2] for x in url.split("?")[1].split("&") if x.startswith("network=")]
        if len(names) > 10 or self.silent & set(names):
            return Answer("refused", 422)
        return Answer("station,valid,lon,lat,elevation,tmpf,dwpf,drct,sknt,alti,mslp\n"
                      + "".join(f"X{st},2026-12-21 07:52,-90.0,38.0,100.0,50.0,41.0,270,10,29.92,M\n" for st in names))


WIDE = dict(south=30.0, north=48.0, west=-104.0, east=-76.0)


def test_a_wide_area_is_asked_ten_states_at_a_time(tmp_path):
    states = b.select_states_for_bounds(WIDE["west"], WIDE["east"], WIDE["south"], WIDE["north"])
    assert len(states) > 20
    net = TenAtMost()
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **WIDE)
    assert net.count(b.STATION_ARCHIVE) == -(-len(states) // 10) and net.count(b.STATION_SECOND) == 0
    assert set(stations(info)) == {f"KX{st}" for st in states}
    assert info["fetch_mode"] == "groups_of_networks" and info["note"] is None


def test_a_state_that_gives_no_answer_is_named_and_the_others_are_kept(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    states = b.select_states_for_bounds(WIDE["west"], WIDE["east"], WIDE["south"], WIDE["north"])
    info = b.fetch_and_build_surface_obs(TenAtMost(silent={"IA"}), tmp_path, T0, 15, **WIDE)
    assert set(stations(info)) == {f"KX{st}" for st in states if st != "IA"}
    assert info["states"]["no_report"] == ["IA"] and info["states"]["no_answer"] == [] and info["note"] is None
    assert "; no report in IA" in capsys.readouterr().err


class Unsteady(TenAtMost):
    """An archive that cannot be reached at the given requests (counted from 0)."""

    def __init__(self, fails, metars=()):
        super().__init__()
        self.fails, self.metars = set(fails), list(metars)

    def get(self, url, timeout=None):
        if url.startswith(b.STATION_ARCHIVE) and self.count(b.STATION_ARCHIVE) in self.fails:
            self.asked.append((url, timeout))
            raise requests.exceptions.ConnectTimeout("no answer")
        return super().get(url, timeout)


def wide_states():
    return b.select_states_for_bounds(WIDE["west"], WIDE["east"], WIDE["south"], WIDE["north"])


@pytest.mark.parametrize("fails", [{0}, {1}, {0, 1}, {1, 2}, {0, 1, 2}])
def test_groups_that_cannot_connect_once_are_read_after_the_others(tmp_path, monkeypatch, capsys, fails):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    net = Unsteady(fails)
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **WIDE)
    states = wide_states()
    assert set(stations(info)) == {f"KX{st}" for st in states} and info["note"] is None and info["states"] == dict(asked=states, no_answer=[], no_report=[], from_second_source=[])
    assert net.count(b.STATION_SECOND) == 0 and net.count(b.STATION_ARCHIVE) == -(-len(states) // 10) + len(fails)
    assert f"{len(states)} station reports: {len(states)} from mesonet.agron.iastate.edu\n" in capsys.readouterr().err


@pytest.mark.parametrize("group", [0, 1, 2])
def test_a_group_that_never_answers_comes_from_the_second_source_alone(tmp_path, monkeypatch, capsys, group):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    states = wide_states()
    lost = states[10 * group:10 * group + 10]
    groups = -(-len(states) // 10)
    net = Unsteady({group, groups, groups + 1}, [metar(f"K{st}2", 40.0, -90.0, state=st) for st in states if st != lost[0]])
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **WIDE)
    assert set(stations(info)) == {f"KX{st}" for st in states if st not in lost} | {f"K{st}2" for st in lost[1:]}
    assert {u.split("ids=@")[1][:2] for u, _ in net.asked if u.startswith(b.STATION_SECOND)} == set(lost)
    assert info["source"] == "IEM_ASOS_METAR_PUBLIC+AVIATIONWEATHER_GOV_METAR" and info["note"] is None
    assert info["states"] == dict(asked=states, no_answer=[], no_report=[lost[0]], from_second_source=lost[1:])
    assert info["reports_by_source"] == {b.STATION_ARCHIVE: len(states) - len(lost), b.STATION_SECOND: len(lost) - 1}
    err = capsys.readouterr().err
    assert f"{len(states) - len(lost)} from mesonet.agron.iastate.edu, {len(lost) - 1} from aviationweather.gov; no report in {lost[0]}" in err


def test_a_state_neither_source_answers_for_is_named_as_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    states = wide_states()

    class OneDead(TenAtMost):
        def get(self, url, timeout=None):
            if "ids=@IA" in url:
                raise requests.exceptions.ConnectTimeout("no answer")
            return super().get(url, timeout)

    info = b.fetch_and_build_surface_obs(OneDead(silent={"IA"}), tmp_path, T0, 15, **WIDE)
    assert info["states"] == dict(asked=states, no_answer=["IA"], no_report=[], from_second_source=[])
    assert "No answer for the stations of IA" in info["note"] and "; no answer for IA\n" in capsys.readouterr().err


class Both(TenAtMost):
    """Neither source can be reached for the first ``n`` requests of all."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def get(self, url, timeout=None):
        if len(self.asked) < self.n:
            self.asked.append((url, timeout))
            raise requests.exceptions.ConnectTimeout("no answer")
        return super().get(url, timeout)


def test_when_neither_source_answers_both_are_asked_again(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(b.time, "sleep", waits.append)
    states = wide_states()
    first_round = b.STATION_TRIES * -(-len(states) // 10) + len(states)
    info = b.fetch_and_build_surface_obs(Both(first_round), tmp_path, T0, 15, **WIDE)
    assert set(stations(info)) == {f"KX{st}" for st in states} and info["outcome"] == "reports" and 2.0 in waits


@pytest.mark.parametrize("old", [False, True])
def test_nothing_from_either_source_ends_in_one_plain_line(tmp_path, monkeypatch, capsys, old):
    monkeypatch.setattr(b, "STATION_TOTAL_S", 4.0)
    monkeypatch.setattr(b, "STATION_ARCHIVE_S", 2.0)
    monkeypatch.setattr(b.time, "time", lambda real=time.time, now=time.time(): T0.timestamp() + 600 + (40 * 86400 if old else 0) + real() - now)
    net = Both(10 ** 9)
    t = time.monotonic()
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **WIDE)
    assert time.monotonic() - t < 7 and info["train_path"] is None and info["outcome"] == "no_answer"
    want = ("surface reports: none, the archive did not answer and the second source keeps only the last 15 days" if old
            else "surface reports: none, both sources did not answer")
    assert capsys.readouterr().err == f"woof rda: {want}\n" and want in info["note"]
    assert info["states"]["no_answer"] == wide_states() and info["states"]["no_report"] == []
    assert (net.count(b.STATION_SECOND) == 0) == old


def test_an_area_without_reports_is_set_apart_from_sources_that_did_not_answer(tmp_path, capsys):
    header = "station,valid,lon,lat,elevation,tmpf,dwpf,drct,sknt,alti,mslp\n"
    info = build(Net(header), tmp_path)
    assert info["outcome"] == "no_reports_in_the_area" and info["states"]["no_answer"] == []
    assert capsys.readouterr().err == "woof rda: surface reports: none, no reports in this area\n"


def test_a_wide_area_with_the_archive_dead_comes_from_the_second_source_in_time(tmp_path, monkeypatch):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    states = wide_states()
    net = Unsteady(range(99), [metar(f"K{st}2", 40.0, -90.0, state=st) for st in states])
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **WIDE)
    assert set(stations(info)) == {f"K{st}2" for st in states} and info["fetch_mode"] == "aviationweather_metar"
    assert b.STATION_ARCHIVE_S < b.STATION_TOTAL_S <= 60.0


def test_only_the_window_up_to_the_analysis_time_is_kept(tmp_path):
    net = Net(requests.exceptions.ConnectionError("down"), [metar("KAAA", 30, -82, 5), metar("KBBB", 30, -83, -5), metar("KCCC", 30, -84, 50),
                                                           metar("KDDD", 30, -85, 5, wdir="VRB")])
    got = stations(build(net, tmp_path))
    assert set(got) == {"KAAA", "KDDD"}
    assert not np.isfinite(got["KDDD"]["windEastward"]) or abs(got["KDDD"]["windEastward"]) > 1e5


def test_an_answer_at_the_service_limit_is_followed_by_the_older_reports(tmp_path):
    many = [metar(f"K{i:03d}", 27 + (i % 30) * 0.29, -85.9 + (i // 30) * 0.5, minutes=i // 20) for i in range(600)]
    net = Net(requests.exceptions.ConnectionError("down"), many)
    assert len(stations(build(net, tmp_path))) == 600


def test_every_state_of_the_area_is_asked_and_one_failing_state_does_not_lose_the_others(tmp_path):
    class OneDown(Net):
        def get(self, url, timeout=None):
            if "ids=@FL" in url:
                raise requests.exceptions.HTTPError("502")
            return super().get(url, timeout)

    net = OneDown(requests.exceptions.ConnectionError("down"),
                  [metar("KATL", 33.6, -84.4), metar("KJAX", 30.5, -81.7, state="FL"), metar("KCAE", 33.9, -81.1, state="SC"),
                   metar("KDCA", 38.8, -77.0, state="VA")])
    assert set(stations(build(net, tmp_path))) == {"KATL", "KCAE"}


def test_both_down_says_so_and_leaves_no_file(tmp_path, capsys):
    net = Net(requests.exceptions.ConnectionError("down"))
    old = tmp_path / b.surface_obs_filename(T0, holdout=False, minute_stamped=False)
    old.write_bytes(b"an older set")
    info = build(net, tmp_path)
    assert info["n_train_obs"] == 0 and info["train_path"] is None and info["holdout_path"] is None and not old.exists()
    assert info["fetch_mode"] == "none" and info["note"].startswith("No station reports were available")
    assert "mesonet.agron.iastate.edu" in info["note"] and "aviationweather.gov" in info["note"]
    assert capsys.readouterr().err == ("woof rda: surface reports: none, mesonet.agron.iastate.edu did not answer and "
                                       "aviationweather.gov has no reports in this area\n")


def test_a_source_that_hangs_is_given_up_within_the_step_limit(tmp_path, monkeypatch):
    class Hanging(Net):
        def get(self, url, timeout=None):
            if self.hang == "both" or url.startswith(b.STATION_ARCHIVE):
                time.sleep(30)
            return super().get(url, timeout)

    assert b.STATION_ARCHIVE_S < b.STATION_TOTAL_S <= 120
    monkeypatch.setattr(b, "STATION_ARCHIVE_S", 0.4)
    monkeypatch.setattr(b, "STATION_TOTAL_S", 1.5)
    net = Hanging("", [metar("KJAX", 30.5, -81.7)])
    net.hang = "archive"
    t = time.time()
    assert build(net, tmp_path)["fetch_mode"] == "aviationweather_metar" and time.time() - t < 5
    net.hang = "both"
    t = time.time()
    info = build(net, tmp_path)
    assert info["fetch_mode"] == "none" and info["note"] and time.time() - t < 5


def test_the_archive_failing_state_by_state_does_not_outlast_its_share(tmp_path, monkeypatch):
    class Slow(Net):
        def get(self, url, timeout=None):
            if url.startswith(b.STATION_ARCHIVE):
                self.asked.append((url, timeout))
                time.sleep(0.15)
                raise requests.exceptions.HTTPError("502")
            return super().get(url, timeout)

    monkeypatch.setattr(b, "STATION_ARCHIVE_S", 1.0)
    t = time.time()
    info = build(Slow("", [metar("KJAX", 30.5, -81.7)]), tmp_path)
    assert info["fetch_mode"] == "aviationweather_metar" and time.time() - t < 6


def test_the_run_says_it_used_no_stations():
    pytest.importorskip("cupy")
    from woof_rda.engines.fourdvar.runner import station_notes

    none = {"sfc_info": {"stations_used": 0, "rows_in_files": 0}}
    assert station_notes(none) == ["No station reports were available: the analysis used radar only."]
    assert station_notes(dict(none, vad_levels=40))[0].endswith("the analysis used radar and radar wind profiles, and no surface stations.")
    assert "None of the 12 station reports" in station_notes({"sfc_info": {"stations_used": 0, "rows_in_files": 12}})[0]
    assert station_notes({"sfc_info": {"stations_used": 5, "rows_in_files": 12}}) == []


def test_the_status_file_carries_the_note(tmp_path):
    fd = pytest.importorskip("woof_rda.engines.fast.cycle_driver")
    note = "No station reports were available: the analysis used radar only."
    fd.write_status_files(tmp_path, "c_x", T0, "complete", {}, {}, "National hourly analysis", done=True, notes=[note])
    assert json.loads((tmp_path / "status.json").read_text())["notes"] == [note]
    fd.write_status_files(tmp_path, "c_x", T0, "complete", {}, {}, "National hourly analysis", done=True)
    assert "notes" not in json.loads((tmp_path / "status.json").read_text())


def test_the_fast_engine_goes_on_with_radar_only_when_the_build_says_there_were_no_reports(tmp_path):
    fd = pytest.importorskip("woof_rda.engines.fast.cycle_driver")
    start = T0 - dt.timedelta(minutes=15)
    with pytest.raises(fd.MissingDataError):  # a file missing with nothing said about it is still an error
        fd.stations_or_none(tmp_path, T0, start)
    receipt = tmp_path / "obs_build_receipt.json"
    receipt.write_text(json.dumps({"surface_obs": {"note": None}}))
    with pytest.raises(fd.MissingDataError):
        fd.stations_or_none(tmp_path, T0, start)
    receipt.write_text(json.dumps({"surface_obs": build(Net(requests.exceptions.ConnectionError("down")), tmp_path)}))
    assert fd.stations_or_none(tmp_path, T0, start) is None
    assert fd.no_station_notes({"asos": 0}, None) == ["No station reports were available: the analysis used radar only."]
    assert fd.no_station_notes({"asos": 7}, None) == []
    build(Net(requests.exceptions.ConnectionError("down"), [metar(f"K{i:03d}", 30 + 0.01 * i, -82) for i in range(40)]), tmp_path)
    assert fd.stations_or_none(tmp_path, T0, start).name == "surface_obs_20261221_0800Z.nc4"


US = dict(south=24.6, north=49.3, west=-124.6, east=-67.0)


def test_states_the_second_source_refuses_are_named_when_the_archive_is_down(tmp_path, monkeypatch):
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    states = b.select_states_for_bounds(US["west"], US["east"], US["south"], US["north"])
    refused = states[::2]

    class Half(Net):
        def get(self, url, timeout=None):
            if any(f"ids=@{st}&" in url for st in refused):
                self.asked.append((url, timeout))
                return Answer("too many requests", 429)
            return super().get(url, timeout)

    info = b.fetch_and_build_surface_obs(
        Half(requests.exceptions.ConnectionError("down"), [metar(f"KX{st}", 40.0, -90.0, state=st) for st in states]), tmp_path, T0, 15, **US)
    assert info["states"]["no_answer"] == refused and all(st in info["note"] for st in refused)
    assert set(stations(info)) == {f"KX{st}" for st in states if st not in refused}


def test_an_answer_that_breaks_off_after_its_first_part_does_not_count_as_whole():
    class Breaks(Net):
        def get(self, url, timeout=None):
            if len(self.asked) == 1:
                raise requests.exceptions.ReadTimeout("no answer")
            return super().get(url, timeout)

    many = [metar(f"K{i:03d}", 30.0, -83.0, minutes=i // 40) for i in range(600)]
    rows, answered = {}, set()
    b.second_source_stations(Breaks(None, many), ["GA"], T0 - dt.timedelta(minutes=45), T0, rows, answered)
    assert len(rows) == 400 and answered == set()


@pytest.mark.parametrize("box,held", [(dict(south=25.0, north=27.0, west=-79.2, east=-77.0), None),
                                      (dict(south=46.5, north=47.2, west=-98.6, east=-97.6), "KBAC")])
def test_an_area_left_without_a_station_goes_on_with_radar(tmp_path, capsys, box, held):
    """Sea only, or one station that is held back: the fast engine took the missing file for a fault."""
    fd = pytest.importorskip("woof_rda.engines.fast.cycle_driver")
    net = Net(requests.exceptions.ConnectionError("down"), [metar(held, 46.94, -98.02, state="ND")] if held else [])
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, **box)
    assert info["train_path"] is None and "radar only" in info["note"]
    assert held is None or "No station reports" in capsys.readouterr().err
    (tmp_path / "obs_build_receipt.json").write_text(json.dumps({"surface_obs": info}))
    assert fd.stations_or_none(tmp_path, T0, T0 - dt.timedelta(minutes=15)) is None


def test_a_busy_archive_is_given_more_time(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(b.time, "sleep", waits.append)

    class Busy(TenAtMost):
        def get(self, url, timeout=None):
            if not self.asked:
                self.asked.append((url, timeout))
                raise requests.exceptions.RetryError("too many 429 error responses")
            return super().get(url, timeout)

    info = b.fetch_and_build_surface_obs(Busy(), tmp_path, T0, 15, **WIDE)
    assert len(stations(info)) == len(wide_states()) and waits[0] == 2.0


def test_the_platforms_of_the_gulf_are_asked_for(tmp_path):
    net = Net(requests.exceptions.ConnectionError("down"), [metar("KGRY", 27.62, -90.44, state="LA"), metar("KXER", 27.95, -91.0, state="LA")])
    info = b.fetch_and_build_surface_obs(net, tmp_path, T0, 15, south=26.0, north=28.3, west=-92.5, east=-88.3)
    assert info["n_total_stations_reported"] == 2
