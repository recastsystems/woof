"""An ERA5 download that stops goes on, a longer window fetches only its new hours, and a plain fetch downloads.

3.0.19: a stopped download kept nothing, 30 hours asked for in a folder of 24 ended in a
FileExistsError traceback, and `woof fetch --source era5` wrote a Copernicus request file,
said to get a key and exited 0.  The reader's own half is tools/zarr_bridge/tests/cli.rs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof import cli, era5_acquisition, era5_arco, zarr_bridge

WINDOW = ["fetch", "--source", "era5", "--cycle", "1999-05-03T00", "--area", "30,-99,31,-98"]


@pytest.fixture
def store(monkeypatch):
    """The native reader's place: what each run asked it for."""
    asked = []

    def extract(request, *, request_path, output, progress):
        asked.append(request)
        kept = Path(request["keep_times"])
        kept.mkdir(exist_ok=True)
        for time in request["times"][:2]:
            (kept / f"{time[:13]}.time").write_bytes(b"kept")
        if extract.stops:
            raise ValueError("Native Zarr acquisition failed: connection reset")
        output.write_text(json.dumps(request["times"]))
        return {"schema": "arwen.regular-forcing.v1"}

    extract.stops = False
    monkeypatch.setattr(zarr_bridge, "extract_regular_zarr", extract)
    monkeypatch.setattr(era5_arco, "_validate", lambda *a, **k: {"checks": [], "failures": []})
    monkeypatch.setattr("woof.fetch.cds_credentials_present", lambda: False)
    return asked, extract


def test_a_plain_fetch_downloads_from_the_keyless_store(tmp_path, store, capsys):
    asked, _ = store
    assert cli.main([*WINDOW, "--hours", "12", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "era5-combined.nc").is_file() and len(asked) == 1
    said = capsys.readouterr().out
    assert "needs no key" in said and "cdsapi" not in said
    # --retrieve on a computer without a key downloads as well.
    assert cli.main([*WINDOW, "--hours", "12", "--retrieve", "--out", str(tmp_path / "b")]) == 0
    assert (tmp_path / "b" / "era5-combined.nc").is_file()


def test_a_copernicus_key_does_not_put_a_held_window_in_its_queue(tmp_path, store, monkeypatch, capsys):
    """A key sent every ERA5 request to the Copernicus queue, for hours the public store serves at once."""
    from datetime import datetime

    from woof import fetch

    asked, _ = store
    monkeypatch.setattr(fetch, "cds_credentials_present", lambda: True)
    monkeypatch.setattr(era5_acquisition, "retrieve_era5",
                        lambda **_: pytest.fail("the Copernicus queue was used"))
    for extra in ([], ["--retrieve"]):
        out = tmp_path / ("b" if extra else "a")
        assert cli.main([*WINDOW, "--hours", "12", *extra, "--out", str(out)]) == 0
        assert (out / "era5-combined.nc").is_file()
    assert len(asked) == 2 and "needs no key" in capsys.readouterr().out

    # Only a window the public store does not hold yet goes to Copernicus.
    now, newest = datetime(2026, 12, 20), datetime(2026, 12, 11)
    monkeypatch.setattr(fetch, "resolve_latest_cycle", lambda *a, **k: newest)
    assert fetch.era5_default_provider(datetime(2026, 12, 14), 24, now=now) == ("cds", newest)
    assert fetch.era5_default_provider(datetime(2026, 12, 10), 24, now=now) == ("arco", newest)
    monkeypatch.setattr(fetch, "cds_credentials_present", lambda: False)
    assert fetch.era5_default_provider(datetime(2026, 12, 14), 24, now=now) == ("arco", newest)


def test_the_request_file_has_its_own_flag(tmp_path, store, capsys):
    asked, _ = store
    out = tmp_path / "request"
    assert cli.main([*WINDOW, "--hours", "12", "--write-cds-request", "--out", str(out)]) == 0
    assert (out / "era5-cds-request.json").is_file() and not asked
    assert cli.main([*WINDOW, "--hours", "12", "--write-cds-request", "--era5-provider", "arco",
                     "--out", str(out)]) == 2
    assert "downloads nothing" in capsys.readouterr().err


def test_a_stopped_download_keeps_its_times_and_the_next_one_uses_them(tmp_path, store):
    asked, extract = store
    extract.stops = True
    assert cli.main([*WINDOW, "--hours", "12", "--out", str(tmp_path)]) == 2
    kept = tmp_path / ".era5-arco-kept"
    assert len(list(kept.iterdir())) == 2
    killed = tmp_path / ".era5-arco-abc123"
    killed.mkdir()
    (killed / "era5-combined.nc").write_bytes(b"half")
    extract.stops = False
    assert cli.main([*WINDOW, "--hours", "12", "--out", str(tmp_path)]) == 0
    assert asked[1]["keep_times"] == str(kept)
    assert sorted(path.name for path in tmp_path.iterdir() if not path.name.startswith(".woof")
                  and "lock" not in path.name) == ["era5-arco-acquisition.json", "era5-combined.nc"]


def test_a_longer_window_takes_the_hours_already_there(tmp_path, store, capsys):
    asked, _ = store
    assert cli.main([*WINDOW, "--hours", "24", "--out", str(tmp_path)]) == 0
    assert cli.main([*WINDOW, "--hours", "30", "--out", str(tmp_path)]) == 0
    assert asked[0]["reuse"] == [] and asked[1]["reuse"] == [str(tmp_path / "era5-combined.nc")]
    assert "holds 25 of the 31 times; reading the other 6" in capsys.readouterr().out
    assert len(json.loads((tmp_path / "era5-combined.nc").read_text())) == 31
    receipt = json.loads((tmp_path / "era5-arco-acquisition.json").read_text())
    assert receipt["request"]["hours"] == 30 and "reuse" not in receipt["request"]["native_request"]


def test_another_area_is_refused_in_a_sentence_and_the_file_stays(tmp_path, store, capsys):
    assert cli.main([*WINDOW, "--hours", "24", "--out", str(tmp_path)]) == 0
    before = (tmp_path / "era5-combined.nc").read_bytes()
    other = [*WINDOW[:-1], "40,-99,41,-98"]
    assert cli.main([*other, "--hours", "30", "--out", str(tmp_path)]) == 2
    said = capsys.readouterr().err
    assert "area: on disk" in said and "--force-refetch" in said and "Traceback" not in said
    assert (tmp_path / "era5-combined.nc").read_bytes() == before


class _Client:
    """A CDS that serves each request's text and stops after ``serves`` of them."""

    def __init__(self, serves):
        self.serves, self.asked = serves, []

    def retrieve(self, dataset, request):
        if len(self.asked) == self.serves:
            raise RuntimeError("connection reset")
        self.asked.append(dataset + json.dumps(request["day"] + request["time"]))
        text = self.asked[-1]

        class Result:
            content_length = len(text)

            @staticmethod
            def download(target):
                Path(target).write_text(text)
        return Result


def test_a_copernicus_retrieval_continues_and_extends(tmp_path, monkeypatch):
    class Passed:
        checks = ()

    monkeypatch.setattr(era5_acquisition, "_validate", lambda *a, **k: Passed)

    def run(hours, out, serves=99):
        client = _Client(serves)
        monkeypatch.setattr(era5_acquisition, "_client", lambda progress: client)
        era5_acquisition.retrieve_era5(cycle="1999-05-03T00", hours=hours, area="30,-99,31,-98",
                                       out=out, progress=lambda line: None)
        return client.asked

    straight = run(30, tmp_path / "straight")
    out = tmp_path / "stopped"
    with pytest.raises(ValueError):
        run(30, out, serves=1)
    again = run(30, out)
    assert len(again) == len(straight) - 1
    combined = "era5-combined.grib"
    assert (out / combined).read_bytes() == (tmp_path / "straight" / combined).read_bytes()
    assert not (out / ".era5-cds-kept").exists()

    longer = tmp_path / "longer"
    run(24, longer)
    added = run(30, longer)
    # The first day is whole in the 24 h file; only the second day's requests go out.
    assert added and all('"03"' not in request for request in added)
    assert (longer / combined).read_bytes() == (tmp_path / "straight" / combined).read_bytes()
