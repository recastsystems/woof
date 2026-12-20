"""The credit a start's licence asks for, on every map and receipt of a run (woof.hex.start_credit).

THE BREAKAGE THESE PREVENT (19 Dec 2026): the two GraphCast rows named CC BY 4.0 weights and no credit; `woof hex
products` on a finished run dropped the credit its own forecast had drawn; a GFS run ordered by a command that started
from IFS carried ECMWF's line; and no ensemble map carried a line at all.
"""

from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import init_sources as src
from woof.hex import render_door, start_credit as sc

GOOGLE_C3S = "© Google LLC, CC BY 4.0; Copernicus C3S 2026; modified"
ECMWF = "© 2026 ECMWF, CC BY 4.0, modified"


@pytest.fixture(autouse=True)
def no_line_set(monkeypatch):
    for name in (sc.SOURCE_CREDIT_ENV, sc.CREDIT_ROW_ENV, "RUSTWX_THEME"):
        monkeypatch.setenv(name, "x")   # recorded, so whatever a test sets is put back
        monkeypatch.delenv(name)


def _start(folder, source, cycle="2026-12-08_06:00:00", row=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "init.nc").write_bytes(b"")
    (folder / sc.INIT_RECORD).write_text(json.dumps({"source": source, "cycle": cycle, "row": row or {"id": source}}))
    return folder / "init.nc"


def test_every_row_whose_licence_asks_for_a_credit_names_it():
    rows = src.load_table()["sources"]
    lacking = []
    for row in rows:
        if row.get("status") == "refused":
            continue
        licence = json.dumps(row["license"], ensure_ascii=False)
        asks = re.search(r"CC[- ]BY|with attribution|; attribution:", licence) or (
            (row.get("generation") or {}).get("ic_source") in ("era5", "ifs"))
        if asks and not row.get("map_credit"):
            lacking.append(row["id"])
        if row.get("generation") and asks and not row.get("attribution"):
            lacking.append(row["id"] + " (no attribution for the receipt)")
    assert not lacking
    # A line is printed beside the map's own words, so it stays near the widest source slot (69 characters).
    assert max(len(sc.words(r, "2026") or "") for r in rows) <= 69


@pytest.mark.parametrize("name", ["earth2-graphcast-operational", "earth2-graphcast-small"])
def test_the_graphcast_rows_credit_google_and_the_era5_they_start_from(name):
    row = sc.table_row(name)
    assert row["license"]["weights"] == {"name": "CC BY 4.0", "source": "https://storage.googleapis.com/dm_graphcast/LICENSE"}
    assert sc.words(row, "2026-12-08T06") == GOOGLE_C3S
    for phrase in ("Google LLC", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "modified",
                   "not a forecast of Google", "Copernicus Climate Change Service information"):
        assert phrase in row["attribution"]


def test_a_run_drawn_later_keeps_the_credit_its_start_asks_for(tmp_path):
    init = _start(tmp_path / "init", "earth2-graphcast-small")
    assert sc.for_maps(init) == GOOGLE_C3S
    # A record an earlier version wrote names the row and no line.
    old = _start(tmp_path / "old", "ifs", row={"id": "ifs", "license": "CC-BY-4.0 (ECMWF open data)"})
    assert sc.for_maps(old) == ECMWF
    # The init is gone: the forecast's own receipt still says it.
    run = tmp_path / "forecast"
    (run / "history").mkdir(parents=True)
    (run / "forecast-receipt.json").write_text(json.dumps({"init": {"path": "/gone/init.nc"}, sc.RECORD_KEY: sc.init_record(init)}))
    for frame in (run / "history.2026-12-08_06.00.00.nc", run / "history" / "history.2026-12-08_06.00.00.nc"):
        assert sc.for_maps(run / "meta" / "zgrid.nc", [frame]) == GOOGLE_C3S


@pytest.mark.parametrize("words, line", [
    ("earth2-graphcast-small 2026-12-08T06; global row global-60km", GOOGLE_C3S),
    ("IFS 2026-12-08T06 (woof hex init-source)", ECMWF),
    ("GFS 2026-12-08T06 (woof hex init-source)", ""),
    ("staged analysis", "")])
def test_an_mpas_suite_run_whose_init_is_gone_is_credited_from_its_request(tmp_path, words, line):
    """Such a run writes native-physics-request.json and no forecast-receipt.json (a real 120 km gfs_v17 run)."""
    (tmp_path / "native-physics-request.json").write_text(json.dumps(
        {"init": "/gone/init.nc", "grid": "/gone/grid.nc", "init_source": words, "start": "2026-12-08_06:00:00"}))
    assert sc.for_maps(tmp_path / "meta" / "zgrid.nc", [tmp_path / "history.2026-12-08_06.00.00.nc"]) == line


def test_a_start_that_asks_for_nothing_gets_no_line_even_inside_another_run(tmp_path):
    sc.credit_start("ifs", "2026-12-08T06")
    assert os.environ[sc.SOURCE_CREDIT_ENV] == ECMWF
    assert sc.for_maps() == ECMWF
    gfs = _start(tmp_path / "gfs", "gfs")
    assert sc.for_maps(gfs) == ""
    assert sc.asks(sc.init_record(gfs)) is None
    sc.credit_start("icon", "2026-12-08T06")
    assert os.environ[sc.SOURCE_CREDIT_ENV] == "Source: Deutscher Wetterdienst, CC BY 4.0, modified"
    sc.credit_start("gfs", "2026-12-08T06")
    assert sc.SOURCE_CREDIT_ENV not in os.environ and sc.CREDIT_ROW_ENV not in os.environ


def test_a_hosts_line_wins_everywhere(tmp_path, monkeypatch):
    monkeypatch.setenv(sc.SOURCE_CREDIT_ENV, "  host\n words ")
    sc.credit_start("ifs", "2026-12-08T06")
    assert sc.CREDIT_ROW_ENV not in os.environ
    assert sc.for_maps(_start(tmp_path / "i", "earth2-graphcast-small")) == "host words"


def test_the_render_door_draws_the_runs_own_line(tmp_path):
    init = _start(tmp_path / "init", "earth2-graphcast-operational")
    theme = render_door.source_credit_theme(tmp_path, None, 1800, 1000, sc.for_maps(init))
    assert json.loads(open(theme, encoding="utf-8").read()) == {"text": {"source_label": f"WOOF-HEX-A · {GOOGLE_C3S}"}}
    assert render_door.source_credit_theme(tmp_path, None, 1800, 1000, "") is None


def test_several_starts_are_credited_once_each():
    assert sc.joined([ECMWF, None, "", ECMWF, GOOGLE_C3S]) == f"{ECMWF} · {GOOGLE_C3S}"
    assert sc.on_source("Init IFS-ENS 2026-12-08 06Z x8", ECMWF) == f"Init IFS-ENS 2026-12-08 06Z x8 · {ECMWF}"
    assert sc.on_source("woof hex sensitivity", "") == "woof hex sensitivity"


def test_a_cf_plane_heads_its_map_with_the_credit(tmp_path):
    from netCDF4 import Dataset
    from datetime import datetime
    from woof.hex.ad_doors import write_cf_plane
    host = SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray)
    lon, lat = np.meshgrid(np.arange(0.0, 4.0), np.arange(0.0, 3.0))
    write_cf_plane(tmp_path / "p.nc", host, lat, lon, datetime(2026, 12, 8), "x", "K", np.zeros((3, 4), "f4"),
                   "woof hex sensitivity", GOOGLE_C3S)
    with Dataset(tmp_path / "p.nc") as ds:
        assert ds.source == f"woof hex sensitivity · {GOOGLE_C3S}"


def test_an_ensembles_label_carries_its_members_credit(tmp_path):
    from woof.hex.ensemble_products import credited_label
    members = [{"init": _start(tmp_path / f"m{k}", name), "frames": {}, "forecast": tmp_path / f"f{k}"}
               for k, name in enumerate(("ifs-ens", "ifs-ens", "gefs", "icon"))]
    label = "Init IFS-ENS 2026-12-08 06Z x4"
    assert credited_label(label, members[:2]) == (f"{label} · {ECMWF}", ECMWF)
    both = f"{ECMWF} · Source: Deutscher Wetterdienst, CC BY 4.0, modified"
    assert credited_label(label, members) == (f"{label} · {both}", both)
    assert credited_label(label, members[2:3]) == (label, "")
