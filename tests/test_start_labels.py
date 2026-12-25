"""A map says what its run started from, and carries the credit that data asks for."""
from __future__ import annotations

from datetime import datetime

import netCDF4
import pytest

from woof import render, rustwx, start_labels
from woof.source_adapters import source_adapters

START = datetime(2026, 12, 21)


@pytest.fixture(autouse=True)
def _no_host_credit(monkeypatch):
    monkeypatch.delenv(rustwx.SOURCE_CREDIT_ENV, raising=False)


def _file(path, **attributes):
    with netCDF4.Dataset(path, "w") as ds:
        ds.setncatts({"GPUWM_VERSION": "3.0.18", **attributes})
    return path


@pytest.mark.parametrize("source, line", [
    ("ecmwf-open-data", "ECMWF IFS start \u00b7 \u00a9 2026 ECMWF, CC BY 4.0, modified"),
    ("era5", "ERA5 reanalysis start \u00b7 Contains modified Copernicus Climate Change Service information 2026"),
    ("icon-global", "ICON global start \u00b7 Data: Deutscher Wetterdienst, modified"),
    ("gem-hrdps", "GEM HRDPS start \u00b7 Data source: Environment and Climate Change Canada, modified"),
    ("hrrr", "HRRR start"),
    ("gfs", "GFS start"),
])
def test_a_maps_source_line_names_the_start_and_its_credit(tmp_path, source, line):
    path = _file(tmp_path / "wrfout_d01_a.nc", **start_labels.start_label_attrs(source, START))
    assert render.source_label_for(path) == f"{render.default_source_label()} \u00b7 {line}"


def test_every_runnable_source_names_its_model_and_every_foreign_one_its_credit():
    foreign = ("ECMWF", "ERA5", "ICON", "DWD", "GEM ", "Canadian")
    for adapter in source_adapters():
        if not adapter.runnable or adapter.source_id in ("mapped", "wrf", "ngen-csv"):
            continue
        assert start_labels.start_model(adapter.source_id), adapter.source_id
        if any(word in adapter.display_name for word in foreign) and not adapter.source_id.startswith("earth2"):
            assert start_labels.start_credit(adapter.source_id, 2026), adapter.source_id


def test_a_file_without_the_attributes_and_an_unnamed_source_say_what_they_said(tmp_path):
    assert start_labels.start_label_attrs("mapped", START) == start_labels.start_label_attrs(None, START) == {}
    assert render.source_label_for(_file(tmp_path / "wrfout_d01_b.nc")) == render.default_source_label()


def test_the_doors_own_credit_is_written_and_printed_once(tmp_path, monkeypatch):
    monkeypatch.setenv(rustwx.SOURCE_CREDIT_ENV, "\u00a9 Google LLC, modified")
    attrs = start_labels.start_label_attrs("ecmwf-open-data", START)
    path = _file(tmp_path / "wrfout_d01_c.nc", **attrs)
    label = render.source_label_for(path)
    assert label.count("Google") == 1 and "ECMWF IFS start" in label and "CC BY" not in label
    monkeypatch.delenv(rustwx.SOURCE_CREDIT_ENV)
    assert render.source_label_for(path) == label


def test_the_history_writers_attributes_carry_them(monkeypatch):
    from woof import runtime
    from woof.io import wrfout
    monkeypatch.setattr(wrfout, "wrf_global_attrs", lambda *args, **kwargs: {"GRID_ID": 1})
    written = runtime._global_wrf_attrs(object(), START, source="ecmwf-open-data")
    assert written["GPUWM_START_MODEL"] == "ECMWF IFS"
    assert written["GPUWM_START_CREDIT"] == "\u00a9 2026 ECMWF, CC BY 4.0, modified"
    assert not [name for name in runtime._global_wrf_attrs(object(), START) if name.startswith("GPUWM_START_")]


def test_a_map_of_several_starts_names_each_model_and_credit_once(monkeypatch):
    from datetime import datetime

    from woof.start_labels import label_of_starts, start_label_attrs

    monkeypatch.delenv("WOOF_SOURCE_CREDIT", raising=False)
    when = datetime(2026, 12, 7)
    rows = [start_label_attrs(source, when) for source in ("hrrr", "ecmwf-open-data", "hrrr", "ecmwf-open-data")]
    words = label_of_starts("WOOF 3", rows)
    assert words.startswith("WOOF 3 \u00b7 ") and " and ECMWF IFS start \u00b7 " in words
    assert words.count("ECMWF, CC BY 4.0") == 1
    assert label_of_starts("WOOF 3", rows[:1]).endswith(" start")
    assert label_of_starts("WOOF 3", [{}, {}]) is None


def test_a_start_of_its_own_gives_the_name_and_both_publishers_get_their_credit(tmp_path):
    """An HRRR start with GFS at the edges was labelled "GFS start": the run's source is the one of its edges."""
    from types import SimpleNamespace

    receipt = {"initial_source": {"source": "hrrr-native", "blend": {"blend": "hrrr-gfs"}}}
    for prepared in (SimpleNamespace(source="gfs-pressure", proof=receipt),
                     SimpleNamespace(source="gfs-pressure", source_identity=receipt),
                     SimpleNamespace(source="gfs-pressure", proof={}, cache_identity={"source_identity": receipt})):
        own = start_labels.separate_start(prepared)
        attrs = start_labels.start_label_attrs(prepared.source, START, own)
        assert start_labels.start_line(attrs) == "HRRR start"
    assert start_labels.separate_start(SimpleNamespace(source="gfs", proof={}, cache_identity={})) is None
    assert start_labels.separate_start(SimpleNamespace(source="gfs")) is None

    # The name is the start's; the edges' publisher is still credited, and each of two publishers once.
    ecmwf = start_labels.start_credit("ecmwf-open-data", 2026)
    dwd = start_labels.start_credit("icon-global", 2026)
    path = _file(tmp_path / "wrfout_d01_a.nc", **start_labels.start_label_attrs("ecmwf-open-data", START, "hrrr-native"))
    assert render.source_label_for(path).endswith(f" \u00b7 HRRR start \u00b7 {ecmwf}")
    both = start_labels.start_label_attrs("ecmwf-open-data", START, "icon-global")
    assert start_labels.start_line(both) == f"ICON global start \u00b7 {dwd} \u00b7 {ecmwf}"
    words = start_labels.label_of_starts("WOOF 3", [both, start_labels.start_label_attrs("ecmwf-open-data", START)])
    assert words.count(ecmwf) == words.count(dwd) == 1
