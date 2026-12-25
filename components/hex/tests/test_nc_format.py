"""``--nc-format`` writes the format it names, and the receipt says what was written (woof.hex.render_door)."""

from __future__ import annotations

import argparse
import json
import subprocess

import netCDF4
import pytest

from woof.hex import export_door, render_door

KINDS = {"netcdf4": "NETCDF4", "cdf5": "NETCDF3_64BIT_DATA", "cdf2": "NETCDF3_64BIT_OFFSET", "cdf1": "NETCDF3_CLASSIC"}


def _file(path, word):
    with netCDF4.Dataset(path, "w", format=KINDS[word]) as data:
        data.createDimension("x", 1)
    return path


@pytest.mark.parametrize("word", sorted(KINDS))
def test_a_file_s_own_bytes_say_what_it_is(tmp_path, word):
    assert render_door.written_format(_file(tmp_path / f"{word}.nc", word)) == word
    assert render_door.written_format(tmp_path / "none.nc") is None


@pytest.mark.parametrize("word, flag, compression", [("netcdf4", "cdf5", None), ("cdf5", "cdf5", "none"),
                                                      ("cdf2", "cdf2", "none")])
def test_the_converter_is_told_to_write_the_format_named(monkeypatch, tmp_path, word, flag, compression):
    monkeypatch.delenv(render_door.COMPRESSION_ENV, raising=False)
    monkeypatch.setenv(render_door.COMPRESSION_ENV_LEGACY, "1")
    seen = {}

    def run(command, *, log_prefix, env=None):
        seen.update(command=command, env=env)
        (tmp_path / "convert-report.json").write_text(json.dumps({"frames": []}))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(render_door, "_run", run)
    render_door.convert_frames(tmp_path / "rw_mpas_convert", histories=[tmp_path / "h.nc"], mesh=tmp_path / "m.nc",
                               scratch=tmp_path, window="mesh", field_set="full", simulation_start=None, nc_format=word)
    assert seen["command"][seen["command"].index("--format") + 1] == flag
    if compression is None:
        assert seen["env"] is None, "compressed netCDF-4 is what the converter writes by itself"
    else:
        assert seen["env"][render_door.COMPRESSION_ENV] == compression
        assert render_door.COMPRESSION_ENV_LEGACY not in seen["env"] and "PATH" in seen["env"]


def test_the_receipt_and_a_second_export_go_by_the_file(monkeypatch, tmp_path):
    monkeypatch.delenv(render_door.COMPRESSION_ENV, raising=False)
    history, frame = _file(tmp_path / "h.nc", "netcdf4"), _file(tmp_path / "f.nc", "netcdf4")
    assert export_door._format_of([{"frame": str(frame)}], "cdf5") == "netcdf4"
    row = {"window": "mesh", "field_set": "full", "remap": "product", "nc_format": "cdf5", "domain": 1,
           "history": str(history), "history_identity": export_door._history_identity(str(history)), "frame": str(frame),
           "bytes": frame.stat().st_size}
    entry = {"window": "mesh", "domain": 1}
    kept = {word: len(export_door._reusable([row], entry, field_set="full", remap="product", nc_format=word))
            for word in render_door.NC_FORMATS}
    assert kept == {"netcdf4": 1, "cdf5": 0, "cdf2": 0}
    monkeypatch.setenv(render_door.COMPRESSION_ENV, "none")
    assert render_door.asked_format("netcdf4") == "cdf5" and render_door.asked_format("cdf2") == "cdf2"


def test_compressed_is_the_default_of_both_commands():
    for add in (render_door.add_render_arguments, export_door.add_export_arguments):
        parser = argparse.ArgumentParser()
        add(parser)
        assert parser.get_default("nc_format") == "netcdf4"
