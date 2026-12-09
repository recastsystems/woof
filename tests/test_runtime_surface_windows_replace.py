"""The runtime-surface append survives a destination another handle holds.

GitHub issue #6: an HRRR run on Windows 11 stopped in its fetch with
``[WinError 5] Access is denied`` on the rename of the runtime-surface
scratch copy (``.runtime-surface-*/combined.grib2``) over the soil file it
extends.  The append ended in a bare ``os.replace`` (MoveFileExW), which
Windows refuses whenever any other handle is open on the destination at
that instant: a virus scan or indexer reading the 400 MB soil file rw_fetch
has just closed, or a stat.  The rename now goes through
``filesystem_paths.replace_file_with_retry`` (POSIX rename semantics, then
about 4 s of backoff), and a lead whose every field fell back appends
nothing and renames nothing.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path

import pytest

from woof import runtime_surface_fetch as rsf
from woof.source_adapters import get_source_adapter

CYCLE = datetime(2026, 10, 15, 0)
SOIL = b"GRIB-soil" * 4096
RECORD = b"GRIB-veg-record"


def _fake_published_record(monkeypatch):
    """rw_fetch hands back one wrfsfc file whose VEG record is selected."""
    from woof import fetch, rustwx_fetch

    def run_fetch(binary, *, out, **kwargs):
        name = "hrrr.t00z.wrfsfcf24.grib2"
        (Path(out) / name).write_bytes(RECORD)
        return {"files": [{"name": name, "mode": "idx-subset", "sha256": "0" * 64,
                           "grib_url": "https://example.invalid/" + name}]}

    def extract(original, field, numeric_selector):
        Path(field).write_bytes(Path(original).read_bytes())

    monkeypatch.setattr(rustwx_fetch, "write_pattern_file", lambda *a, **k: None)
    monkeypatch.setattr(rustwx_fetch, "run_fetch", run_fetch)
    monkeypatch.setattr(rsf, "extract_runtime_record", extract)
    monkeypatch.setattr(fetch, "count_grib2_messages", lambda path: 1)


def _append(soil):
    return rsf.append_runtime_surface_records(
        soil, adapter=get_source_adapter("hrrr"), cycle=CYCLE, lead=24,
        host="s3", binary=Path("rw_fetch"), progress=lambda *a: None)


def test_a_refused_first_rename_does_not_stop_the_fetch(tmp_path, monkeypatch):
    """Windows' answer while another handle holds the soil file, twice, then free."""
    _fake_published_record(monkeypatch)
    soil = tmp_path / "hrrr.t00z.soilf24.grib2"
    soil.write_bytes(SOIL)
    real_replace, refusals = os.replace, []

    def replace(source, destination):
        if len(refusals) < 2:
            refusals.append(os.fspath(destination))
            raise PermissionError(13, "Access is denied", os.fspath(source))
        return real_replace(source, destination)

    # On Windows the POSIX-semantics rename succeeds first and never asks
    # os.replace; elsewhere the backoff meets the two refusals and goes on.
    monkeypatch.setattr(os, "replace", replace)
    (row,) = _append(soil)
    assert row["field"] == "VEGFRA" and row["bytes"] == len(RECORD)
    assert soil.read_bytes() == SOIL + RECORD
    assert not list(tmp_path.glob(".runtime-surface-*"))


def test_a_lead_that_appends_nothing_renames_nothing(tmp_path, monkeypatch):
    from woof import rustwx_fetch

    def run_fetch(binary, *, out, **kwargs):
        raise rustwx_fetch.RwFetchError(
            "fetch", "1 of 1 --var-pattern selectors matched no index record "
            "(first: VEG:surface); refusing to download a silently smaller "
            "subset", returncode=rustwx_fetch.EXIT_REFUSED)

    def run_probe(binary, **kwargs):
        url = ("https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20261015/"
               "conus/hrrr.t00z.wrfsfcf24.grib2")
        return {"schema": rustwx_fetch.PROBE_REPORT_SCHEMA, "hours": [{
            "forecast_hour": 24, "source": "aws", "grib_url": url,
            "idx_url": url + ".idx", "mode": "idx-subset",
            "probe": {"idx_record_count": 148}}]}

    monkeypatch.setattr(rustwx_fetch, "write_pattern_file", lambda *a, **k: None)
    monkeypatch.setattr(rustwx_fetch, "run_fetch", run_fetch)
    monkeypatch.setattr(rustwx_fetch, "run_probe", run_probe)

    def replace(source, destination):
        raise AssertionError(f"renamed {source} over {destination}")

    monkeypatch.setattr(os, "replace", replace)
    soil = tmp_path / "hrrr.t00z.soilf24.grib2"
    soil.write_bytes(SOIL)
    (row,) = _append(soil)
    assert row["fallback_id"] == "static-greenfrac-monthly-climatology"
    assert soil.read_bytes() == SOIL


def _open_like_a_scanner(path):
    """A read handle shared for read, write and delete, as scanners open files."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                     ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.HANDLE)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.CreateFileW(os.fspath(path), 0x80000000, 0x7, None, 3, 0x80, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    return lambda: kernel32.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows rename semantics")
@pytest.mark.parametrize("holder", ["scanner", "python-open"])
def test_windows_soil_file_held_open_at_the_rename(tmp_path, monkeypatch, holder):
    """The reported failure on a real NTFS rename: a handle on the destination.

    ``scanner`` shares delete (a virus scan, an indexer) and is held for the
    whole append; ``python-open`` is Python's own ``open``, which does not
    share delete, released 1 s in, inside the helper's backoff.
    """
    _fake_published_record(monkeypatch)
    soil = tmp_path / "hrrr.t00z.soilf24.grib2"
    soil.write_bytes(SOIL)
    if holder == "scanner":
        release = _open_like_a_scanner(soil)
        try:
            _append(soil)
        finally:
            release()
    else:
        stream = open(soil, "rb")
        timer = threading.Timer(1.0, stream.close)
        timer.start()
        try:
            _append(soil)
        finally:
            timer.join()
    assert soil.read_bytes() == SOIL + RECORD
