"""What an installed woof (a built wheel in a fresh environment) does with the GFS v17 fix files, its derivative
doors' recovery text and its notices.  Every test reads the package through ``import woof``, never through this
checkout's paths, so the same file runs against a wheel: ``pytest tests/test_gfs_v17_installed_paths.py`` from a
folder outside any checkout with the wheel installed.

THE BREAKAGES THESE PREVENT (engine audit of the 3.0.8 candidate, each reproduced on the built wheel):
  * GfsRadiation(nlay) and its twin, built without ``data_dir``, read the packaged folder the tables had left, and
    failed on the first table of a fresh install;
  * a folder of NOAA-named tables passed verification, and the CO2 and solar readers then opened runtime names only
    (the CO2 reader walked down to a 1956 file that does not exist);
  * a folder whose only CO2 years come after the forecast passed the check that the readers cannot use;
  * two threads staging one table shared a temporary file named by process id, and one failed its rename;
  * the override copy wrote the cache's table in place, so a reader could see part of it;
  * ``woof sensitivity --suite gfs_v17`` told the user to give ``--columns``, which its parser refuses;
  * recovery commands named generators that are in neither the wheel nor the sdist, with no word of where they are;
  * the SAMF module named a licence notice that does not exist;
  * NOTICE promised to fetch and check the C768 soil colour, which the fix-file manifest does not list.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import io
import os
import re
import shutil
import threading
import urllib.error
from pathlib import Path

import pytest

import woof
from woof.core import gfs_radiation as gr
from woof.core import gfs_radiation_fix as grf
from woof.core import gfs_radiation_inputs as gri

_ENV = ("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_FIX_DIR", "WOOF_GFS_PHOTOCHEM_DIR", "WOOF_GFS_MERRA2_DIR",
        "WOOF_GFS_RADIATION_URL_BASE", "WOOF_GFS_RADIATION_AUTO_FETCH", "WOOF_GFS_RADIATION_SKIP_VERIFY",
        "WOOF_OFFLINE")


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WOOF_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path


# ------------------------------------------------------------------------------------------------ table payloads
def _co2_text(year: int, co2g1: float = 420.0) -> str:
    """A CO2 history table in NOAA's layout: a header (year in columns 1-4, the upper-air mean in 99-105), then
    12 months x 12 latitude rows of 24 seven-character values."""
    head = f"{year:04d}".ljust(98) + f"{co2g1:7.2f}"
    rows = ["".join(f"{co2g1 + m + 0.01 * j:7.2f}" for _ in range(24)) for m in range(12) for j in range(12)]
    return "\n".join([head] + rows) + "\n"


def _solar_text() -> str:
    return "1882 2024 1990 2000 1360.80\n" + "".join(f"{y} {0.1 * (y % 11):.4f}\n" for y in range(1882, 2025))


def _payload(name: str) -> bytes:
    if name.startswith("co2historicaldata_"):
        return _co2_text(int(name[len("co2historicaldata_"):-4])).encode()
    if name == "solarconstant_noaa_an.txt":
        return _solar_text().encode()
    return f"mock-{name}".encode()


def _noaa_named_folder(folder: Path, monkeypatch, co2_years=(2023, 2024, 2025)) -> dict:
    """The real manifest's runtime names and NOAA aliases, with synthetic bytes pinned in place of NOAA's; every
    table that has a NOAA name is written under that name only."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = grf.load_radiation_fix_manifest()
    rows = []
    for e in manifest["radiation_files"]:
        row = dict(e)
        name = row["runtime_name"]
        keep = name in grf._CORE_RADIATION_FILES or name == "co2monthlycyc.txt" or (
            name.startswith("co2historicaldata_") and int(name[18:22]) in co2_years)
        payload = _payload(name)
        row["bytes"], row["sha256"] = len(payload), hashlib.sha256(payload).hexdigest()
        if keep:
            on_disk = row["aliases"][0] if row.get("aliases") else name
            (folder / on_disk).write_bytes(payload)
        rows.append(row)
    fake = dict(manifest, radiation_files=rows, photochem_files=[], merra2_files=[])
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: fake)
    return fake


# ------------------------------------------------------------------------------------------------ finding 1
def test_a_configuration_built_without_a_folder_reads_the_bound_forecasts_folder(clean_env, monkeypatch):
    calls = []

    def ensure(explicit=None, **kw):
        calls.append(explicit)
        return str(clean_env / "resolved")

    monkeypatch.setattr(grf, "ensure_radiation_data_dir", ensure)
    assert gr._data_dir() == str(clean_env / "resolved")
    assert calls == [None]


@pytest.mark.parametrize("route", ["forward", "twin", "fast"])
def test_explicit_table_folder_uses_the_verified_cache(clean_env, monkeypatch, route):
    """A configuration given ``data_dir`` resolves it as the bound forecast does: a partial folder is checked and
    completed from the verified cache, on the forward, its twin and the binary32 fast route alike."""
    from woof.ad.gfs_v17.radiation.twin import GfsRadiationTwin
    from woof.core.gfs_radiation_fast import GfsRadiationFast
    # The override lacks one core table. It and the mirror together supply all pinned files.
    override = clean_env / "partial"
    rows = _noaa_named_folder(override, monkeypatch)["radiation_files"]
    (override / rows[0]["runtime_name"]).unlink()
    mirror = clean_env / "mirror"
    mirror.mkdir()
    for row in rows:
        (mirror / row["runtime_name"]).write_bytes(_payload(row["runtime_name"]))
    monkeypatch.setenv("WOOF_GFS_RADIATION_URL_BASE", str(mirror))
    # Exercise both constructors up to the boundary between file resolution and NetCDF loading.
    class TableOpened(Exception):
        pass
    def check_table(path, band):
        assert Path(path) == grf.default_gfs_v17_cache_dir() / rows[0]["runtime_name"]
        assert Path(path).read_bytes() == _payload(rows[0]["runtime_name"])
        raise TableOpened
    import sys
    from types import ModuleType
    monkeypatch.setitem(sys.modules, "cupy", ModuleType("cupy"))
    monkeypatch.setattr(gr, "load_gas_table", check_table)
    with pytest.raises(TableOpened):
        if route == "fast":
            from woof import numerics
            monkeypatch.setattr(numerics, "mode", lambda: "fast")  # the battery runs strict; this route is fast-only
            GfsRadiationFast(55, precision="single", data_dir=override)
        else:
            (GfsRadiationTwin if route == "twin" else gr.GfsRadiation)(55, data_dir=override)


def test_radiation_module_names_the_reference_comparison():
    assert "tests/test_gfs_radiation.py" in gr.__doc__


def test_the_default_constructors_build_on_a_fresh_install():
    """On a card with NOAA's tables already fetched: GfsRadiation(nlay) and GfsRadiationTwin(nlay) with no folder."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no card")
    except Exception:
        pytest.skip("no card")
    if not (Path(grf.resolve_radiation_data_dir()) / "rrtmgp-data-lw-g128-210809.nc").is_file():
        pytest.skip("NOAA's radiation tables are not fetched on this machine (python -m woof.core.gfs_radiation_fix)")
    rad = gr.GfsRadiation(55)
    assert Path(rad.dir) == Path(grf.ensure_radiation_data_dir())
    from woof.ad.gfs_v17.radiation.twin import GfsRadiationTwin
    tw = GfsRadiationTwin(55)
    assert tw.lw["ngpt"] == rad.lw["ngpt"] == 128


# ------------------------------------------------------------------------------------------------ finding 2
def test_a_noaa_named_folder_that_passes_verification_serves_every_reader(clean_env, monkeypatch):
    folder = clean_env / "noaa"
    _noaa_named_folder(folder, monkeypatch)
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    assert Path(grf.ensure_radiation_data_dir(folder, year=2024)) == folder.resolve()

    m, glb = gri.co2_month_map(str(folder), 2024, 5)
    assert m.shape == (12, 24) and glb == pytest.approx(420.0e-6)
    co2map, co2glb = gr.co2_month(str(folder), 2024, 5)
    assert co2map.shape == (12, 24) and co2glb == pytest.approx(420.0e-6)
    # a forecast past the newest table extrapolates from it, as gas_update does
    _, glb_later = gri.co2_month_map(str(folder), 2027, 5)
    assert glb_later == pytest.approx((420.0 + 2.0 * (2027 - 2025)) * 1.0e-6)

    st = gri.solar_state(str(folder), 2024, 5, 21, 0)
    assert st.solcon > 1300.0
    solar = gr._pinned(str(folder), "solarconstant_noaa_an.txt")
    assert Path(solar).name == "global_solarconstant_noaa_an.txt"
    assert gr.solar_constant_noaa(solar, 2024) > 1300.0
    assert Path(gr._pinned(str(folder), "optics_DU.dat")).name == "optics_DU.v15_3.dat"


def test_noaa_named_tables_are_still_checked_by_size_and_sha256(clean_env, monkeypatch):
    folder = clean_env / "noaa"
    _noaa_named_folder(folder, monkeypatch)
    (folder / "global_co2historicaldata_2024.txt").write_bytes(_payload("co2historicaldata_2022.txt"))
    with pytest.raises(ValueError, match="co2historicaldata_2024.txt"):
        gri.co2_month_map(str(folder), 2024, 5)
    (folder / "global_solarconstant_noaa_an.txt").write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="solarconstant_noaa_an.txt"):
        gri.solar_state(str(folder), 2024, 5, 21, 0)


def test_only_co2_years_at_or_before_the_forecast_are_eligible(clean_env, monkeypatch):
    folder = clean_env / "later-only"
    _noaa_named_folder(folder, monkeypatch, co2_years=(2025,))
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="co2historicaldata"):
        grf.ensure_radiation_data_dir(folder, year=2024)
    with pytest.raises(FileNotFoundError, match="at or before 2024"):
        gri.co2_month_map(str(folder), 2024, 5)
    with pytest.raises(FileNotFoundError, match="at or before 2024"):
        gr.co2_month(str(folder), 2024, 5)
    assert Path(grf.ensure_radiation_data_dir(folder, year=2025)) == folder.resolve()


# ------------------------------------------------------------------------------------------------ finding 3
def test_two_threads_staging_one_table_both_get_the_checked_table(clean_env, monkeypatch):
    data = _solar_text().encode()
    entry = {"runtime_name": "solarconstant_noaa_an.txt", "aliases": [], "bytes": len(data),
             "sha256": hashlib.sha256(data).hexdigest(), "noaa_key": "fix/am/20220805/global_solarconstant_noaa_an.txt",
             "url": "https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/global_solarconstant_noaa_an.txt"}
    fake = {"schema": grf.GFS_RADIATION_MANIFEST_SCHEMA, "wheel_files": [], "radiation_files": [entry],
            "photochem_files": [], "merra2_files": []}
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: fake)
    dest = clean_env / "stage"
    fetched = threading.Barrier(2, timeout=10)
    moved = threading.Barrier(2, timeout=10)
    real_replace = os.replace

    class Body:
        def __init__(self):
            self.left = data

        def read(self, n=-1):
            out, self.left = (self.left, b"") if n is None or n < 0 else (self.left[:n], self.left[n:])
            return out

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=None):
        fetched.wait()                  # both writers hold the same table at once
        return Body()

    def replace(src, dst):
        try:
            moved.wait()                # both writers publish at once
        except threading.BrokenBarrierError:
            pass
        return real_replace(src, dst)

    monkeypatch.setattr(grf.os, "replace", replace)
    out = {}

    def run(i):
        try:
            out[i] = grf._stage_entry(entry, dest, urlopen_fn=opener, allow_network=True)
        except Exception as e:          # the record names what the losing thread saw
            out[i] = e

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert out == {0: dest / entry["runtime_name"], 1: dest / entry["runtime_name"]}, out
    assert (dest / entry["runtime_name"]).read_bytes() == data
    assert [p.name for p in dest.iterdir()] == [entry["runtime_name"]]


def test_a_publish_refused_once_as_windows_refuses_it_still_publishes_the_table(clean_env, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: on Windows the second of two writers moving a checked table into place at
    once was refused (PermissionError 13, public ci 48102746724, cpu windows-2025) by a bare os.replace, and its
    staging failed.  The publish goes through woof.filesystem_paths.replace_file_with_retry; the refusal is
    played here, once, on every platform."""
    data = _solar_text().encode()
    entry = {"runtime_name": "solarconstant_noaa_an.txt", "aliases": [], "bytes": len(data),
             "sha256": hashlib.sha256(data).hexdigest(), "noaa_key": "fix/am/20220805/global_solarconstant_noaa_an.txt",
             "url": "https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/global_solarconstant_noaa_an.txt"}
    fake = {"schema": grf.GFS_RADIATION_MANIFEST_SCHEMA, "wheel_files": [], "radiation_files": [entry],
            "photochem_files": [], "merra2_files": []}
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: fake)
    dest = clean_env / "stage"
    real_replace = os.replace
    refused = []

    def replace(src, dst):
        if not refused:
            refused.append(dst)
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst)

    # On Windows replace_file_with_retry renames with POSIX semantics first and reaches os.replace only when that
    # rename is refused. On the hosted runner the first rename succeeded, so nothing was refused and this test
    # failed (public ci 48251380541, cpu windows-2025). It is refused here too, so the retry runs on every platform.
    from woof import filesystem_paths

    def refuse_posix_rename(source, destination):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(filesystem_paths, "_windows_posix_replace", refuse_posix_rename)

    class Body(io.BytesIO):
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(os, "replace", replace)
    out = grf._stage_entry(entry, dest, urlopen_fn=lambda req, timeout=None: Body(data), allow_network=True)
    assert refused and out == dest / entry["runtime_name"]
    assert out.read_bytes() == data
    assert [p.name for p in dest.iterdir()] == [entry["runtime_name"]]


def test_the_override_copy_publishes_only_a_checked_whole_table(clean_env, monkeypatch):
    folder = clean_env / "partial"
    fake = _noaa_named_folder(folder, monkeypatch)
    (folder / "rrtmgp-data-sw-g112-210809.nc").unlink()          # a core table missing: the cache is filled
    mirror = clean_env / "mirror"
    mirror.mkdir()
    for e in fake["radiation_files"]:
        (mirror / e["runtime_name"]).write_bytes(_payload(e["runtime_name"]))
    cache = grf.default_gfs_v17_cache_dir()
    written = []
    real_copy = shutil.copyfile

    def copy(src, dst, *a, **k):
        written.append(Path(dst))
        return real_copy(src, dst, *a, **k)

    monkeypatch.setattr(grf.shutil, "copyfile", copy)
    got = grf.ensure_radiation_data_dir(folder, year=2024, auto_fetch=True, url_base=str(mirror))
    assert Path(got) == cache
    finals = {cache / e["runtime_name"] for e in fake["radiation_files"]}
    assert written and not [p for p in written if p in finals], "a table was written in place, not published whole"
    assert (cache / "co2historicaldata_2024.txt").read_bytes() == _payload("co2historicaldata_2024.txt")
    assert not list(cache.glob(".*.part"))


# ------------------------------------------------------------------------------------------------ finding 4
def _parser():
    from woof.ad import cli
    top = argparse.ArgumentParser(prog="woof")
    cli.register_cli(top.add_subparsers(dest="command"))
    return top


def test_the_sensitivity_door_names_only_what_its_parsers_take(monkeypatch, capsys):
    from woof.ad import cli
    from woof.ad.gfs_v17 import step as S
    monkeypatch.setattr(S, "coverage", lambda *a, **k: {"have": ["get_prs_fv3", "GFS_radiation"], "missing": []})
    top = _parser()
    args = top.parse_args(["sensitivity", "--steps", "1", "--measure", "T", "--suite", "gfs_v17"])
    assert cli._gfs_v17_door(args, "sensitivity") == 2
    text = capsys.readouterr().out
    # a whole command it names ("woof <door> --flag VALUE ..."), not the "woof <door>:" prefix of its own lines
    commands = re.findall(r"woof ((?:adjoint-test|sensitivity)(?![:\w-])(?: (?:--[a-z0-9-]+|[A-Za-z0-9_.]+))*)",
                          text)
    assert commands, text
    rest = text
    for c in commands:
        top.parse_args(c.split())                                  # every whole command it names parses
        rest = rest.replace(c, "")
    for flag in re.findall(r"(--[a-z0-9-]+)", rest):                # every bare flag is one this door takes
        assert flag in {a for act in _sub(top, "sensitivity")._actions for a in act.option_strings}, (flag, text)


def _sub(top, name):
    for act in top._actions:
        if isinstance(act, argparse._SubParsersAction):
            return act.choices[name]
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------ finding 5
def test_recovery_commands_say_where_their_generators_are(monkeypatch):
    noahmp = pytest.importorskip("woof.ad.gfsv17.noahmp")
    monkeypatch.setattr(noahmp, "forward_source_matches", lambda: False)
    with pytest.raises(noahmp.ForwardChanged) as nm:
        noahmp.NoahmpGFSTwin()
    from woof.ad.tempo_gfs import generate
    monkeypatch.setattr(generate, "forward_digests", lambda directory=None: {"tempo_moved.cuh": "0" * 64})
    with pytest.raises(RuntimeError) as tempo:
        generate.check_pins()
    for msg in (str(nm.value), str(tempo.value)):
        tools = re.findall(r"tools/[A-Za-z0-9_/.-]+\.py", msg)
        assert tools, msg
        assert f"source checkout of woof {woof.__version__}" in msg, msg
        assert "not in the wheel or sdist" in msg, msg
        root = _source_root()
        if root is not None:                                        # in a checkout the named scripts exist
            assert all((root / t).is_file() for t in tools), tools


def _source_root() -> Path | None:
    root = Path(woof.__file__).resolve().parents[1]
    return root if (root / "pyproject.toml").is_file() and (root / "tools").is_dir() else None


def test_the_samf_guide_says_where_its_reference_harness_is():
    root = _source_root()
    guide = root / "docs" / "samf-ccpp.md" if root is not None else None
    if guide is not None and guide.is_file():
        text = guide.read_text(encoding="utf-8")
    elif sdist := os.environ.get("WOOF_TEST_SDIST"):
        import tarfile
        with tarfile.open(sdist, "r:gz") as archive:
            prefix = f"gpuwm-{woof.__version__}/"
            assert not any(name.startswith(prefix + "tools/samf_ccpp_reference") for name in archive.getnames())
            text = archive.extractfile(prefix + "docs/samf-ccpp.md").read().decode()
    else:
        pytest.skip("set WOOF_TEST_SDIST to check the source guide beside an installed wheel")
    i = text.index("tools/samf_ccpp_reference")
    assert "source checkout" in text[i:i + 200] and "not in the wheel" in text[i:i + 200]


# ------------------------------------------------------------------------------------------------ finding 6
def _licence_files() -> set[str]:
    """Licence and notice files beside the imported woof: the checkout's licenses/ folder when woof is imported
    from one, else the installed distribution's licence files."""
    root = _source_root()
    if root is not None and (root / "licenses").is_dir():
        return {p.name for p in (root / "licenses").iterdir()}
    names = set()
    try:
        for f in importlib.metadata.files("woof") or ():
            parts = Path(str(f)).parts
            if "licenses" in parts[1:]:
                names.add(parts[-1])
    except importlib.metadata.PackageNotFoundError:
        pass
    return names


def test_every_licence_notice_the_sources_name_is_distributed():
    shipped = _licence_files()
    if not shipped:
        pytest.skip("no installed distribution metadata and no source tree licences folder")
    pkg = Path(woof.__file__).resolve().parent
    named = {}
    for py in pkg.rglob("*.py"):
        for m in re.findall(r"licenses/((?:NOTICE|LICENSE)-[A-Za-z0-9_.-]*?\.txt)", py.read_text(encoding="utf-8",
                                                                                                errors="replace")):
            named.setdefault(m, py.relative_to(pkg.parent).as_posix())
    assert "NOTICE-CCPP-SAMF.txt" in named
    missing = {n: where for n, where in named.items() if n not in shipped}
    assert not missing, missing
    from woof.core import samf_ccpp
    assert "licenses/NOTICE-CCPP-SAMF.txt" in inspect.getsource(samf_ccpp).split('"""')[1]


# ------------------------------------------------------------------------------------------------ finding 7
def _notice_text() -> str:
    """The NOTICE beside the imported woof: the checkout's when woof is imported from one, else the installed
    distribution's."""
    root = _source_root()
    if root is not None and (root / "NOTICE").is_file():
        return (root / "NOTICE").read_text(encoding="utf-8")
    try:
        for f in importlib.metadata.files("woof") or ():
            if Path(str(f)).name == "NOTICE" and "licenses" in Path(str(f)).parts:
                return Path(f.locate()).read_text(encoding="utf-8")
    except importlib.metadata.PackageNotFoundError:
        pass
    pytest.skip("no NOTICE reachable")


def test_notice_promises_fetching_and_checking_only_for_manifest_files():
    text = " ".join(_notice_text().split())
    i = text.index("NOAA's GFS fix files the suite reads")
    fetched = text[i:text.index("are not in this package", i)]
    listed = " ".join(e["runtime_name"] for g in ("radiation_files", "photochem_files", "merra2_files")
                      for e in grf.load_radiation_fix_manifest()[g]).lower()
    if "soil" in fetched.lower():
        assert "soil" in listed, "NOTICE says soil colour is fetched and checked; the manifest lists no soil file"
    assert "--soil-color-tile" in text and "SOIL_COLOR_PINS" in text


class _TableServer:
    """Answers with ``payload``; ``script`` says what each early request gets instead."""

    def __init__(self, payload, script=()):
        self.payload, self.script, self.asked = payload, list(script), 0

    def __call__(self, request, timeout=None):
        import http.client
        self.asked += 1
        fault = self.script.pop(0) if self.script else None
        if fault == "dropped":
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        if isinstance(fault, int):
            raise urllib.error.HTTPError(request.full_url, fault, "refused", {}, None)
        body = self.payload[:len(self.payload) // 2] if fault == "cut short" else self.payload
        answer = io.BytesIO(body)
        answer.headers = {"Content-Length": str(len(self.payload))}
        return answer


def _small_table(monkeypatch, payload):
    fix = grf
    entry = {"runtime_name": "small_table.txt", "url": "https://tables.invalid/small_table.txt",
             "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    monkeypatch.setattr(fix, "manifest_entry", lambda name, manifest=None: entry)
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    waits = []
    monkeypatch.setattr("time.sleep", waits.append)
    return fix, entry, waits


def test_a_table_download_the_server_drops_is_asked_for_again(tmp_path, monkeypatch):
    payload = b"solar constant\n" * 100
    fix, entry, waits = _small_table(monkeypatch, payload)
    server = _TableServer(payload, ["dropped", "cut short", 503])
    got = fix._stage_entry(entry, tmp_path / "tables", urlopen_fn=server, allow_network=True)
    assert got.read_bytes() == payload
    assert server.asked == 4 and waits == [2.0, 4.0, 8.0]
    assert [p.name for p in (tmp_path / "tables").iterdir()] == ["small_table.txt"]


def test_a_wrong_or_missing_table_is_not_asked_for_again(tmp_path, monkeypatch):
    payload = b"solar constant\n" * 100
    fix, entry, waits = _small_table(monkeypatch, payload)
    wrong = _TableServer(b"another table!\n" * 100)
    with pytest.raises(ValueError):
        fix._stage_entry(entry, tmp_path / "tables", urlopen_fn=wrong, allow_network=True)
    missing = _TableServer(payload, [404])
    with pytest.raises(urllib.error.HTTPError):
        fix._stage_entry(entry, tmp_path / "tables", urlopen_fn=missing, allow_network=True)
    assert (wrong.asked, missing.asked, waits) == (1, 1, [])
    assert not list((tmp_path / "tables").iterdir())
