"""The HRRR start carries HRRR's own vertical velocity and numbers on the native route.

THE BREAKAGE THIS PREVENTS (Portland, HRRR 14 Dec 2026 15Z, 2 km over 1,024 km): the native route started from
HRRR's mass with W = 0 and every number 0; reflectivity drawn from zero numbers put 20 dBZ or more over 8.5 % of the
start against 2.7 % with HRRR's own numbers, and the start had no vertical motion anywhere.
"""
import argparse
import json

import pytest


def test_omega_is_a_gated_extra_beside_the_numbers():
    from woof.ingest.native_extras import EXTRA_GATES, gate_extra_fields, requested_extra_fields

    assert EXTRA_GATES["OMEGA"] == "PASS discipline=0 category=2 parameter=8 level_type=105"
    assert requested_extra_fields(("QNR", "OMEGA", "QNC", "QNI")) == ("OMEGA", "QNC", "QNI", "QNR")
    gate = {"extra_fields": "OMEGA,QNC", "extra_OMEGA": EXTRA_GATES["OMEGA"], "extra_QNC": EXTRA_GATES["QNC"]}
    assert gate_extra_fields(gate) == ("OMEGA", "QNC")
    with pytest.raises(ValueError):
        gate_extra_fields({**gate, "extra_OMEGA": "PASS discipline=0 category=2 parameter=9 level_type=105"})
    with pytest.raises(ValueError):
        requested_extra_fields(("VVEL",))


def test_the_subset_selects_vvel_on_all_fifty_levels_for_omega():
    from tools import download_hrrr_native_subset as subset

    extras = ("OMEGA", "QNC", "QNI", "QNR")
    assert subset.atmosphere_record_count(extras=extras) == subset.ATMOSPHERE_RECORD_COUNT + 4 * 50
    selectors = subset.atmosphere_selectors(extras)
    assert "VVEL:1 hybrid level" in selectors and "VVEL:50 hybrid level" in selectors
    assert "VVEL:1 hybrid level" not in subset.atmosphere_selectors()


def test_the_native_route_fetch_asks_for_the_start_extras(tmp_path):
    from woof.preparation_assets import HRRR_START_EXTRAS, hrrr_start_fetch_hints

    assert HRRR_START_EXTRAS == ("OMEGA", "QNC", "QNI", "QNR")
    hints = {"source": "hrrr", "cycle": "2026-12-14T15"}
    assert hrrr_start_fetch_hints(hints)["native_extras"] == "OMEGA,QNC,QNI,QNR"
    assert "native_extras" not in hrrr_start_fetch_hints({"source": "gfs", "cycle": "2026-12-14T12"})
    assert hrrr_start_fetch_hints({}) == {}


def test_the_fetch_cli_reads_native_extras_through_the_gate_table():
    from woof.fetch import _native_extras_argument

    assert _native_extras_argument(argparse.Namespace(native_extras="QNR,OMEGA")) == ("OMEGA", "QNR")
    assert _native_extras_argument(argparse.Namespace(native_extras="")) == ()
    assert _native_extras_argument(argparse.Namespace()) == ()
    assert _native_extras_argument(argparse.Namespace(source="gfs", native_extras=None)) == ()
    assert _native_extras_argument(argparse.Namespace(source="hrrr", native_extras=None)) == ("OMEGA", "QNC", "QNI", "QNR")
    assert _native_extras_argument(argparse.Namespace(source="hrrr", native_extras="none")) == ()
    with pytest.raises(ValueError):
        _native_extras_argument(argparse.Namespace(native_extras="OMEGA,OMEGA"))


def test_the_decoder_reads_the_extras_the_series_fetch_brought(tmp_path):
    from woof.preparation_assets import hrrr_start_decoder_extras

    folder = tmp_path / "hrrr"
    folder.mkdir()
    series = tmp_path / "series.tsv"
    series.write_text(f"0\t{folder / 'hrrr.t15z.wrfnatf00.grib2'}\t{folder / 'hrrr.t15z.soilf00.grib2'}\n")
    assert hrrr_start_decoder_extras(series) == ()  # no manifest: decoded as before
    (folder / "fetch-manifest.json").write_text(json.dumps({"native_extras": ["OMEGA", "QNC", "QNI", "QNR"]}))
    assert hrrr_start_decoder_extras(series) == ("OMEGA", "QNC", "QNI", "QNR")
    (folder / "fetch-manifest.json").write_text(json.dumps({"native_extras": ["QNC"]}))
    assert hrrr_start_decoder_extras(series) == ("QNC",)
    (folder / "fetch-manifest.json").write_text(json.dumps({}))
    assert hrrr_start_decoder_extras(series) == ()
    assert hrrr_start_decoder_extras(None) == ()


def test_a_preparation_beside_its_fetch_reads_the_extras_before_the_manifest_exists(tmp_path, capsys):
    """One ``woof go`` command prepares while it downloads: the manifest comes with the last file."""
    from woof.fetch import _posting_loop, parse_cycle, register_cli
    from woof.ingest.boundary_stream import POSTING_DIRNAME
    from woof.preparation_assets import HRRR_START_EXTRAS, hrrr_start_decoder_extras

    folder = tmp_path / "hrrr"
    series = tmp_path / "series.tsv"
    series.write_text(f"0\t{folder / 'hrrr.t20z.wrfnatf00.grib2'}\t{folder / 'hrrr.t20z.soilf00.grib2'}\n")

    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers())

    def scheduled(*extra):
        args = parser.parse_args(["fetch", "--source", "hrrr", "--cycle", "2025-05-19T20", "--hours", "2",
                                  "--out", str(folder), *extra])
        loop = _posting_loop("hrrr", parse_cycle(args.cycle, "hrrr"), args, leads=(0, 1, 2))
        loop.start()
        return hrrr_start_decoder_extras(series, folder / POSTING_DIRNAME)

    assert scheduled() == HRRR_START_EXTRAS
    assert not (folder / "fetch-manifest.json").exists()
    assert capsys.readouterr().err == ""
    # A fetch that did not ask for them is decoded as before, and the start's lack is said.
    assert scheduled("--native-extras", "none") == ()
    assert "fetched without OMEGA, QNC, QNI, QNR" in capsys.readouterr().err


def test_every_door_that_fetches_an_hrrr_start_asks_for_its_extras(tmp_path, monkeypatch, capsys):
    """Ensemble recipes, the stream and the wizard's printed chain compose a fetch of their own."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    import shlex

    from woof import stream
    from woof.cli import main
    from woof.ensemble.recipes import SourceTrajectory
    from woof.fetch import _native_extras_argument, register_cli
    from woof.preparation_assets import HRRR_START_EXTRAS

    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers())

    def asked(argv):
        return _native_extras_argument(parser.parse_args(["fetch", *argv]))

    start = datetime(2025, 5, 19, 20, tzinfo=timezone.utc)
    argv = SourceTrajectory(source="hrrr", cycle=start).fetch_argv(start, start + timedelta(hours=2), tmp_path)
    assert asked(argv) == HRRR_START_EXTRAS
    earlier = start - timedelta(hours=2)
    argv = SourceTrajectory(source="gfs", cycle=earlier).fetch_argv(earlier, earlier + timedelta(hours=3), tmp_path)
    assert asked(argv) == ()

    calls = []
    monkeypatch.setattr(stream, "fetch_hrrr", lambda **request: calls.append(request))
    monkeypatch.setattr(stream, "check_prior_request", lambda *args, **request: None)
    monkeypatch.setattr(stream, "_declared_runtime_surface", lambda plan: None)
    owner = SimpleNamespace(_ensure_fetch_engine=lambda: ("python", None), progress=print, probe=None,
                            sleeper=None, monotonic=None)
    backend = next(kind for kind in vars(stream).values()
                   if isinstance(kind, type) and "fetch_prefix" in vars(kind) and "bind_plan_authorities" in vars(kind))
    backend.fetch_prefix(owner, SimpleNamespace(area=None, wait_timeout_seconds=1.0, cache_dir=None), start, 1, tmp_path)
    assert tuple(calls[0]["extras"]) == HRRR_START_EXTRAS

    monkeypatch.chdir(tmp_path)
    assert main(["domain", "--source", "hrrr", "--cycle", "2025-05-19T20", "--hours", "2", "--point", "35.3,-97.5",
                 "--root-dx", "3", "--vram-gib", "16", "--out", str(tmp_path / "plains.toml"), "--explain"]) in (0, None)
    printed = capsys.readouterr().out.replace("\\\n", " ")
    fetch = next(line for line in printed.splitlines() if "woof fetch --source hrrr" in line)
    assert asked(shlex.split(fetch.split("woof fetch ", 1)[1])) == HRRR_START_EXTRAS
